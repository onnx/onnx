# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for the operator test coverage report (onnx/backend/test/stat_coverage.py)."""

from __future__ import annotations

import io
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import onnx
from onnx import TensorProto, defs, helper
from onnx.backend.test import loader, stat_coverage

DOCS_DIR = Path(__file__).parents[2] / "docs"
HAS_ML = stat_coverage.is_ml(defs.get_all_schemas())
COMMON = defs.OpSchema.SupportType.COMMON
EXPERIMENTAL = defs.OpSchema.SupportType.EXPERIMENTAL


@pytest.fixture(autouse=True)
def _restore_covered_operators(monkeypatch: pytest.MonkeyPatch) -> None:
    # gen_node_test_coverage() stores its result in these module globals.
    monkeypatch.setattr(stat_coverage, "common_covered", [])
    monkeypatch.setattr(stat_coverage, "experimental_covered", [])


def _schema(name: str, support_level: Any = COMMON, domain: str = "") -> Any:
    return SimpleNamespace(name=name, support_level=support_level, domain=domain)


def _use_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *models: onnx.ModelProto
) -> None:
    """Make the report read these models instead of the real model tests."""
    tests = []
    for model in models:
        name = model.graph.name
        (tmp_path / name).mkdir()
        onnx.save(model, tmp_path / name / "model.onnx")
        tests.append(SimpleNamespace(url=f"https://example.com/{name}", name=name))
    monkeypatch.setattr(stat_coverage, "load_model_tests", lambda kind: tests)  # noqa: ARG005
    monkeypatch.setattr(
        stat_coverage.Runner,
        "prepare_model_data",
        lambda model_test: str(tmp_path / model_test.name),
    )


def _model(name: str, nodes: list[onnx.NodeProto], domain: str = "") -> onnx.ModelProto:
    graph = helper.make_graph(nodes, name, [], [])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid(domain, 1)])


@pytest.mark.skipif(not HAS_ML, reason="ONNX was built without ai.onnx.ml")
def test_main_reproduces_committed_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ["TestCoverage.md", "TestCoverage-ml.md"]
    if not all((DOCS_DIR / name).is_file() for name in names):
        pytest.skip("Coverage reports are not included in source distributions")
    # main() finds the docs directory and the light models relative to the script.
    script_dir = tmp_path / "onnx" / "backend" / "test"
    shutil.copytree(Path(loader.DATA_DIR) / "light", script_dir / "data" / "light")
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(stat_coverage, "__file__", str(script_dir / "stat_coverage.py"))

    stat_coverage.main()

    assert sorted(p.name for p in (tmp_path / "docs").iterdir()) == sorted(names)
    for name in names:
        generated = (tmp_path / "docs" / name).read_text(encoding="utf-8")
        committed = (DOCS_DIR / name).read_text(encoding="utf-8")
        # Not a plain assert: pytest would diff files of several megabytes.
        if generated != committed:
            pytest.fail(
                f"docs/{name} is outdated, "
                "run python onnx/backend/test/stat_coverage.py"
            )


def test_missing_light_model_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "onnx" / "backend" / "test" / "stat_coverage.py"
    monkeypatch.setattr(stat_coverage, "__file__", str(script))
    with pytest.raises(FileNotFoundError, match="Unable to find model"):
        stat_coverage.gen_model_test_coverage([], io.StringIO(), False)


def test_node_coverage_counts_and_sections(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        stat_coverage,
        "collect_snippets",
        lambda: {"Tested": [("b", "code_b"), ("a", "code_a")], "NewTested": []},
    )
    schemas = [
        _schema("Tested"),
        _schema("Untested"),
        _schema("RandomNormal"),
        _schema("NewTested", EXPERIMENTAL),
        _schema("NewUntested", EXPERIMENTAL),
        _schema("OtherDomain", domain="ai.onnx.ml"),
    ]
    out = io.StringIO()
    stat_coverage.gen_node_test_coverage(schemas, out, False)
    text = out.getvalue()

    # Random generators cannot be tested by value and do not count as gaps.
    assert "covered 1/2 (50.00%, 1 generators excluded) common operators" in text
    assert "covered 1/2 (50.00%, 0 generators excluded) experimental operators" in text
    assert "### Tested\nThere are 2 test cases" in text
    assert text.index("<summary>a</summary>") < text.index("<summary>b</summary>")
    assert "### Untested (call for test cases)" in text
    assert "### RandomNormal (random generator operator)" in text
    assert "OtherDomain" not in text
    assert stat_coverage.common_covered == ["Tested"]
    assert stat_coverage.experimental_covered == ["NewTested"]


def test_node_coverage_without_operators() -> None:
    out = io.StringIO()
    stat_coverage.gen_node_test_coverage([], out, True)
    assert "covered 0/0 (N/A) common operators" in out.getvalue()
    assert "covered 0/0 (N/A) experimental operators" in out.getvalue()


def _tensor(value: float) -> TensorProto:
    return helper.make_tensor("t", TensorProto.FLOAT, [1], [value])


def _graph(name: str) -> onnx.GraphProto:
    return helper.make_graph([], name, [], [])


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(1.0, 2.0, id="float"),
        pytest.param(1, 2, id="int"),
        pytest.param("a", "b", id="string"),
        pytest.param(_tensor(1), _tensor(2), id="tensor"),
        pytest.param(_graph("a"), _graph("b"), id="graph"),
        pytest.param([1.0], [2.0], id="floats"),
        pytest.param([1], [2], id="ints"),
        pytest.param(["a"], ["b"], id="strings"),
        pytest.param([_tensor(1)], [_tensor(2)], id="tensors"),
        pytest.param([_graph("a")], [_graph("b")], id="graphs"),
    ],
)
def test_model_coverage_counts_distinct_attribute_values(
    first: Any, second: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nodes = [
        helper.make_node("Tested", [], [], used=value)
        for value in (first, second, first)
    ]
    nodes.append(helper.make_node("Untested", [], [], used=first))
    _use_models(monkeypatch, tmp_path, _model("model", nodes))
    monkeypatch.setattr(stat_coverage, "common_covered", ["Tested"])
    schema = SimpleNamespace(name="Tested", attributes={"used": None, "unused": None})

    out = io.StringIO()
    stat_coverage.gen_model_test_coverage([schema], out, False)  # type: ignore[list-item]
    text = out.getvalue()

    assert "## model\n" in text
    assert "(75.0%)" in text
    assert "<summary>Tested: 1 out of 2 attributes covered</summary>" in text
    assert "unused: 0\nused: 2\n" in text
    assert "Untested" not in text


def test_ml_report_only_lists_models_with_ml_operators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    core = _model("core_model", [helper.make_node("A", [], [])])
    ml = _model("ml_model", [helper.make_node("B", [], [])], "ai.onnx.ml")
    _use_models(monkeypatch, tmp_path, core, ml)
    out = io.StringIO()
    stat_coverage.gen_model_test_coverage([], out, True)
    assert "## ml_model\n" in out.getvalue()
    assert "core_model" not in out.getvalue()
    assert "No model tests present" not in out.getvalue()


def test_ml_report_without_ml_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_models(
        monkeypatch, tmp_path, _model("core_model", [helper.make_node("A", [], [])])
    )
    out = io.StringIO()
    stat_coverage.gen_model_test_coverage([], out, True)
    assert "No model tests present for selected domain" in out.getvalue()
