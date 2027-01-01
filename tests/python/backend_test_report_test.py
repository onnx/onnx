# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for the backend coverage report (onnx/backend/test/report/coverage.py)."""

from __future__ import annotations

import csv
import importlib.util
import io
import sys
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

import onnx
from onnx import defs, helper

if importlib.util.find_spec("tabulate") is None:
    # The report only uses tabulate to lay out one text table. Stand in for it
    # while importing the module, so that these tests do not require it.
    _stub = ModuleType("tabulate")
    _stub.tabulate = lambda rows, **_: "\n".join("  ".join(row) for row in rows)  # type: ignore[attr-defined]
    sys.modules["tabulate"] = _stub
    try:
        from onnx.backend.test.report import coverage
    finally:
        del sys.modules["tabulate"]
else:
    from onnx.backend.test.report import coverage

if TYPE_CHECKING:
    from pathlib import Path

COMMON = defs.OpSchema.SupportType.COMMON
EXPERIMENTAL = defs.OpSchema.SupportType.EXPERIMENTAL


def _model(name: str, *op_types: str) -> onnx.ModelProto:
    nodes = [helper.make_node(op_type, ["x"], ["y"]) for op_type in op_types]
    return helper.make_model(helper.make_graph(nodes, name, [], []))


def _report(cov: coverage.Coverage) -> str:
    out = io.StringIO()
    cov.report_text(out)
    return out.getvalue()


@pytest.fixture
def csv_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Enable the CSV report and limit it to four known operators."""
    schemas: list[Any] = [
        SimpleNamespace(name="Relu", domain="", support_level=COMMON),
        SimpleNamespace(name="Abs", domain="", support_level=COMMON),
        SimpleNamespace(name="NewOp", domain="", support_level=EXPERIMENTAL),
        SimpleNamespace(name="Scaler", domain="ai.onnx.ml", support_level=COMMON),
    ]
    monkeypatch.setattr(coverage, "_all_schemas", schemas)
    monkeypatch.setenv("CSVDIR", str(tmp_path))
    return tmp_path


def _write_csv(
    monkeypatch: pytest.MonkeyPatch, backend: str, cov: coverage.Coverage
) -> None:
    monkeypatch.setenv("BACKEND", backend)
    _report(cov)


def _read_csv(path: Path, key: str) -> dict[str, dict[str, str]]:
    with open(path) as f:
        return {row.pop(key): row for row in csv.DictReader(f)}


def test_text_report_counts_operators_and_attribute_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CSVDIR", raising=False)
    nodes = [
        helper.make_node("Gemm", ["a", "b"], ["y"], alpha=alpha, transA=1)
        for alpha in (0.5, 1.5, 0.5)
    ]
    nodes.append(helper.make_node("Transpose", ["x"], ["y"], perm=[1, 0]))
    nodes.append(helper.make_node("Relu", ["x"], ["y"]))
    cov = coverage.Coverage()
    cov.add_proto(
        helper.make_model(helper.make_graph(nodes, "test_g", [], [])), "passed", False
    )
    for op_type in ("Relu", "Abs"):
        cov.add_node(helper.make_node(op_type, ["x"], ["y"]), "loaded")

    text = _report(cov)

    total = len(coverage._all_schemas)
    assert f"Operators (passed/loaded/total): 3/2/{total}\n" in text
    rows = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    gemm = rows.index("Gemm alpha: 2")
    # Attributes that no test sets are listed after the ones that are set.
    assert rows[gemm + 1 : gemm + 4] == ["transA: 1", "beta: 0", "transB: 0"]
    assert "Transpose perm: 1" in rows
    assert "Relu No attributes" in rows
    # Only real models are tracked by name.
    assert not cov.models["passed"]


def test_csv_report_for_one_backend(
    csv_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cov = coverage.Coverage()
    good = _model("good", "Relu")
    cov.add_proto(good, "loaded", True)
    cov.add_proto(good, "passed", True)
    cov.add_proto(_model("bad", "Relu", "Abs"), "loaded", True)
    _write_csv(monkeypatch, "backend_a", cov)

    nodes = _read_csv(csv_dir / "nodes.csv", "Op")
    assert nodes == {
        "Abs": {"backend_a": "Failed!"},
        "NewOp (Experimental)": {"backend_a": "Failed!"},
        "Relu": {"backend_a": "Passed!"},
        "Summary": {"backend_a": "1/3 node tests passed"},
    }
    models = _read_csv(csv_dir / "models.csv", "Model")
    assert models == {
        "good": {"backend_a": "1/1 nodes covered: Passed!"},
        "bad": {"backend_a": "1/2 nodes covered: Failed!"},
        "Summary": {"backend_a": "1/2 model tests passed"},
    }
    assert (csv_dir / "metadata.csv").read_text().startswith("Latest Update,")


def test_csv_report_merges_backends(
    csv_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = coverage.Coverage()
    first.add_proto(_model("shared", "Relu"), "passed", True)
    _write_csv(monkeypatch, "backend_a", first)

    second = coverage.Coverage()
    second.add_proto(_model("shared", "Abs"), "loaded", True)
    second.add_proto(_model("only_b", "Abs"), "passed", True)
    # An operator that the existing file does not know yet.
    coverage._all_schemas.append(
        SimpleNamespace(name="Tan", domain="", support_level=COMMON)  # type: ignore[arg-type]
    )
    _write_csv(monkeypatch, "backend_b", second)

    nodes = _read_csv(csv_dir / "nodes.csv", "Op")
    assert nodes["Relu"] == {"backend_a": "Passed!", "backend_b": "Failed!"}
    assert nodes["Abs"] == {"backend_a": "Failed!", "backend_b": "Passed!"}
    assert nodes["Tan"] == {"backend_a": "Skipped!", "backend_b": "Failed!"}
    assert nodes["Summary"] == {
        "backend_a": "1/3 node tests passed",
        "backend_b": "1/4 node tests passed",
    }
    models = _read_csv(csv_dir / "models.csv", "Model")
    assert models["shared"] == {
        "backend_a": "1/1 nodes covered: Passed!",
        "backend_b": "1/1 nodes covered: Failed!",
    }
    assert models["only_b"]["backend_a"] == "Skipped!"
    assert models["Summary"] == {
        "backend_a": "1/1 model tests passed",
        "backend_b": "1/2 model tests passed",
    }


def test_csv_report_replaces_earlier_result_of_the_same_backend(
    csv_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = coverage.Coverage()
    failed.add_proto(_model("model", "Relu"), "loaded", True)
    _write_csv(monkeypatch, "backend_a", failed)
    passed = coverage.Coverage()
    passed.add_proto(_model("model", "Relu"), "passed", True)
    _write_csv(monkeypatch, "backend_a", passed)

    nodes = _read_csv(csv_dir / "nodes.csv", "Op")
    assert nodes["Relu"] == {"backend_a": "Passed!"}
    assert nodes["Summary"] == {"backend_a": "1/3 node tests passed"}
    models = _read_csv(csv_dir / "models.csv", "Model")
    assert models["model"] == {"backend_a": "1/1 nodes covered: Passed!"}
    assert models["Summary"] == {"backend_a": "1/1 model tests passed"}


def test_coverage_objects_reject_mixed_names() -> None:
    node = coverage.NodeCoverage()
    node.add(helper.make_node("Relu", ["x"], ["y"]))
    with pytest.raises(AssertionError):
        node.add(helper.make_node("Abs", ["x"], ["y"]))
    attr = coverage.AttrCoverage()
    attr.add(helper.make_attribute("axis", 1))
    with pytest.raises(AssertionError):
        attr.add(helper.make_attribute("perm", [1]))
    model = coverage.ModelCoverage()
    model.add(_model("a", "Relu"))
    with pytest.raises(AssertionError):
        model.add(_model("b", "Relu"))
