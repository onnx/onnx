# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
import runpy
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import onnx
from onnx import TensorProto, defs, helper, version_converter

FUZZ_DIR = Path(__file__).resolve().parents[2] / "onnx" / "fuzz"


class _ScriptedFDP:
    """Returns scripted values first, then the minimum of each range."""

    def __init__(self, ints=(), bools=()):
        self._ints = list(ints)
        self._bools = list(bools)

    def ConsumeIntInRange(self, low: int, high: int) -> int:
        value = self._ints.pop(0) if self._ints else low
        assert low <= value <= high
        return value

    def ConsumeBool(self) -> bool:
        return self._bools.pop(0) if self._bools else False


@pytest.fixture
def harness(monkeypatch):
    atheris = SimpleNamespace(
        instrument_imports=contextlib.nullcontext, FuzzedDataProvider=Mock()
    )
    monkeypatch.setitem(sys.modules, "atheris", atheris)
    return runpy.run_path(str(FUZZ_DIR / "fuzz_version_converter.py"))


def _relu_model(opset: int = 15) -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node("Relu", ["X"], ["Y"])],
        "relu",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


def test_seed_models_reach_version_converter(harness, monkeypatch, tmp_path) -> None:
    generator = runpy.run_path(str(FUZZ_DIR / "make_seed_corpus.py"))
    archives = [
        tmp_path / f"{name}.zip" for name in ("vc", "parser", "checker", "shape")
    ]
    monkeypatch.setattr(sys, "argv", ["make_seed_corpus.py", *map(str, archives)])
    assert generator["main"]() == 0

    convert = Mock(wraps=version_converter.convert_version)
    monkeypatch.setattr(version_converter, "convert_version", convert)
    with zipfile.ZipFile(archives[0]) as corpus:
        names = corpus.namelist()
        assert names
        for name in names:
            harness["TestOneInput"](corpus.read(name))
    assert convert.called
    harness["atheris"].FuzzedDataProvider.assert_not_called()


@pytest.mark.parametrize("opset", [8, 12, 16, 20])
def test_raw_model_always_takes_raw_path(harness, monkeypatch, opset: int) -> None:
    raw = _relu_model(opset).SerializeToString()
    convert = Mock(side_effect=lambda _model, target: _relu_model(target))
    monkeypatch.setattr(version_converter, "convert_version", convert)

    harness["TestOneInput"](raw)

    assert convert.called
    assert convert.call_args_list[0].args[0].graph.name == "relu"
    harness["atheris"].FuzzedDataProvider.assert_not_called()


def test_invalid_bytes_without_structured_toggle_are_ignored(
    harness, monkeypatch
) -> None:
    convert = Mock()
    monkeypatch.setattr(version_converter, "convert_version", convert)

    harness["TestOneInput"](b"\xff\xff\xff\x00")

    convert.assert_not_called()
    harness["atheris"].FuzzedDataProvider.assert_not_called()


def test_structured_fallback_builds_and_converts(harness, monkeypatch) -> None:
    relu_idx = next(
        i
        for i, schema in enumerate(harness["_SCHEMAS"])
        if schema.name == "Relu" and schema.since_version == 14
    )
    fdp = _ScriptedFDP(ints=[relu_idx, 1, 1, 0, 0, 1, 0, 2, 10])
    harness["atheris"].FuzzedDataProvider = Mock(return_value=fdp)

    convert = Mock(wraps=version_converter.convert_version)
    monkeypatch.setattr(version_converter, "convert_version", convert)

    harness["TestOneInput"](b"\xff\xff\xff\x05")

    assert convert.called
    targets = [call.args[1] for call in convert.call_args_list]
    assert 13 in targets
    assert 15 in targets
    assert 10 in targets


@pytest.mark.parametrize("n_inputs", [0, 1])
def test_subgraph_can_hold_schema_node(harness, n_inputs: int) -> None:
    schema_idx = next(
        i
        for i, schema in enumerate(harness["_SCHEMAS"])
        if schema.name == "Relu" and schema.since_version == 6
    )
    fdp = _ScriptedFDP(ints=[3, schema_idx, n_inputs])

    graph = harness["_make_subgraph"](fdp, "branch")

    assert [node.op_type for node in graph.node] == ["Relu"]
    assert len(graph.node[0].input) == n_inputs
    assert [value.name for value in graph.input] == list(graph.node[0].input)


def test_candidate_target_versions(harness) -> None:
    latest = defs.onnx_opset_version()
    model = _relu_model(12)
    assert harness["_candidate_target_versions"](model, extra_target=7) == [
        11,
        13,
        latest,
        7,
    ]
    assert harness["_candidate_target_versions"](model, extra_target=12) == [
        11,
        13,
        latest,
    ]
    assert harness["_candidate_target_versions"](model, extra_target=13) == [
        11,
        13,
        latest,
    ]
    assert harness["_candidate_target_versions"](_relu_model(1)) == [2, latest]
    assert harness["_candidate_target_versions"](_relu_model(latest)) == [latest - 1]


def test_invalid_converted_model_is_a_finding(harness, monkeypatch) -> None:
    valid_model = _relu_model(15)

    def _broken_convert(_model, target):
        broken = _relu_model(target)
        broken.graph.node[0].input.append("missing_input")
        return broken

    monkeypatch.setattr(
        version_converter, "convert_version", Mock(side_effect=_broken_convert)
    )

    with pytest.raises(AssertionError, match="produced an invalid model"):
        harness["TestOneInput"](valid_model.SerializeToString())


def test_mismatched_converted_opset_is_a_finding(harness, monkeypatch) -> None:
    valid_model = _relu_model(15)
    wrong_opset = _relu_model(15)
    monkeypatch.setattr(
        version_converter, "convert_version", Mock(return_value=wrong_opset)
    )

    with pytest.raises(AssertionError, match="Converted model has opset"):
        harness["TestOneInput"](valid_model.SerializeToString())


def test_conversion_exception_is_ignored(harness, monkeypatch) -> None:
    valid_model = _relu_model(15)
    monkeypatch.setattr(
        version_converter,
        "convert_version",
        Mock(side_effect=version_converter.ConvertError("unsupported")),
    )
    harness["TestOneInput"](valid_model.SerializeToString())
