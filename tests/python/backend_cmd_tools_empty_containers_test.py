# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

import pytest

from onnx import MapProto, SequenceProto, TensorProto, helper, numpy_helper
from onnx.backend.test import cmd_tools
from onnx.backend.test.case import model as model_cases
from onnx.backend.test.case.test_case import TestCase

if TYPE_CHECKING:
    from pathlib import Path

    from onnx import TypeProto


def _export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, type_proto: TypeProto, value: Any
) -> tuple[bytes, bytes]:
    info = helper.make_value_info("container", type_proto)
    graph = helper.make_graph([], "containers", [info], [info])
    case = TestCase(
        name="test_empty_container",
        model_name=graph.name,
        url=None,
        model_dir=None,
        model=helper.make_model(graph),
        data_sets=[([value], [value])],
        kind="simple",
        rtol=0,
        atol=0,
    )
    monkeypatch.setattr(model_cases, "collect_testcases", lambda: [case])
    cmd_tools.generate_data(argparse.Namespace(output=str(tmp_path)))
    data = tmp_path / case.kind / case.name / "test_data_set_0"
    return (data / "input_0.pb").read_bytes(), (data / "output_0.pb").read_bytes()


@pytest.mark.parametrize(
    ("key_type", "sequence_values"),
    [(TensorProto.STRING, False), (TensorProto.INT64, True)],
)
def test_generate_data_empty_maps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key_type: int,
    sequence_values: bool,
) -> None:
    tensor_type = helper.make_tensor_type_proto(TensorProto.FLOAT, [2])
    value_type = (
        helper.make_sequence_type_proto(tensor_type) if sequence_values else tensor_type
    )
    map_type = helper.make_map_type_proto(key_type, value_type)
    expected_type = SequenceProto.SEQUENCE if sequence_values else SequenceProto.TENSOR

    exported = _export(tmp_path, monkeypatch, map_type, {})

    for data in exported:
        proto = MapProto.FromString(data)
        assert proto.name == "container"
        assert proto.key_type == key_type
        assert proto.HasField("values")
        assert proto.values.elem_type == expected_type
        assert numpy_helper.to_dict(proto) == {}


@pytest.mark.parametrize("value", [[], [[]], [[[]]]])
def test_generate_data_empty_nested_sequences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: list[Any]
) -> None:
    tensor = helper.make_tensor_type_proto(TensorProto.FLOAT, [2])
    sequence = helper.make_sequence_type_proto(tensor)
    nested = helper.make_sequence_type_proto(sequence)
    outer = helper.make_sequence_type_proto(nested)

    exported = _export(tmp_path, monkeypatch, outer, value)

    for data in exported:
        proto = SequenceProto.FromString(data)
        assert proto.name == "container"
        assert proto.elem_type == SequenceProto.SEQUENCE
        for child in proto.sequence_values:
            assert child.elem_type == SequenceProto.SEQUENCE
            for grandchild in child.sequence_values:
                assert grandchild.elem_type == SequenceProto.TENSOR
        assert numpy_helper.to_list(proto) == value


def test_generate_data_empty_sequence_of_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tensor = helper.make_tensor_type_proto(TensorProto.FLOAT, [2])
    map_type = helper.make_map_type_proto(TensorProto.STRING, tensor)
    sequence = helper.make_sequence_type_proto(map_type)

    exported = _export(tmp_path, monkeypatch, sequence, [])

    for data in exported:
        proto = SequenceProto.FromString(data)
        assert proto.name == "container"
        assert proto.elem_type == SequenceProto.MAP
        assert numpy_helper.to_list(proto) == []
