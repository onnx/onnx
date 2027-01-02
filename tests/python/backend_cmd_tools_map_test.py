# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

import numpy as np

import onnx
from onnx import MapProto, SequenceProto, TensorProto, helper, numpy_helper
from onnx.backend.test import cmd_tools
from onnx.backend.test.case import model as model_cases
from onnx.backend.test.case.test_case import TestCase

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_generate_data_map_inputs_and_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vector = helper.make_tensor_type_proto(TensorProto.FLOAT, [2])
    ids = helper.make_value_info(
        "ids", helper.make_map_type_proto(TensorProto.INT64, vector)
    )
    labels = helper.make_value_info(
        "labels", helper.make_map_type_proto(TensorProto.STRING, vector)
    )
    # Pass the maps through in reverse order to distinguish input and output slots.
    graph = helper.make_graph([], "maps", [ids, labels], [labels, ids])
    by_id = {
        7: np.array([1, -2], dtype=np.float32),
        -3: np.array([3, 4], dtype=np.float32),
    }
    by_label = {"cat": np.array([5, 6], dtype=np.float32)}
    case = TestCase(
        name="test_maps",
        model_name=graph.name,
        url=None,
        model_dir=None,
        model=helper.make_model(graph),
        data_sets=[([by_id, by_label], [by_label, by_id])],
        kind="simple",
        rtol=0,
        atol=0,
    )
    monkeypatch.setattr(model_cases, "collect_testcases", lambda: [case])
    cmd_tools.generate_data(argparse.Namespace(output=str(tmp_path)))

    directory = tmp_path / case.kind / case.name
    model = onnx.load(directory / "model.onnx")
    onnx.checker.check_model(model)
    assert model.graph == graph
    data = directory / "test_data_set_0"
    expected_ids = ("ids", TensorProto.INT64, {7: [1, -2], -3: [3, 4]})
    expected_labels = ("labels", TensorProto.STRING, {b"cat": [5, 6]})
    for slot, expected in (
        ("input_0", expected_ids),
        ("input_1", expected_labels),
        ("output_0", expected_labels),
        ("output_1", expected_ids),
    ):
        name, key_type, vectors = expected
        proto = MapProto.FromString((data / f"{slot}.pb").read_bytes())
        assert proto.name == name
        assert proto.key_type == key_type
        assert proto.values.elem_type == SequenceProto.TENSOR
        # Check the serialized count before to_dict collapses duplicate keys.
        assert len(proto.keys) + len(proto.string_keys) == len(vectors)
        actual = numpy_helper.to_dict(proto)
        assert actual.keys() == vectors.keys()
        for key, values in vectors.items():
            np.testing.assert_array_equal(
                actual[key], np.array(values, dtype=np.float32), strict=True
            )
