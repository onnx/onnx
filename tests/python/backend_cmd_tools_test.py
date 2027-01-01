# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Cover sequence inputs/outputs in cmd_tools.generate_data (WP2, #9193)."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

import numpy as np

import onnx
from onnx import SequenceProto, TensorProto, checker, helper, numpy_helper
from onnx.backend.test import cmd_tools
from onnx.backend.test.case import model as model_cases
from onnx.backend.test.case.test_case import TestCase

if TYPE_CHECKING:
    import pathlib


def _sequence_model() -> onnx.ModelProto:
    seq_type = helper.make_sequence_type_proto(
        helper.make_tensor_type_proto(TensorProto.FLOAT, [2])
    )
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "sequence-identity",
        [helper.make_value_info("input", seq_type)],
        [helper.make_value_info("output", seq_type)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    checker.check_model(model)
    return model


def test_generate_data_sequence_input_output(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    nonempty = [np.array([1, 2], dtype=np.float32), np.array([3, 4], dtype=np.float32)]
    case = TestCase(
        name="test_sequence_export",
        model_name="test_sequence_export",
        url=None,
        model_dir=None,
        model=_sequence_model(),
        data_sets=[([nonempty], [nonempty]), ([[]], [[]])],
        kind="simple",
        rtol=1e-5,
        atol=1e-8,
    )
    monkeypatch.setattr(model_cases, "collect_testcases", lambda: [case])
    cmd_tools.generate_data(argparse.Namespace(output=str(tmp_path)))

    generated = tmp_path / "simple" / "test_sequence_export"
    checker.check_model(onnx.load(generated / "model.onnx"))

    for i, expected in enumerate((nonempty, [])):
        for prefix, name in (("input", "input"), ("output", "output")):
            proto = onnx.SequenceProto()
            proto.ParseFromString(
                (generated / f"test_data_set_{i}" / f"{prefix}_0.pb").read_bytes()
            )
            assert proto.name == name
            assert proto.elem_type == SequenceProto.TENSOR
            actual = numpy_helper.to_list(proto)
            assert len(actual) == len(expected)
            for got, want in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(got, want, strict=True)
