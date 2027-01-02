# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse

import numpy as np
import pytest

import onnx
from onnx import OptionalProto, numpy_helper
from onnx.backend.test import cmd_tools
from onnx.backend.test.case import model as model_cases


@pytest.mark.parametrize("value", [None, np.array([1, -2], dtype=np.float32)])
def test_generate_data_optional_round_trip(tmp_path, monkeypatch, value) -> None:
    model = onnx.parser.parse_model(
        """
        <ir_version: 8, opset_import: ["": 16]>
        optional_identity (optional(float[2]) x) => (optional(float[2]) y) {
            y = Identity(x)
        }
        """
    )
    cases = []
    monkeypatch.setattr(model_cases, "_SimpleModelTestCases", cases)
    model_cases.expect(model, inputs=[value], outputs=[value])
    monkeypatch.setattr(model_cases, "collect_testcases", lambda: cases)

    cmd_tools.generate_data(argparse.Namespace(output=str(tmp_path)))

    generated = tmp_path / "simple" / model.graph.name
    assert onnx.load(generated / "model.onnx") == model
    data_dir = generated / "test_data_set_0"
    for filename, name in (("input_0.pb", "x"), ("output_0.pb", "y")):
        proto = OptionalProto.FromString((data_dir / filename).read_bytes())
        assert proto.name == name
        if value is None:
            assert proto.elem_type == OptionalProto.UNDEFINED
            assert not proto.HasField("tensor_value")
        else:
            assert proto.elem_type == OptionalProto.TENSOR
            np.testing.assert_array_equal(
                numpy_helper.to_optional(proto), value, strict=True
            )
