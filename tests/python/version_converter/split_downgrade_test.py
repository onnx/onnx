# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx.reference import ReferenceEvaluator


class TestSplitDowngrade:
    def test_split_11_to_10_negative_axis(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            split (float[2, 3] x) => (float[2, 1] a, float[2, 2] b) {
                a, b = Split <axis = -1, split = [1, 2]> (x)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        axis = next(a for a in converted.graph.node[0].attribute if a.name == "axis")
        assert axis.i == 1
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        for got, expected in zip(
            ReferenceEvaluator(converted).run(None, {"x": x}),
            ReferenceEvaluator(model).run(None, {"x": x}),
            strict=True,
        ):
            assert_allclose(got, expected)

    def test_split_11_to_10_negative_axis_unknown_rank_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            split (float[2, 3] x) => (float[2, 1] a, float[2, 2] b) {
                a, b = Split <axis = -1, split = [1, 2]> (x)
            }
        """)
        model.graph.input[0].type.tensor_type.ClearField("shape")
        for output in model.graph.output:
            output.type.tensor_type.ClearField("shape")

        with pytest.raises(RuntimeError, match="input rank is known"):
            onnx.version_converter.convert_version(model, 10)
