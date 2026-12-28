# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx.reference import ReferenceEvaluator


class TestHardmaxDowngrade:
    def test_hardmax_11_to_10_negative_axis(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            hardmax (float[2, 3, 4] x) => (float[2, 3, 4] y) {
                y = Hardmax <axis = -1> (x)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        assert converted.graph.node[0].attribute[0].i == 2
        x = np.random.default_rng(0).standard_normal((2, 3, 4)).astype(np.float32)
        assert_allclose(
            ReferenceEvaluator(converted).run(None, {"x": x})[0],
            ReferenceEvaluator(model).run(None, {"x": x})[0],
        )

    def test_hardmax_11_to_10_negative_axis_unknown_rank_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            hardmax (float[2, 3, 4] x) => (float[2, 3, 4] y) {
                y = Hardmax <axis = -1> (x)
            }
        """)
        model.graph.input[0].type.tensor_type.ClearField("shape")
        model.graph.output[0].type.tensor_type.ClearField("shape")

        with pytest.raises(RuntimeError, match="input rank is known"):
            onnx.version_converter.convert_version(model, 10)
