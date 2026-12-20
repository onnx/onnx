# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx.reference import ReferenceEvaluator


class TestSqueezeDowngrade:
    def test_squeeze_11_to_10_negative_axes(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            squeeze (float[2, 1, 3] x) => (float[2, 3] y) {
                y = Squeeze <axes = [-2]> (x)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        assert list(converted.graph.node[0].attribute[0].ints) == [1]
        x = np.arange(6, dtype=np.float32).reshape(2, 1, 3)
        assert_allclose(
            ReferenceEvaluator(converted).run(None, {"x": x})[0],
            ReferenceEvaluator(model).run(None, {"x": x})[0],
        )

    def test_squeeze_11_to_10_negative_axes_unknown_rank_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            squeeze (float[2, 1, 3] x) => (float[2, 3] y) {
                y = Squeeze <axes = [-2]> (x)
            }
        """)
        model.graph.input[0].type.tensor_type.ClearField("shape")
        model.graph.output[0].type.tensor_type.ClearField("shape")

        with pytest.raises(RuntimeError, match="input rank is known"):
            onnx.version_converter.convert_version(model, 10)

    def test_squeeze_11_to_10_mixed_sign_axes(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            squeeze (float[2, 1, 1] x) => (float[2] y) {
                y = Squeeze <axes = [-1, 1]> (x)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        assert list(converted.graph.node[0].attribute[0].ints) == [1, 2]

    def test_squeeze_11_to_10_repeated_axis(self) -> None:
        # -2 and 1 name the same dimension of a rank-3 input.
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            squeeze (float[2, 1, 1] x) => (float[2] y) {
                y = Squeeze <axes = [-2, 1, 2]> (x)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        assert list(converted.graph.node[0].attribute[0].ints) == [1, 2]
