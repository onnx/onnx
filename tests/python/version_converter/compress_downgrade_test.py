# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx.reference import ReferenceEvaluator


class TestCompressDowngrade:
    def test_compress_11_to_10_negative_axis(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            compress (float[2, 3] x, bool[3] c) => (float[2, N] y) {
                y = Compress <axis = -1> (x, c)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        assert converted.graph.node[0].attribute[0].i == 1
        feeds = {
            "x": np.arange(6, dtype=np.float32).reshape(2, 3),
            "c": np.array([True, False, True]),
        }
        assert_allclose(
            ReferenceEvaluator(converted).run(None, feeds)[0],
            ReferenceEvaluator(model).run(None, feeds)[0],
        )

    def test_compress_11_to_10_negative_axis_unknown_rank_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            compress (float[2, 3] x, bool[3] c) => (float[2, N] y) {
                y = Compress <axis = -1> (x, c)
            }
        """)
        model.graph.input[0].type.tensor_type.ClearField("shape")
        model.graph.output[0].type.tensor_type.ClearField("shape")

        with pytest.raises(RuntimeError, match="input rank is known"):
            onnx.version_converter.convert_version(model, 10)
