# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx.reference import ReferenceEvaluator


class TestTopKDowngrade:
    def test_topk_uses_values_type_for_untyped_input(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11, "custom" : 1]>
            topk () => (int32[2] values, int64[2] indices) {
                x = custom.Source ()
                k = Constant <value = int64[1] {2}> ()
                values, indices = TopK (x, k)
            }
        """)
        with pytest.raises(RuntimeError, match="float16, float and double"):
            onnx.version_converter.convert_version(model, 10)

    @pytest.mark.parametrize(
        "attrs", ["axis = -1", "axis = 1, largest = 1, sorted = 1"]
    )
    def test_topk_11_to_10(self, attrs) -> None:
        model = onnx.parser.parse_model(f"""
            <ir_version: 6, opset_import: ["" : 11]>
            topk (float[2, 3] x) => (float[2, 2] values, int64[2, 2] indices) {{
                k = Constant <value = int64[1] {{2}}> ()
                values, indices = TopK <{attrs}> (x, k)
            }}
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        x = np.array([[3, 1, 2], [0, 5, 4]], dtype=np.float32)
        for got, expected in zip(
            ReferenceEvaluator(converted).run(None, {"x": x}),
            ReferenceEvaluator(model).run(None, {"x": x}),
            strict=True,
        ):
            assert_allclose(got, expected)

    @pytest.mark.parametrize(
        ("dtype", "attrs", "match"),
        [
            ("float", "largest = 0", "largest must be 1"),
            ("float", "sorted = 0", "sorted must be 1"),
            ("int32", "axis = -1", "float16, float and double"),
        ],
    )
    def test_topk_11_to_10_unsupported_fails(self, dtype, attrs, match) -> None:
        model = onnx.parser.parse_model(f"""
            <ir_version: 6, opset_import: ["" : 11]>
            topk ({dtype}[2, 3] x) => ({dtype}[2, 2] values, int64[2, 2] indices) {{
                k = Constant <value = int64[1] {{2}}> ()
                values, indices = TopK <{attrs}> (x, k)
            }}
        """)

        with pytest.raises(RuntimeError, match=match):
            onnx.version_converter.convert_version(model, 10)
