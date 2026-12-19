# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

import ml_dtypes
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from onnx import checker, helper
from onnx.reference import ReferenceEvaluator

_LOW_PRECISION = [np.float16, ml_dtypes.bfloat16]


def _run_einsum(
    equation: str,
    inputs: list[np.ndarray],
    out_shape: tuple[int, ...],
    *,
    opset: int = 28,
) -> np.ndarray:
    tensor_type = helper.np_dtype_to_tensor_dtype(inputs[0].dtype)
    input_names = [f"X{i}" for i in range(len(inputs))]
    node = helper.make_node("Einsum", input_names, ["Y"], equation=equation)
    graph = helper.make_graph(
        [node],
        "einsum_test",
        [
            helper.make_tensor_value_info(name, tensor_type, val.shape)
            for name, val in zip(input_names, inputs, strict=True)
        ],
        [helper.make_tensor_value_info("Y", tensor_type, out_shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    checker.check_model(model, full_check=True)
    (out,) = ReferenceEvaluator(model).run(
        None, dict(zip(input_names, inputs, strict=True))
    )
    assert isinstance(out, np.ndarray)
    return out


class TestEinsumLowPrecision:
    @pytest.mark.parametrize("dtype", _LOW_PRECISION)
    def test_low_precision_long_slice_avoids_precision_saturation(
        self, dtype: Any
    ) -> None:
        # Summing 4096 ones along axis 0 stalled at 2048 when accumulated in float16.
        x: np.ndarray = np.ones((4096, 2), dtype=dtype)
        opset = 12 if dtype is np.float16 else 28
        out = _run_einsum("ij->j", [x], (2,), opset=opset)
        assert out.dtype == np.dtype(dtype)
        assert_array_equal(out, np.full((2,), 4096.0, dtype=dtype))

    @pytest.mark.parametrize("dtype", _LOW_PRECISION)
    def test_low_precision_cancelling_partial_sums_avoids_overflow(
        self, dtype: Any
    ) -> None:
        # Intermediate sum 256 * 1000 = 256000 exceeds float16 max (65504),
        # while the final value 25600 is representable.
        x = np.concatenate(
            [
                np.full((256, 2), 1000.0, dtype=dtype),
                np.full((256, 2), -900.0, dtype=dtype),
            ],
            axis=0,
        )
        opset = 12 if dtype is np.float16 else 28
        out = _run_einsum("ij->j", [x], (2,), opset=opset)
        assert out.dtype == np.dtype(dtype)
        assert_array_equal(out, np.full((2,), 25600.0, dtype=dtype))

    @pytest.mark.parametrize("dtype", _LOW_PRECISION)
    def test_low_precision_multi_operand_avoids_intermediate_overflow(
        self, dtype: Any
    ) -> None:
        # A @ B = 80000 overflows float16 before scaling by C = 0.5 yields 40000.
        a: np.ndarray = np.array([[40000.0, 40000.0]], dtype=dtype)
        b: np.ndarray = np.array([[1.0], [1.0]], dtype=dtype)
        c: np.ndarray = np.array([[0.5]], dtype=dtype)
        opset = 12 if dtype is np.float16 else 28
        out = _run_einsum("ij,jk,kl->il", [a, b, c], (1, 1), opset=opset)
        assert out.dtype == np.dtype(dtype)
        assert_array_equal(out, np.array([[40000.0]], dtype=dtype))

    @pytest.mark.parametrize("dtype", _LOW_PRECISION)
    def test_low_precision_scalar_inner_product(self, dtype: Any) -> None:
        a: np.ndarray = np.array([1024.0, 1.0, -1024.0], dtype=dtype)
        b: np.ndarray = np.ones((3,), dtype=dtype)
        opset = 12 if dtype is np.float16 else 28
        out = _run_einsum("i,i->", [a, b], (), opset=opset)
        assert out.dtype == np.dtype(dtype)
        assert out.shape == ()
        assert_array_equal(out, np.array(1.0, dtype=dtype))

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
    def test_other_dtypes_unchanged(self, dtype: Any) -> None:
        rng = np.random.default_rng(0)
        if np.issubdtype(dtype, np.integer):
            a: np.ndarray = rng.integers(-5, 6, size=(2, 3, 4), dtype=dtype)
            b: np.ndarray = rng.integers(-5, 6, size=(2, 4, 5), dtype=dtype)
        else:
            a = rng.standard_normal((2, 3, 4)).astype(dtype)
            b = rng.standard_normal((2, 4, 5)).astype(dtype)
        out = _run_einsum("bij,bjk->bik", [a, b], (2, 3, 5), opset=12)
        expected = np.einsum("bij,bjk->bik", a, b, optimize=True).astype(dtype)
        assert out.dtype == np.dtype(dtype)
        if np.issubdtype(dtype, np.integer):
            assert_array_equal(out, expected)
        else:
            assert_allclose(out, expected, rtol=1e-12 if dtype == np.float64 else 1e-6)
