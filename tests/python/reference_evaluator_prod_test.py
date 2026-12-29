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


def _run_cumprod(
    x: np.ndarray,
    axis: int = 0,
    exclusive: int = 0,
    reverse: int = 0,
    opset: int = 26,
) -> np.ndarray:
    axis_arr = np.array(axis, dtype=np.int64)
    node = helper.make_node(
        "CumProd",
        ["x", "axis"],
        ["y"],
        exclusive=exclusive,
        reverse=reverse,
    )
    graph = helper.make_graph(
        [node],
        "cumprod_test",
        [
            helper.make_tensor_value_info(
                "x", helper.np_dtype_to_tensor_dtype(x.dtype), x.shape
            ),
            helper.make_tensor_value_info(
                "axis", helper.np_dtype_to_tensor_dtype(axis_arr.dtype), ()
            ),
        ],
        [
            helper.make_tensor_value_info(
                "y", helper.np_dtype_to_tensor_dtype(x.dtype), x.shape
            )
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    checker.check_model(model)
    (out,) = ReferenceEvaluator(model).run(None, {"x": x, "axis": axis_arr})
    assert isinstance(out, np.ndarray)
    return out


def _run_reduce_prod(
    data: np.ndarray,
    axes: list[int] | None = None,
    keepdims: int = 1,
    opset: int = 18,
    noop_with_empty_axes: int = 0,
) -> np.ndarray:
    inputs: dict[str, np.ndarray] = {"data": data}
    node_inputs = ["data"]
    attrs: dict[str, Any] = {"keepdims": keepdims}
    if opset >= 18:
        attrs["noop_with_empty_axes"] = noop_with_empty_axes
        if axes is not None:
            axes_arr = np.array(axes, dtype=np.int64)
            inputs["axes"] = axes_arr
            node_inputs.append("axes")
    elif axes is not None:
        attrs["axes"] = axes

    node = helper.make_node("ReduceProd", node_inputs, ["y"], **attrs)
    if opset >= 18 and noop_with_empty_axes and axes == []:
        out_shape: tuple[int, ...] = data.shape
    else:
        norm_axes = (
            tuple(range(data.ndim)) if not axes else tuple(a % data.ndim for a in axes)
        )
        if keepdims:
            out_shape = tuple(
                1 if i in norm_axes else dim for i, dim in enumerate(data.shape)
            )
        else:
            out_shape = tuple(
                dim for i, dim in enumerate(data.shape) if i not in norm_axes
            )
    graph = helper.make_graph(
        [node],
        "reduce_prod_test",
        [
            helper.make_tensor_value_info(
                name, helper.np_dtype_to_tensor_dtype(val.dtype), val.shape
            )
            for name, val in inputs.items()
        ],
        [
            helper.make_tensor_value_info(
                "y", helper.np_dtype_to_tensor_dtype(data.dtype), out_shape
            )
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    checker.check_model(model)
    (out,) = ReferenceEvaluator(model).run(None, inputs)
    assert isinstance(out, np.ndarray)
    return out


class TestCumProdLowPrecision:
    def test_float16_intermediate_overflow_recovers(self) -> None:
        # 256 * 256 = 65536 overflows float16 (max 65504), but multiplying by
        # 1/256 yields 256, which is exactly representable in float16.
        x = np.array([256.0, 256.0, 1.0 / 256.0], dtype=np.float16)
        with np.errstate(over="ignore"):
            out = _run_cumprod(x, axis=0)
        assert out.dtype == np.float16
        assert_array_equal(out, np.array([256.0, np.inf, 256.0], dtype=np.float16))

    def test_float16_exclusive_intermediate_overflow(self) -> None:
        x = np.array([256.0, 256.0, 1.0 / 256.0, 1.0], dtype=np.float16)
        with np.errstate(over="ignore"):
            out = _run_cumprod(x, axis=0, exclusive=1)
        assert out.dtype == np.float16
        assert_array_equal(out, np.array([1.0, 256.0, np.inf, 256.0], dtype=np.float16))

    def test_float16_reverse_intermediate_underflow(self) -> None:
        # From the back, (1/16)^8 = 2^-32 underflows float16 to 0.0, while the
        # full product with 16^8 is exactly 1.0.
        x = np.array([16.0] * 8 + [0.0625] * 8, dtype=np.float16)
        out = _run_cumprod(x, axis=0, reverse=1)
        assert out.dtype == np.float16
        assert_allclose(out[0], np.float16(1.0))

    def test_bfloat16_accumulation_precision(self) -> None:
        # 1.0078125 = 1 + 2^-7 is exact in bfloat16; repeated bfloat16 rounding
        # drifts to 2.0625 instead of the float32-accumulated 2.171875.
        x = np.full(100, 1.0078125, dtype=ml_dtypes.bfloat16)
        out = _run_cumprod(x, axis=0)
        expected = np.cumprod(x.astype(np.float32), axis=0).astype(ml_dtypes.bfloat16)
        assert out.dtype == ml_dtypes.bfloat16
        assert_array_equal(out, expected)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
    def test_other_dtypes_preserved(self, dtype: np.dtype) -> None:
        x = np.array([1, 2, 3, 4], dtype=dtype)
        out = _run_cumprod(x, axis=0)
        assert out.dtype == dtype
        assert_array_equal(out, np.cumprod(x, axis=0))


class TestReduceProdLowPrecision:
    @pytest.mark.parametrize("opset", [13, 18])
    @pytest.mark.parametrize("keepdims", [0, 1])
    def test_float16_strided_axis_intermediate_overflow(
        self, opset: int, keepdims: int
    ) -> None:
        # Along axis=0, 256 * 256 = 65536 overflows float16 before * (1/256)
        # brings the product back to 256.
        data = np.array(
            [[256.0, 1.0], [256.0, 2.0], [1.0 / 256.0, 3.0]], dtype=np.float16
        )
        out = _run_reduce_prod(data, axes=[0], keepdims=keepdims, opset=opset)
        expected = np.array([256.0, 6.0], dtype=np.float16)
        if keepdims:
            expected = expected.reshape(1, 2)
        assert out.dtype == np.float16
        assert_array_equal(out, expected)

    @pytest.mark.parametrize("opset", [13, 18])
    @pytest.mark.parametrize("keepdims", [0, 1])
    def test_bfloat16_accumulation_precision(self, opset: int, keepdims: int) -> None:
        data = np.full(100, 1.0078125, dtype=ml_dtypes.bfloat16)
        out = _run_reduce_prod(data, axes=[0], keepdims=keepdims, opset=opset)
        reduced = (
            np.prod(data.astype(np.float32), axis=(0,), keepdims=True)
            if keepdims
            else np.prod(data.astype(np.float32), axis=(0,), keepdims=False)
        )
        expected = np.asarray(reduced, dtype=ml_dtypes.bfloat16)
        assert out.dtype == ml_dtypes.bfloat16
        assert out.shape == expected.shape
        assert_array_equal(out, expected)

    def test_float16_noop_with_empty_axes(self) -> None:
        data = np.array([2.0, 3.0], dtype=np.float16)
        out = _run_reduce_prod(
            data, axes=[], keepdims=1, opset=18, noop_with_empty_axes=1
        )
        assert out.dtype == np.float16
        assert_array_equal(out, data)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
    def test_other_dtypes_preserved(self, dtype: np.dtype) -> None:
        data = np.array([[1, 2], [3, 4]], dtype=dtype)
        out = _run_reduce_prod(data, axes=[0], keepdims=0, opset=18)
        assert out.dtype == dtype
        assert_array_equal(out, np.array([3, 8], dtype=dtype))
