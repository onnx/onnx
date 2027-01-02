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


def _run_conv(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None = None,
    *,
    group: int = 1,
    opset: int = 22,
) -> np.ndarray:
    tensor_type = helper.np_dtype_to_tensor_dtype(x.dtype)
    inputs: dict[str, np.ndarray] = {"X": x, "W": w}
    input_names = ["X", "W"]
    if b is not None:
        inputs["B"] = b
        input_names.append("B")
    node = helper.make_node("Conv", input_names, ["Y"], group=group)
    out_shape = (x.shape[0], w.shape[0], *x.shape[2:])
    graph = helper.make_graph(
        [node],
        "conv_test",
        [
            helper.make_tensor_value_info(name, tensor_type, val.shape)
            for name, val in inputs.items()
        ],
        [helper.make_tensor_value_info("Y", tensor_type, out_shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    checker.check_model(model, full_check=True)
    (out,) = ReferenceEvaluator(model).run(None, inputs)
    assert isinstance(out, np.ndarray)
    return out


class TestConvLowPrecision:
    @pytest.mark.parametrize("dtype", _LOW_PRECISION)
    def test_low_precision_bias_cancellation_avoids_overflow(self, dtype: Any) -> None:
        # Channel dot product 40000 + 40000 = 80000 overflows float16 (max 65504),
        # while adding bias -40000 yields a representable result of 40000.
        x: np.ndarray = np.array([40000.0, 40000.0], dtype=dtype).reshape(1, 2, 1, 1)
        w: np.ndarray = np.ones((1, 2, 1, 1), dtype=dtype)
        b: np.ndarray = np.array([-40000.0], dtype=dtype)
        out = _run_conv(x, w, b)
        assert out.dtype == np.dtype(dtype)
        assert_array_equal(out, np.array([[[[40000.0]]]], dtype=dtype))

    @pytest.mark.parametrize("dtype", _LOW_PRECISION)
    def test_low_precision_intermediate_rounding_before_bias(self, dtype: Any) -> None:
        # In float16, 2048 + 1 rounds back to 2048 before adding bias -2048,
        # returning 0 instead of 1.
        x: np.ndarray = np.array([2048.0, 1.0], dtype=dtype).reshape(1, 2, 1, 1)
        w: np.ndarray = np.ones((1, 2, 1, 1), dtype=dtype)
        b: np.ndarray = np.array([-2048.0], dtype=dtype)
        out = _run_conv(x, w, b)
        assert out.dtype == np.dtype(dtype)
        assert_array_equal(out, np.array([[[[1.0]]]], dtype=dtype))

    @pytest.mark.parametrize("dtype", _LOW_PRECISION)
    def test_low_precision_grouped_multi_channel_bias(self, dtype: Any) -> None:
        # Verify both multi-channel bias path (B.size > 1) and group > 1.
        x: np.ndarray = np.array([40000.0, 40000.0, 2048.0, 1.0], dtype=dtype).reshape(
            1, 4, 1, 1
        )
        w: np.ndarray = np.ones((2, 2, 1, 1), dtype=dtype)
        b: np.ndarray = np.array([-40000.0, -2048.0], dtype=dtype)
        out = _run_conv(x, w, b, group=2)
        assert out.dtype == np.dtype(dtype)
        assert_array_equal(out, np.array([[[[40000.0]], [[1.0]]]], dtype=dtype))

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_other_dtypes_unchanged(self, dtype: Any) -> None:
        x: np.ndarray = np.arange(1, 9, dtype=dtype).reshape(1, 2, 2, 2)
        w: np.ndarray = np.ones((2, 2, 1, 1), dtype=dtype)
        b: np.ndarray = np.array([1.5, -2.5], dtype=dtype)
        out = _run_conv(x, w, b)
        expected = x.sum(axis=1, keepdims=True).repeat(2, axis=1) + b.reshape(
            1, 2, 1, 1
        )
        assert out.dtype == np.dtype(dtype)
        assert_allclose(out, expected, rtol=1e-12 if dtype == np.float64 else 1e-6)
