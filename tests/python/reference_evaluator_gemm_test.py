# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

import ml_dtypes
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from onnx import checker, helper
from onnx.reference import ReferenceEvaluator


def _run_gemm(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray | None = None,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    transA: int = 0,
    transB: int = 0,
    opset: int = 13,
    broadcast: int | None = None,
) -> np.ndarray:
    inputs: dict[str, np.ndarray] = {"A": a, "B": b}
    node_inputs = ["A", "B"]
    if c is not None:
        inputs["C"] = c
        node_inputs.append("C")

    attrs: dict[str, Any] = {
        "alpha": alpha,
        "beta": beta,
        "transA": transA,
        "transB": transB,
    }
    if broadcast is not None:
        attrs["broadcast"] = broadcast

    node = helper.make_node("Gemm", node_inputs, ["Y"], **attrs)
    a_eff = a.swapaxes(-1, -2) if (transA and a.ndim > 1) else a
    b_eff = b.T if transB else b
    out_shape = (*a_eff.shape[:-1], b_eff.shape[-1])

    graph = helper.make_graph(
        [node],
        "gemm_test",
        [
            helper.make_tensor_value_info(
                name, helper.np_dtype_to_tensor_dtype(val.dtype), val.shape
            )
            for name, val in inputs.items()
        ],
        [
            helper.make_tensor_value_info(
                "Y", helper.np_dtype_to_tensor_dtype(a.dtype), out_shape
            )
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    checker.check_model(model)
    (out,) = ReferenceEvaluator(model).run(None, inputs)
    assert isinstance(out, np.ndarray)
    return out


class TestGemmLowPrecision:
    @pytest.mark.parametrize("opset", [13, 29])
    def test_float16_alpha_scaling_avoids_intermediate_overflow(
        self, opset: int
    ) -> None:
        # 40000 + 40000 = 80000 overflows float16 (max 65504), but scaling by
        # alpha=0.5 yields 40000, which is representable in float16.
        a = np.array([[40000.0, 40000.0]], dtype=np.float16)
        b = np.array([[1.0], [1.0]], dtype=np.float16)
        out = _run_gemm(a, b, alpha=0.5, opset=opset)
        assert out.dtype == np.float16
        assert_array_equal(out, np.array([[40000.0]], dtype=np.float16))

    @pytest.mark.parametrize("opset", [13, 29])
    def test_float16_bias_cancellation_avoids_intermediate_overflow(
        self, opset: int
    ) -> None:
        # A @ B = 80000 overflows float16, but adding C = -40000 yields 40000.
        a = np.array([[40000.0, 40000.0]], dtype=np.float16)
        b = np.array([[1.0], [1.0]], dtype=np.float16)
        c = np.array([[-40000.0]], dtype=np.float16)
        out = _run_gemm(a, b, c, alpha=1.0, beta=1.0, opset=opset)
        assert out.dtype == np.float16
        assert_array_equal(out, np.array([[40000.0]], dtype=np.float16))

    @pytest.mark.parametrize("opset", [13, 29])
    def test_float16_transposed_inputs(self, opset: int) -> None:
        a = np.array([[40000.0], [40000.0]], dtype=np.float16)
        b = np.array([[1.0, 1.0]], dtype=np.float16)
        out = _run_gemm(a, b, alpha=0.5, transA=1, transB=1, opset=opset)
        assert out.dtype == np.float16
        assert_array_equal(out, np.array([[40000.0]], dtype=np.float16))

    @pytest.mark.parametrize("broadcast", [0, 1])
    def test_float16_opset6_broadcast_modes(self, broadcast: int) -> None:
        a = np.array([[40000.0, 40000.0]], dtype=np.float16)
        b = np.array([[1.0], [1.0]], dtype=np.float16)
        c = np.array([[-40000.0]], dtype=np.float16)
        out = _run_gemm(a, b, c, alpha=1.0, beta=1.0, opset=6, broadcast=broadcast)
        assert out.dtype == np.float16
        assert_array_equal(out, np.array([[40000.0]], dtype=np.float16))

    @pytest.mark.parametrize("opset", [13, 29])
    def test_bfloat16_intermediate_rounding_before_bias(self, opset: int) -> None:
        # In bfloat16, 1024 + 1 rounds back to 1024 before adding C = -1024,
        # yielding 0 instead of 1 when A @ B is not kept in float32.
        a = np.array([[1024.0, 1.0]], dtype=ml_dtypes.bfloat16)
        b = np.array([[1.0], [1.0]], dtype=ml_dtypes.bfloat16)
        c = np.array([[-1024.0]], dtype=ml_dtypes.bfloat16)
        out = _run_gemm(a, b, c, alpha=1.0, beta=1.0, opset=opset)
        assert out.dtype == ml_dtypes.bfloat16
        assert_array_equal(out, np.array([[1.0]], dtype=ml_dtypes.bfloat16))

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
    def test_other_dtypes_preserved(self, dtype: np.dtype) -> None:
        a = np.array([[1, 2], [3, 4]], dtype=dtype)
        b = np.array([[5, 6], [7, 8]], dtype=dtype)
        c = np.array([[1, 1], [1, 1]], dtype=dtype)
        out = _run_gemm(a, b, c, opset=13)
        assert out.dtype == dtype
        assert_array_equal(out, np.dot(a, b) + c)
