# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest
from numpy.testing import assert_allclose

from onnx import TensorProto, checker, helper
from onnx.reference import ReferenceEvaluator

_LOW_PRECISION = [np.float16, ml_dtypes.bfloat16]


def _run_reduce(op_type, x, axes, opset, keepdims=1):
    tensor_type = helper.np_dtype_to_tensor_dtype(x.dtype)
    inputs = [helper.make_tensor_value_info("X", tensor_type, x.shape)]
    feeds = {"X": x}
    node_inputs = ["X"]
    attrs = {"keepdims": keepdims}
    if opset >= 18:
        axes_arr = np.array(axes, dtype=np.int64)
        inputs.append(
            helper.make_tensor_value_info("axes", TensorProto.INT64, axes_arr.shape)
        )
        feeds["axes"] = axes_arr
        node_inputs.append("axes")
    else:
        attrs["axes"] = list(axes)

    out_shape = [
        1 if i in axes else d
        for i, d in enumerate(x.shape)
        if keepdims or i not in axes
    ]
    node = helper.make_node(op_type, node_inputs, ["Y"], **attrs)
    graph = helper.make_graph(
        [node],
        op_type.lower(),
        inputs,
        [helper.make_tensor_value_info("Y", tensor_type, out_shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    checker.check_model(model)
    (result,) = ReferenceEvaluator(model).run(None, feeds)
    return result


@pytest.mark.parametrize("opset", [13, 18])
@pytest.mark.parametrize("dtype", _LOW_PRECISION)
@pytest.mark.parametrize("keepdims", [0, 1])
def test_reduce_mean_low_precision_long_slice(opset, dtype, keepdims):
    # The mean of 4096 ones along axis=0 (non-contiguous, bypassing NumPy's
    # pairwise path) was 0.5 in float16 and 0.0625 in bfloat16 when the sum
    # was accumulated in the input dtype.
    x = np.ones((4096, 2), dtype=dtype)
    got = _run_reduce("ReduceMean", x, [0], opset=opset, keepdims=keepdims)

    assert got.dtype == np.dtype(dtype)
    expected_shape = (1, 2) if keepdims else (2,)
    assert got.shape == expected_shape
    assert_allclose(got.astype(np.float32), np.ones(expected_shape, np.float32))


@pytest.mark.parametrize("dtype", _LOW_PRECISION)
def test_reduce_mean_low_precision_all_axes(dtype):
    x = np.ones((4096, 2), dtype=dtype)
    got = _run_reduce("ReduceMean", x, [0, 1], opset=18, keepdims=0)

    assert got.dtype == np.dtype(dtype)
    assert got.shape == ()
    assert float(got) == 1.0


def test_reduce_mean_float16_large_values_still_finite():
    # Kept from the previous overflow fix: the float16 sum overflows, the mean
    # does not.
    x = np.full((4, 2), 60000.0, dtype=np.float16)
    got = _run_reduce("ReduceMean", x, [0], opset=18)

    assert got.dtype == np.float16
    assert_allclose(got.astype(np.float32), np.full((1, 2), 60000.0), rtol=1e-3)


@pytest.mark.parametrize("opset", [13, 18])
def test_reduce_log_sum_exp_bfloat16_long_slice(opset):
    # The sum of 4096 exp(0) stalled at 256 in bfloat16, so the result was
    # log(256) = 5.53 instead of log(4096) = 8.32.
    x = np.zeros((4096, 2), dtype=ml_dtypes.bfloat16)
    got = _run_reduce("ReduceLogSumExp", x, [0], opset=opset)

    assert got.dtype == np.dtype(ml_dtypes.bfloat16)
    expected = np.full((1, 2), np.log(4096), dtype=np.float32)
    assert_allclose(got.astype(np.float32), expected, rtol=1e-2)


@pytest.mark.parametrize("op_type", ["ReduceMean", "ReduceLogSumExp"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reduce_mean_log_sum_exp_other_dtypes_unchanged(op_type, dtype):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 5)).astype(dtype)

    got = _run_reduce(op_type, x, [1], opset=18)
    if op_type == "ReduceMean":
        expected = np.mean(x, axis=1, keepdims=True)
    else:
        expected = np.log(np.sum(np.exp(x), axis=1, keepdims=True))

    assert got.dtype == np.dtype(dtype)
    assert_allclose(got, expected, rtol=1e-12 if dtype == np.float64 else 1e-6)
