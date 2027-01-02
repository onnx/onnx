# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from onnx import TensorProto
from onnx.checker import check_model
from onnx.helper import (
    make_graph,
    make_model,
    make_node,
    make_opsetid,
    make_tensor_value_info,
    np_dtype_to_tensor_dtype,
)
from onnx.reference import ReferenceEvaluator
from onnx.reference.ops.op_col2im import (
    _col2im_naive_implementation_2d,
    col2im_naive_implementation,
)


@pytest.mark.parametrize(
    "group,inputs_per_group,outputs_per_group",
    [(1, 1, 1), (2, 1, 1), (2, 2, 2), (3, 2, 2), (2, 2, 3), (2, 3, 2)],
)
@pytest.mark.parametrize("with_bias", [False, True])
def test_conv_transpose_grouped_bias(
    group, inputs_per_group, outputs_per_group, with_bias
):
    input_channels = group * inputs_per_group
    output_channels = group * outputs_per_group
    input_shape = [2, input_channels, 1, 1]
    weight_shape = [input_channels, outputs_per_group, 1, 1]
    output_shape = [2, output_channels, 1, 1]
    inputs = [
        make_tensor_value_info("X", TensorProto.FLOAT, input_shape),
        make_tensor_value_info("W", TensorProto.FLOAT, weight_shape),
    ]
    feeds = {
        "X": np.arange(2 * input_channels, dtype=np.float32).reshape(input_shape),
        "W": np.ones(weight_shape, dtype=np.float32),
    }
    if with_bias:
        inputs.append(make_tensor_value_info("B", TensorProto.FLOAT, [output_channels]))
        feeds["B"] = np.arange(1, output_channels + 1, dtype=np.float32)
    node = make_node("ConvTranspose", list(feeds), ["Y"], group=group)
    graph = make_graph(
        [node],
        "g",
        inputs,
        [make_tensor_value_info("Y", TensorProto.FLOAT, output_shape)],
    )
    model = make_model(graph, opset_imports=[make_opsetid("", 11)])
    check_model(model)

    group_sums = feeds["X"].reshape(2, group, inputs_per_group).sum(axis=2)
    expected = np.repeat(group_sums, outputs_per_group, axis=1)
    if with_bias:
        expected += feeds["B"]
    got = ReferenceEvaluator(model).run(None, feeds)[0]
    assert_array_equal(got, expected.reshape(output_shape))
    assert got.dtype == np.float32


def _run_conv_transpose(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None = None,
    *,
    group: int = 1,
    opset: int = 22,
) -> np.ndarray:
    proto_dt = np_dtype_to_tensor_dtype(x.dtype)
    inputs = [
        make_tensor_value_info("X", proto_dt, list(x.shape)),
        make_tensor_value_info("W", proto_dt, list(w.shape)),
    ]
    feeds = {"X": x, "W": w}
    if b is not None:
        inputs.append(make_tensor_value_info("B", proto_dt, list(b.shape)))
        feeds["B"] = b
    node = make_node("ConvTranspose", list(feeds), ["Y"], group=group)
    graph = make_graph(
        [node],
        "conv_transpose_low_precision",
        inputs,
        [make_tensor_value_info("Y", proto_dt, [None] * x.ndim)],
    )
    model = make_model(graph, opset_imports=[make_opsetid("", opset)])
    check_model(model)
    (out,) = ReferenceEvaluator(model).run(None, feeds)
    assert isinstance(out, np.ndarray)
    return out


def _run_col2im(
    data: np.ndarray,
    image_shape: list[int],
    block_shape: list[int],
    opset: int = 18,
) -> np.ndarray:
    proto_dt = np_dtype_to_tensor_dtype(data.dtype)
    img_arr = np.array(image_shape, dtype=np.int64)
    blk_arr = np.array(block_shape, dtype=np.int64)
    node = make_node("Col2Im", ["X", "image_shape", "block_shape"], ["Y"])
    graph = make_graph(
        [node],
        "col2im_low_precision",
        [
            make_tensor_value_info("X", proto_dt, list(data.shape)),
            make_tensor_value_info(
                "image_shape", TensorProto.INT64, list(img_arr.shape)
            ),
            make_tensor_value_info(
                "block_shape", TensorProto.INT64, list(blk_arr.shape)
            ),
        ],
        [make_tensor_value_info("Y", proto_dt, [None, None, *image_shape])],
    )
    model = make_model(graph, opset_imports=[make_opsetid("", opset)])
    check_model(model)
    (out,) = ReferenceEvaluator(model).run(
        None,
        {"X": data, "image_shape": img_arr, "block_shape": blk_arr},
    )
    assert isinstance(out, np.ndarray)
    return out


@pytest.mark.parametrize("dtype", [np.float16, ml_dtypes.bfloat16])
def test_conv_transpose_low_precision_channel_overflow_and_bias(dtype):
    # 64 * (32 * 32) = 65536 > 65504 (float16 max), cancelled by -65280 to 256.
    x = np.full((1, 64, 1, 1), 32.0, dtype=dtype)
    w = np.full((64, 1, 1, 1), 32.0, dtype=dtype)
    b = np.array([-65280.0], dtype=dtype)

    y = _run_conv_transpose(x, w, b, group=1)
    assert y.dtype == np.dtype(dtype)
    assert_allclose(y[0, 0, 0, 0].astype(np.float32), np.float32(256.0), atol=1e-2)


@pytest.mark.parametrize("dtype", [np.float16, ml_dtypes.bfloat16])
def test_conv_transpose_low_precision_overlap_and_bias_cancellation(dtype):
    x = np.array([2048.0, 0.25, -2048.0], dtype=dtype).reshape((1, 1, 1, 3))
    w = np.ones((1, 1, 1, 3), dtype=dtype)

    y = _run_conv_transpose(x, w, group=1)
    assert y.dtype == np.dtype(dtype)
    assert_allclose(y[0, 0, 0, 2].astype(np.float32), np.float32(0.25), atol=1e-3)

    x_bias = np.array([2048.0, 0.25], dtype=dtype).reshape((1, 1, 1, 2))
    w_bias = np.ones((1, 1, 1, 2), dtype=dtype)
    b_bias = np.array([-2048.0], dtype=dtype)

    y_bias = _run_conv_transpose(x_bias, w_bias, b_bias, group=1)
    assert y_bias.dtype == np.dtype(dtype)
    assert_allclose(y_bias[0, 0, 0, 1].astype(np.float32), np.float32(0.25), atol=1e-3)


@pytest.mark.parametrize("dtype", [np.float16, ml_dtypes.bfloat16])
def test_conv_transpose_grouped_low_precision(dtype):
    # W has shape (C=4, M/group=1, 1, 1) with group=2; channels [0:2] and [2:4].
    x = np.array([2048.0, 0.25, -2048.0, 0.5], dtype=dtype).reshape((1, 4, 1, 1))
    w = np.ones((4, 1, 1, 1), dtype=dtype)
    b = np.array([-2048.0, 2048.0], dtype=dtype)

    y = _run_conv_transpose(x, w, b, group=2)
    assert y.dtype == np.dtype(dtype)
    assert_allclose(
        y[0, :, 0, 0].astype(np.float32),
        np.array([0.25, 0.5], dtype=np.float32),
        atol=1e-2,
    )


@pytest.mark.parametrize("dtype", [np.float16, ml_dtypes.bfloat16])
def test_col2im_low_precision_accumulation_and_2d_parity(dtype):
    # Overlapping 1x3 patches summed at pixel (0, 2): 2048 + 0.25 - 2048 = 0.25.
    data = np.zeros((1, 3, 3), dtype=dtype)
    data[0, 0, 2] = dtype(2048.0)
    data[0, 1, 1] = dtype(0.25)
    data[0, 2, 0] = dtype(-2048.0)

    y = _run_col2im(data, [1, 5], [1, 3])
    assert y.dtype == np.dtype(dtype)
    assert_allclose(y[0, 0, 0, 2].astype(np.float32), np.float32(0.25), atol=1e-3)

    # Overflow guard in Col2Im: 64 overlapping +1024 terms exceed float16 max (65504)
    # before -1024 brings the final sum back into range (64512.0).
    data_ovf = np.zeros((1, 65, 65), dtype=dtype)
    for c_col in range(64):
        data_ovf[0, c_col, 64 - c_col] = dtype(1024.0)
    data_ovf[0, 64, 0] = dtype(-1024.0)
    y_ovf = _run_col2im(data_ovf, [1, 129], [1, 65])
    assert y_ovf.dtype == np.dtype(dtype)
    assert_allclose(
        y_ovf[0, 0, 0, 64].astype(np.float32), np.float32(64512.0), atol=1.0
    )

    # Direct 2D helper parity on low-precision inputs.
    r1 = _col2im_naive_implementation_2d(
        data[0],
        np.array([1, 5]),
        (1, 3),
        np.array([1, 1]),
        np.array([0, 0, 0, 0]),
        np.array([1, 1]),
    )
    r2 = col2im_naive_implementation(
        data[0],
        np.array([1, 5]),
        (1, 3),
        np.array([1, 1]),
        np.array([0, 0, 0, 0]),
        np.array([1, 1]),
    )
    assert r1.dtype == np.dtype(dtype)
    assert r2.dtype == np.dtype(dtype)
    assert_array_equal(r1, r2)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_conv_transpose_and_col2im_other_dtypes_unchanged(dtype):
    x = np.arange(1 * 2 * 2 * 2, dtype=dtype).reshape((1, 2, 2, 2))
    w = np.ones((2, 1, 2, 2), dtype=dtype)
    b = np.array([1.5], dtype=dtype)
    y = _run_conv_transpose(x, w, b, group=1)
    assert y.dtype == np.dtype(dtype)

    data = np.ones((1, 4, 4), dtype=dtype)
    yc = _run_col2im(data, [3, 3], [2, 2])
    assert yc.dtype == np.dtype(dtype)
