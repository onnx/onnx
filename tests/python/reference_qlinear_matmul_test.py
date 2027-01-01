# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from onnx import checker, helper, shape_inference
from onnx.reference import ReferenceEvaluator


def _evaluate(left, right, opset=21):
    inputs = {
        "a": left[0],
        "a_scale": left[1],
        "a_zero_point": left[2],
        "b": right[0],
        "b_scale": right[1],
        "b_zero_point": right[2],
        "y_scale": np.array(1, left[1].dtype),
        "y_zero_point": np.array(0, np.uint8),
    }
    node = helper.make_node("QLinearMatMul", list(inputs), ["y"])
    graph = helper.make_graph(
        [node],
        "row_quantization",
        [
            helper.make_tensor_value_info(
                name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape
            )
            for name, value in inputs.items()
        ],
        [
            helper.make_tensor_value_info(
                "y", helper.np_dtype_to_tensor_dtype(inputs["y_zero_point"].dtype), None
            )
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    # Shape inference supplies the output shape without changing the input data.
    model = shape_inference.infer_shapes(model, strict_mode=True)
    checker.check_model(model, full_check=True)
    original = {name: value.copy() for name, value in inputs.items()}
    result = ReferenceEvaluator(model).run(None, inputs)[0]
    for name, value in inputs.items():
        np.testing.assert_array_equal(value, original[name])
    return result


@pytest.mark.parametrize(
    ("opset", "dtype"), [(10, np.float32), (21, np.float16), (21, np.float32)]
)
@pytest.mark.parametrize(
    ("rows", "inner", "expected"),
    [
        (2, 3, [[5, 7], [20, 26]]),
        (2, 2, [[4, 1], [15, 6]]),  # A wrong axis broadcasts silently.
        (1, 3, [[5, 7]]),
    ],
)
def test_qlinear_matmul_row_parameters(opset, dtype, rows, inner, expected):
    a = np.array([[2, 3, 4], [5, 6, 7]], np.uint8)[:rows, :inner]
    b = np.array([[1, 2], [3, 1], [1, 3]], np.int8)[:inner]
    left = (a, np.array([0.5, 1], dtype)[:rows], np.array([1, 2], np.uint8)[:rows])
    right = (b, np.array([1, 2], dtype), np.array([0, 1], np.int8))
    actual = _evaluate(left, right, opset)
    np.testing.assert_array_equal(actual, np.array(expected, np.uint8), strict=True)


@pytest.mark.parametrize("shape", [(), (1,)])
def test_qlinear_matmul_per_tensor_parameters(shape):
    a = np.array([[2, 3, 4], [5, 6, 7]], np.uint8)
    b = np.array([[1, 2], [3, 1], [1, 3]], np.int8)
    left = (a, np.full(shape, 0.5, np.float32), np.full(shape, 1, np.uint8))
    right = (b, np.array([1, 2], np.float32), np.array([0, 1], np.int8))
    np.testing.assert_array_equal(_evaluate(left, right), [[5, 7], [12, 16]])


def test_qlinear_matmul_batched_columns():
    a = np.array([[2, 3, 4], [5, 6, 7]], np.uint8)
    b = np.array([[1, 2], [3, 1], [1, 3]], np.int8)
    left = (a, np.array([0.5, 1], np.float32), np.array([1, 2], np.uint8))
    right = (
        np.stack([b, b]),
        np.array([[[1, 2]], [[2, 4]]], np.float32),
        np.array([[[0, 1]], [[0, 1]]], np.int8),
    )
    np.testing.assert_array_equal(
        _evaluate(left, right), [[[5, 7], [20, 26]], [[10, 14], [40, 52]]]
    )


@pytest.mark.parametrize("batch", [1, 2, 3])
@pytest.mark.parametrize("vector_on_left", [False, True])
def test_qlinear_matmul_batch_with_vector(batch, vector_on_left):
    # With two batches and two rows an unadjusted scale silently adds an axis.
    matrix = np.arange(batch * 6, dtype=np.uint8).reshape(batch, 2, 3)
    scale = np.broadcast_to(np.array([[0.5], [1.0]], np.float32), (batch, 2, 1))
    zero = np.broadcast_to(np.array([[1], [2]], np.uint8), (batch, 2, 1))
    vector = (
        np.array([1, 2, 3], np.uint8),
        np.array(1, np.float32),
        np.array(0, np.uint8),
    )
    if batch == 1:
        matrix, scale, zero = matrix[0], scale[0, :, 0], zero[0, :, 0]
    if vector_on_left:
        right = (
            matrix.swapaxes(-1, -2),
            scale.swapaxes(-1, -2) if batch > 1 else scale,
            zero.swapaxes(-1, -2) if batch > 1 else zero,
        )
        actual = _evaluate(vector, right)
    else:
        actual = _evaluate((matrix, scale, zero), vector)
    expected = np.array([[1, 14], [19, 50], [37, 86]], dtype=np.uint8)
    np.testing.assert_array_equal(
        actual, expected[0] if batch == 1 else expected[:batch], strict=True
    )
