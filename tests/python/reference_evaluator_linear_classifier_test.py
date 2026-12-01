# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

import onnx
from onnx import ONNX_ML, TensorProto, helper
from onnx.reference import ReferenceEvaluator

pytestmark = pytest.mark.skipif(not ONNX_ML, reason="onnx not compiled with ai.onnx.ml")


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("transform", ["NONE", "LOGISTIC", "SOFTMAX"])
def test_linear_classifier_input_contract(dtype, vector, n_classes, transform):
    batch = np.array([[1, 2], [-1, -2]], dtype=dtype)
    x = batch[0] if vector else batch
    original = x.copy()
    weights = [1.0, 0.0] if n_classes == 2 else [1.0, 0.0, 0.0, 1.0, -1.0, -1.0]
    intercepts = [0.125] if n_classes == 2 else [0.125, -0.25, 0.5]
    labels = [10, 20] if n_classes == 2 else [10, 20, 30]
    node = helper.make_node(
        "LinearClassifier",
        ["X"],
        ["Y", "Z"],
        domain="ai.onnx.ml",
        coefficients=weights,
        intercepts=intercepts,
        classlabels_ints=labels,
        post_transform=transform,
    )
    n_rows = 1 if vector else 2
    model = helper.make_model(
        helper.make_graph(
            [node],
            "classifier",
            [
                helper.make_tensor_value_info(
                    "X", helper.np_dtype_to_tensor_dtype(np.dtype(dtype)), x.shape
                )
            ],
            [
                helper.make_tensor_value_info("Y", TensorProto.INT64, [n_rows]),
                helper.make_tensor_value_info(
                    "Z", TensorProto.FLOAT, [n_rows, n_classes]
                ),
            ],
        ),
        opset_imports=[helper.make_opsetid("ai.onnx.ml", 1)],
    )
    onnx.checker.check_model(model)
    scores = (
        x.reshape(n_rows, 2).astype(np.float64) @ np.array(weights).reshape(-1, 2).T
    )
    scores += intercepts
    if n_classes == 2:
        scores = np.concatenate([-scores, scores], axis=1)
    expected_labels = np.array(labels, dtype=np.int64)[np.argmax(scores, axis=1)]
    if transform == "LOGISTIC":
        scores = 1 / (1 + np.exp(-scores))
    elif transform == "SOFTMAX":
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        scores /= scores.sum(axis=1, keepdims=True)
    actual_labels, actual_scores = ReferenceEvaluator(model).run(None, {"X": x})
    np.testing.assert_array_equal(actual_labels, expected_labels)
    np.testing.assert_allclose(
        actual_scores, scores.astype(np.float32), rtol=1e-6, atol=1e-7
    )
    np.testing.assert_array_equal(x, original)
    assert actual_scores.dtype == np.float32
    assert actual_scores.shape == (n_rows, n_classes)
