# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

import onnx
from onnx import ONNX_ML, TensorProto
from onnx.helper import (
    make_graph,
    make_model_gen_version,
    make_node,
    make_opsetid,
    make_tensor_value_info,
)
from onnx.reference import ReferenceEvaluator


def _evaluate_svm(op_type, x, outputs, **attributes):
    node = make_node(
        op_type,
        ["X"],
        [output.name for output in outputs],
        domain="ai.onnx.ml",
        **attributes,
    )
    model = make_model_gen_version(
        make_graph(
            [node],
            "svm",
            [make_tensor_value_info("X", TensorProto.FLOAT, x.shape)],
            outputs,
        ),
        opset_imports=[make_opsetid("", 18), make_opsetid("ai.onnx.ml", 1)],
    )
    onnx.checker.check_model(model, full_check=True)
    return ReferenceEvaluator(model).run(None, {"X": x})


@pytest.mark.skipif(not ONNX_ML, reason="onnx not compiled with ai.onnx.ml")
@pytest.mark.parametrize(
    "kernel, string_labels, expected_labels, expected_scores",
    [
        ("LINEAR", False, [20, 10], [[2, 3, -2], [3, 2, -3]]),
        ("LINEAR", True, ["b", "a"], [[2, 3, -2], [3, 2, -3]]),
        ("POLY", False, [20, 10], [[5, -5], [-5, 5]]),
        ("POLY", True, ["c", "c"], [[-5, 0, -16], [5, 0, -21]]),
    ],
)
def test_svm_classifier_vector(kernel, string_labels, expected_labels, expected_scores):
    attributes = {"kernel_type": kernel, "post_transform": "NONE"}
    if string_labels:
        attributes["classlabels_strings"] = ["a", "b", "c"]
        label_type = TensorProto.STRING
    else:
        attributes["classlabels_ints"] = (
            [10, 20, 30] if kernel == "LINEAR" else [10, 20]
        )
        label_type = TensorProto.INT64
    attributes["rho"] = (
        [0.0, 0.0, 0.0] if string_labels or kernel == "LINEAR" else [0.0]
    )
    if kernel == "LINEAR":
        attributes["coefficients"] = [1.0, 0.0, 0.0, 1.0, -1.0, 0.0]
    else:
        attributes.update(
            kernel_params=[1.0, 0.0, 2.0],
            coefficients=[1.0, -1.0, 0.0, 0.0, 1.0, -1.0]
            if string_labels
            else [1.0, -1.0],
            support_vectors=[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
            if string_labels
            else [1.0, 0.0, 0.0, 1.0],
            vectors_per_class=[1, 1, 1] if string_labels else [1, 1],
        )

    batch = np.array([[2, 3], [3, 2]], dtype=np.float32)
    results = []
    for x in (batch[0], batch[:1], batch):
        n = 1 if x.ndim == 1 else x.shape[0]
        outputs = [
            make_tensor_value_info("L", label_type, [n]),
            make_tensor_value_info(
                "Y", TensorProto.FLOAT, [n, len(expected_scores[0])]
            ),
        ]
        labels, scores = _evaluate_svm("SVMClassifier", x, outputs, **attributes)
        np.testing.assert_array_equal(labels, expected_labels[:n])
        np.testing.assert_array_equal(
            scores, np.array(expected_scores[:n], dtype=np.float32)
        )
        assert labels.shape == (n,)
        assert scores.shape == (n, len(expected_scores[0]))
        assert scores.dtype == np.float32
        results.append((labels, scores))
    for vector, matrix in zip(results[0], results[1], strict=True):
        np.testing.assert_array_equal(vector, matrix)


@pytest.mark.skipif(not ONNX_ML, reason="onnx not compiled with ai.onnx.ml")
@pytest.mark.parametrize(
    "kernel, one_class, expected",
    [
        ("LINEAR", 0, [[8.5], [-7.5], [2.5]]),
        ("LINEAR", 1, [[1], [-1], [1]]),
        ("POLY", 0, [[7.5], [7.5], [-0.5]]),
        ("POLY", 1, [[1], [1], [-1]]),
    ],
)
def test_svm_regressor_vector(kernel, one_class, expected):
    attributes = {
        "kernel_type": kernel,
        "one_class": one_class,
        "post_transform": "NONE",
    }
    if kernel == "LINEAR":
        attributes.update(coefficients=[1.0, 2.0], rho=[0.5])
    else:
        attributes.update(
            coefficients=[2.0],
            rho=[-0.5],
            n_supports=1,
            support_vectors=[1.0, 0.0],
            kernel_params=[1.0, 0.0, 2.0],
        )
    expected = np.array(expected, dtype=np.float32)

    batch = np.array([[2, 3], [-2, -3], [0, 1]], dtype=np.float32)
    results = []
    for x in (batch[0], batch[:1], batch):
        n = 1 if x.ndim == 1 else x.shape[0]
        outputs = [make_tensor_value_info("Y", TensorProto.FLOAT, [n, 1])]
        (scores,) = _evaluate_svm("SVMRegressor", x, outputs, **attributes)
        np.testing.assert_array_equal(scores, expected[:n])
        assert scores.shape == (n, 1)
        assert scores.dtype == np.float32
        results.append(scores)
    np.testing.assert_array_equal(results[0], results[1])
