# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

import onnx
from onnx import ONNX_ML, TensorProto, helper
from onnx.reference import ReferenceEvaluator

pytestmark = pytest.mark.skipif(not ONNX_ML, reason="onnx not compiled with ai.onnx.ml")

SUPPORT_VECTORS = np.array([[0.0, 1.0], [2.0, 1.0]])
SV_COEFFICIENTS = np.array([1.5, -0.7])
LINEAR_COEFFICIENTS = np.array([0.5, -1.25])
RHO = 0.25
GAMMA = 0.5


def expected_scores(x: np.ndarray, kernel: str) -> np.ndarray:
    x = x.reshape(-1, 2).astype(np.float64)
    if kernel == "LINEAR":
        scores = x @ LINEAR_COEFFICIENTS
    else:
        sq_dist = ((x[:, None, :] - SUPPORT_VECTORS[None, :, :]) ** 2).sum(axis=2)
        scores = np.exp(-GAMMA * sq_dist) @ SV_COEFFICIENTS
    result: np.ndarray = (scores + RHO).reshape(-1, 1)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("kernel", ["LINEAR", "RBF"])
def test_svm_regressor_input_contract(dtype, vector, kernel):
    batch = np.array([[1, 2], [3, 1]], dtype=dtype)
    x = batch[0] if vector else batch
    original = x.copy()
    if kernel == "LINEAR":
        attributes = {"coefficients": LINEAR_COEFFICIENTS.tolist()}
    else:
        attributes = {
            "kernel_type": "RBF",
            "kernel_params": [GAMMA, 0.0, 3.0],
            "n_supports": 2,
            "support_vectors": SUPPORT_VECTORS.ravel().tolist(),
            "coefficients": SV_COEFFICIENTS.tolist(),
        }
    node = helper.make_node(
        "SVMRegressor", ["X"], ["Y"], domain="ai.onnx.ml", rho=[RHO], **attributes
    )
    n_rows = 1 if vector else 2
    model = helper.make_model(
        helper.make_graph(
            [node],
            "regressor",
            [
                helper.make_tensor_value_info(
                    "X", helper.np_dtype_to_tensor_dtype(np.dtype(dtype)), x.shape
                )
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [n_rows, 1])],
        ),
        opset_imports=[helper.make_opsetid("ai.onnx.ml", 1)],
    )
    onnx.checker.check_model(model)
    (actual,) = ReferenceEvaluator(model).run(None, {"X": x})
    assert actual.dtype == np.float32
    assert actual.shape == (n_rows, 1)
    np.testing.assert_allclose(
        actual, expected_scores(x, kernel).astype(np.float32), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(x, original)
