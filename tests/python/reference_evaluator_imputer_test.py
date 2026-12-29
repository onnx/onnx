# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

import onnx
from onnx import ONNX_ML, helper
from onnx.reference import ReferenceEvaluator

pytestmark = pytest.mark.skipif(not ONNX_ML, reason="onnx not compiled with ai.onnx.ml")


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("shape", [(4,), (1, 4), (2, 4), (0, 4)])
@pytest.mark.parametrize("per_feature", [False, True])
@pytest.mark.parametrize("replace_nan", [False, True])
def test_imputer_input_shapes(dtype, shape, per_feature, replace_nan):
    floating = np.issubdtype(dtype, np.floating)
    if replace_nan and not floating:
        pytest.skip("NaN replacement applies only to floating-point inputs")
    missing = np.nan if replace_nan else (-1.0 if floating else -1)
    row = np.array([missing, 2, missing, 4], dtype=dtype)
    x = np.tile(row, int(np.prod(shape)) // 4).reshape(shape)
    original = x.copy()
    values = [5, 6, 7, 8] if per_feature else [5]
    attrs = (
        {
            "imputed_value_floats": [float(v) for v in values],
            "replaced_value_float": missing,
        }
        if floating
        else {"imputed_value_int64s": values, "replaced_value_int64": missing}
    )
    tensor_type = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    node = helper.make_node("Imputer", ["X"], ["Y"], domain="ai.onnx.ml", **attrs)
    model = helper.make_model(
        helper.make_graph(
            [node],
            "imputer",
            [helper.make_tensor_value_info("X", tensor_type, shape)],
            [helper.make_tensor_value_info("Y", tensor_type, shape)],
        ),
        opset_imports=[helper.make_opsetid("ai.onnx.ml", 1)],
    )
    onnx.checker.check_model(model)
    expected_row = np.array([5, 2, 7 if per_feature else 5, 4], dtype=dtype)
    expected = np.tile(expected_row, int(np.prod(shape)) // 4).reshape(shape)
    actual = ReferenceEvaluator(model).run(None, {"X": x})[0]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(x, original)
    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    assert not np.shares_memory(actual, x)


@pytest.mark.parametrize("shape", [(), (1, 2, 3)])
def test_imputer_rejects_unsupported_input_ranks(shape):
    node = helper.make_node(
        "Imputer", ["X"], ["Y"], domain="ai.onnx.ml", imputed_value_floats=[5.0]
    )
    with pytest.raises(TypeError):
        ReferenceEvaluator(node).run(None, {"X": np.zeros(shape, dtype=np.float32)})
