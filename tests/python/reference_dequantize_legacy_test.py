# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from onnx import TensorProto, checker, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


@pytest.mark.parametrize(
    ("opset", "x", "scale", "zero_point", "axis", "expected"),
    [
        (10, [-2, 0, 1, 3], 0.5, 1, None, [-1.5, -0.5, 0.0, 1.0]),
        (12, [-2, 0, 1, 3], 0.5, None, None, [-1.0, 0.0, 0.5, 1.5]),
        (13, [[2, 4], [6, 8]], [0.5, 2.0], [0, 1], 0, [[1.0, 2.0], [10.0, 14.0]]),
        (18, [[2, 4], [6, 8]], [0.5, 2.0], None, None, [[1.0, 8.0], [3.0, 16.0]]),
        (19, [[2, 4], [6, 8]], [0.5, 2.0], None, None, [[1.0, 8.0], [3.0, 16.0]]),
    ],
)
def test_dequantize_linear_legacy_opsets(opset, x, scale, zero_point, axis, expected):
    data = np.asarray(x, dtype=np.int8)
    inputs = ["x", "scale"]
    initializers = [
        numpy_helper.from_array(np.asarray(scale, dtype=np.float32), name="scale")
    ]
    if zero_point is not None:
        inputs.append("zero_point")
        initializers.append(
            numpy_helper.from_array(
                np.asarray(zero_point, dtype=np.int8), name="zero_point"
            )
        )
    attrs = {} if axis is None else {"axis": axis}
    graph = helper.make_graph(
        [helper.make_node("DequantizeLinear", inputs, ["y"], **attrs)],
        "dequantize",
        [helper.make_tensor_value_info("x", TensorProto.INT8, data.shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, data.shape)],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    checker.check_model(model)
    (actual,) = ReferenceEvaluator(model).run(None, {"x": data})
    assert actual.dtype == np.float32
    assert_array_equal(actual, np.asarray(expected, dtype=np.float32))
