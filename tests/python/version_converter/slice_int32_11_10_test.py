# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


@pytest.mark.parametrize(
    ("source", "shared"),
    [("constant", False), ("initializer", False), ("initializer", True)],
)
def test_slice_11_to_10_int32_negative_axes(source: str, shared: bool) -> None:
    # Use mixed signed axes, including -rank, to exercise normalization.
    axes = numpy_helper.from_array(np.array([-3, 2], dtype=np.int32), name="axes")
    initializers = [
        numpy_helper.from_array(np.array([1, 0], dtype=np.int32), name="starts"),
        numpy_helper.from_array(np.array([3, 5], dtype=np.int32), name="ends"),
        numpy_helper.from_array(np.array([1, 2], dtype=np.int32), name="steps"),
    ]
    nodes = []
    if source == "initializer":
        initializers.append(axes)
    else:
        nodes.append(helper.make_node("Constant", [], ["axes"], value=axes))
    nodes.append(
        helper.make_node("Slice", ["x", "starts", "ends", "axes", "steps"], ["y"])
    )
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4, 3])]
    if shared:
        nodes.append(helper.make_node("Identity", ["axes"], ["original_axes"]))
        outputs.append(
            helper.make_tensor_value_info("original_axes", TensorProto.INT32, [2])
        )
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "slice",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 4, 5])],
            outputs,
            initializer=initializers,
        ),
        opset_imports=[helper.make_opsetid("", 11)],
        ir_version=6,
    )
    onnx.checker.check_model(model, full_check=True)
    converted = onnx.version_converter.convert_version(model, 10)
    onnx.checker.check_model(converted, full_check=True)

    slice_node = next(node for node in converted.graph.node if node.op_type == "Slice")
    axes_node = next(
        node for node in converted.graph.node if node.output[0] == slice_node.input[3]
    )
    assert axes_node.op_type == "Constant"
    normalized = numpy_helper.to_array(axes_node.attribute[0].t)
    assert normalized.dtype == np.dtype(np.int32)
    assert_array_equal(normalized, np.array([0, 2], dtype=np.int32))
    assert ("axes" in {tensor.name for tensor in converted.graph.initializer}) == shared
    assert not any("axes" in node.output for node in converted.graph.node)

    x = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    expected = x[1:3, :, 0:5:2]
    for m in (model, converted):
        got = ReferenceEvaluator(m).run(None, {"x": x})
        assert_array_equal(got[0], expected)
        if shared:
            assert_array_equal(got[1], np.array([-3, 2], dtype=np.int32))
