# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator


@pytest.mark.parametrize("source", ["initializer", "constant"])
@pytest.mark.parametrize("shared", [False, True])
def test_topk_10_to_9_constant_k_lifetime(source: str, shared: bool) -> None:
    k = helper.make_tensor("k", TensorProto.INT64, [1], [2])
    nodes = [helper.make_node("TopK", ["x", "k"], ["values", "indices"], axis=0)]
    initializers = []
    if source == "initializer":
        initializers.append(k)
    else:
        nodes.insert(0, helper.make_node("Constant", [], ["k"], value=k))

    outputs = [
        helper.make_tensor_value_info("values", TensorProto.FLOAT, [2, 3]),
        helper.make_tensor_value_info("indices", TensorProto.INT64, [2, 3]),
    ]
    if shared:
        nodes.append(helper.make_node("Identity", ["k"], ["retained_k"]))
        outputs.append(
            helper.make_tensor_value_info("retained_k", TensorProto.INT64, [1])
        )
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "topk",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 3])],
            outputs,
            initializer=initializers,
        ),
        opset_imports=[helper.make_opsetid("", 10)],
        ir_version=5,
    )
    onnx.checker.check_model(model, full_check=True)
    target_opset = 9
    converted = onnx.version_converter.convert_version(model, target_opset)
    onnx.checker.check_model(converted, full_check=True)

    assert converted.opset_import[0].version == target_opset
    topk = next(node for node in converted.graph.node if node.op_type == "TopK")
    assert list(topk.input) == ["x"]
    assert {attr.name: helper.get_attribute_value(attr) for attr in topk.attribute} == {
        "axis": 0,
        "k": 2,
    }
    assert [t.name for t in converted.graph.initializer] == (
        ["k"] if shared and source == "initializer" else []
    )
    assert [node.op_type for node in converted.graph.node] == (
        (["Constant"] if shared and source == "constant" else [])
        + ["TopK"]
        + (["Identity"] if shared else [])
    )
    x = np.array([[3, 1, -2], [0, 5, 4], [1, -3, 6]], dtype=np.float32)
    expected_values = np.array([[3, 5, 6], [1, 1, 4]], dtype=np.float32)
    expected_indices = np.array([[0, 1, 2], [2, 0, 1]], dtype=np.int64)
    for m in (model, converted):
        got = ReferenceEvaluator(m).run(None, {"x": x})
        assert_array_equal(got[0], expected_values)
        assert_array_equal(got[1], expected_indices)
        if shared:
            assert_array_equal(got[2], np.array([2], dtype=np.int64))
