# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""The function body of Celu-12 keeps the shape of its input, as the operator does."""

from __future__ import annotations

import numpy as np
import pytest

import onnx
from onnx import TensorProto, defs, helper
from onnx.reference import ReferenceEvaluator


def _models(shape, **attrs):
    node = helper.make_node("Celu", ["x"], ["y"], **attrs)
    graph = helper.make_graph(
        [node],
        "test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_empty_tensor_value_info("y")],
    )
    direct = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=8
    )

    input_type = helper.make_tensor_type_proto(TensorProto.FLOAT, shape)
    body = onnx.FunctionProto()
    body.ParseFromString(
        defs.get_schema("Celu", 12).get_context_dependent_function(
            node.SerializeToString(), [input_type.SerializeToString()]
        )
    )
    body.domain = "test"
    expanded = onnx.ModelProto()
    expanded.CopyFrom(direct)
    expanded.graph.node[0].domain = "test"
    expanded.functions.append(body)
    expanded.opset_import.append(helper.make_opsetid("test", 1))
    return direct, expanded


def _inferred_shape(model):
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    output_type = inferred.graph.output[0].type.tensor_type
    assert output_type.HasField("shape")
    return [d.dim_value for d in output_type.shape.dim]


@pytest.mark.parametrize("shape", [[], [1], [3], [2, 3]])
@pytest.mark.parametrize("attrs", [{}, {"alpha": 2.0}])
def test_function_body_matches_the_operator(shape, attrs):
    direct, expanded = _models(shape, **attrs)
    assert _inferred_shape(expanded) == _inferred_shape(direct) == shape

    x = np.linspace(-3, 3, int(np.prod(shape, dtype=np.int64)), dtype=np.float32)
    x = x.reshape(shape)
    expected = ReferenceEvaluator(direct).run(None, {"x": x})[0]
    actual = ReferenceEvaluator(expanded).run(None, {"x": x})[0]
    assert actual.shape == expected.shape == tuple(shape)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
