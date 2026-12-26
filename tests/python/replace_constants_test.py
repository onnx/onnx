# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from onnx.tools.replace_constants import replace_initializer_by_constant_of_shape


def _model(dtype=np.float32):
    value = np.zeros(129, dtype=dtype)
    init = numpy_helper.from_array(value, name="A")
    constant = helper.make_node(
        "Constant", [], ["B"], name="constant", value=numpy_helper.from_array(value)
    )
    constant.doc_string = "Keep this node documentation."
    helper.set_metadata_props(constant, {"source": "constant"})
    existing = helper.make_node("ConstantOfShape", ["shape"], ["C"], name="existing")
    existing.doc_string = "Keep the existing node too."
    helper.set_metadata_props(existing, {"source": "existing"})
    graph = helper.make_graph(
        [constant, existing],
        "mixed",
        [],
        [
            helper.make_tensor_value_info("A", init.data_type, [129]),
            helper.make_tensor_value_info("B", init.data_type, [129]),
            helper.make_tensor_value_info("C", TensorProto.FLOAT, [129]),
        ],
        [init, numpy_helper.from_array(np.array([129], dtype=np.int64), name="shape")],
        doc_string="Graph documentation",
        value_info=[helper.make_tensor_value_info("shape", TensorProto.INT64, [1])],
    )
    helper.set_metadata_props(graph, {"source": "graph"})
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    helper.set_metadata_props(model, {"source": "model"})
    return model


@pytest.mark.parametrize("fill", [0, 0.25, 0.5, 1])
@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.int32, np.int64, np.bool_]
)
def test_fill_is_consistent_across_constant_sources(fill, dtype):
    model = _model(dtype)
    original = model.SerializeToString()
    result = replace_initializer_by_constant_of_shape(
        model, value_constant_of_shape=fill
    )
    onnx.checker.check_model(result)
    outputs = ReferenceEvaluator(result).run(None, {})
    for value, expected_dtype in zip(outputs, [dtype, dtype, np.float32], strict=True):
        assert_array_equal(value, np.full(129, fill, dtype=expected_dtype), strict=True)
    assert model.SerializeToString() == original


def test_repeated_fill_one_and_metadata_preservation():
    model = _model()
    first = replace_initializer_by_constant_of_shape(
        model, value_constant_of_shape=0.25
    )
    result = replace_initializer_by_constant_of_shape(first, value_constant_of_shape=1)
    onnx.checker.check_model(result)
    for output in ReferenceEvaluator(result).run(None, {}):
        assert_array_equal(output, np.ones(129, dtype=np.float32))
    assert result.metadata_props == model.metadata_props
    assert result.graph.metadata_props == model.graph.metadata_props
    assert result.graph.doc_string == model.graph.doc_string
    assert result.graph.value_info == model.graph.value_info
    for original in model.graph.node:
        node = next(node for node in result.graph.node if node.name == original.name)
        assert node.doc_string == original.doc_string
        assert node.metadata_props == original.metadata_props


def _nested_function_model():
    branch = helper.make_graph(
        [helper.make_node("ConstantOfShape", ["shape"], ["value"])],
        "branch",
        [],
        [helper.make_tensor_value_info("value", TensorProto.FLOAT, [129])],
        doc_string="branch documentation",
    )
    node = helper.make_node(
        "If",
        ["condition"],
        ["result"],
        then_branch=branch,
        else_branch=branch,
        name="choose",
    )
    node.doc_string = "Nested control flow"
    function = helper.make_function(
        "local",
        "Fill",
        ["shape", "condition"],
        ["result"],
        [node],
        [helper.make_opsetid("", 23)],
        attributes=["unused"],
        attribute_protos=[helper.make_attribute("defaulted", 2.0)],
        doc_string="Function documentation",
    )
    helper.set_metadata_props(function, {"source": "function"})
    function.value_info.append(
        helper.make_tensor_value_info("shape", TensorProto.INT64, [1])
    )
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Fill", ["shape", "condition"], ["Y"], domain="local", unused=3.0
                )
            ],
            "nested",
            [],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [129])],
            [
                numpy_helper.from_array(np.array([129], dtype=np.int64), name="shape"),
                numpy_helper.from_array(np.array(True), name="condition"),
            ],
        ),
        functions=[function],
        opset_imports=[helper.make_opsetid("", 23), helper.make_opsetid("local", 1)],
    )


@pytest.mark.parametrize("use_range", [False, True])
def test_recurse_inside_local_functions_and_preserve_declarations(use_range):
    model = _nested_function_model()
    original = model.SerializeToString()
    result = replace_initializer_by_constant_of_shape(
        model, use_range=use_range, value_constant_of_shape=1
    )
    onnx.checker.check_model(result)
    expected = (
        np.arange(129, dtype=np.float32) / 129
        if use_range
        else np.ones(129, dtype=np.float32)
    )
    assert_array_equal(ReferenceEvaluator(result).run(None, {})[0], expected)
    function = result.functions[0]
    for field in (
        "attribute",
        "attribute_proto",
        "doc_string",
        "value_info",
        "metadata_props",
    ):
        assert getattr(function, field) == getattr(model.functions[0], field)
    owner = next(node for node in function.node if node.op_type == "If")
    assert owner.name == "choose"
    assert owner.doc_string == "Nested control flow"
    for attr in owner.attribute:
        assert attr.g.doc_string == "branch documentation"
        assert any(
            node.op_type == ("Range" if use_range else "ConstantOfShape")
            for node in attr.g.node
        )
    assert model.SerializeToString() == original


@pytest.mark.parametrize("op_type", ["Constant", "ConstantOfShape"])
@pytest.mark.parametrize("use_range", [False, True])
def test_custom_operator_identity_and_graph_lists(op_type, use_range):
    branch = _model().graph
    node = helper.make_node(
        op_type, [], [], domain="custom", branches=[branch, branch], name="custom_node"
    )
    node.overload = "variant"
    node.doc_string = "Custom operator"
    helper.set_metadata_props(node, {"source": "custom"})
    graph = helper.make_graph([node], "custom_graph", [], [])
    result = replace_initializer_by_constant_of_shape(
        graph, use_range=use_range, value_constant_of_shape=1
    )
    transformed = next(node for node in result.node if node.domain == "custom")
    expected = copy.deepcopy(node)
    del expected.attribute[:]
    actual = copy.deepcopy(transformed)
    del actual.attribute[:]
    assert actual == expected
    for branch in transformed.attribute[0].graphs:
        assert branch.doc_string == "Graph documentation"
        if use_range:
            assert all(node.op_type != "ConstantOfShape" for node in branch.node)
        else:
            for node in branch.node:
                if node.op_type == "ConstantOfShape":
                    assert numpy_helper.to_array(node.attribute[0].t).item() == 1


def test_shape_names_do_not_collide_with_existing_values():
    model = _model()
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([5], dtype=np.int64), name="A__SHAPE")
    )
    model.graph.node.insert(
        0,
        helper.make_node(
            "Constant",
            [],
            ["B__SHAPE"],
            value=numpy_helper.from_array(np.array([7], dtype=np.int64)),
        ),
    )
    result = replace_initializer_by_constant_of_shape(model, value_constant_of_shape=1)
    onnx.checker.check_model(result)
    for output in ReferenceEvaluator(result).run(None, {}):
        assert_array_equal(output, np.ones(129, dtype=np.float32))


def test_range_ignores_fill_even_for_integer_constants():
    result = replace_initializer_by_constant_of_shape(
        _model(np.int32), use_range=True, value_constant_of_shape=float("inf")
    )
    onnx.checker.check_model(result)
    assert all(node.op_type != "ConstantOfShape" for node in result.graph.node)


@pytest.mark.parametrize("use_range", [False, True])
def test_generated_subgraph_names_do_not_shadow_outer_values(use_range):
    model = _nested_function_model()
    function = model.functions[0]
    # The body does not capture these names, but reusing them still violates SSA.
    function.node.insert(
        0,
        helper.make_node(
            "Constant",
            [],
            ["value__SHAPE"],
            value=numpy_helper.from_array(np.array([7], dtype=np.int64)),
        ),
    )
    function.node.insert(
        0,
        helper.make_node(
            "Constant",
            [],
            ["zero"],
            value=numpy_helper.from_array(np.array(0, dtype=np.int64)),
        ),
    )
    owner = next(node for node in function.node if node.op_type == "If")
    for attr in owner.attribute:
        del attr.g.node[:]
        attr.g.node.append(
            helper.make_node(
                "Constant",
                [],
                ["value"],
                value=numpy_helper.from_array(np.zeros(129, dtype=np.float32)),
            )
        )
    onnx.checker.check_model(model)
    result = replace_initializer_by_constant_of_shape(
        model, use_range=use_range, value_constant_of_shape=1
    )
    onnx.checker.check_model(result)
    expected = (
        np.arange(129, dtype=np.float32) / 129
        if use_range
        else np.ones(129, dtype=np.float32)
    )
    assert_array_equal(ReferenceEvaluator(result).run(None, {})[0], expected)


@pytest.mark.parametrize("kind", ["graph", "function"])
@pytest.mark.parametrize("use_range", [False, True])
def test_direct_graph_and_function_calls_do_not_mutate_input(kind, use_range):
    model = _model() if kind == "graph" else _nested_function_model()
    original = model.graph if kind == "graph" else model.functions[0]
    before = original.SerializeToString()
    result = replace_initializer_by_constant_of_shape(
        original, use_range=use_range, value_constant_of_shape=1
    )
    assert result is not original
    assert original.SerializeToString() == before
    assert result.SerializeToString() != before


@pytest.mark.parametrize("use_range", [False, True])
def test_referenced_graph_attributes_remain_references(use_range):
    node = helper.make_node("If", ["condition"], ["result"])
    node.attribute.extend(
        onnx.AttributeProto(
            name=name, type=onnx.AttributeProto.GRAPH, ref_attr_name="branch"
        )
        for name in ("then_branch", "else_branch")
    )
    function = helper.make_function(
        "local",
        "Choose",
        ["condition"],
        ["result"],
        [node],
        [helper.make_opsetid("", 23)],
        attributes=["branch"],
    )
    onnx.checker.check_function(function)
    original = function.SerializeToString()
    result = replace_initializer_by_constant_of_shape(
        function, use_range=use_range, value_constant_of_shape=1
    )
    onnx.checker.check_function(result)
    transformed = next(node for node in result.node if node.op_type == "If")
    assert transformed == node
    assert function.SerializeToString() == original


@pytest.mark.parametrize("binding_field", ["initialization_binding", "update_binding"])
@pytest.mark.parametrize("use_range", [False, True])
def test_training_bindings_keep_initializers_and_reserve_names(
    binding_field, use_range
):
    model = _model()
    model.graph.initializer.append(
        numpy_helper.from_array(np.zeros(129, dtype=np.float32), name="D")
    )
    model.graph.output.append(
        helper.make_tensor_value_info("D", TensorProto.FLOAT, [129])
    )
    # Training graphs share the main graph's namespace. Reserve the name the
    # replacement for D would otherwise generate.
    training = model.training_info.add()
    training.algorithm.CopyFrom(
        helper.make_graph(
            [helper.make_node("Identity", ["A"], ["D__SHAPE"])],
            "training",
            [],
            [helper.make_tensor_value_info("D__SHAPE", TensorProto.FLOAT, [129])],
        )
    )
    training.initialization.CopyFrom(
        helper.make_graph(
            [
                helper.make_node(
                    "Constant", [], ["initial"], value=model.graph.initializer[0]
                )
            ],
            "initialization",
            [],
            [helper.make_tensor_value_info("initial", TensorProto.FLOAT, [129])],
        )
    )
    getattr(training, binding_field).add(
        key="A",
        value="initial" if binding_field == "initialization_binding" else "D__SHAPE",
    )
    onnx.checker.check_model(model)
    original = model.SerializeToString()
    result = replace_initializer_by_constant_of_shape(
        model, use_range=use_range, value_constant_of_shape=1
    )
    onnx.checker.check_model(result)
    initializers = {init.name: init for init in result.graph.initializer}
    assert initializers["A"] == model.graph.initializer[0]
    assert "D" not in initializers
    assert "D__SHAPE" not in initializers
    assert result.training_info == model.training_info
    # The checker does not validate training bindings, so check the targets too.
    for info in result.training_info:
        targets = set(initializers) | {init.name for init in info.algorithm.initializer}
        assert all(binding.key in targets for binding in getattr(info, binding_field))
    outputs = ReferenceEvaluator(result).run(None, {})
    assert_array_equal(outputs[0], np.zeros(129, dtype=np.float32))
    expected = (
        np.arange(129, dtype=np.float32) / 129
        if use_range
        else np.ones(129, dtype=np.float32)
    )
    assert_array_equal(outputs[-1], expected)
    assert model.SerializeToString() == original


@pytest.mark.parametrize("graph_list", [False, True])
@pytest.mark.parametrize("use_range", [False, True])
def test_function_default_graphs_are_transformed_without_name_collisions(
    graph_list, use_range
):
    branch = _model().graph
    branch.initializer.append(
        numpy_helper.from_array(np.array([7], dtype=np.int64), name="outer__SHAPE")
    )
    outputs = ["out_A", "out_B", "out_C"]
    node = helper.make_node(
        "Custom" if graph_list else "If",
        ["condition"],
        outputs,
        domain="custom" if graph_list else "",
    )
    node.attribute.extend(
        onnx.AttributeProto(
            name=name,
            type=onnx.AttributeProto.GRAPHS
            if graph_list
            else onnx.AttributeProto.GRAPH,
            ref_attr_name="branches",
        )
        for name in (("branches",) if graph_list else ("then_branch", "else_branch"))
    )
    function = helper.make_function(
        "local",
        "Defaults",
        ["condition"],
        outputs,
        [
            helper.make_node(
                "Constant",
                [],
                ["A__SHAPE"],
                value=numpy_helper.from_array(np.array(0, dtype=np.int64)),
            ),
            helper.make_node(
                "Constant",
                [],
                ["outer"],
                value=numpy_helper.from_array(np.zeros(129, dtype=np.float32)),
            ),
            node,
        ],
        [helper.make_opsetid("", 23), helper.make_opsetid("custom", 1)],
        attribute_protos=[
            helper.make_attribute(
                "branches", [branch, branch] if graph_list else branch
            )
        ],
    )
    onnx.checker.check_function(function)
    original = function.SerializeToString()
    result = replace_initializer_by_constant_of_shape(
        function, use_range=use_range, value_constant_of_shape=1
    )
    onnx.checker.check_function(result)
    assert result.node[-1] == node
    assert "outer__SHAPE" not in {name for node in result.node for name in node.output}
    attr = result.attribute_proto[0]
    for graph in attr.graphs if graph_list else [attr.g]:
        onnx.checker.check_graph(graph)
        assert "A__SHAPE" not in {init.name for init in graph.initializer}
        assert graph.metadata_props == branch.metadata_props
        assert graph.doc_string == branch.doc_string
        if use_range:
            assert all(node.op_type != "ConstantOfShape" for node in graph.node)
        expected = (
            np.arange(129, dtype=np.float32) / 129
            if use_range
            else np.ones(129, dtype=np.float32)
        )
        for output in ReferenceEvaluator(graph, opsets={"": 23}).run(None, {}):
            assert_array_equal(output, expected)
    assert function.SerializeToString() == original
