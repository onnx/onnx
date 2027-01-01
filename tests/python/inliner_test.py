# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from onnx import (
    AttributeProto,
    FunctionProto,
    TensorProto,
    checker,
    defs,
    helper,
    inliner,
    numpy_helper,
    parser,
)
from onnx.reference import ReferenceEvaluator


class TestInliner:
    def test_nested_sparse_initializer_collision(self):
        model = parser.parse_model(
            """
            <ir_version: 13, opset_import: ["" : 29, "local" : 1]>
            graph (float[2,1] X) => (float[2,1] Y) { Y = local.scan(X) }
            <opset_import: ["" : 29], domain: "local">
            scan (x) => (y) {
                y = Scan (x) <
                    num_scan_inputs = 1,
                    body = step (float[1] item) => (float[1] result) {
                        temp = Identity(item)
                        result = Add(temp, temp__1)
                    }
                >
            }
            """
        )
        body = next(
            attr.g
            for attr in model.functions[0].node[0].attribute
            if attr.name == "body"
        )
        body.sparse_initializer.append(
            helper.make_sparse_tensor(
                numpy_helper.from_array(np.array([7.0], dtype=np.float32), "temp__1"),
                numpy_helper.from_array(np.array([0], dtype=np.int64)),
                [1],
            )
        )
        checker.check_model(model)
        expanded = inliner.inline_local_functions(model)
        checker.check_model(expanded)
        expanded_body = next(
            attr.g for attr in expanded.graph.node[0].attribute if attr.name == "body"
        )
        initializer = expanded_body.sparse_initializer[0]
        assert initializer.values.name != expanded_body.node[0].output[0]
        assert initializer.values.name == expanded_body.node[1].input[1]
        assert initializer.values.raw_data == body.sparse_initializer[0].values.raw_data
        assert initializer.indices == body.sparse_initializer[0].indices

    def test_scan_initializer_preserves_input_override(self):
        model = parser.parse_model(
            """
            <ir_version: 13, opset_import: ["" : 29, "local" : 1]>
            graph (float[2,1] X) => (float[2,1] Y) { Y = local.scan(X) }
            <opset_import: ["" : 29], domain: "local">
            scan (x) => (y) {
                y = Scan (x) <
                    num_scan_inputs = 1,
                    body = step (float[1] item) => (float[1] result) {
                        result = Identity(item)
                    }
                >
            }
            """
        )
        body = next(
            attr.g
            for attr in model.functions[0].node[0].attribute
            if attr.name == "body"
        )
        body.initializer.append(
            numpy_helper.from_array(np.array([99.0], dtype=np.float32), name="item")
        )
        checker.check_model(model)
        feeds = {"X": np.array([[2.0], [3.0]], dtype=np.float32)}
        np.testing.assert_array_equal(
            ReferenceEvaluator(model).run(None, feeds)[0], feeds["X"]
        )
        expanded = inliner.inline_local_functions(model)
        checker.check_model(expanded)
        np.testing.assert_array_equal(
            ReferenceEvaluator(expanded).run(None, feeds)[0], feeds["X"]
        )

    @pytest.mark.parametrize("extra_output", ["", "Unexpected"])
    def test_trailing_optional_output_binding(self, extra_output):
        model = parser.parse_model(
            """
            <ir_version: 13, opset_import: ["" : 29, "local" : 1]>
            graph (float[1] X) => (float[1] Y) { Y = local.identity(X) }
            <opset_import: ["" : 29], domain: "local">
            identity (x) => (y) { y = Identity(x) }
            """
        )
        model.graph.node[0].output.append(extra_output)
        if extra_output:
            with pytest.raises(RuntimeError, match="actual parameters"):
                inliner.inline_local_functions(model)
        else:
            checker.check_model(inliner.inline_local_functions(model), full_check=True)

    def test_groupedmatmul_linked_transb(self):
        model = parser.parse_model(
            """
            <ir_version: 13, opset_import: ["" : 29, "local" : 1]>
            g (float[1,2] X, float[1,2,2] W, int64[1,1] I) => (float[1,1,2] Y) {
                Y = local.project <transpose = 1> (X, W, I)
            }
            <domain: "local", opset_import: ["" : 29]>
            project <transpose> (float[1,2] X, float[1,2,2] W, int64[1,1] I)
                => (float[1,1,2] Y) {
                Y = GroupedMatMul <transB: int = @transpose> (X, W, I)
            }
            """
        )
        node = model.functions[0].node[0]
        schema = defs.get_schema("GroupedMatMul", 29)
        input_types = [value.type.SerializeToString() for value in model.graph.input]
        assert not schema.get_context_dependent_function(
            node.SerializeToString(), input_types
        )
        inlined = inliner.inline_selected_functions(
            model,
            [("local", "project")],
            exclude=True,
            inline_schema_functions=True,
        )
        retained_node = inlined.functions[0].node[0]
        assert retained_node.op_type == "GroupedMatMul"
        assert retained_node.attribute[0].ref_attr_name == "transpose"
        assert not retained_node.attribute[0].HasField("i")
        checker.check_model(inlined)
        feeds = {
            "X": np.array([[1, 2]], dtype=np.float32),
            "W": np.array([[[1, 3], [5, 7]]], dtype=np.float32),
            "I": np.array([[0]], dtype=np.int64),
        }
        expected = np.array([[[7, 19]]], dtype=np.float32)
        for candidate in (model, inlined):
            evaluator = ReferenceEvaluator(candidate)
            np.testing.assert_array_equal(evaluator.run(None, feeds)[0], expected)
            function = evaluator.functions_[("local", "project")]
            for transpose in (0, 1, 2, 0):
                result = function.run(None, feeds, attributes={"transpose": transpose})
                expected_call = (
                    expected if transpose else np.array([[[11, 17]]], dtype=np.float32)
                )
                np.testing.assert_array_equal(result[0], expected_call)
        bound = inliner.inline_selected_functions(
            inlined, [], exclude=True, inline_schema_functions=True
        )
        assert not bound.functions
        assert all(node.op_type != "GroupedMatMul" for node in bound.graph.node)
        assert any(node.op_type == "Transpose" for node in bound.graph.node)
        checker.check_model(bound)
        np.testing.assert_array_equal(
            ReferenceEvaluator(bound).run(None, feeds)[0], expected
        )

    def test_groupedmatmul_implicit_zero_transb(self):
        model = parser.parse_model(
            """
            <ir_version: 13, opset_import: ["" : 29]>
            g (float[1,2] X, float[1,2,2] W, int64[1,1] I) => (float[1,1,2] Y) {
                Y = GroupedMatMul (X, W, I)
            }
            """
        )
        model.graph.node[0].attribute.add(name="transB", type=2)
        checker.check_model(model)
        feeds = {
            "X": np.array([[1, 2]], dtype=np.float32),
            "W": np.array([[[1, 3], [5, 7]]], dtype=np.float32),
            "I": np.array([[0]], dtype=np.int64),
        }
        for candidate in (
            model,
            inliner.inline_selected_functions(
                model, [], exclude=True, inline_schema_functions=True
            ),
        ):
            np.testing.assert_array_equal(
                ReferenceEvaluator(candidate).run(None, feeds)[0],
                np.array([[[11, 17]]], dtype=np.float32),
            )

    def test_basic(self):
        model = parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y)
            {
                Y = local.foo (X)
            }

            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo (x) => (y) {
                temp = Add(x, x)
                y = local.bar(temp)
            }

            <opset_import: [ "" : 17 ], domain: "local">
            bar (x) => (y) {
                y = Mul (x, x)
            }
        """
        )
        inlined = inliner.inline_local_functions(model)
        inlined_nodes = inlined.graph.node
        # function-call should be replaced by Add, followed by Mul
        assert len(inlined_nodes) == 2
        assert inlined_nodes[0].op_type == "Add"
        assert inlined_nodes[1].op_type == "Mul"

    def test_selective_inlining(self):
        model = parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y)
            {
                T = local.square (X)
                Y = local.double_and_square (T)
            }

            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            double_and_square (x) => (y) {
                double = Add(x, x)
                y = local.square(double)
            }

            <opset_import: [ "" : 17 ], domain: "local">
            square (x) => (y) {
                y = Mul (x, x)
            }
        """
        )
        inlined = inliner.inline_selected_functions(
            model, [("local", "square")], exclude=False
        )
        inlined_nodes = inlined.graph.node
        # function-call to square should be replaced by Add, but not the one to double_and_square
        assert len(inlined_nodes) == 2
        assert inlined_nodes[0].op_type == "Mul"
        assert inlined_nodes[1].op_type == "double_and_square"

        # check call to square inside double_and_square was inlined:
        function_nodes = inlined.functions[0].node
        assert len(function_nodes) == 2
        assert function_nodes[0].op_type == "Add"
        assert function_nodes[1].op_type == "Mul"

    def test_selective_exclusion(self):
        model = parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y)
            {
                T = local.square (X)
                Y = local.double_and_square (T)
            }

            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            double_and_square (x) => (y) {
                double = Add(x, x)
                y = local.square(double)
            }

            <opset_import: [ "" : 17 ], domain: "local">
            square (x) => (y) {
                y = Mul (x, x)
            }
        """
        )
        inlined = inliner.inline_selected_functions(
            model, [("local", "double_and_square")], exclude=True
        )
        inlined_nodes = inlined.graph.node
        # function-call to square should be replaced by Add, but not the one to double_and_square
        assert len(inlined_nodes) == 2
        assert inlined_nodes[0].op_type == "Mul"
        assert inlined_nodes[1].op_type == "double_and_square"

        # check call to square inside double_and_square was inlined:
        function_nodes = inlined.functions[0].node
        assert len(function_nodes) == 2
        assert function_nodes[0].op_type == "Add"
        assert function_nodes[1].op_type == "Mul"

    def test_inline_rejects_cyclic_function(self):
        model = parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y) { Y = local.foo (X) }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo (x) => (y) { y = local.foo (x) }
        """
        )
        with pytest.raises(checker.ValidationError):
            inliner.inline_local_functions(model)

    def test_schema_function_inlining(self):
        model = parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 20]>
            agraph (float[N] X) => (float[N] Y)
            {
                Y = Softsign (X)
            }
        """
        )
        inlined = inliner.inline_selected_functions(
            model, [], exclude=True, inline_schema_functions=True
        )
        inlined_nodes = inlined.graph.node
        assert "Abs" in [n.op_type for n in inlined_nodes]

    def test_sequence_map_inlining_rejects_missing_input_type(self):
        model = parser.parse_model(
            """
            <ir_version: 13, opset_import: [ "" : 17 ]>
            missing_sequence_type (seq(float) input) => (seq(float) output) {
                output = SequenceMap (input) <
                    body = body (float body_input) => (float body_output) {
                        body_output = Identity(body_input)
                    }
                >
            }
            """
        )
        model.graph.input[0].ClearField("type")
        model.graph.output[0].ClearField("type")

        with pytest.raises(ValueError, match="Expected a sequence type"):
            inliner.inline_selected_functions(
                model, [], exclude=True, inline_schema_functions=True
            )

    def test_inline_ignores_constant_without_outputs(self):
        model = parser.parse_model(
            """
            <ir_version: 13, opset_import: [ "" : 13, "local" : 1 ]>
            constant_without_outputs (float[1] X) => (float[1] Y) {
                = Constant()
                Y = local.identity(X)
            }

            <opset_import: [ "" : 12 ], domain: "local">
            identity (X) => (Y) {
                Y = Identity(X)
            }
            """
        )

        inlined = inliner.inline_local_functions(model, convert_version=True)

        assert [node.op_type for node in inlined.graph.node] == [
            "Constant",
            "Identity",
        ]


def _referenced_attributes(nodes) -> set[str]:
    names = set()
    for node in nodes:
        for attr in node.attribute:
            if attr.ref_attr_name:
                names.add(attr.ref_attr_name)
            if attr.HasField("g"):
                names |= _referenced_attributes(attr.g.node)
            for graph in attr.graphs:
                names |= _referenced_attributes(graph.node)
    return names


def _has_default(schema: defs.OpSchema, name: str) -> bool:
    attr = schema.attributes.get(name)
    return attr is not None and attr.default_value.type != AttributeProto.UNDEFINED


def _static_bodies_with_defaulted_references() -> list:
    """Schema function bodies that reference an attribute with a schema default."""
    cases = []
    for schema in defs.get_all_schemas_with_history():
        if not schema.has_function:
            continue
        for version in schema.function_opset_versions:
            body = FunctionProto.FromString(
                schema.get_function_with_opset_version(version)
            )
            if any(
                _has_default(schema, name) for name in _referenced_attributes(body.node)
            ):
                # The body is used for model opsets from max(since_version, version).
                opset = max(schema.since_version, version)
                cases.append(
                    pytest.param(
                        schema.domain,
                        schema.name,
                        opset,
                        None,
                        id=f"{schema.name}-{schema.since_version}-opset{opset}",
                    )
                )
    return cases


# Context-dependent function bodies that reference attributes, with the input
# types needed to build them.
_CONTEXT_DEPENDENT_CASES = [
    pytest.param(
        "",
        "CastLike",
        25,
        [(TensorProto.FLOAT, [2, 3]), (TensorProto.FLOAT16, [2, 3])],
        id="CastLike-25",
    ),
    pytest.param(
        "",
        "Gemm",
        29,
        [
            (TensorProto.FLOAT, [2, 3]),
            (TensorProto.FLOAT, [3, 4]),
            (TensorProto.FLOAT, [4]),
        ],
        id="Gemm-29",
    ),
    pytest.param("", "GeGLU", 29, [(TensorProto.FLOAT, [2, 4])], id="GeGLU-29"),
    pytest.param(
        "",
        "MeanVarianceNormalization",
        29,
        [(TensorProto.FLOAT, [2, 3, 4, 5])],
        id="MeanVarianceNormalization-29",
    ),
    pytest.param(
        "",
        "SoftmaxCrossEntropyLoss",
        13,
        [(TensorProto.FLOAT, [2, 3]), (TensorProto.INT64, [2])],
        id="SoftmaxCrossEntropyLoss-13",
    ),
    # seed has no default: the reference stays unbound.
    pytest.param("", "Bernoulli", 22, [(TensorProto.FLOAT, [2, 3])], id="Bernoulli-22"),
]


class TestInlinerAttributeDefaults:
    """An attribute that the call node omits is bound to its default when inlining."""

    @pytest.mark.parametrize(
        ("domain", "op_type", "opset", "input_types"),
        [*_static_bodies_with_defaulted_references(), *_CONTEXT_DEPENDENT_CASES],
    )
    def test_schema_function_binds_attribute_defaults(
        self, domain, op_type, opset, input_types
    ):
        schema = defs.get_schema(op_type, opset, domain)
        if input_types is None:
            input_types = [(TensorProto.FLOAT, None)] * schema.min_input
        inputs = [f"x{i}" for i in range(len(input_types))]
        node = helper.make_node(op_type, inputs, ["y"], domain=domain)
        if schema.has_function:
            body_bytes = schema.get_function_with_opset_version(opset)
        else:
            # The body builder for the opset is the latest one not newer than the opset.
            builder_version = max(
                v
                for v in schema.context_dependent_function_opset_versions
                if v <= opset
            )
            body_bytes = schema.get_context_dependent_function_with_opset_version(
                builder_version,
                node.SerializeToString(),
                [
                    helper.make_tensor_type_proto(t, s).SerializeToString()
                    for t, s in input_types
                ],
            )
        body = FunctionProto.FromString(body_bytes)
        model = helper.make_model(
            helper.make_graph(
                [node],
                "g",
                [
                    helper.make_tensor_value_info(name, t, s)
                    for name, (t, s) in zip(inputs, input_types, strict=True)
                ],
                [helper.make_tensor_value_info("y", TensorProto.UNDEFINED, None)],
            ),
            opset_imports=[helper.make_opsetid(domain, opset)],
        )
        inlined = inliner.inline_selected_functions(
            model, [(domain, op_type)], exclude=False, inline_schema_functions=True
        )
        assert [n.op_type for n in inlined.graph.node] == [n.op_type for n in body.node]
        for body_node, inlined_node in zip(body.node, inlined.graph.node, strict=True):
            actual = {a.name: a for a in inlined_node.attribute}
            for attr in body_node.attribute:
                if not attr.ref_attr_name:
                    assert attr.name in actual
                elif _has_default(schema, attr.ref_attr_name):
                    default = schema.attributes[attr.ref_attr_name].default_value
                    assert attr.name in actual, (
                        f"{body_node.op_type}.{attr.name} = @{attr.ref_attr_name} "
                        "is not bound to the schema default"
                    )
                    assert actual[attr.name].type == default.type
                    assert helper.get_attribute_value(
                        actual[attr.name]
                    ) == helper.get_attribute_value(default)
                else:
                    assert attr.name not in actual

    @pytest.mark.parametrize(
        ("opset", "node_text", "feeds"),
        [
            *(
                pytest.param(
                    opset,
                    "Y = MeanVarianceNormalization (X)",
                    {"X": np.arange(120, dtype=np.float32).reshape(2, 3, 4, 5) % 7},
                    id=f"MeanVarianceNormalization-opset{opset}",
                )
                for opset in (9, 13, 18, 29)
            ),
            pytest.param(
                16,
                "Y = LeakyRelu (X)",
                {"X": np.linspace(-2, 2, 120, dtype=np.float32).reshape(2, 3, 4, 5)},
                id="LeakyRelu-16",
            ),
            pytest.param(
                18,
                "Y = HardSigmoid (X)",
                {"X": np.linspace(-4, 4, 120, dtype=np.float32).reshape(2, 3, 4, 5)},
                id="HardSigmoid-6-opset18",
            ),
            pytest.param(
                18,
                "Y = Selu (X)",
                {"X": np.linspace(-2, 2, 120, dtype=np.float32).reshape(2, 3, 4, 5)},
                id="Selu-6-opset18",
            ),
            pytest.param(
                17,
                "Y = HannWindow (X)",
                {"X": np.array(10, dtype=np.int64)},
                id="HannWindow-17",
            ),
            pytest.param(
                18,
                "Y = ReduceL1 (X, axes)",
                {
                    "X": np.linspace(-2, 2, 120, dtype=np.float32).reshape(2, 3, 4, 5),
                    "axes": np.array([1], dtype=np.int64),
                },
                id="ReduceL1-18",
            ),
            pytest.param(
                29,
                "Y = Gemm (A, B, C)",
                {
                    "A": np.linspace(-1, 1, 6, dtype=np.float32).reshape(2, 3),
                    "B": np.linspace(-1, 1, 12, dtype=np.float32).reshape(3, 4),
                    "C": np.linspace(-1, 1, 4, dtype=np.float32),
                },
                id="Gemm-29",
            ),
        ],
    )
    def test_schema_function_default_matches_reference(self, opset, node_text, feeds):
        node = parser.parse_node(node_text)
        model = helper.make_model(
            helper.make_graph(
                [node],
                "g",
                [
                    helper.make_tensor_value_info(
                        name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape
                    )
                    for name, value in feeds.items()
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)],
            ),
            opset_imports=[helper.make_opsetid("", opset)],
        )
        expected = ReferenceEvaluator(model).run(None, feeds)[0]
        model.graph.output[0].CopyFrom(
            helper.make_tensor_value_info("Y", TensorProto.FLOAT, expected.shape)
        )
        op_type = model.graph.node[0].op_type
        inlined = inliner.inline_selected_functions(
            model, [("", op_type)], exclude=False, inline_schema_functions=True
        )
        assert op_type not in [n.op_type for n in inlined.graph.node]
        checker.check_model(inlined, full_check=True)
        actual = ReferenceEvaluator(inlined).run(None, feeds)[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    def test_local_function_binds_attribute_proto_default(self):
        functions = """
            <opset_import: ["" : 18], domain: "local">
            scale <alpha: float = 2.0, beta> (x) => (y) {
                a = Constant <value_float: float = @alpha> ()
                t = Mul (x, a)
                y = LeakyRelu <alpha: float = @beta> (t)
            }
        """
        header = '<ir_version: 13, opset_import: ["" : 18, "local" : 1]>'
        feeds = {"X": np.array([-1.0, 0.5, 3.0], dtype=np.float32)}

        def run(call: str) -> tuple[np.ndarray, list]:
            model = parser.parse_model(
                f"{header} g (float[3] X) => (float[3] Y) {{ Y = {call} (X) }}"
                f"{functions}"
            )
            inlined = inliner.inline_local_functions(model)
            assert not inlined.functions
            checker.check_model(inlined, full_check=True)
            return ReferenceEvaluator(inlined).run(None, feeds)[0], inlined.graph.node

        # alpha is omitted: it is bound to the default declared in attribute_proto.
        # beta is omitted and has no default: the reference is dropped, so LeakyRelu
        # uses its own default 0.01.
        result, nodes = run("local.scale")
        assert helper.get_attribute_value(nodes[0].attribute[0]) == 2.0
        assert len(nodes[2].attribute) == 0
        x = feeds["X"] * 2.0
        np.testing.assert_allclose(result, np.where(x < 0, 0.01 * x, x), rtol=1e-6)

        # Attributes set on the call node take precedence over the default.
        result, nodes = run("local.scale <alpha: float = 3.0, beta: float = 0.5>")
        assert helper.get_attribute_value(nodes[0].attribute[0]) == 3.0
        x = feeds["X"] * 3.0
        np.testing.assert_allclose(result, np.where(x < 0, 0.5 * x, x), rtol=1e-6)

    def test_local_function_rejects_recursive_graph_default(self):
        def identity_graph(name: str, output: str):
            return helper.make_graph(
                [helper.make_node("Identity", ["x"], [output])],
                name,
                [],
                [helper.make_tensor_value_info(output, TensorProto.FLOAT, [1])],
            )

        recursive_default = helper.make_graph(
            [helper.make_node("recursive", ["cond", "x"], ["then_y"], domain="local")],
            "recursive_default",
            [],
            [helper.make_tensor_value_info("then_y", TensorProto.FLOAT, [1])],
        )
        if_node = helper.make_node("If", ["cond"], ["y"])
        if_node.attribute.extend(
            [
                helper.make_attribute_ref(
                    "then_branch", AttributeProto.GRAPH, ref_attr_name="branch"
                ),
                helper.make_attribute(
                    "else_branch", identity_graph("else_branch", "else_y")
                ),
            ]
        )
        function = helper.make_function(
            "local",
            "recursive",
            ["cond", "x"],
            ["y"],
            [if_node],
            [helper.make_opsetid("", 21), helper.make_opsetid("local", 1)],
            attribute_protos=[helper.make_attribute("branch", recursive_default)],
        )
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("recursive", ["cond", "x"], ["y"], domain="local")],
                "g",
                [
                    helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("x", TensorProto.FLOAT, [1]),
                ],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
            ),
            functions=[function],
            opset_imports=[
                helper.make_opsetid("", 21),
                helper.make_opsetid("local", 1),
            ],
        )

        with pytest.raises(
            checker.ValidationError,
            match="Cycle detected in model-local function references",
        ):
            inliner.inline_local_functions(model)

    def test_local_function_accepts_unreferenced_recursive_graph_default(self):
        # The body never references the graph default, so it is never substituted
        # and its call back to the function cannot recurse.
        recursive_default = helper.make_graph(
            [helper.make_node("unused_default", ["x"], ["d"], domain="local")],
            "recursive_default",
            [],
            [helper.make_tensor_value_info("d", TensorProto.FLOAT, [1])],
        )
        function = helper.make_function(
            "local",
            "unused_default",
            ["x"],
            ["y"],
            [helper.make_node("Identity", ["x"], ["y"])],
            [helper.make_opsetid("", 21), helper.make_opsetid("local", 1)],
            attribute_protos=[helper.make_attribute("branch", recursive_default)],
        )
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("unused_default", ["x"], ["y"], domain="local")],
                "g",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
            ),
            functions=[function],
            opset_imports=[
                helper.make_opsetid("", 21),
                helper.make_opsetid("local", 1),
            ],
        )

        checker.check_model(model)
        inlined = inliner.inline_local_functions(model)
        assert [node.op_type for node in inlined.graph.node] == ["Identity"]
        assert len(inlined.functions) == 0


class TestInlinerAttributeDefaultsInKeptFunctions:
    """A kept function that passes one of its attributes on to an inlined call."""

    @staticmethod
    def _model(a_decl: str, extra_functions: str = "", b_body: str = "") -> str:
        b_body = (
            b_body or "s = Constant <value_float: float = @alpha> ()\ny = Mul (x, s)"
        )
        return f"""
            <ir_version: 9, opset_import: [ "" : 18, "local" : 1 ]>
            agraph (float[3] X) => (float[3] Y) {{ Y = local.A (X) }}

            <opset_import: [ "" : 18, "local" : 1 ], domain: "local">
            A <{a_decl}> (x) => (y) {{ y = local.B <alpha: float = @a> (x) }}

            <opset_import: [ "" : 18, "local" : 1 ], domain: "local">
            B <alpha: float = 2.0> (x) => (y) {{ {b_body} }}
            {extra_functions}
        """

    @staticmethod
    def _run(model) -> np.ndarray:
        # Inline the remaining calls into the main graph, where every reference is
        # bound, so that the result can be evaluated without model-local functions.
        x = np.array([-1.0, 0.5, 2.0], dtype=np.float32)
        expanded = inliner.inline_local_functions(model)
        return ReferenceEvaluator(expanded).run(None, {"X": x})[0]

    def test_call_is_kept_when_callee_default_would_be_lost(self):
        model = parser.parse_model(self._model("a"))
        inlined = inliner.inline_selected_functions(model, [("local", "B")])

        functions = {f.name: f for f in inlined.functions}
        assert set(functions) == {"A", "B"}
        assert [n.op_type for n in functions["A"].node] == ["B"]
        checker.check_model(inlined)
        np.testing.assert_allclose(self._run(inlined), self._run(model))

    def test_call_is_inlined_when_kept_function_has_default(self):
        model = parser.parse_model(self._model("a: float = 3.0"))
        inlined = inliner.inline_selected_functions(model, [("local", "B")])

        functions = {f.name: f for f in inlined.functions}
        assert set(functions) == {"A"}
        constant = functions["A"].node[0]
        assert constant.op_type == "Constant"
        assert constant.attribute[0].ref_attr_name == "a"
        checker.check_model(inlined)
        np.testing.assert_allclose(self._run(inlined), self._run(model))

    def test_kept_callee_body_is_inlined(self):
        # B is kept for the call in A, so the call to C in B's body must be inlined
        # before C is removed.
        c_function = """
            <opset_import: [ "" : 18 ], domain: "local">
            C <beta: float = 2.0> (x) => (y) {
                s = Constant <value_float: float = @beta> ()
                y = Mul (x, s)
            }
        """
        model = parser.parse_model(
            self._model(
                "a",
                extra_functions=c_function,
                b_body="y = local.C <beta: float = @alpha> (x)",
            )
        )
        inlined = inliner.inline_selected_functions(
            model, [("local", "B"), ("local", "C")]
        )

        functions = {f.name: f for f in inlined.functions}
        assert set(functions) == {"A", "B"}
        assert [n.op_type for n in functions["B"].node] == ["Constant", "Mul"]
        checker.check_model(inlined)
        np.testing.assert_allclose(self._run(inlined), self._run(model))

    def test_schema_call_is_kept_when_schema_default_would_be_lost(self):
        model = parser.parse_model(
            """
            <ir_version: 9, opset_import: [ "" : 16, "local" : 1 ]>
            agraph (float[3] X) => (float[3] Y) { Y = local.A (X) }

            <opset_import: [ "" : 16 ], domain: "local">
            A <a> (x) => (y) { y = LeakyRelu <alpha: float = @a> (x) }
            """
        )
        inlined = inliner.inline_selected_functions(
            model, [("", "LeakyRelu")], inline_schema_functions=True
        )

        assert [n.op_type for n in inlined.functions[0].node] == ["LeakyRelu"]
        checker.check_model(inlined)
        np.testing.assert_allclose(self._run(inlined), self._run(model))


class TestInlinerInvalidAttributeDefaults:
    """A default that cannot replace a reference is ignored, as if there were none."""

    def test_default_of_other_type_is_ignored(self):
        model = parser.parse_model(
            """
            <ir_version: 9, opset_import: [ "" : 18, "local" : 1 ]>
            agraph (float[3] X) => (float[3] Y) { Y = local.F (X) }

            <opset_import: [ "" : 18 ], domain: "local">
            F <alpha: int = 2> (x) => (y) { y = LeakyRelu <alpha: float = @alpha> (x) }
            """
        )
        inlined = inliner.inline_local_functions(model)

        assert [n.op_type for n in inlined.graph.node] == ["LeakyRelu"]
        assert len(inlined.graph.node[0].attribute) == 0

    def test_default_without_value_is_ignored(self):
        model = parser.parse_model(
            """
            <ir_version: 9, opset_import: [ "" : 18, "local" : 1 ]>
            agraph (int64[1] S) => (float[N] Y) { Y = local.F (S) }

            <opset_import: [ "" : 18 ], domain: "local">
            F <value> (s) => (y) { y = ConstantOfShape <value: tensor = @value> (s) }
            """
        )
        function = model.functions[0]
        del function.attribute[:]
        function.attribute_proto.add(name="value", type=AttributeProto.TENSOR)
        inlined = inliner.inline_local_functions(model)

        assert [n.op_type for n in inlined.graph.node] == ["ConstantOfShape"]
        assert len(inlined.graph.node[0].attribute) == 0
