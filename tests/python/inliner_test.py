# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from onnx import (
    TensorProto,
    TypeProto,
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

    def test_context_dependent_function_with_unknown_input_type(self):
        # The CastLike inside the If branch reads a value local to that branch,
        # whose type the inliner cannot look up. It must be left as a call
        # rather than aborting the whole inlining pass.
        model = parser.parse_model(
            """
            <ir_version: 10, opset_import: [ "" : 21 ]>
            agraph (bool cond, float[2] X) => (float[2] Y, float[2] Z)
            {
                one = Constant <value_ints = [1, 1]> ()
                Y = CastLike (one, X)
                Z = If (cond) <
                    then_branch = then_graph () => (float[2] out) {
                        two = Constant <value_ints = [2, 2]> ()
                        two_f = CastLike (two, X)
                        local = Mul (X, two_f)
                        out = CastLike (two, local)
                    },
                    else_branch = else_graph () => (float[2] out) {
                        out = Identity (X)
                    }
                >
            }
        """
        )
        inlined = inliner.inline_selected_functions(
            model, [("", "CastLike")], inline_schema_functions=True
        )
        checker.check_model(inlined, full_check=True)

        top_level_ops = [n.op_type for n in inlined.graph.node]
        assert "CastLike" not in top_level_ops
        assert "Cast" in top_level_ops
        branch = next(
            a.g for a in inlined.graph.node[-1].attribute if a.name == "then_branch"
        )
        assert "CastLike" in [n.op_type for n in branch.node]

        feeds = {"cond": np.array(True), "X": np.array([1.5, -2.0], dtype=np.float32)}
        expected = ReferenceEvaluator(model).run(None, feeds)
        actual = ReferenceEvaluator(inlined).run(None, feeds)
        for e, a in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(e, a)

    @pytest.mark.parametrize("inputs", ["S, local", "local, S"])
    def test_sequence_map_with_unknown_input_type(self, inputs):
        # The body depends on which inputs are sequences, so the call must be kept
        # when the type of any of them is unknown.
        model = parser.parse_model(
            """
            <ir_version: 10, opset_import: [ "" : 21 ]>
            agraph (bool cond, seq(float[2]) S) => (seq(float[2]) T)
            {
                T = If (cond) <
                    then_branch = then_graph () => (seq(float[2]) out) {
                        local = Identity (S)
                        out = SequenceMap (INPUTS) <
                            body = add (float[2] a, float[2] b) => (float[2] c) {
                                c = Add (a, b)
                            }
                        >
                    },
                    else_branch = else_graph () => (seq(float[2]) out) {
                        out = Identity (S)
                    }
                >
            }
        """.replace("INPUTS", inputs)
        )
        inlined = inliner.inline_selected_functions(
            model, [("", "SequenceMap")], inline_schema_functions=True
        )
        checker.check_model(inlined, full_check=True)
        branch = next(
            a.g for a in inlined.graph.node[0].attribute if a.name == "then_branch"
        )
        assert [n.op_type for n in branch.node] == ["Identity", "SequenceMap"]

    @pytest.mark.parametrize("known", [(True, False), (False, True), (False, False)])
    def test_sequence_map_function_is_empty_for_unknown_input_type(self, known):
        # A body that cannot be built must not be returned partially.
        node = parser.parse_node(
            """
            T = SequenceMap (A, B) <
                body = add (float[2] a, float[2] b) => (float[2] c) {
                    c = Add (a, b)
                }
            >
            """
        ).SerializeToString()
        sequence = helper.make_sequence_type_proto(
            helper.make_tensor_type_proto(TensorProto.FLOAT, [2])
        )
        schema = defs.get_schema("SequenceMap", 17)

        types = [sequence.SerializeToString()] * 2
        assert schema.get_context_dependent_function(node, types)

        types = [(sequence if k else TypeProto()).SerializeToString() for k in known]
        assert not schema.get_context_dependent_function(node, types)
        assert not schema.get_context_dependent_function_with_opset_version(
            17, node, types
        )

    def test_sequence_map_function_rejects_non_sequence_input(self):
        node = parser.parse_node(
            """
            T = SequenceMap (A) <
                body = body (float a) => (float b) {
                    b = Identity (a)
                }
            >
            """
        )
        tensor = helper.make_tensor_type_proto(TensorProto.FLOAT, [])
        schema = defs.get_schema("SequenceMap", 17)
        with pytest.raises(ValueError, match="Expected a sequence type"):
            schema.get_context_dependent_function(
                node.SerializeToString(), [tensor.SerializeToString()]
            )

    def test_sequence_map_inlining_keeps_call_with_missing_input_type(self):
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

        inlined = inliner.inline_selected_functions(
            model, [], exclude=True, inline_schema_functions=True
        )
        assert [node.op_type for node in inlined.graph.node] == ["SequenceMap"]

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
