# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from onnx import checker, defs, helper, inliner, numpy_helper, parser
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRunExpand


class TestInliner:
    @pytest.mark.parametrize("version", [9, 17, 18])
    def test_shrink_builder_version(self, version):
        model = parser.parse_model(
            f"""
            <ir_version: 9, opset_import: ["" : {version}]>
            g (float[2] x) => (float[2] y) {{ y = Shrink(x) }}
            """
        )
        expanded = inliner.inline_selected_functions(
            model, [("", "Shrink")], inline_schema_functions=True
        )
        checker.check_model(expanded, full_check=True)
        if version < 18:
            assert expanded.graph.node[0].op_type == "Shrink"
            return
        assert all(node.op_type != "Shrink" for node in expanded.graph.node)
        schema = defs.get_schema("Shrink", version)
        assert schema.get_context_dependent_function(
            model.graph.node[0].SerializeToString(),
            [model.graph.input[0].type.SerializeToString()],
        )

        class Shrink(OpRunExpand):
            op_domain = ""

        evaluator = ReferenceEvaluator(model, new_ops=[Shrink])
        (actual,) = evaluator.run(None, {"x": np.array([0.25, 2], dtype=np.float32)})
        np.testing.assert_array_equal(actual, [0, 2])

    @pytest.mark.parametrize("attribute", ["lambd", "bias"])
    def test_shrink_retained_function(self, attribute):
        model = parser.parse_model(
            f"""
            <ir_version: 10, opset_import: ["" : 18, "local" : 1]>
            g (float[2] X) => (float[2] Y) {{ Y = local.s <a = 1.0> (X) }}
            <domain: "local", opset_import: ["" : 18]>
            s <a> (float[2] inner) => (float[2] z) {{
                z = Shrink <{attribute}: float = @a> (inner)
            }}
            """
        )
        node = model.functions[0].node[0]
        assert not defs.get_schema(
            "Shrink"
        ).get_context_dependent_function_with_opset_version(
            18,
            node.SerializeToString(),
            [model.graph.input[0].type.SerializeToString()],
        )
        expanded = inliner.inline_selected_functions(
            model, [("", "Shrink")], inline_schema_functions=True
        )
        checker.check_model(expanded)
        retained = expanded.functions[0].node[0]
        assert retained.op_type == "Shrink"
        assert retained.attribute[0].ref_attr_name == "a"

    def test_shrink_typed_local_input(self):
        model = parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 18, "local" : 1]>
            g (int64[2] X) => (int64[2] Y) { Y = local.s(X) }
            <domain: "local", opset_import: ["" : 18]>
            s (int64[2] inner) => (int64[2] z) { z = Shrink(inner) }
            """
        )
        expanded = inliner.inline_selected_functions(
            model, [("", "Shrink")], inline_schema_functions=True
        )
        checker.check_model(expanded)
        assert all(n.op_type != "Shrink" for n in expanded.functions[0].node)

    def test_shrink_subgraph_local_input(self):
        model = parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 18]>
            g (bool cond, float[2] X) => (float[2] Y) {
                Y = If (cond) <
                    then_branch = then_graph () => (float[2] y) {
                        inner = Identity(X)
                        y = Shrink(inner)
                    },
                    else_branch = else_graph () => (float[2] z) { z = Identity(X) }
                >
            }
            """
        )
        expanded = inliner.inline_selected_functions(
            model, [("", "Shrink")], inline_schema_functions=True
        )
        checker.check_model(expanded, full_check=True)
        branch = next(
            a.g for a in expanded.graph.node[0].attribute if a.name == "then_branch"
        )
        assert branch.node[-1].op_type == "Shrink"

    @pytest.mark.parametrize(
        ("dtype", "values", "bias", "threshold", "expected"),
        [
            (np.int32, [-4, -1, 0, 1, 4], 0.5, 1.0, [-3, 0, 0, 0, 3]),
            (np.uint32, [0, 1, 2, 4], 0.0, 1.0, [0, 0, 2, 4]),
            (np.uint64, [1, 2**63 + 3], 0.5, 1.0, [0, 2**63 + 2]),
            (np.int64, [-(2**53 + 3), 2**53 + 3], 0.5, 1.0, [-(2**53 + 2), 2**53 + 2]),
            (np.int64, [-2, 2], 3.5, 1.0, [1, -1]),
            (np.int64, [-2, 2], -0.5, 1.0, [-2, 2]),
            (np.uint64, [2**63, 2**63 + 1], 0.0, float(2**63), [0, 2**63 + 1]),
            (np.int64, [-(2**63), 2**63 - 1], 0.0, float(2**63), [0, 0]),
            (np.float32, [-2, 0, 2], 0.5, 1.0, [-1.5, 0, 1.5]),
        ],
    )
    def test_shrink_expansion(self, dtype, values, bias, threshold, expected):
        x = np.array(values, dtype=dtype)
        elem_type = helper.np_dtype_to_tensor_dtype(x.dtype)
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("Shrink", ["x"], ["y"], lambd=threshold, bias=bias)],
                "shrink",
                [helper.make_tensor_value_info("x", elem_type, x.shape)],
                [helper.make_tensor_value_info("y", elem_type, x.shape)],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        expanded = inliner.inline_selected_functions(
            model, [("", "Shrink")], inline_schema_functions=True
        )
        assert all(node.op_type != "Shrink" for node in expanded.graph.node)
        checker.check_model(expanded, full_check=True)
        (actual,) = ReferenceEvaluator(expanded).run(None, {"x": x})
        np.testing.assert_array_equal(
            actual, np.array(expected, dtype=dtype), strict=True
        )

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
