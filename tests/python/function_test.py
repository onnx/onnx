# SPDX-License-Identifier: Apache-2.0

# Copyright (c) ONNX Project Contributors
from __future__ import annotations

import numpy as np
import pytest

import onnx
from onnx import checker, inliner, utils
from onnx.reference import ReferenceEvaluator


class TestFunction:
    def _verify_function_set(self, extracted_model, function_set, func_domain):
        checker.check_model(extracted_model)
        assert len(extracted_model.functions) == len(function_set)
        for function in function_set:
            assert (
                next(
                    (
                        f
                        for f in extracted_model.functions
                        if f.name == function and f.domain == func_domain
                    ),
                    None,
                )
                is not None
            )

    def test_extract_model_with_local_function(self) -> None:
        r"""#   1. build a model with graph below. extract models with output combinations
        #   2. validate extracted models' local functions
        #
        # model graph:
        #      i0                    i1                 i2
        #      |   __________________|__________________/_________
        #      |  |                  |             |   /          |
        #      |  |                  |             |  /           |
        #   func_add        func_identity          add         identity
        #    |  ___\___________\____________________|_________    |
        #    | |    \           \                   |  _______|___|
        #    | |     \           \                  | |       |   |
        #    add     function_nested_identity_add   add     function_nested_identity_add
        #     |                 |                    |              |
        #     |                 |                    |              |
        #   o_func_add      o_all_func0           o_no_func     o_all_func1
        #
        # where function_nested_identity_add is a function that is defined with functions:
        #       a               b
        #       |               |
        #   func_identity   func_identity
        #             \       /
        #             func_add
        #                |
        #                c
        #
        """
        # function common
        func_domain = "local"
        func_opset_imports = [onnx.helper.make_opsetid("", 14)]
        func_nested_opset_imports = [
            onnx.helper.make_opsetid("", 14),
            onnx.helper.make_opsetid(func_domain, 1),
        ]

        # add function
        func_add_name = "func_add"
        func_add_inputs = ["a", "b"]
        func_add_outputs = ["c"]
        func_add_nodes = [onnx.helper.make_node("Add", ["a", "b"], ["c"])]
        func_add = onnx.helper.make_function(
            func_domain,
            func_add_name,
            func_add_inputs,
            func_add_outputs,
            func_add_nodes,
            func_opset_imports,
        )

        # identity function
        func_identity_name = "func_identity"
        func_identity_inputs = ["a"]
        func_identity_outputs = ["b"]
        func_identity_nodes = [onnx.helper.make_node("Identity", ["a"], ["b"])]
        func_identity = onnx.helper.make_function(
            func_domain,
            func_identity_name,
            func_identity_inputs,
            func_identity_outputs,
            func_identity_nodes,
            func_opset_imports,
        )

        # nested identity/add function
        func_nested_identity_add_name = "func_nested_identity_add"
        func_nested_identity_add_inputs = ["a", "b"]
        func_nested_identity_add_outputs = ["c"]
        func_nested_identity_add_nodes = [
            onnx.helper.make_node("func_identity", ["a"], ["a1"], domain=func_domain),
            onnx.helper.make_node("func_identity", ["b"], ["b1"], domain=func_domain),
            onnx.helper.make_node("func_add", ["a1", "b1"], ["c"], domain=func_domain),
        ]
        func_nested_identity_add = onnx.helper.make_function(
            func_domain,
            func_nested_identity_add_name,
            func_nested_identity_add_inputs,
            func_nested_identity_add_outputs,
            func_nested_identity_add_nodes,
            func_nested_opset_imports,
        )

        # create graph nodes
        node_func_add = onnx.helper.make_node(
            func_add_name, ["i0", "i1"], ["t0"], domain=func_domain
        )
        node_add0 = onnx.helper.make_node("Add", ["i1", "i2"], ["t2"])
        node_add1 = onnx.helper.make_node("Add", ["t0", "t2"], ["o_func_add"])
        node_func_identity = onnx.helper.make_node(
            func_identity_name, ["i1"], ["t1"], domain=func_domain
        )
        node_identity = onnx.helper.make_node("Identity", ["i1"], ["t3"])
        node_add2 = onnx.helper.make_node("Add", ["t3", "t2"], ["o_no_func"])
        node_func_nested0 = onnx.helper.make_node(
            func_nested_identity_add_name,
            ["t0", "t1"],
            ["o_all_func0"],
            domain=func_domain,
        )
        node_func_nested1 = onnx.helper.make_node(
            func_nested_identity_add_name,
            ["t3", "t2"],
            ["o_all_func1"],
            domain=func_domain,
        )

        graph_name = "graph_with_imbedded_functions"
        ir_version = 8
        opset_imports = [
            onnx.helper.make_opsetid("", 14),
            onnx.helper.make_opsetid("local", 1),
        ]
        tensor_type_proto = onnx.helper.make_tensor_type_proto(elem_type=2, shape=[5])

        graph = onnx.helper.make_graph(
            [
                node_func_add,
                node_add0,
                node_add1,
                node_func_identity,
                node_identity,
                node_func_nested0,
                node_func_nested1,
                node_add2,
            ],
            graph_name,
            [
                onnx.helper.make_value_info(name="i0", type_proto=tensor_type_proto),
                onnx.helper.make_value_info(name="i1", type_proto=tensor_type_proto),
                onnx.helper.make_value_info(name="i2", type_proto=tensor_type_proto),
            ],
            [
                onnx.helper.make_value_info(
                    name="o_no_func", type_proto=tensor_type_proto
                ),
                onnx.helper.make_value_info(
                    name="o_func_add", type_proto=tensor_type_proto
                ),
                onnx.helper.make_value_info(
                    name="o_all_func0", type_proto=tensor_type_proto
                ),
                onnx.helper.make_value_info(
                    name="o_all_func1", type_proto=tensor_type_proto
                ),
            ],
        )

        meta = {
            "ir_version": ir_version,
            "opset_imports": opset_imports,
            "producer_name": "test_extract_model_with_local_function",
            "functions": [func_identity, func_add, func_nested_identity_add],
        }
        model = onnx.helper.make_model(graph, **meta)

        checker.check_model(model)
        extracted_with_no_function = utils.Extractor(model).extract_model(
            ["i0", "i1", "i2"], ["o_no_func"]
        )
        self._verify_function_set(extracted_with_no_function, {}, func_domain)

        extracted_with_add_function = utils.Extractor(model).extract_model(
            ["i0", "i1", "i2"], ["o_func_add"]
        )
        self._verify_function_set(
            extracted_with_add_function, {func_add_name}, func_domain
        )

        extracted_with_o_all_function0 = utils.Extractor(model).extract_model(
            ["i0", "i1", "i2"], ["o_all_func0"]
        )
        self._verify_function_set(
            extracted_with_o_all_function0,
            {func_add_name, func_identity_name, func_nested_identity_add_name},
            func_domain,
        )

        extracted_with_o_all_function1 = utils.Extractor(model).extract_model(
            ["i0", "i1", "i2"], ["o_all_func1"]
        )
        self._verify_function_set(
            extracted_with_o_all_function1,
            {func_add_name, func_identity_name, func_nested_identity_add_name},
            func_domain,
        )

        extracted_with_o_all_function2 = utils.Extractor(model).extract_model(
            ["i0", "i1", "i2"],
            ["o_no_func", "o_func_add", "o_all_func0", "o_all_func1"],
        )
        self._verify_function_set(
            extracted_with_o_all_function2,
            {func_add_name, func_identity_name, func_nested_identity_add_name},
            func_domain,
        )

    @pytest.mark.parametrize("in_function", [False, True])
    def test_extract_model_with_local_function_in_subgraph(
        self, in_function: bool
    ) -> None:
        opsets = [
            onnx.helper.make_opsetid("", 18),
            onnx.helper.make_opsetid("local", 1),
        ]
        double = onnx.helper.make_function(
            "local",
            "Double",
            ["x"],
            ["y"],
            [onnx.helper.make_node("Add", ["x", "x"], ["y"])],
            opsets,
        )
        unused = onnx.helper.make_function(
            "local",
            "Unused",
            ["x"],
            ["y"],
            [onnx.helper.make_node("Identity", ["x"], ["y"])],
            opsets,
        )
        then_branch = onnx.helper.make_graph(
            [onnx.helper.make_node("Double", ["X"], ["then_y"], domain="local")],
            "then_branch",
            [],
            [onnx.helper.make_tensor_value_info("then_y", onnx.TensorProto.FLOAT, [2])],
        )
        else_branch = onnx.helper.make_graph(
            [
                onnx.helper.make_node("Neg", ["X"], ["neg_x"]),
                onnx.helper.make_node("Double", ["neg_x"], ["else_y"], domain="local"),
            ],
            "else_branch",
            [],
            [onnx.helper.make_tensor_value_info("else_y", onnx.TensorProto.FLOAT, [2])],
        )
        node = onnx.helper.make_node(
            "If", ["cond"], ["Y"], then_branch=then_branch, else_branch=else_branch
        )
        functions = [double, unused]
        expected_functions = {"Double"}
        if in_function:
            functions.append(
                onnx.helper.make_function(
                    "local", "Wrapper", ["X", "cond"], ["Y"], [node], opsets
                )
            )
            node = onnx.helper.make_node(
                "Wrapper", ["X", "cond"], ["Y"], domain="local"
            )
            expected_functions.add("Wrapper")
        graph = onnx.helper.make_graph(
            [node],
            "subgraph_local_function",
            [
                onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2]),
                onnx.helper.make_tensor_value_info("cond", onnx.TensorProto.BOOL, []),
            ],
            [onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2])],
        )
        model = onnx.helper.make_model(
            graph, functions=functions, opset_imports=opsets, ir_version=9
        )
        checker.check_model(model)
        extracted = utils.Extractor(model).extract_model(["X", "cond"], ["Y"])
        self._verify_function_set(extracted, expected_functions, "local")
        runner = ReferenceEvaluator(inliner.inline_local_functions(extracted))
        x = np.array([1.0, -2.0], dtype=np.float32)
        for condition in (True, False):
            expected = x * 2 if condition else -x * 2
            np.testing.assert_array_equal(
                runner.run(None, {"X": x, "cond": np.array(condition)})[0], expected
            )


class TestExtractFunctionOverloads:
    @staticmethod
    def _functions():
        return [
            onnx.helper.make_function(
                domain,
                "F",
                ["x"],
                ["y"],
                [onnx.helper.make_node(op_type, ["x"], ["y"])],
                [onnx.helper.make_opsetid("", 18)],
                overload=overload,
            )
            for domain, overload, op_type in [
                ("local", "", "Identity"),
                ("local", "unused", "Relu"),
                ("local", "neg", "Neg"),
                ("local", "abs", "Abs"),
                ("other", "neg", "Abs"),
            ]
        ]

    @staticmethod
    def _model(nodes, functions, output_names, with_condition=False):
        inputs = [onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2])]
        if with_condition:
            inputs.append(
                onnx.helper.make_tensor_value_info("cond", onnx.TensorProto.BOOL, [])
            )
        return onnx.helper.make_model(
            onnx.helper.make_graph(
                nodes,
                "overloaded_functions",
                inputs,
                [
                    onnx.helper.make_tensor_value_info(
                        name, onnx.TensorProto.FLOAT, [2]
                    )
                    for name in output_names
                ],
            ),
            functions=functions,
            opset_imports=[
                onnx.helper.make_opsetid("", 18),
                onnx.helper.make_opsetid("local", 1),
                onnx.helper.make_opsetid("other", 1),
            ],
            ir_version=10,
        )

    @staticmethod
    def _check_extraction(model, outputs, expected_functions, feeds, expected_values):
        original = model.SerializeToString()
        checker.check_model(model, full_check=True)
        extracted = utils.Extractor(model).extract_model(
            [value.name for value in model.graph.input], outputs
        )
        assert model.SerializeToString() == original
        checker.check_model(extracted, full_check=True)
        assert len(extracted.functions) == len(expected_functions)
        assert {
            (function.name, function.domain, function.overload)
            for function in extracted.functions
        } == expected_functions
        for candidate in (model, extracted):
            runner = ReferenceEvaluator(inliner.inline_local_functions(candidate))
            actual_values = runner.run(outputs, feeds)
            assert len(actual_values) == len(expected_values)
            for actual, expected in zip(actual_values, expected_values, strict=True):
                np.testing.assert_array_equal(actual, expected)
        assert model.SerializeToString() == original

    @pytest.mark.parametrize(
        "outputs",
        [("neg",), ("abs",), ("default",), ("neg", "abs", "default", "other", "again")],
    )
    def test_extract_direct_overloads(self, outputs) -> None:
        calls = [
            ("neg", "local", "neg"),
            ("abs", "local", "abs"),
            ("default", "local", ""),
            ("other", "other", "neg"),
            ("again", "local", "neg"),
        ]
        model = self._model(
            [
                onnx.helper.make_node(
                    "F", ["X"], [output], domain=domain, overload=overload
                )
                for output, domain, overload in calls
            ],
            self._functions(),
            [call[0] for call in calls],
        )
        x = np.array([-2, 3], dtype=np.float32)
        values = {"neg": -x, "abs": abs(x), "default": x, "other": abs(x), "again": -x}
        self._check_extraction(
            model,
            list(outputs),
            {
                ("F", domain, overload)
                for output, domain, overload in calls
                if output in outputs
            },
            {"X": x},
            [values[output] for output in outputs],
        )

    def test_extract_nested_overloads(self) -> None:
        wrapper = onnx.helper.make_function(
            "local",
            "Wrapper",
            ["X"],
            ["Y"],
            [
                onnx.helper.make_node(
                    "F", ["X"], ["neg"], domain="local", overload="neg"
                ),
                onnx.helper.make_node("F", ["neg"], ["Y"], domain="local", overload=""),
            ],
            [onnx.helper.make_opsetid("local", 1)],
            overload="nested",
        )
        model = self._model(
            [
                onnx.helper.make_node(
                    "Wrapper", ["X"], ["Y"], domain="local", overload="nested"
                )
            ],
            [*self._functions(), wrapper],
            ["Y"],
        )
        x = np.array([-2, 3], dtype=np.float32)
        self._check_extraction(
            model,
            ["Y"],
            {("Wrapper", "local", "nested"), ("F", "local", "neg"), ("F", "local", "")},
            {"X": x},
            [-x],
        )

    @pytest.mark.parametrize("in_function", [False, True])
    def test_extract_overloads_in_subgraphs(self, in_function) -> None:
        branches = {}
        for name, overload in [("then_branch", "neg"), ("else_branch", "abs")]:
            branches[name] = onnx.helper.make_graph(
                [
                    onnx.helper.make_node(
                        "F", ["X"], [name], domain="local", overload=overload
                    )
                ],
                name,
                [],
                [onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [2])],
            )
        node = onnx.helper.make_node("If", ["cond"], ["Y"], **branches)
        functions = self._functions()
        expected_functions = {("F", "local", "neg"), ("F", "local", "abs")}
        if in_function:
            functions.append(
                onnx.helper.make_function(
                    "local",
                    "Wrapper",
                    ["X", "cond"],
                    ["Y"],
                    [node],
                    [
                        onnx.helper.make_opsetid("", 18),
                        onnx.helper.make_opsetid("local", 1),
                    ],
                    overload="branches",
                )
            )
            node = onnx.helper.make_node(
                "Wrapper", ["X", "cond"], ["Y"], domain="local", overload="branches"
            )
            expected_functions.add(("Wrapper", "local", "branches"))
        model = self._model([node], functions, ["Y"], with_condition=True)
        x = np.array([-2, 3], dtype=np.float32)
        for condition in (True, False):
            self._check_extraction(
                model,
                ["Y"],
                expected_functions,
                {"X": x, "cond": np.array(condition)},
                [-x if condition else abs(x)],
            )
