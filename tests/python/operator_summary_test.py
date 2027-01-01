# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import onnx
import onnx.defs
import onnx.parser
from onnx import ModelProto, TensorProto, checker, helper
from onnx.tools.operator_summary import (
    OperatorKind,
    OperatorSummary,
    summarize_operators,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class TestSummarizeOperators:
    @staticmethod
    def kinds(
        summary: OperatorSummary,
    ) -> dict[tuple[str, str], tuple[OperatorKind, int | None, int]]:
        return {
            (op.domain, op.op_type): (op.kind, op.opset_version, op.count)
            for op in summary.operators
        }

    def test_standard(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 21]>
            agraph (float[2] x) => (float[2] y) {
                t = Relu(x)
                u = Relu(t)
                y = Identity(u)
            }
            """
        )
        summary = summarize_operators(model)
        assert self.kinds(summary) == {
            ("", "Identity"): (OperatorKind.STANDARD, 21, 1),
            ("", "Relu"): (OperatorKind.STANDARD, 21, 2),
        }
        assert summary.uses_only_standard_operators
        assert summary.all_operators_defined

    def test_standard_domains(self) -> None:
        nodes = [
            helper.make_node("Relu", ["x"], ["t"], domain="ai.onnx"),
            helper.make_node(
                "Binarizer", ["t"], ["y"], domain=onnx.defs.ONNX_ML_DOMAIN
            ),
        ]
        graph = helper.make_graph(
            nodes,
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        )
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("ai.onnx", 21),
                helper.make_opsetid(onnx.defs.ONNX_ML_DOMAIN, 1),
            ],
        )
        ml_schema_available = onnx.defs.has("Binarizer", 1, onnx.defs.ONNX_ML_DOMAIN)
        ml_kind = OperatorKind.STANDARD if ml_schema_available else OperatorKind.UNKNOWN
        summary = summarize_operators(model)
        # "ai.onnx" and "" both name the default domain.
        assert self.kinds(summary) == {
            ("", "Relu"): (OperatorKind.STANDARD, 21, 1),
            ("ai.onnx.ml", "Binarizer"): (ml_kind, 1, 1),
        }
        assert summary.uses_only_standard_operators is ml_schema_available
        assert summary.all_operators_defined is ml_schema_available

    def test_unregistered_custom_domain(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 21, "com.example" : 1]>
            agraph (float[2] x) => (float[2] y) {
                t = com.example.MyOp(x)
                y = Relu(t)
            }
            """
        )
        # The checker accepts the model; the summary shows what it depends on.
        checker.check_model(model)
        summary = summarize_operators(model)
        assert self.kinds(summary) == {
            ("", "Relu"): (OperatorKind.STANDARD, 21, 1),
            ("com.example", "MyOp"): (OperatorKind.UNKNOWN, 1, 1),
        }
        assert not summary.uses_only_standard_operators
        assert not summary.all_operators_defined

    def test_registered_custom_domain(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 21, "com.example" : 1]>
            agraph (float[2] x) => (float[2] y) {
                y = com.example.MyOp(x)
            }
            """
        )
        onnx.defs.register_schema(onnx.defs.OpSchema("MyOp", "com.example", 1))
        try:
            summary = summarize_operators(model)
        finally:
            onnx.defs.deregister_schema("MyOp", 1, "com.example")
        assert self.kinds(summary) == {
            ("com.example", "MyOp"): (OperatorKind.CUSTOM, 1, 1),
        }
        assert not summary.uses_only_standard_operators
        assert summary.all_operators_defined

    def test_preview_domain(self) -> None:
        node = helper.make_node(
            "Adagrad",
            ["r", "t", "x", "g", "h"],
            ["x_new", "h_new"],
            domain=onnx.defs.AI_ONNX_PREVIEW_TRAINING_DOMAIN,
        )
        graph = helper.make_graph([node], "g", [], [])
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 21),
                helper.make_opsetid(onnx.defs.AI_ONNX_PREVIEW_TRAINING_DOMAIN, 1),
            ],
        )
        summary = summarize_operators(model)
        assert self.kinds(summary) == {
            ("ai.onnx.preview.training", "Adagrad"): (
                OperatorKind.PREVIEW,
                1,
                1,
            ),
        }
        assert not summary.uses_only_standard_operators
        assert summary.all_operators_defined

    def test_domain_not_imported(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 21]>
            agraph (float[2] x) => (float[2] y) {
                y = com.example.Relu(x)
            }
            """
        )
        summary = summarize_operators(model)
        assert self.kinds(summary) == {
            ("com.example", "Relu"): (OperatorKind.UNKNOWN, None, 1),
        }

    def test_subgraphs(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 21, "com.example" : 1]>
            agraph (bool cond, float[2] x) => (float[2] y) {
                y = If (cond) <
                    then_branch = g1 () => (float[2] t) { t = Relu(x) },
                    else_branch = g2 () => (float[2] e) { e = com.example.MyOp(x) }
                >
            }
            """
        )
        summary = summarize_operators(model)
        assert self.kinds(summary) == {
            ("", "If"): (OperatorKind.STANDARD, 21, 1),
            ("", "Relu"): (OperatorKind.STANDARD, 21, 1),
            ("com.example", "MyOp"): (OperatorKind.UNKNOWN, 1, 1),
        }

    def test_model_local_functions(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 21, "local" : 1]>
            agraph (float[2] x) => (float[2] y) {
                t = local.f(x)
                y = local.f(t)
            }
            <domain: "local", opset_import: ["" : 21]>
            f (a) => (b) {
                b = Relu(a)
            }
            <domain: "local", opset_import: ["" : 21, "com.example" : 1]>
            unused (a) => (b) {
                b = com.example.MyOp(a)
            }
            """
        )
        summary = summarize_operators(model)
        # A called function's body is listed once; uncalled functions are left out.
        assert self.kinds(summary) == {
            ("", "Relu"): (OperatorKind.STANDARD, 21, 1),
            ("local", "f"): (OperatorKind.FUNCTION, 1, 2),
        }
        assert summary.uses_only_standard_operators

    def test_model_local_function_domain_not_imported(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 21]>
            agraph (float[2] x) => (float[2] y) {
                y = local.f(x)
            }
            <domain: "local", opset_import: ["" : 21]>
            f (a) => (b) {
                b = Relu(a)
            }
            """
        )
        summary = summarize_operators(model)
        assert self.kinds(summary) == {
            ("local", "f"): (OperatorKind.UNKNOWN, None, 1),
        }
        assert not summary.uses_only_standard_operators
        assert not summary.all_operators_defined

    def test_model_local_function_with_custom_body(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 21, "local" : 1]>
            agraph (float[2] x) => (float[2] y) {
                y = local.f(x)
            }
            <domain: "local", opset_import: ["" : 21, "com.example" : 2]>
            f (a) => (b) {
                c = com.example.MyOp(a)
                b = local.g(c)
            }
            <domain: "local", opset_import: ["" : 21]>
            g (a) => (b) {
                b = Relu(a)
            }
            """
        )
        summary = summarize_operators(model)
        # Nodes in a function resolve against the function's opset imports.
        assert self.kinds(summary) == {
            ("com.example", "MyOp"): (OperatorKind.UNKNOWN, 2, 1),
            ("local", "f"): (OperatorKind.FUNCTION, 1, 1),
            ("local", "g"): (OperatorKind.UNKNOWN, None, 1),
        }
        assert not summary.uses_only_standard_operators

    def test_recursive_function(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 21, "local" : 1]>
            agraph (float[2] x) => (float[2] y) {
                y = local.f(x)
            }
            <domain: "local", opset_import: ["" : 21, "local" : 1]>
            f (a) => (b) {
                b = local.f(a)
            }
            """
        )
        summary = summarize_operators(model)
        assert self.kinds(summary) == {
            ("local", "f"): (OperatorKind.FUNCTION, 1, 2),
        }

    @staticmethod
    def function_with_graph_default(*, body_refers: bool) -> onnx.FunctionProto:
        # local.f has a graph-valued attribute "branch" whose default uses
        # com.example.MyOp. If body_refers, the body runs "branch" in an If.
        identity = onnx.parser.parse_graph("e () => (float[2] t) { t = Identity(a) }")
        then_branch = (
            helper.make_attribute_ref(
                "then_branch", onnx.AttributeProto.GRAPH, ref_attr_name="branch"
            )
            if body_refers
            else helper.make_attribute("then_branch", identity)
        )
        if_node = helper.make_node("If", ["cond"], ["b"], else_branch=identity)
        if_node.attribute.append(then_branch)
        default = onnx.parser.parse_graph(
            "d () => (float[2] t) { t = com.example.MyOp(a) }"
        )
        return helper.make_function(
            "local",
            "f",
            ["cond", "a"],
            ["b"],
            [if_node],
            opset_imports=[
                helper.make_opsetid("", 21),
                helper.make_opsetid("com.example", 1),
            ],
            attribute_protos=[helper.make_attribute("branch", default)],
        )

    @staticmethod
    def model_calling(
        op_type: str,
        calls: Sequence[Sequence[onnx.AttributeProto]],
        functions: Sequence[onnx.FunctionProto],
    ) -> ModelProto:
        nodes = []
        for i, attributes in enumerate(calls):
            node = helper.make_node(op_type, ["cond", "x"], [f"y{i}"], domain="local")
            node.attribute.extend(attributes)
            nodes.append(node)
        graph = helper.make_graph(nodes, "g", [], [])
        return helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 21),
                helper.make_opsetid("local", 1),
            ],
            functions=functions,
        )

    def test_function_graph_default_used(self) -> None:
        function = self.function_with_graph_default(body_refers=True)
        model = self.model_calling("f", [[]], [function])
        summary = summarize_operators(model)
        # The default runs in the function's scope, with its opset imports.
        assert self.kinds(summary) == {
            ("", "Identity"): (OperatorKind.STANDARD, 21, 1),
            ("", "If"): (OperatorKind.STANDARD, 21, 1),
            ("com.example", "MyOp"): (OperatorKind.UNKNOWN, 1, 1),
            ("local", "f"): (OperatorKind.FUNCTION, 1, 1),
        }
        assert not summary.all_operators_defined

    def test_function_graph_default_not_referenced(self) -> None:
        function = self.function_with_graph_default(body_refers=False)
        model = self.model_calling("f", [[]], [function])
        summary = summarize_operators(model)
        assert self.kinds(summary) == {
            ("", "Identity"): (OperatorKind.STANDARD, 21, 2),
            ("", "If"): (OperatorKind.STANDARD, 21, 1),
            ("local", "f"): (OperatorKind.FUNCTION, 1, 1),
        }
        assert summary.uses_only_standard_operators

    def test_function_graph_default_overridden(self) -> None:
        function = self.function_with_graph_default(body_refers=True)
        branch = helper.make_attribute(
            "branch", onnx.parser.parse_graph("c () => (float[2] t) { t = Relu(x) }")
        )
        model = self.model_calling("f", [[branch], [branch]], [function])
        summary = summarize_operators(model)
        assert self.kinds(summary) == {
            ("", "Identity"): (OperatorKind.STANDARD, 21, 1),
            ("", "If"): (OperatorKind.STANDARD, 21, 1),
            ("", "Relu"): (OperatorKind.STANDARD, 21, 2),
            ("local", "f"): (OperatorKind.FUNCTION, 1, 2),
        }
        assert summary.uses_only_standard_operators

    def test_function_graph_default_unset_by_one_call(self) -> None:
        function = self.function_with_graph_default(body_refers=True)
        branch = helper.make_attribute(
            "branch", onnx.parser.parse_graph("c () => (float[2] t) { t = Relu(x) }")
        )
        model = self.model_calling("f", [[branch], [], []], [function])
        summary = summarize_operators(model)
        # The default is listed once, however many calls leave it unset.
        assert self.kinds(summary) == {
            ("", "Identity"): (OperatorKind.STANDARD, 21, 1),
            ("", "If"): (OperatorKind.STANDARD, 21, 1),
            ("", "Relu"): (OperatorKind.STANDARD, 21, 1),
            ("com.example", "MyOp"): (OperatorKind.UNKNOWN, 1, 1),
            ("local", "f"): (OperatorKind.FUNCTION, 1, 3),
        }

    def test_function_graph_default_through_reference(self) -> None:
        f = self.function_with_graph_default(body_refers=True)
        call_f = helper.make_node("f", ["cond", "a"], ["b"], domain="local")
        call_f.attribute.append(
            helper.make_attribute_ref("branch", onnx.AttributeProto.GRAPH)
        )
        g = helper.make_function(
            "local",
            "g",
            ["cond", "a"],
            ["b"],
            [call_f],
            opset_imports=[helper.make_opsetid("local", 1)],
            attributes=["branch"],
        )
        model = self.model_calling("g", [[]], [f, g])
        summary = summarize_operators(model)
        # g leaves "branch" unset, so f's default runs.
        assert self.kinds(summary) == {
            ("", "Identity"): (OperatorKind.STANDARD, 21, 1),
            ("", "If"): (OperatorKind.STANDARD, 21, 1),
            ("com.example", "MyOp"): (OperatorKind.UNKNOWN, 1, 1),
            ("local", "f"): (OperatorKind.FUNCTION, 1, 1),
            ("local", "g"): (OperatorKind.FUNCTION, 1, 1),
        }

    def test_sorted(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["" : 21, "com.example" : 1]>
            agraph (float[2] x) => (float[2] y) {
                t = Relu(x)
                u = com.example.B(t)
                v = com.example.A(u)
                y = Identity(v)
            }
            """
        )
        summary = summarize_operators(model)
        assert [(op.domain, op.op_type) for op in summary.operators] == [
            ("", "Identity"),
            ("", "Relu"),
            ("com.example", "A"),
            ("com.example", "B"),
        ]
