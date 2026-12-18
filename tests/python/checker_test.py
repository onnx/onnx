# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import tempfile
from typing import TYPE_CHECKING

import numpy as np
import pytest

import onnx.defs
import onnx.parser
from onnx import (
    GraphProto,
    ModelProto,
    SparseTensorProto,
    TensorProto,
    checker,
    helper,
    numpy_helper,
    shape_inference,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path


class TestChecker:
    @property
    def _sample_float_tensor(self) -> TensorProto:
        np_array = np.random.randn(2, 3).astype(np.float32)
        return helper.make_tensor(
            name="test",
            data_type=TensorProto.FLOAT,
            dims=(2, 3),
            vals=np_array.reshape(6).tolist(),
        )

    def make_sparse(
        self,
        shape: Sequence[int],
        values: Sequence[int],
        indices_shape: Sequence[int],
        indices: Sequence[int],
        name: str = "spval",
    ) -> SparseTensorProto:
        sparse = SparseTensorProto()
        sparse.dims.extend(shape)
        nnz = len(values)

        sparse.values.CopyFrom(
            helper.make_tensor(name, TensorProto.INT64, (nnz,), values)
        )
        sparse.indices.CopyFrom(
            helper.make_tensor("spind", TensorProto.INT64, indices_shape, indices)
        )
        return sparse

    def test_check_node(self) -> None:
        node = helper.make_node("Relu", ["X"], ["Y"], name="test")

        checker.check_node(node)

    def test_check_node_input_marked_optional(self) -> None:
        # GivenTensorFill's input is marked optional, hence it is used in this test.
        node = helper.make_node("GivenTensorFill", [], ["Y"], name="test")
        checker.check_node(node)

        # Explicitly pass the empty string as optional
        node = helper.make_node("GivenTensorFill", [""], ["Y"], name="test")
        checker.check_node(node)

        # Input of RELU is not optional
        node = helper.make_node("Relu", [""], ["Y"], name="test")
        with pytest.raises(checker.ValidationError):
            checker.check_node(node)

    def test_check_function_nested(self) -> None:
        func_domain = "local"
        func_nested_opset_imports = [
            helper.make_opsetid("", 14),
            helper.make_opsetid(func_domain, 1),
        ]
        # nested identity/add function
        func_nested_identity_add_name = "func_nested_identity_add"
        func_nested_identity_add_inputs = ["a", "b"]
        func_nested_identity_add_outputs = ["c"]
        func_nested_identity_add_nodes = [
            helper.make_node("func_identity", ["a"], ["a1"], domain=func_domain),
            helper.make_node("func_identity", ["b"], ["b1"], domain=func_domain),
            helper.make_node("func_add", ["a1", "b1"], ["c"], domain=func_domain),
        ]
        func_nested_identity_add = helper.make_function(
            func_domain,
            func_nested_identity_add_name,
            func_nested_identity_add_inputs,
            func_nested_identity_add_outputs,
            func_nested_identity_add_nodes,
            func_nested_opset_imports,
        )
        checker.check_function(func_nested_identity_add)

    @staticmethod
    def _make_function_with_defaults(
        attribute_protos: Sequence[onnx.AttributeProto],
        attributes: Sequence[str] = (),
    ) -> onnx.FunctionProto:
        return helper.make_function(
            "local",
            "f",
            ["x"],
            ["y"],
            [helper.make_node("Identity", ["x"], ["y"])],
            [helper.make_opsetid("", 21)],
            attributes=list(attributes),
            attribute_protos=list(attribute_protos),
        )

    def test_check_function_attribute_defaults(self) -> None:
        function = self._make_function_with_defaults(
            [
                helper.make_attribute("alpha", 1.0),
                helper.make_attribute(
                    "value", helper.make_tensor("v", TensorProto.FLOAT, [2], [1.0, 2.0])
                ),
            ],
            attributes=["beta"],
        )
        checker.check_function(function)

    @pytest.mark.parametrize(
        "case",
        [
            "duplicate_default",
            "declared_with_and_without_default",
            "type_mismatch",
            "missing_name",
            "malformed_tensor",
            "attribute_reference",
        ],
    )
    def test_check_function_invalid_attribute_defaults(self, case: str) -> None:
        attributes: list[str] = []
        attr = helper.make_attribute("alpha", 1.0)
        attribute_protos = [attr]
        if case == "duplicate_default":
            attribute_protos.append(helper.make_attribute("alpha", 2.0))
            match = "duplicate attributes"
        elif case == "declared_with_and_without_default":
            attributes = ["alpha"]
            match = "duplicate attributes"
        elif case == "type_mismatch":
            attr.type = onnx.AttributeProto.INT
            match = "type field and data field mismatch"
        elif case == "missing_name":
            attr.ClearField("name")
            match = "Field 'name'"
        elif case == "attribute_reference":
            attr.ref_attr_name = "other"
            match = "must not use ref_attr_name"
        else:
            tensor = helper.make_tensor("v", TensorProto.FLOAT, [2], [1.0, 2.0])
            del tensor.float_data[1]
            attribute_protos = [helper.make_attribute("value", tensor)]
            match = "float_data"

        function = self._make_function_with_defaults(attribute_protos, attributes)
        with pytest.raises(checker.ValidationError, match=match):
            checker.check_function(function)

    def test_check_function_graph_default_cannot_capture_later_value(self) -> None:
        default_graph = helper.make_graph(
            [helper.make_node("Identity", ["later"], ["then_value"])],
            "then_graph",
            [],
            [helper.make_tensor_value_info("then_value", TensorProto.FLOAT, [1])],
        )
        else_graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["else_value"])],
            "else_graph",
            [],
            [helper.make_tensor_value_info("else_value", TensorProto.FLOAT, [1])],
        )
        if_node = helper.make_node("If", ["cond"], ["y"])
        if_node.attribute.extend(
            [
                helper.make_attribute_ref(
                    "then_branch",
                    onnx.AttributeProto.GRAPH,
                    ref_attr_name="branch",
                ),
                helper.make_attribute("else_branch", else_graph),
            ]
        )
        function = helper.make_function(
            "local",
            "f",
            ["cond", "x"],
            ["y"],
            [if_node, helper.make_node("Identity", ["x"], ["later"])],
            [helper.make_opsetid("", 21)],
            attribute_protos=[helper.make_attribute("branch", default_graph)],
        )

        with pytest.raises(checker.ValidationError, match="later"):
            checker.check_function(function)

    @staticmethod
    def _make_function_with_nested_branch_ref(
        captured: str, body_tail: Sequence[onnx.NodeProto] = ()
    ) -> onnx.FunctionProto:
        """Builds a function whose outer If contains an inner If that takes its
        then_branch from the graph default ``branch``, which reads ``captured``.
        The outer then_branch defines ``tmp`` before the inner If.
        """

        def identity_graph(name: str, src: str, dst: str) -> onnx.GraphProto:
            return helper.make_graph(
                [helper.make_node("Identity", [src], [dst])],
                name,
                [],
                [helper.make_tensor_value_info(dst, TensorProto.FLOAT, [1])],
            )

        inner_if = helper.make_node("If", ["cond"], ["inner_y"])
        inner_if.attribute.extend(
            [
                helper.make_attribute_ref(
                    "then_branch", onnx.AttributeProto.GRAPH, ref_attr_name="branch"
                ),
                helper.make_attribute(
                    "else_branch", identity_graph("inner_else", "tmp", "inner_else_y")
                ),
            ]
        )
        outer_then = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["tmp"]), inner_if],
            "outer_then",
            [],
            [helper.make_tensor_value_info("inner_y", TensorProto.FLOAT, [1])],
        )
        outer_if = helper.make_node(
            "If",
            ["cond"],
            ["y"],
            then_branch=outer_then,
            else_branch=identity_graph("outer_else", "x", "outer_else_y"),
        )
        return helper.make_function(
            "local",
            "f",
            ["cond", "x"],
            ["y"],
            [outer_if, *body_tail],
            [helper.make_opsetid("", 21)],
            attribute_protos=[
                helper.make_attribute(
                    "branch", identity_graph("branch", captured, "branch_y")
                )
            ],
        )

    def test_check_function_nested_graph_default_captures_subgraph_value(
        self,
    ) -> None:
        """A graph default referenced in a subgraph may capture that subgraph's values."""
        checker.check_function(self._make_function_with_nested_branch_ref("tmp"))

    def test_check_function_nested_graph_default_cannot_capture_later_value(
        self,
    ) -> None:
        function = self._make_function_with_nested_branch_ref(
            "later", [helper.make_node("Identity", ["x"], ["later"])]
        )
        with pytest.raises(checker.ValidationError, match="later"):
            checker.check_function(function)

    def test_check_function_default_type_must_match_reference(self) -> None:
        """A reference must declare the same type as the default it refers to."""
        else_graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["else_value"])],
            "else_graph",
            [],
            [helper.make_tensor_value_info("else_value", TensorProto.FLOAT, [1])],
        )
        if_node = helper.make_node("If", ["cond"], ["y"])
        if_node.attribute.extend(
            [
                helper.make_attribute_ref(
                    "then_branch", onnx.AttributeProto.GRAPH, ref_attr_name="branch"
                ),
                helper.make_attribute("else_branch", else_graph),
            ]
        )
        function = helper.make_function(
            "local",
            "f",
            ["cond", "x"],
            ["y"],
            [if_node],
            [helper.make_opsetid("", 21)],
            attribute_protos=[helper.make_attribute("branch", 1.0)],
        )
        with pytest.raises(checker.ValidationError, match="FLOAT"):
            checker.check_function(function)

    @staticmethod
    def _make_leaky_relu_function(
        ref_attr_name: str = "alpha",
        attribute_protos: Sequence[onnx.AttributeProto] = (),
        attributes: Sequence[str] = (),
    ) -> onnx.FunctionProto:
        node = helper.make_node("LeakyRelu", ["x"], ["y"])
        node.attribute.append(
            helper.make_attribute_ref(
                "alpha", onnx.AttributeProto.FLOAT, ref_attr_name=ref_attr_name
            )
        )
        return helper.make_function(
            "local",
            "f",
            ["x"],
            ["y"],
            [node],
            [helper.make_opsetid("", 21)],
            attributes=list(attributes),
            attribute_protos=list(attribute_protos),
        )

    def test_check_function_attribute_reference(self) -> None:
        """A reference to a declared attribute is valid, with or without a default."""
        checker.check_function(
            self._make_leaky_relu_function(
                attribute_protos=[helper.make_attribute("alpha", 0.5)]
            )
        )
        checker.check_function(self._make_leaky_relu_function(attributes=["alpha"]))

    def test_check_function_reference_to_undeclared_attribute(self) -> None:
        function = self._make_leaky_relu_function(
            ref_attr_name="undeclared",
            attribute_protos=[helper.make_attribute("alpha", 0.5)],
        )
        with pytest.raises(checker.ValidationError, match="does not declare"):
            checker.check_function(function)

    def test_check_function_untyped_default_is_reported_as_such(self) -> None:
        """A referenced default without a type is reported as missing its type,
        not as a type mismatch with the reference.
        """
        untyped = helper.make_attribute("alpha", 0.5)
        untyped.ClearField("type")
        function = self._make_leaky_relu_function(attribute_protos=[untyped])
        with pytest.raises(checker.ValidationError, match="Field 'type'"):
            checker.check_function(function)

    @pytest.mark.parametrize("referenced", [False, True])
    @pytest.mark.parametrize(
        "kind", ["tensor", "tensors", "sparse_tensor", "sparse_tensors"]
    )
    @pytest.mark.parametrize(
        ("data_type", "valid"),
        [(TensorProto.FLOAT, True), (TensorProto.FLOAT8E4M3FN, False)],
    )
    def test_check_function_default_tensor_ir_version(
        self, data_type: int, valid: bool, kind: str, referenced: bool
    ) -> None:
        """Tensor-valued defaults are checked against the IR version, whether
        or not a node refers to them.
        """
        tensor = helper.make_tensor("v", data_type, [1], [1.0])
        sparse_tensor = helper.make_sparse_tensor(
            tensor, helper.make_tensor("i", TensorProto.INT64, [1], [0]), [2]
        )
        value = {
            "tensor": tensor,
            "tensors": [tensor],
            "sparse_tensor": sparse_tensor,
            "sparse_tensors": [sparse_tensor],
        }[kind]
        default = helper.make_attribute("value", value)
        if referenced:
            node = helper.make_node("Op", ["x"], ["y"], domain="custom")
            node.attribute.append(
                helper.make_attribute_ref("value", default.type, ref_attr_name="value")
            )
        else:
            node = helper.make_node("Identity", ["x"], ["y"])
        function = helper.make_function(
            "local",
            "f",
            ["x"],
            ["y"],
            [node],
            [helper.make_opsetid("", 21), helper.make_opsetid("custom", 1)],
            attribute_protos=[default],
        )
        ctx = checker.C.CheckerContext()
        ctx.ir_version = 8
        ctx.opset_imports = {"": 21, "custom": 1}

        if valid:
            checker.check_function(function, ctx)
        else:
            with pytest.raises(
                checker.ValidationError, match="requires IR version >= 9"
            ):
                checker.check_function(function, ctx)

    def test_check_function_unreferenced_graph_default_may_reuse_body_names(
        self,
    ) -> None:
        """An unreferenced graph default is never substituted, so its internal
        names may coincide with names produced by the function body.
        """
        default_graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "branch",
            [],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
        function = self._make_function_with_defaults(
            [helper.make_attribute("branch", default_graph)]
        )
        checker.check_function(function)

    def test_check_model_invalid_function_attribute_default(self) -> None:
        """check_model validates the attribute defaults of model-local functions."""
        type_mismatch = helper.make_attribute("alpha", 1.0)
        type_mismatch.type = onnx.AttributeProto.INT
        function = self._make_function_with_defaults([type_mismatch])
        graph = helper.make_graph(
            [helper.make_node("f", ["x"], ["y"], domain="local")],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 21),
                helper.make_opsetid("local", 1),
            ],
            functions=[function],
        )
        with pytest.raises(
            checker.ValidationError, match="type field and data field mismatch"
        ):
            checker.check_model(model)

        function.attribute_proto[0].type = onnx.AttributeProto.FLOAT
        model.functions[0].CopyFrom(function)
        checker.check_model(model)

    @pytest.mark.parametrize("referenced", [False, True])
    @pytest.mark.parametrize("ref_attr_name", ["missing", "alpha"])
    def test_check_function_graph_default_must_not_contain_references(
        self, ref_attr_name: str, referenced: bool
    ) -> None:
        """References nested in a default are never bound when the default is
        substituted, so they are rejected, whether or not they name a declared
        attribute and whether or not a node refers to the default.
        """
        leaky_relu = helper.make_node("LeakyRelu", ["x"], ["branch_y"])
        leaky_relu.attribute.append(
            helper.make_attribute_ref(
                "alpha", onnx.AttributeProto.FLOAT, ref_attr_name=ref_attr_name
            )
        )
        default_graph = helper.make_graph(
            [leaky_relu],
            "branch",
            [],
            [helper.make_tensor_value_info("branch_y", TensorProto.FLOAT, [1])],
        )
        if referenced:
            else_graph = helper.make_graph(
                [helper.make_node("Identity", ["x"], ["else_y"])],
                "else_graph",
                [],
                [helper.make_tensor_value_info("else_y", TensorProto.FLOAT, [1])],
            )
            node = helper.make_node("If", ["cond"], ["y"])
            node.attribute.extend(
                [
                    helper.make_attribute_ref(
                        "then_branch", onnx.AttributeProto.GRAPH, ref_attr_name="branch"
                    ),
                    helper.make_attribute("else_branch", else_graph),
                ]
            )
        else:
            node = helper.make_node("Identity", ["x"], ["y"])
        function = helper.make_function(
            "local",
            "f",
            ["cond", "x"],
            ["y"],
            [node],
            [helper.make_opsetid("", 21)],
            attribute_protos=[
                helper.make_attribute("alpha", 0.5),
                helper.make_attribute("branch", default_graph),
            ],
        )
        with pytest.raises(
            checker.ValidationError, match="must not refer to function attribute"
        ):
            checker.check_function(function)

    def test_check_function_empty_ref_attr_name_is_not_a_reference(self) -> None:
        """As in the IR spec, only a nonempty ref_attr_name makes a reference."""
        # An implicit zero with an explicitly empty ref_attr_name.
        implicit_zero = onnx.AttributeProto(
            name="alpha", type=onnx.AttributeProto.FLOAT, ref_attr_name=""
        )
        assert implicit_zero.HasField("ref_attr_name")
        # A concrete value with an explicitly empty ref_attr_name.
        concrete = helper.make_attribute("alpha", 0.5)
        concrete.ref_attr_name = ""
        default = helper.make_attribute("beta", 1.0)
        default.ref_attr_name = ""
        for attr in (implicit_zero, concrete):
            node = helper.make_node("LeakyRelu", ["x"], ["y"])
            node.attribute.append(attr)
            function = helper.make_function(
                "local",
                "f",
                ["x"],
                ["y"],
                [node],
                [helper.make_opsetid("", 21)],
                attribute_protos=[default],
            )
            checker.check_function(function)

    @pytest.mark.parametrize(
        "attr_type",
        [
            onnx.AttributeProto.TENSOR,
            onnx.AttributeProto.GRAPH,
            onnx.AttributeProto.SPARSE_TENSOR,
            onnx.AttributeProto.TYPE_PROTO,
        ],
    )
    def test_check_function_message_default_requires_value(
        self, attr_type: int
    ) -> None:
        default = onnx.AttributeProto(name="value", type=attr_type)
        function = self._make_function_with_defaults([default])
        with pytest.raises(checker.ValidationError, match="has no value"):
            checker.check_function(function)

    @pytest.mark.parametrize(
        "attr_type",
        [
            onnx.AttributeProto.FLOAT,
            onnx.AttributeProto.INT,
            onnx.AttributeProto.STRING,
            onnx.AttributeProto.FLOATS,
            onnx.AttributeProto.INTS,
            onnx.AttributeProto.TENSORS,
            onnx.AttributeProto.GRAPHS,
        ],
    )
    def test_check_function_default_implicit_value_is_valid(
        self, attr_type: int
    ) -> None:
        """Implicit scalar zeros and empty repeated defaults remain valid."""
        default = onnx.AttributeProto(name="value", type=attr_type)
        checker.check_function(self._make_function_with_defaults([default]))

    def test_check_graph_ir_version_3(self) -> None:
        ctx = checker.C.CheckerContext()
        ctx.ir_version = 3
        ctx.opset_imports = {"": onnx.defs.onnx_opset_version()}

        lex_ctx = checker.C.LexicalScopeContext()

        def check_ir_version_3(g: GraphProto) -> None:
            checker.check_graph(g, ctx, lex_ctx)

        node = helper.make_node("Relu", ["X"], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        check_ir_version_3(graph)

        graph.initializer.extend([self._sample_float_tensor])

        graph.initializer[0].name = "no-exist"

        with pytest.raises(checker.ValidationError):
            check_ir_version_3(graph)

        graph.initializer[0].name = "X"
        check_ir_version_3(graph)

    def test_check_graph(self) -> None:
        node = helper.make_node("Relu", ["X"], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        checker.check_graph(graph)

        graph.initializer.extend([self._sample_float_tensor])

        graph.initializer[0].name = "no-exist"
        checker.check_graph(graph)

        graph.initializer[0].name = "X"
        checker.check_graph(graph)

    def test_check_einsum_bfloat16(self) -> None:
        # Einsum gained bfloat16 at opset 28; opset 12 predates it. Only
        # full_check reaches the type constraint, so the accept/reject pair
        # has to go through check_model rather than shape inference alone.
        def model(opset: int) -> ModelProto:
            node = helper.make_node(
                "Einsum", ["X", "Y"], ["Z"], equation="bij,bjk->bik"
            )
            graph = helper.make_graph(
                [node],
                "test",
                [
                    helper.make_tensor_value_info("X", TensorProto.BFLOAT16, [5, 2, 3]),
                    helper.make_tensor_value_info("Y", TensorProto.BFLOAT16, [5, 3, 4]),
                ],
                [helper.make_tensor_value_info("Z", TensorProto.BFLOAT16, [5, 2, 4])],
            )
            return helper.make_model(
                graph,
                producer_name="test",
                opset_imports=[helper.make_opsetid("", opset)],
            )

        checker.check_model(model(28), full_check=True)

        with pytest.raises(shape_inference.InferenceError):
            checker.check_model(model(12), full_check=True)

    def test_check_graph_types(self) -> None:
        # This is for https://github.com/onnx/onnx/issues/3849.
        # It confirms that type checking is performed
        # when checker.check_model is called with full_check=True

        node_div = helper.make_node("Div", ["X", "Y"], ["Z"], name="test_div")
        node_identity = helper.make_node("Identity", ["Z"], ["W"], name="test_identity")

        graph = helper.make_graph(
            [node_div, node_identity],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2]),
                # intentionally use a BOOL type which is not supported by the Div op.
                helper.make_tensor_value_info("Y", TensorProto.BOOL, [1, 2]),
            ],
            [helper.make_tensor_value_info("W", TensorProto.FLOAT, [1, 2])],
        )

        model = helper.make_model(graph, producer_name="test")

        with pytest.raises(shape_inference.InferenceError):
            checker.check_model(model, True)

        checker.check_graph(graph)

        graph = helper.make_graph(
            [node_div, node_identity],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2]),
                # intentionally use a Int32 type which is in conflict with Div's other input X.
                helper.make_tensor_value_info("Y", TensorProto.INT32, [1, 2]),
            ],
            [helper.make_tensor_value_info("W", TensorProto.FLOAT, [1, 2])],
        )

        model = helper.make_model(graph, producer_name="test")

        with pytest.raises(shape_inference.InferenceError):
            checker.check_model(model, True)

        checker.check_graph(graph)

    def test_check_opaque_type_requires_name(self) -> None:
        # Opaque types must have a non-empty name (domain is optional and, if
        # empty, is treated as equivalent to the standard "ai.onnx" domain,
        # matching the convention used for operator domains).
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["": 21]>
            agraph (opaque() x) => (opaque() y) {
                y = Identity(x)
            }
            """
        )
        with pytest.raises(checker.ValidationError):
            checker.check_model(model)

    def test_check_opaque_type_with_name(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: ["": 21]>
            agraph (opaque(test.domain,MyType) x) => (opaque(test.domain,MyType) y) {
                y = Identity(x)
            }
            """
        )
        checker.check_model(model)

    def test_check_graph_empty_initializer_name(self) -> None:
        node = helper.make_node("Relu", ["X"], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        checker.check_graph(graph)

        # Supply no name for the initializer
        graph.initializer.extend([self._sample_float_tensor])
        graph.initializer[0].name = ""
        with pytest.raises(checker.ValidationError):
            checker.check_graph(graph)

    def test_check_graph_empty_sparse_initializer_name(self) -> None:
        node = helper.make_node("Relu", ["X"], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        checker.check_graph(graph)

        # Supply no name for the sparse_initializer
        sparse = self.make_sparse([100], [13, 17, 19], [3], [9, 27, 81], "")
        graph.sparse_initializer.extend([sparse])
        with pytest.raises(checker.ValidationError):
            checker.check_graph(graph)

    def test_check_graph_duplicate_init_names(self) -> None:
        node = helper.make_node("Relu", ["X"], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        checker.check_graph(graph)

        graph.initializer.extend([self._sample_float_tensor])
        graph.initializer[0].name = "X"

        # Add sparse initializer with the same name as above
        sparse = self.make_sparse([100], [13, 17, 19], [3], [9, 27, 81], "X")
        graph.sparse_initializer.extend([sparse])
        with pytest.raises(checker.ValidationError):
            checker.check_graph(graph)

    def test_check_graph_optional_input(self) -> None:
        # GivenTensorFill's input is marked optional, hence it is used in this test.
        node = helper.make_node("GivenTensorFill", [""], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        checker.check_graph(graph)

    def test_check_graph_ssa(self) -> None:
        relu1 = helper.make_node("Relu", ["X"], ["Z"], name="relu1")
        relu2 = helper.make_node("Relu", ["Y"], ["Z"], name="relu2")

        graph = helper.make_graph(
            [relu1, relu2],
            "test",
            inputs=[
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2]),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2]),
            ],
            outputs=[helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1, 2])],
        )
        with pytest.raises(checker.ValidationError):
            checker.check_graph(graph)

    def test_check_graph_topologically_sorted(self) -> None:
        n1 = helper.make_node("Scale", ["X"], ["Y"], scale=2.0, name="n1")
        n2 = helper.make_node("Scale", ["Y"], ["Z"], scale=3.0, name="n2")

        graph = helper.make_graph(
            [n2, n1],
            "test",
            inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            outputs=[helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1, 2])],
        )
        with pytest.raises(checker.ValidationError):
            checker.check_graph(graph)

    def test_check_model(self) -> None:
        node = helper.make_node("Relu", ["X"], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        model = helper.make_model(graph, producer_name="test")

        checker.check_model(model)

    def test_check_serialized_model(self) -> None:
        node = helper.make_node("Relu", ["X"], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        model = helper.make_model(graph, producer_name="test")

        checker.check_model(model.SerializeToString())

    def test_check_model_malformed_bytes_raises(self) -> None:
        # Bytes that cannot be parsed as a ModelProto (e.g. truncated or
        # corrupted data) must raise instead of silently checking whatever
        # partially-populated proto happened to result from the failed parse.
        with pytest.raises(ValueError):
            checker.check_model(b"\xff\xff\xff\xff\xff not a valid protobuf")

    @pytest.mark.parametrize(
        "trailer",
        [b"\x00" + b"\xff" * 16, b"\x0c" + b"\xff" * 8],
        ids=["zero_tag", "end_group_tag"],
    )
    def test_check_model_trailing_data_raises(self, trailer: bytes) -> None:
        # A 0 tag or an end-group tag ends the parse early. The bytes after it
        # must be rejected rather than silently dropped, matching
        # onnx.load_from_string, which rejects the same input.
        node = helper.make_node("Relu", ["X"], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        model = helper.make_model(graph, producer_name="test")

        with pytest.raises(ValueError):
            checker.check_model(model.SerializeToString() + trailer)

    @pytest.mark.parametrize(
        "trailer",
        [b"\x00", b"\x00" * 16, b"\x0c", b"\x0c\xff", b"\x80", b"\x12\x05x"],
        ids=[
            "zero_tag",
            "zero_padding",
            "end_group",
            "end_group_trailer",
            "varint",
            "string",
        ],
    )
    def test_check_model_path_trailing_data_raises(self, trailer: bytes) -> None:
        node = helper.make_node("Relu", ["X"], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        model = helper.make_model(graph, producer_name="test")

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, "model.onnx")
            with open(model_path, "wb") as f:
                f.write(model.SerializeToString() + trailer)
            with pytest.raises(checker.ValidationError):
                checker.check_model(model_path)

    @pytest.mark.parametrize("doc_size", [0, 8192, 65536])
    def test_check_model_path_streaming(self, tmp_path: Path, doc_size: int) -> None:
        model = helper.make_model(helper.make_graph([], "test", [], []))
        model.doc_string = "x" * doc_size
        model_path = tmp_path / "模型.onnx"
        serialized = model.SerializeToString()
        model_path.write_bytes(serialized)
        checker.check_model(model_path)

        # A length-delimited field that spans stream buffers must not be
        # accepted if its payload ends before the declared length.
        model_path.write_bytes(serialized + b"\x32\x80\x80\x04" + b"x" * 32767)
        with pytest.raises(checker.ValidationError):
            checker.check_model(model_path)

    def test_check_model_protobuf_size_boundary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        node = helper.make_node("Relu", ["X"], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        model = helper.make_model(graph, producer_name="test")
        serialized = model.SerializeToString()

        monkeypatch.setattr(checker, "MAXIMUM_PROTOBUF", len(serialized))
        checker.check_model(serialized)

    def test_check_model_protobuf_size_over_limit_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        node = helper.make_node("Relu", ["X"], ["Y"], name="test")
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        model = helper.make_model(graph, producer_name="test")
        serialized = model.SerializeToString()

        monkeypatch.setattr(checker, "MAXIMUM_PROTOBUF", len(serialized) - 1)
        with pytest.raises(ValueError):
            checker.check_model(serialized)

    def test_check_old_model(self) -> None:
        node = helper.make_node("Pad", ["X"], ["Y"], paddings=(0, 0, 0, 0))
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        onnx_id = helper.make_opsetid("", 1)
        model = helper.make_model(graph, producer_name="test", opset_imports=[onnx_id])

        checker.check_model(model)

    def test_check_tensor(self) -> None:
        tensor = self._sample_float_tensor
        checker.check_tensor(tensor)

        input_np = np.random.randn(2, 3).astype(np.float32)

        tensor.raw_data = onnx.numpy_helper.tobytes_little_endian(input_np)
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)

    def test_check_string_tensor(self) -> None:
        tensor = TensorProto()
        tensor.data_type = TensorProto.STRING
        tensor.dims.append(1)
        tensor.string_data.append(b"Test")
        checker.check_tensor(tensor)

        del tensor.string_data[:]
        tensor.raw_data = b"Test"
        # string data should not be stored in raw_data field
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)

    def test_check_tensor_mismatched_field(self) -> None:
        tensor = self._sample_float_tensor
        tensor.data_type = TensorProto.INT32
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)

    def test_nested_graph(self) -> None:
        n1 = helper.make_node("Scale", ["X"], ["Y"], scale=2.0, name="n1")
        n2 = helper.make_node("Scale", ["Y"], ["Z"], scale=3.0, name="n2")

        graph = helper.make_graph(
            [n1, n2],
            "nested",
            inputs=[],
            outputs=[helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1, 2])],
        )

        i1 = helper.make_node(
            "If", ["cond"], ["Z"], then_branch=graph, else_branch=graph
        )

        graph = helper.make_graph(
            [i1],
            "test",
            inputs=[
                helper.make_tensor_value_info("cond", TensorProto.BOOL, [1]),
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2]),
            ],
            outputs=[helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1, 2])],
        )

        checker.check_graph(graph)

    def test_nested_graph_without_subgraph_input_shape(self) -> None:
        n1 = helper.make_node("Scale", ["X"], ["Y"], scale=2.0, name="n1")
        n2 = helper.make_node("Scale", ["Y"], ["Z"], scale=3.0, name="n2")

        input_x = onnx.ValueInfoProto()
        input_x.name = "X"
        graph = helper.make_graph(
            [n1, n2],
            "nested",
            inputs=[],
            outputs=[helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1, 2])],
        )

        i1 = helper.make_node(
            "If", ["cond"], ["Z"], then_branch=graph, else_branch=graph
        )

        graph = helper.make_graph(
            [i1],
            "test",
            inputs=[
                helper.make_tensor_value_info("cond", TensorProto.BOOL, [1]),
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2]),
            ],
            outputs=[helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1, 2])],
        )

        checker.check_graph(graph)

    @property
    def _sample_0_elem_tensor(self) -> TensorProto:
        np_array = np.random.randn(0, 3).astype(np.float32)
        return helper.make_tensor(
            name="test",
            data_type=TensorProto.FLOAT,
            dims=(0, 3),
            vals=np_array.reshape(0).tolist(),
        )

    def test_check_tensor_zero_elem(self) -> None:
        tensor = self._sample_0_elem_tensor
        checker.check_tensor(tensor)

    def test_check_removed_experimental_op(self) -> None:
        node = helper.make_node("ConstantFill", [], ["Y"], name="test", shape=[1, 2])
        checker.check_node(node)

    def test_skip_schema_check_on_non_standard_domain(self) -> None:
        node = helper.make_node(
            "NonExistOp", ["X"], ["Y"], name="test", domain="test.domain"
        )
        graph = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        onnx_id = helper.make_opsetid("test.domain", 1)
        model = helper.make_model(graph, producer_name="test", opset_imports=[onnx_id])
        checker.check_model(model)

    def test_check_sparse_tensor(self) -> None:
        sparse = self.make_sparse([100], [13, 17, 19], [3], [9, 27, 81])
        checker.check_sparse_tensor(sparse)

    def test_check_sparse_tensor_invalid_index(self) -> None:
        # index value 181 is out-of-range
        sparse = self.make_sparse([100], [13, 17, 19], [3], [9, 27, 181])
        with pytest.raises(checker.ValidationError):
            checker.check_sparse_tensor(sparse)

    def test_check_sparse_tensor_unordered(self) -> None:
        # index values are not in sorted order
        sparse = self.make_sparse([100], [13, 17, 19], [3], [27, 9, 81])
        with pytest.raises(checker.ValidationError):
            checker.check_sparse_tensor(sparse)

    def test_check_sparse_tensor_linear_index_with_large_dense_shape(self) -> None:
        maximum = np.iinfo(np.int64).max
        sparse = self.make_sparse([2, maximum], [13], [1], [maximum])
        checker.check_sparse_tensor(sparse)

        out_of_range = self.make_sparse([1, maximum], [13], [1], [maximum])
        with pytest.raises(checker.ValidationError):
            checker.check_sparse_tensor(out_of_range)

    def test_check_sparse_tensor_coo_format(self) -> None:
        sparse = self.make_sparse([10, 10], [13, 17, 19], [3, 2], [0, 9, 2, 7, 8, 1])
        checker.check_sparse_tensor(sparse)

    def test_check_sparse_tensor_coo_order_with_large_dense_shape(self) -> None:
        maximum = np.iinfo(np.int64).max
        sorted_sparse = self.make_sparse([3, maximum], [13, 17], [2, 2], [0, 1, 2, 2])
        checker.check_sparse_tensor(sorted_sparse)

        descending = self.make_sparse([3, maximum], [13, 17], [2, 2], [2, 2, 0, 1])
        with pytest.raises(checker.ValidationError):
            checker.check_sparse_tensor(descending)

    def test_check_sparse_tensor_coo_format_invalid_index(self) -> None:
        sparse = self.make_sparse([10, 10], [13, 17, 19], [3, 2], [0, 9, 0, 27, 8, 1])
        with pytest.raises(checker.ValidationError):
            checker.check_sparse_tensor(sparse)

    def test_check_sparse_tensor_coo_format_invalid_shape(self) -> None:
        sparse = self.make_sparse([10, 10], [13, 17, 19], [2, 3], [0, 9, 2, 7, 8, 1])
        with pytest.raises(checker.ValidationError):
            checker.check_sparse_tensor(sparse)

    def test_check_sparse_tensor_coo_format_invalid_dim2(self) -> None:
        sparse = self.make_sparse([10, 10], [13, 17, 19], [3, 1], [0, 1, 2])
        with pytest.raises(checker.ValidationError):
            checker.check_sparse_tensor(sparse)

    def test_check_sparse_matmul(self) -> None:
        M = 5
        N = 10
        # Create ValueInfoProto for input X of shape [N]
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [N])
        # Create a [M,N] sparse-matrix constant C
        sparse_tensor = self.make_sparse([M, N], [2, 3, 1], [3], [3, 11, 37])
        node1 = helper.make_node("Constant", [], ["C"], sparse_value=sparse_tensor)
        # Create ValueInfoProto for output Y of shape [M]
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [M])
        # Compute Y = C X
        node2 = helper.make_node("MatMul", ["C", "X"], ["Y"])
        # create graph
        graph = helper.make_graph([node1, node2], "sparse_matmul", [X], [Y])
        # check graph
        checker.check_graph(graph)

    def test_check_model_unsupported_input_type(self) -> None:
        N = 10
        X = helper.make_tensor_value_info("X", TensorProto.BOOL, [N])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [N])
        Z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [N])
        onnx_id = helper.make_opsetid("", 6)
        node = helper.make_node("Add", ["X", "Y"], ["Z"])
        graph = helper.make_graph([node], "test_add_input", [X, Y], [Z])
        model = helper.make_model(graph, producer_name="test", opset_imports=[onnx_id])
        with pytest.raises(shape_inference.InferenceError):
            checker.check_model(model, True)

    def test_check_model_inconsistent_type(self) -> None:
        N = 10
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [N])
        Y = helper.make_tensor_value_info("Y", TensorProto.INT32, [N])
        Z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [N])
        onnx_id = helper.make_opsetid("", 6)
        node = helper.make_node("Add", ["X", "Y"], ["Z"])
        graph = helper.make_graph([node], "test_add_input", [X, Y], [Z])
        model = helper.make_model(graph, producer_name="test", opset_imports=[onnx_id])
        with pytest.raises(shape_inference.InferenceError):
            checker.check_model(model, True)

    def test_check_model_unsupported_output_type(self) -> None:
        N = 10
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [N])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [N])
        Z = helper.make_tensor_value_info("Z", TensorProto.BOOL, [N])
        onnx_id = helper.make_opsetid("", 6)
        node = helper.make_node("Add", ["X", "Y"], ["Z"])
        graph = helper.make_graph([node], "test_add_input", [X, Y], [Z])
        model = helper.make_model(graph, producer_name="test", opset_imports=[onnx_id])
        with pytest.raises(shape_inference.InferenceError):
            checker.check_model(model, True)

    def test_loop_with_same_initializer_input_below_ir4(self) -> None:
        # This is for testing IR<4: tensors must exist both in initializer and input
        # shape_inference should allow different number of graph input and node input for Loop
        # Comes from a tf2onnx model

        model = helper.make_model(
            opset_imports=[helper.make_operatorsetid("", 8)],
            ir_version=3,
            graph=helper.make_graph(
                name="test-loop",
                inputs=[
                    helper.make_tensor_value_info(
                        "input_0", TensorProto.INT32, shape=[1]
                    ),
                    helper.make_tensor_value_info(
                        "while_maximum_iterations_0", TensorProto.INT64, shape=[]
                    ),
                    helper.make_tensor_value_info(
                        "const_fold_opt__18", TensorProto.INT64, shape=[1]
                    ),
                    helper.make_tensor_value_info(
                        "const_fold_opt__17", TensorProto.FLOAT, shape=[]
                    ),
                    helper.make_tensor_value_info(
                        "Const_0", TensorProto.INT32, shape=[1]
                    ),
                ],
                outputs=[
                    helper.make_tensor_value_info(
                        "output_0", TensorProto.INT32, shape=[1]
                    )
                ],
                initializer=[
                    numpy_helper.from_array(
                        np.array(9223372036854775807, dtype=np.int64),
                        name="while_maximum_iterations_0",
                    ),
                    numpy_helper.from_array(
                        np.array([-1], dtype=np.int64), name="const_fold_opt__18"
                    ),
                    numpy_helper.from_array(
                        np.array(10.0, dtype=np.float32), name="const_fold_opt__17"
                    ),
                    numpy_helper.from_array(
                        np.array([1], dtype=np.int32), name="Const_0"
                    ),
                ],
                nodes=[
                    helper.make_node(
                        "Cast",
                        inputs=["input_0"],
                        outputs=["while_cond_158_while_Less__13_0"],
                        name="while_cond_158_while_Less__13",
                        domain="",
                        to=TensorProto.FLOAT,
                    ),
                    helper.make_node(
                        "Less",
                        inputs=[
                            "while_cond_158_while_Less__13_0",
                            "const_fold_opt__17",
                        ],
                        outputs=["while_cond_158_while_Less_0"],
                        name="while_cond_158_while_Less",
                        domain="",
                    ),
                    helper.make_node(
                        "Squeeze",
                        inputs=["while_cond_158_while_Less_0"],
                        outputs=["while_cond_158_while_Squeeze_0"],
                        name="while_cond_158_while_Squeeze",
                        domain="",
                    ),
                    helper.make_node(
                        "Loop",
                        inputs=[
                            "while_maximum_iterations_0",
                            "while_cond_158_while_Squeeze_0",
                            "input_0",
                            "Const_0",
                        ],
                        outputs=["while_loop_0", "while_loop_1"],
                        name="while_loop",
                        body=helper.make_graph(
                            name="while_body",
                            inputs=[
                                helper.make_tensor_value_info(
                                    "while_while_loop_counter_0",
                                    TensorProto.INT64,
                                    shape=[],
                                ),
                                helper.make_tensor_value_info(
                                    "cond__15_0", TensorProto.BOOL, shape=[]
                                ),
                                helper.make_tensor_value_info(
                                    "while_placeholder_0", TensorProto.INT32, shape=[1]
                                ),
                                helper.make_tensor_value_info(
                                    "while_add_const_0_0", TensorProto.INT32, shape=[1]
                                ),
                                helper.make_tensor_value_info(
                                    "const_fold_opt__19", TensorProto.FLOAT, shape=[]
                                ),
                            ],
                            outputs=[
                                helper.make_tensor_value_info(
                                    "cond___while_Identity_graph_outputs_Identity__3_0",
                                    TensorProto.BOOL,
                                    shape=[],
                                ),
                                helper.make_tensor_value_info(
                                    "while_Identity_2_0", TensorProto.INT32, shape=[1]
                                ),
                                helper.make_tensor_value_info(
                                    "while_add_const_0_0", TensorProto.INT32, shape=[1]
                                ),
                            ],
                            initializer=[
                                numpy_helper.from_array(
                                    np.array(10.0, dtype=np.float32),
                                    name="const_fold_opt__19",
                                )
                            ],
                            nodes=[
                                helper.make_node(
                                    "Add",
                                    inputs=[
                                        "while_placeholder_0",
                                        "while_add_const_0_0",
                                    ],
                                    outputs=["while_Identity_2_0"],
                                    name="while_Add",
                                ),
                                helper.make_node(
                                    "Cast",
                                    inputs=["while_Identity_2_0"],
                                    outputs=["cond___while_Less__13_0"],
                                    name="cond___while_Less__13",
                                    domain="",
                                    to=TensorProto.FLOAT,
                                ),
                                helper.make_node(
                                    "Less",
                                    inputs=[
                                        "cond___while_Less__13_0",
                                        "const_fold_opt__19",
                                    ],
                                    outputs=["cond___while_Less_0"],
                                    name="cond___while_Less",
                                    domain="",
                                ),
                                helper.make_node(
                                    "Squeeze",
                                    inputs=["cond___while_Less_0"],
                                    outputs=[
                                        "cond___while_Identity_graph_outputs_Identity__3_0"
                                    ],
                                    name="cond___while_Squeeze",
                                    domain="",
                                ),
                            ],
                        ),
                    ),
                    helper.make_node(
                        "Unsqueeze",
                        inputs=["while_loop_0"],
                        outputs=["Reshape_tensor_0"],
                        name="Reshape_tensor",
                        axes=[0],
                    ),
                    helper.make_node(
                        "Reshape",
                        inputs=["Reshape_tensor_0", "const_fold_opt__18"],
                        outputs=["output_0"],
                        name="Reshape",
                    ),
                ],
            ),
        )
        # Should not throw an error
        checker.check_model(model, full_check=True)

    def test_loop_with_different_initializer_input_below_ir4(self) -> None:
        # This is for testing IR<4: tensors must exist both in initializer and input
        # Testing an optional input which does not exist in initializers
        # Checker should throw an error said the missing input is not in initializers

        model = helper.make_model(
            opset_imports=[helper.make_operatorsetid("", 8)],
            ir_version=3,
            graph=helper.make_graph(
                name="test-loop",
                inputs=[
                    helper.make_tensor_value_info(
                        "input_0", TensorProto.INT32, shape=[1]
                    ),
                    helper.make_tensor_value_info(
                        "while_maximum_iterations_0", TensorProto.INT64, shape=[]
                    ),
                    helper.make_tensor_value_info(
                        "const_fold_opt__18", TensorProto.INT64, shape=[1]
                    ),
                    helper.make_tensor_value_info(
                        "const_fold_opt__17", TensorProto.FLOAT, shape=[]
                    ),
                    helper.make_tensor_value_info(
                        "Const_0", TensorProto.INT32, shape=[1]
                    ),
                ],
                outputs=[
                    helper.make_tensor_value_info(
                        "output_0", TensorProto.INT32, shape=[1]
                    )
                ],
                initializer=[
                    numpy_helper.from_array(
                        np.array(9223372036854775807, dtype=np.int64),
                        name="while_maximum_iterations_0",
                    ),
                    numpy_helper.from_array(
                        np.array([-1], dtype=np.int64), name="const_fold_opt__18"
                    ),
                    numpy_helper.from_array(
                        np.array(10.0, dtype=np.float32), name="const_fold_opt__17"
                    ),
                    numpy_helper.from_array(
                        np.array([1], dtype=np.int32), name="Const_0"
                    ),
                ],
                nodes=[
                    helper.make_node(
                        "Cast",
                        inputs=["input_0"],
                        outputs=["while_cond_158_while_Less__13_0"],
                        name="while_cond_158_while_Less__13",
                        domain="",
                        to=TensorProto.FLOAT,
                    ),
                    helper.make_node(
                        "Less",
                        inputs=[
                            "while_cond_158_while_Less__13_0",
                            "const_fold_opt__17",
                        ],
                        outputs=["while_cond_158_while_Less_0"],
                        name="while_cond_158_while_Less",
                        domain="",
                    ),
                    helper.make_node(
                        "Squeeze",
                        inputs=["while_cond_158_while_Less_0"],
                        outputs=["while_cond_158_while_Squeeze_0"],
                        name="while_cond_158_while_Squeeze",
                        domain="",
                    ),
                    helper.make_node(
                        "Loop",
                        inputs=[
                            "while_maximum_iterations_0",
                            "while_cond_158_while_Squeeze_0",
                            "input_0",
                            "Const_0",
                        ],
                        outputs=["while_loop_0", "while_loop_1"],
                        name="while_loop",
                        body=helper.make_graph(
                            name="while_body",
                            inputs=[
                                helper.make_tensor_value_info(
                                    "while_while_loop_counter_0",
                                    TensorProto.INT64,
                                    shape=[],
                                ),
                                helper.make_tensor_value_info(
                                    "cond__15_0", TensorProto.BOOL, shape=[]
                                ),
                                helper.make_tensor_value_info(
                                    "while_placeholder_0", TensorProto.INT32, shape=[1]
                                ),
                                helper.make_tensor_value_info(
                                    "while_add_const_0_0", TensorProto.INT32, shape=[1]
                                ),
                                # The following input cannot be found in initializer and checker should throw an error
                                helper.make_tensor_value_info(
                                    "const_fold_opt__18", TensorProto.FLOAT, shape=[]
                                ),
                            ],
                            outputs=[
                                helper.make_tensor_value_info(
                                    "cond___while_Less__13_0",
                                    TensorProto.BOOL,
                                    shape=[],
                                ),
                                helper.make_tensor_value_info(
                                    "while_Identity_2_0", TensorProto.INT32, shape=[1]
                                ),
                                helper.make_tensor_value_info(
                                    "while_add_const_0_0", TensorProto.INT32, shape=[1]
                                ),
                            ],
                            initializer=[],
                            nodes=[
                                helper.make_node(
                                    "Add",
                                    inputs=[
                                        "while_placeholder_0",
                                        "while_add_const_0_0",
                                    ],
                                    outputs=["while_Identity_2_0"],
                                    name="while_Add",
                                ),
                                helper.make_node(
                                    "Cast",
                                    inputs=["while_Identity_2_0"],
                                    outputs=["cond___while_Less__13_0"],
                                    name="cond___while_Less__13",
                                    domain="",
                                    to=TensorProto.BOOL,
                                ),
                            ],
                        ),
                    ),
                    helper.make_node(
                        "Unsqueeze",
                        inputs=["while_loop_0"],
                        outputs=["Reshape_tensor_0"],
                        name="Reshape_tensor",
                        axes=[0],
                    ),
                    helper.make_node(
                        "Reshape",
                        inputs=["Reshape_tensor_0", "const_fold_opt__18"],
                        outputs=["output_0"],
                        name="Reshape",
                    ),
                ],
            ),
        )
        with pytest.raises(shape_inference.InferenceError):
            checker.check_model(model, True)

    def test_loop_with_same_initializer_input_above_ir4(self) -> None:
        # This is for testing IR>=4:
        # Cannot use the same name as both a subgraph initializer and subgraph input

        model = helper.make_model(
            opset_imports=[helper.make_operatorsetid("", 11)],
            ir_version=6,
            graph=helper.make_graph(
                name="test-loop",
                inputs=[
                    helper.make_tensor_value_info(
                        "input_0", TensorProto.INT32, shape=[1]
                    ),
                    helper.make_tensor_value_info(
                        "while_maximum_iterations_0", TensorProto.INT64, shape=[]
                    ),
                    helper.make_tensor_value_info(
                        "const_fold_opt__18", TensorProto.INT64, shape=[1]
                    ),
                    helper.make_tensor_value_info(
                        "const_fold_opt__17", TensorProto.FLOAT, shape=[]
                    ),
                    helper.make_tensor_value_info(
                        "Const_0", TensorProto.INT32, shape=[1]
                    ),
                ],
                outputs=[
                    helper.make_tensor_value_info(
                        "output_0", TensorProto.INT32, shape=[1]
                    )
                ],
                initializer=[
                    numpy_helper.from_array(
                        np.array(9223372036854775807, dtype=np.int64),
                        name="while_maximum_iterations_0",
                    ),
                    numpy_helper.from_array(
                        np.array([-1], dtype=np.int64), name="const_fold_opt__18"
                    ),
                    numpy_helper.from_array(
                        np.array(10.0, dtype=np.float32), name="const_fold_opt__17"
                    ),
                    numpy_helper.from_array(
                        np.array([1], dtype=np.int32), name="Const_0"
                    ),
                ],
                nodes=[
                    helper.make_node(
                        "Cast",
                        inputs=["input_0"],
                        outputs=["while_cond_158_while_Less__13_0"],
                        name="while_cond_158_while_Less__13",
                        domain="",
                        to=TensorProto.FLOAT,
                    ),
                    helper.make_node(
                        "Less",
                        inputs=[
                            "while_cond_158_while_Less__13_0",
                            "const_fold_opt__17",
                        ],
                        outputs=["while_cond_158_while_Less_0"],
                        name="while_cond_158_while_Less",
                        domain="",
                    ),
                    helper.make_node(
                        "Squeeze",
                        inputs=["while_cond_158_while_Less_0"],
                        outputs=["while_cond_158_while_Squeeze_0"],
                        name="while_cond_158_while_Squeeze",
                        domain="",
                    ),
                    helper.make_node(
                        "Loop",
                        inputs=[
                            "while_maximum_iterations_0",
                            "while_cond_158_while_Squeeze_0",
                            "input_0",
                            "Const_0",
                        ],
                        outputs=["while_loop_0", "while_loop_1"],
                        name="while_loop",
                        body=helper.make_graph(
                            name="while_body",
                            inputs=[
                                helper.make_tensor_value_info(
                                    "while_while_loop_counter_0",
                                    TensorProto.INT64,
                                    shape=[],
                                ),
                                helper.make_tensor_value_info(
                                    "cond__15_0", TensorProto.BOOL, shape=[]
                                ),
                                helper.make_tensor_value_info(
                                    "while_placeholder_0", TensorProto.INT32, shape=[1]
                                ),
                                helper.make_tensor_value_info(
                                    "while_add_const_0_0", TensorProto.INT32, shape=[1]
                                ),
                            ],
                            outputs=[
                                helper.make_tensor_value_info(
                                    "cond___while_Identity_graph_outputs_Identity__3_0",
                                    TensorProto.BOOL,
                                    shape=[],
                                ),
                                helper.make_tensor_value_info(
                                    "while_Identity_2_0", TensorProto.INT32, shape=[1]
                                ),
                                helper.make_tensor_value_info(
                                    "while_add_const_0_0", TensorProto.INT32, shape=[1]
                                ),
                            ],
                            # Cannot use the same name as both a subgraph initializer and subgraph input: while_while_loop_counter_0
                            initializer=[
                                numpy_helper.from_array(
                                    np.array(10, dtype=np.int64),
                                    name="while_while_loop_counter_0",
                                )
                            ],
                            nodes=[
                                helper.make_node(
                                    "Add",
                                    inputs=[
                                        "while_placeholder_0",
                                        "while_add_const_0_0",
                                    ],
                                    outputs=["while_Identity_2_0"],
                                    name="while_Add",
                                ),
                                helper.make_node(
                                    "Cast",
                                    inputs=["while_Identity_2_0"],
                                    outputs=["cond___while_Less__13_0"],
                                    name="cond___while_Less__13",
                                    domain="",
                                    to=TensorProto.FLOAT,
                                ),
                                helper.make_node(
                                    "Less",
                                    inputs=[
                                        "cond___while_Less__13_0",
                                        "while_while_loop_counter_0",
                                    ],
                                    outputs=["cond___while_Less_0"],
                                    name="cond___while_Less",
                                    domain="",
                                ),
                                helper.make_node(
                                    "Squeeze",
                                    inputs=["cond___while_Less_0"],
                                    outputs=[
                                        "cond___while_Identity_graph_outputs_Identity__3_0"
                                    ],
                                    name="cond___while_Squeeze",
                                    domain="",
                                ),
                            ],
                        ),
                    ),
                    helper.make_node(
                        "Unsqueeze",
                        inputs=["while_loop_0"],
                        outputs=["Reshape_tensor_0"],
                        name="Reshape_tensor",
                        axes=[0],
                    ),
                    helper.make_node(
                        "Reshape",
                        inputs=["Reshape_tensor_0", "const_fold_opt__18"],
                        outputs=["output_0"],
                        name="Reshape",
                    ),
                ],
            ),
        )
        with pytest.raises(shape_inference.InferenceError):
            checker.check_model(model, True)

    def test_empty_list_attribute(self):
        model = onnx.parser.parse_model(
            """
            <
                ir_version: 7,
                opset_import: [ "" : 17]
            >
            agraph (float[N] x) => (int64[M] y)
            {
                y = Constant <value_ints: ints = []>()
            }
        """
        )
        # Should not throw an error
        checker.check_model(model, full_check=True)
        model = onnx.parser.parse_model(
            """
            <
                ir_version: 7,
                opset_import: [ "" : 17]
            >
            agraph (float[N] x) => (float[M] y)
            {
                y = Constant <value_floats: floats = []>()
            }
        """
        )
        # Should not throw an error
        checker.check_model(model, full_check=True)

    def test_check_model_supports_unicode_path(self):
        input_tensor = helper.make_tensor_value_info(
            "input", onnx.TensorProto.FLOAT, [1]
        )
        output_tensor = helper.make_tensor_value_info(
            "output", onnx.TensorProto.FLOAT, [1]
        )
        node = helper.make_node("Identity", ["input"], ["output"])
        graph = helper.make_graph([node], "test", [input_tensor], [output_tensor])
        model = helper.make_model(graph, producer_name="test")

        with tempfile.TemporaryDirectory() as temp_dir:
            unicode_model_path = os.path.join(temp_dir, "模型モデル모델✨.onnx")
            onnx.save(model, unicode_model_path)
            checker.check_model(unicode_model_path, full_check=True)

    def test_graph_output_is_defined(self):
        model = onnx.parser.parse_model(
            """
            <ir_version: 7, opset_import: [ "" : 17]>
            agraph (float[N] x) => (float[N] y, float[N] z)
            {
                y = Add(x, x)
            }
            # Error: z is not defined
        """
        )
        with pytest.raises(checker.ValidationError):
            checker.check_model(model)

    def test_graph_output_is_defined_within_sub_graph(self):
        model = onnx.parser.parse_model(
            """
            <ir_version: 7, opset_import: [ "" : 17]>
            agraph (float[N] x, bool cond) => (float[N] y)
            {
                sum = Add (x, x)
                prod = Mul (x, x)
                y = If (cond) <
                    then_branch = then_graph () => (sum) {},
                    else_branch = else_graph () => (prod) {}
                >
            }
            # Error: sum/prod are accessible inside if-then-else branches, but cannot
            # be used as outputs of the then/else branch implicitly.
            # An explicit "Identity(sum)" must be used to return sum as output.
        """
        )
        with pytest.raises(checker.ValidationError):
            checker.check_model(model)

    def test_check_model_rejects_self_recursive_function(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y) {
                Y = local.foo (X)
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo (x) => (y) { y = local.foo (x) }
        """
        )
        with pytest.raises(checker.ValidationError):
            checker.check_model(model)

    def test_check_model_rejects_indirect_cycle(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y) {
                Y = local.foo (X)
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo (x) => (y) { y = local.bar (x) }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            bar (x) => (y) { y = local.foo (x) }
        """
        )
        with pytest.raises(checker.ValidationError):
            checker.check_model(model)

    def test_check_model_rejects_self_recursion_in_subgraph(self) -> None:
        # Cycle reachable only through an If-branch subgraph nested in the function body.
        model = onnx.parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y) {
                Y = local.foo (X)
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo (x) => (y) {
                cond = Constant <value = bool {1}> ()
                y = If (cond) <
                    then_branch = g_then () => (yt) { yt = local.foo (x) },
                    else_branch = g_else () => (ye) { ye = Identity (x) }
                >
            }
        """
        )
        with pytest.raises(
            checker.ValidationError,
            match="Cycle detected in model-local function references",
        ):
            checker.check_model(model)

    def test_check_model_rejects_mutual_recursion_in_subgraph(self) -> None:
        # Mutual A<->B cycle where each edge lives inside an If-branch subgraph.
        model = onnx.parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y) {
                Y = local.foo (X)
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo (x) => (y) {
                cond = Constant <value = bool {1}> ()
                y = If (cond) <
                    then_branch = foo_then () => (yt) { yt = local.bar (x) },
                    else_branch = foo_else () => (ye) { ye = Identity (x) }
                >
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            bar (x) => (y) {
                cond = Constant <value = bool {1}> ()
                y = If (cond) <
                    then_branch = bar_then () => (yt) { yt = local.foo (x) },
                    else_branch = bar_else () => (ye) { ye = Identity (x) }
                >
            }
        """
        )
        with pytest.raises(
            checker.ValidationError,
            match="Cycle detected in model-local function references",
        ):
            checker.check_model(model)

    def test_check_model_rejects_indirect_cycle_through_subgraph(self) -> None:
        # Three-function indirect cycle foo -> foo2 -> foo3 -> foo where every call
        # edge lives inside an If-branch subgraph, so the cycle is only discoverable
        # through the recursive subgraph descent (not the top-level function bodies).
        model = onnx.parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y) {
                Y = local.foo (X)
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo (x) => (y) {
                cond = Constant <value = bool {1}> ()
                y = If (cond) <
                    then_branch = foo_then () => (yt) { yt = local.foo2 (x) },
                    else_branch = foo_else () => (ye) { ye = Identity (x) }
                >
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo2 (x) => (y) {
                cond = Constant <value = bool {1}> ()
                y = If (cond) <
                    then_branch = foo2_then () => (yt) { yt = local.foo3 (x) },
                    else_branch = foo2_else () => (ye) { ye = Identity (x) }
                >
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo3 (x) => (y) {
                cond = Constant <value = bool {1}> ()
                y = If (cond) <
                    then_branch = foo3_then () => (yt) { yt = local.foo (x) },
                    else_branch = foo3_else () => (ye) { ye = Identity (x) }
                >
            }
        """
        )
        with pytest.raises(
            checker.ValidationError,
            match="Cycle detected in model-local function references",
        ):
            checker.check_model(model)

    def test_check_model_rejects_cycle_in_loop_body(self) -> None:
        # Cycle edge hidden inside a Loop body subgraph rather than an If branch.
        model = onnx.parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y) {
                Y = local.foo (X)
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo (x) => (y) {
                trip = Constant <value = int64 {1}> ()
                cond = Constant <value = bool {1}> ()
                y = Loop (trip, cond, x) <
                    body = loop_body (iter, keep, x_in) => (keep_out, x_out) {
                        keep_out = Identity (keep)
                        x_out = local.foo (x_in)
                    }
                >
            }
        """
        )
        with pytest.raises(
            checker.ValidationError,
            match="Cycle detected in model-local function references",
        ):
            checker.check_model(model)

    def test_check_model_rejects_cycle_in_scan_body(self) -> None:
        # Cycle edge hidden inside a Scan body subgraph, mirroring the Loop-body case.
        model = onnx.parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y) {
                Y = local.foo (X)
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo (x) => (y) {
                y = Scan (x) <
                    num_scan_inputs = 1,
                    body = scan_body (x_in) => (x_out) {
                        x_out = local.foo (x_in)
                    }
                >
            }
        """
        )
        with pytest.raises(
            checker.ValidationError,
            match="Cycle detected in model-local function references",
        ):
            checker.check_model(model)

    def test_check_model_rejects_deeply_nested_cycle(self) -> None:
        # Cycle reachable only through If -> Loop -> self, exercising arbitrary-depth descent.
        model = onnx.parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y) {
                Y = local.foo (X)
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo (x) => (y) {
                cond = Constant <value = bool {1}> ()
                y = If (cond) <
                    then_branch = g_then () => (yt) {
                        trip = Constant <value = int64 {1}> ()
                        loop_cond = Constant <value = bool {1}> ()
                        yt = Loop (trip, loop_cond, x) <
                            body = loop_body (iter, keep, x_in) => (keep_out, x_out) {
                                keep_out = Identity (keep)
                                x_out = local.foo (x_in)
                            }
                        >
                    },
                    else_branch = g_else () => (ye) { ye = Identity (x) }
                >
            }
        """
        )
        with pytest.raises(
            checker.ValidationError,
            match="Cycle detected in model-local function references",
        ):
            checker.check_model(model)

    def test_check_model_accepts_noncyclic_call_from_subgraph(self) -> None:
        # A function whose subgraph calls a DIFFERENT non-cyclic local function must pass.
        model = onnx.parser.parse_model(
            """
            <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
            agraph (float[N] X) => (float[N] Y) {
                Y = local.foo (X)
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            foo (x) => (y) {
                cond = Constant <value = bool {1}> ()
                y = If (cond) <
                    then_branch = g_then () => (yt) { yt = local.bar (x) },
                    else_branch = g_else () => (ye) { ye = Identity (x) }
                >
            }
            <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
            bar (x) => (y) { y = Identity (x) }
        """
        )
        checker.check_model(model)

    def test_check_tensor_invalid_dims(self) -> None:
        """Reject tensors with overflowing or negative dimensions."""
        # Overflow: 2^62 * 2^62 exceeds int64
        tensor = TensorProto()
        tensor.data_type = TensorProto.FLOAT
        tensor.dims.extend([2**62, 2**62])
        tensor.name = "t"
        tensor.raw_data = b"\x00"
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)
        # Negative dim
        tensor2 = TensorProto()
        tensor2.data_type = TensorProto.FLOAT
        tensor2.dims.extend([-1, 4])
        tensor2.name = "t"
        tensor2.raw_data = b"\x00" * 16
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor2)
        # Zero dim: empty tensors are valid and must be accepted.
        tensor3 = TensorProto()
        tensor3.data_type = TensorProto.FLOAT
        tensor3.dims.extend([0])
        tensor3.name = "t"
        checker.check_tensor(tensor3)

    @staticmethod
    def _raw_data_tensor(dtype: int, dims: list[int], nbytes: int) -> TensorProto:
        tensor = TensorProto()
        tensor.data_type = dtype
        tensor.dims.extend(dims)
        tensor.name = "t"
        tensor.raw_data = b"\x00" * nbytes
        return tensor

    def test_check_tensor_raw_data_size(self) -> None:
        """Reject whole-byte tensors whose raw_data payload is too small."""
        # (data type, bytes per element)
        cases = [
            (TensorProto.BOOL, 1),
            (TensorProto.UINT8, 1),
            (TensorProto.FLOAT8E4M3FN, 1),
            (TensorProto.FLOAT16, 2),
            (TensorProto.BFLOAT16, 2),
            (TensorProto.FLOAT, 4),
            (TensorProto.INT32, 4),
            (TensorProto.DOUBLE, 8),
            (TensorProto.INT64, 8),
            (TensorProto.COMPLEX64, 8),
            (TensorProto.COMPLEX128, 16),
        ]
        for dtype, elem_size in cases:
            with pytest.raises(checker.ValidationError):
                checker.check_tensor(
                    self._raw_data_tensor(dtype, [4], 4 * elem_size - 1)
                )
            # Exactly enough bytes must pass.
            checker.check_tensor(self._raw_data_tensor(dtype, [4], 4 * elem_size))

        # Trailing bytes are accepted: external data loaded without a length key reads to EOF.
        checker.check_tensor(self._raw_data_tensor(TensorProto.FLOAT, [4], 64))

        # Segmented tensors use the segment range instead of dims; raw_data holds one
        # chunk of length end - begin, and begin/end must lie in [0, nelem].
        tensor = self._raw_data_tensor(TensorProto.FLOAT, [1000], 16)
        tensor.segment.begin = 0
        tensor.segment.end = 4
        checker.check_tensor(tensor)

        # Segment missing begin or end.
        for kwargs in ({"begin": 0}, {"end": 4}):
            bad = self._raw_data_tensor(TensorProto.FLOAT, [1000], 16)
            for k, v in kwargs.items():
                setattr(bad.segment, k, v)
            with pytest.raises(checker.ValidationError):
                checker.check_tensor(bad)

        # Segment begin < 0.
        bad = self._raw_data_tensor(TensorProto.FLOAT, [1000], 16)
        bad.segment.begin = -1
        bad.segment.end = 4
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(bad)

        # Segment end > nelem.
        bad = self._raw_data_tensor(TensorProto.FLOAT, [1000], 16)
        bad.segment.begin = 0
        bad.segment.end = 1001
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(bad)

        # An unrecognized data_type has no known element size.
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(self._raw_data_tensor(99, [4], 16))

        # Byte-size overflow is reported instead of overflowing int64 internally.
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(
                self._raw_data_tensor(TensorProto.FLOAT, [2**63 - 1], 1)
            )

    @pytest.mark.parametrize(
        "dtype, field, value_count",
        [
            (TensorProto.FLOAT, "float_data", 17),
            (TensorProto.COMPLEX64, "float_data", 34),
            (TensorProto.DOUBLE, "double_data", 17),
            (TensorProto.COMPLEX128, "double_data", 34),
            (TensorProto.INT32, "int32_data", 17),
            (TensorProto.INT64, "int64_data", 17),
            (TensorProto.UINT32, "uint64_data", 17),
            (TensorProto.UINT64, "uint64_data", 17),
            (TensorProto.STRING, "string_data", 17),
            (TensorProto.FLOAT6E2M3, "int32_data", 17),
            (TensorProto.FLOAT6E3M2, "int32_data", 17),
            (TensorProto.INT4, "int32_data", 9),
            (TensorProto.INT2, "int32_data", 5),
        ],
    )
    def test_check_tensor_segment_typed_data(
        self, dtype: int, field: str, value_count: int
    ) -> None:
        tensor = TensorProto(data_type=dtype, dims=[1000])
        tensor.segment.begin = 2
        tensor.segment.end = 19
        values = getattr(tensor, field)
        values.extend([b"value" if field == "string_data" else 0] * value_count)
        checker.check_tensor(tensor)

        values.pop()
        with pytest.raises(checker.ValidationError, match=f"{field} size"):
            checker.check_tensor(tensor)

    @pytest.mark.parametrize("payload", ["raw", "typed", "external"])
    @pytest.mark.parametrize(
        "segment",
        [
            {"begin": 0},
            {"end": 4},
            {"begin": -1, "end": 4},
            {"begin": 5, "end": 4},
            {"begin": 0, "end": 1001},
        ],
        ids=["missing_end", "missing_begin", "negative_begin", "reversed", "past_end"],
    )
    def test_check_tensor_invalid_segment_all_payloads(
        self,
        payload: str,
        segment: dict[str, int],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tensor = TensorProto(data_type=TensorProto.FLOAT, dims=[1000])
        if payload == "raw":
            tensor.raw_data = bytes(4000)
        elif payload == "typed":
            tensor.float_data.extend([0.0] * 1000)
        else:
            monkeypatch.chdir(tmp_path)
            (tmp_path / "weights.bin").write_bytes(bytes(4000))
            tensor.data_location = TensorProto.EXTERNAL
            tensor.external_data.add(key="location", value="weights.bin")
        for key, value in segment.items():
            setattr(tensor.segment, key, value)
        with pytest.raises(checker.ValidationError, match="segment"):
            checker.check_tensor(tensor)

    def test_check_tensor_empty_segment(self) -> None:
        tensor = TensorProto(data_type=TensorProto.FLOAT, dims=[1000])
        tensor.segment.begin = tensor.segment.end = 1000
        checker.check_tensor(tensor)

        tensor.float_data.append(0.0)
        with pytest.raises(checker.ValidationError, match="0-element"):
            checker.check_tensor(tensor)

    def test_check_tensor_packed_subbyte_raw_data(self) -> None:
        """Reject packed sub-byte tensors whose raw_data payload is too small."""
        # 4-bit types (INT4, UINT4, FLOAT4E2M1): 2 elements per byte.
        # 10 elements need ceil(10/2) = 5 bytes; 4 bytes is too small.
        for dtype in (TensorProto.INT4, TensorProto.UINT4, TensorProto.FLOAT4E2M1):
            tensor = TensorProto()
            tensor.data_type = dtype
            tensor.dims.extend([10])
            tensor.name = "t"
            tensor.raw_data = b"\x00" * 4  # 1 byte too short
            with pytest.raises(checker.ValidationError):
                checker.check_tensor(tensor)
            # Exactly enough bytes must pass.
            tensor2 = TensorProto()
            tensor2.data_type = dtype
            tensor2.dims.extend([10])
            tensor2.name = "t"
            tensor2.raw_data = b"\x00" * 5  # ceil(10/2) = 5 bytes
            checker.check_tensor(tensor2)

        # 2-bit types (INT2, UINT2): 4 elements per byte.
        # 10 elements need ceil(10/4) = 3 bytes; 2 bytes is too small.
        for dtype in (TensorProto.INT2, TensorProto.UINT2):
            tensor = TensorProto()
            tensor.data_type = dtype
            tensor.dims.extend([10])
            tensor.name = "t"
            tensor.raw_data = b"\x00" * 2  # 1 byte too short
            with pytest.raises(checker.ValidationError):
                checker.check_tensor(tensor)
            # Exactly enough bytes must pass.
            tensor2 = TensorProto()
            tensor2.data_type = dtype
            tensor2.dims.extend([10])
            tensor2.name = "t"
            tensor2.raw_data = b"\x00" * 3  # ceil(10/4) = 3 bytes
            checker.check_tensor(tensor2)

        # 6-bit types: 10 elements need ceil(10*6/8) = 8 bytes.
        for dtype in (TensorProto.FLOAT6E2M3, TensorProto.FLOAT6E3M2):
            tensor = TensorProto()
            tensor.data_type = dtype
            tensor.dims.extend([10])
            tensor.name = "t"
            tensor.raw_data = b"\x00" * 7
            with pytest.raises(checker.ValidationError):
                checker.check_tensor(tensor)
            tensor.raw_data = b"\x00" * 8
            checker.check_tensor(tensor)

    @pytest.mark.parametrize("dtype", (-1, 999))
    def test_check_tensor_rejects_unknown_data_type(self, dtype: int) -> None:
        tensor = TensorProto()
        tensor.data_type = dtype
        tensor.dims.append(1)
        tensor.name = "t"
        tensor.raw_data = b"\x00"

        with pytest.raises(checker.ValidationError, match="Unrecognized data_type"):
            checker.check_tensor(tensor)

    @pytest.mark.parametrize("elem_type", (-1, 36))
    def test_check_value_info_rejects_invalid_elem_type(self, elem_type: int) -> None:
        model = onnx.parser.parse_model(_IDENTITY_MODEL)
        model.graph.output[0].type.tensor_type.elem_type = elem_type
        with pytest.raises(
            checker.ValidationError, match="not a valid TensorProto::DataType"
        ):
            checker.check_model(model)

    def test_check_value_info_rejects_undefined_map_key_type(self) -> None:
        model = onnx.parser.parse_model(_IDENTITY_MODEL)
        model.graph.input[0].type.ClearField("tensor_type")
        model.graph.input[0].type.map_type.key_type = TensorProto.UNDEFINED
        model.graph.input[
            0
        ].type.map_type.value_type.tensor_type.elem_type = TensorProto.FLOAT
        with pytest.raises(checker.ValidationError, match="must not be UNDEFINED"):
            checker.check_model(model)

    @pytest.mark.parametrize("dtype", (TensorProto.FLOAT6E2M3, TensorProto.FLOAT6E3M2))
    @pytest.mark.parametrize(
        "raw_data, count, valid",
        [
            (b"\x3f", 1, True),
            (b"\x40", 1, False),
            (b"\xff\xff\x03", 3, True),
            (b"\xff\xff\x04", 3, False),
        ],
    )
    def test_check_tensor_segment_float6_padding(
        self, dtype: int, raw_data: bytes, count: int, valid: bool
    ) -> None:
        tensor = self._raw_data_tensor(dtype, [1000], len(raw_data))
        tensor.raw_data = raw_data
        tensor.segment.begin = 5
        tensor.segment.end = 5 + count
        if valid:
            checker.check_tensor(tensor)
        else:
            with pytest.raises(checker.ValidationError, match="padding bits"):
                checker.check_tensor(tensor)

    @pytest.mark.parametrize("dtype", (TensorProto.INT2, TensorProto.UINT2))
    def test_check_tensor_2bit_raw_data_size_does_not_overflow(
        self, dtype: int
    ) -> None:
        tensor = TensorProto()
        tensor.data_type = dtype
        tensor.dims.append(2**63 - 1)
        tensor.name = "t"
        tensor.raw_data = b"\x00"
        with pytest.raises(checker.ValidationError, match="raw_data size"):
            checker.check_tensor(tensor)

    @pytest.mark.parametrize("dtype", (TensorProto.FLOAT6E2M3, TensorProto.FLOAT6E3M2))
    @pytest.mark.parametrize(
        ("num_elements", "invalid_last_byte"),
        ((1, 0x40), (2, 0x10), (3, 0x04)),
    )
    def test_check_tensor_float6_raw_data_padding(
        self, dtype: int, num_elements: int, invalid_last_byte: int
    ) -> None:
        tensor = TensorProto()
        tensor.data_type = dtype
        tensor.dims.extend([num_elements])
        tensor.name = "t"
        tensor.raw_data = bytes((num_elements * 6 + 7) // 8 - 1) + bytes(
            [invalid_last_byte]
        )
        with pytest.raises(checker.ValidationError, match="non-zero padding bits"):
            checker.check_tensor(tensor)

        tensor.raw_data = bytes((num_elements * 6 + 7) // 8)
        checker.check_tensor(tensor)

    @pytest.mark.parametrize("dtype", (TensorProto.FLOAT6E2M3, TensorProto.FLOAT6E3M2))
    @pytest.mark.parametrize("invalid_value", (-1, 64))
    def test_check_tensor_float6_int32_data_high_bits(
        self, dtype: int, invalid_value: int
    ) -> None:
        int32_tensor = helper.make_tensor(
            "int32", TensorProto.INT32, [1], [invalid_value]
        )
        checker.check_tensor(int32_tensor)

        tensor = TensorProto()
        tensor.data_type = dtype
        tensor.dims.extend([1])
        tensor.name = "t"
        tensor.int32_data.append(invalid_value)
        with pytest.raises(checker.ValidationError, match="must use only bits 0-5"):
            checker.check_tensor(tensor)

        tensor.int32_data[0] = 63
        checker.check_tensor(tensor)

    def test_check_tensor_packed_subbyte_int32_data(self) -> None:
        """Reject packed sub-byte tensors whose int32_data payload is too small."""
        # 4-bit types: each int32_data entry holds one byte = 2 elements.
        # 10 elements need ceil(10/2) = 5 int32 values; 4 is too small.
        for dtype in (TensorProto.INT4, TensorProto.UINT4, TensorProto.FLOAT4E2M1):
            tensor = TensorProto()
            tensor.data_type = dtype
            tensor.dims.extend([10])
            tensor.name = "t"
            tensor.int32_data.extend([0] * 4)  # 4 int32, need 5
            with pytest.raises(checker.ValidationError):
                checker.check_tensor(tensor)
            # Exactly enough int32 values must pass.
            tensor2 = TensorProto()
            tensor2.data_type = dtype
            tensor2.dims.extend([10])
            tensor2.name = "t"
            tensor2.int32_data.extend([0] * 5)  # ceil(10/2) = 5
            checker.check_tensor(tensor2)

        # 2-bit types: each int32_data entry holds one byte = 4 elements.
        # 20 elements need ceil(20/4) = 5 int32 values; 4 is too small.
        for dtype in (TensorProto.INT2, TensorProto.UINT2):
            tensor = TensorProto()
            tensor.data_type = dtype
            tensor.dims.extend([20])
            tensor.name = "t"
            tensor.int32_data.extend([0] * 4)  # 4 int32, need 5
            with pytest.raises(checker.ValidationError):
                checker.check_tensor(tensor)
            # Exactly enough int32 values must pass.
            tensor2 = TensorProto()
            tensor2.data_type = dtype
            tensor2.dims.extend([20])
            tensor2.name = "t"
            tensor2.int32_data.extend([0] * 5)  # ceil(20/4) = 5
            checker.check_tensor(tensor2)

    @pytest.mark.parametrize(
        "dtype",
        (
            TensorProto.INT4,
            TensorProto.UINT4,
            TensorProto.FLOAT4E2M1,
            TensorProto.INT2,
            TensorProto.UINT2,
        ),
    )
    def test_check_tensor_packed_int32_data_size_does_not_overflow(
        self, dtype: int
    ) -> None:
        tensor = TensorProto()
        tensor.data_type = dtype
        tensor.dims.append(2**63 - 1)
        tensor.name = "t"
        tensor.int32_data.append(0)

        with pytest.raises(checker.ValidationError, match="int32_data size"):
            checker.check_tensor(tensor)

    def test_check_tensor_unpacked_int32_data(self) -> None:
        """Reject non-packed int32_data-stored tensors whose payload is too small.

        BOOL, INT8, UINT8, INT16, UINT16, FLOAT16, BFLOAT16, and FLOAT8* types are
        stored one element per int32_data entry (they are not bit-packed), unlike
        INT4/UINT4/FLOAT4E2M1. Regression test for a checker/runtime discrepancy
        where check_model() incorrectly accepted these types using the packed
        ceil(nelem/8) formula instead of requiring nelem entries.
        """
        for dtype in (
            TensorProto.BOOL,
            TensorProto.INT8,
            TensorProto.UINT8,
            TensorProto.INT16,
            TensorProto.UINT16,
            TensorProto.FLOAT16,
            TensorProto.BFLOAT16,
            TensorProto.FLOAT8E4M3FN,
            TensorProto.FLOAT8E4M3FNUZ,
            TensorProto.FLOAT8E5M2,
            TensorProto.FLOAT8E5M2FNUZ,
            TensorProto.FLOAT8E8M0,
        ):
            tensor = TensorProto()
            tensor.data_type = dtype
            tensor.dims.extend([32])
            tensor.name = "t"
            # Only 4 int32_data entries; the packed formula ceil(32/8) = 4 would
            # incorrectly accept this, but 32 entries (one per element) are needed.
            tensor.int32_data.extend([0] * 4)
            with pytest.raises(checker.ValidationError):
                checker.check_tensor(tensor)
            # Exactly enough (unpacked) int32 values must pass.
            tensor2 = TensorProto()
            tensor2.data_type = dtype
            tensor2.dims.extend([32])
            tensor2.name = "t"
            tensor2.int32_data.extend([0] * 32)
            checker.check_tensor(tensor2)

    def test_check_tensor_packed_subbyte_zero_elems(self) -> None:
        """Zero-element packed tensors with empty payload must be valid."""
        for dtype in (
            TensorProto.INT4,
            TensorProto.UINT4,
            TensorProto.FLOAT4E2M1,
            TensorProto.INT2,
            TensorProto.UINT2,
        ):
            tensor = TensorProto()
            tensor.data_type = dtype
            tensor.dims.extend([0])
            tensor.name = "t"
            checker.check_tensor(tensor)

    def test_check_tensor_float_double_data_too_small(self) -> None:
        """Reject FLOAT/DOUBLE tensors whose value field has too few entries."""
        tensor = TensorProto()
        tensor.data_type = TensorProto.FLOAT
        tensor.dims.extend([4])
        tensor.name = "t"
        tensor.float_data.extend([0.0] * 3)  # 1 short
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)
        tensor.float_data.append(0.0)
        checker.check_tensor(tensor)

        tensor = TensorProto()
        tensor.data_type = TensorProto.DOUBLE
        tensor.dims.extend([4])
        tensor.name = "t"
        tensor.double_data.extend([0.0] * 3)  # 1 short
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)
        tensor.double_data.append(0.0)
        checker.check_tensor(tensor)

    @pytest.mark.parametrize(
        ("dtype", "min_ir_version"),
        (
            (TensorProto.BFLOAT16, 4),
            (TensorProto.FLOAT8E4M3FN, 9),
            (TensorProto.FLOAT8E4M3FNUZ, 9),
            (TensorProto.FLOAT8E5M2, 9),
            (TensorProto.FLOAT8E5M2FNUZ, 9),
            (TensorProto.UINT4, 10),
            (TensorProto.INT4, 10),
            (TensorProto.FLOAT4E2M1, 11),
            (TensorProto.FLOAT8E8M0, 12),
            (TensorProto.UINT2, 13),
            (TensorProto.INT2, 13),
            (TensorProto.FLOAT6E2M3, 14),
            (TensorProto.FLOAT6E3M2, 14),
        ),
    )
    def test_check_data_type_requires_ir_version(
        self, dtype: int, min_ir_version: int
    ) -> None:
        """Data types must not be used with an IR version older than the one that introduced them."""
        ctx = checker.C.CheckerContext()
        ctx.opset_imports = {"": onnx.defs.onnx_opset_version()}

        tensor = helper.make_tensor("t", dtype, [0], [])
        tensor_value_info = helper.make_tensor_value_info("x", dtype, [1])
        sequence_value_info = helper.make_value_info(
            "s",
            helper.make_sequence_type_proto(helper.make_tensor_type_proto(dtype, [1])),
        )

        ctx.ir_version = min_ir_version - 1
        match = f"requires IR version >= {min_ir_version}"
        with pytest.raises(checker.ValidationError, match=match):
            checker.check_tensor(tensor, ctx)
        with pytest.raises(checker.ValidationError, match=match):
            checker.check_value_info(tensor_value_info, ctx)
        with pytest.raises(checker.ValidationError, match=match):
            checker.check_value_info(sequence_value_info, ctx)

        ctx.ir_version = min_ir_version
        checker.check_tensor(tensor, ctx)
        checker.check_value_info(tensor_value_info, ctx)
        checker.check_value_info(sequence_value_info, ctx)

    def test_check_model_data_type_requires_ir_version(self) -> None:
        """check_model rejects an initializer whose data type is newer than the model's ir_version."""
        graph = helper.make_graph(
            [helper.make_node("Identity", ["w"], ["y"])],
            "g",
            [],
            [helper.make_tensor_value_info("y", TensorProto.INT4, [2])],
            [helper.make_tensor("w", TensorProto.INT4, [2], [1, -1])],
        )
        # INT4 was introduced in IR version 10.
        model = helper.make_model(
            graph, ir_version=9, opset_imports=[helper.make_opsetid("", 19)]
        )
        with pytest.raises(checker.ValidationError, match="int4"):
            checker.check_model(model)

        model.ir_version = 10
        model.opset_import[0].version = 21
        checker.check_model(model)

    @pytest.mark.parametrize(
        "location",
        ["function_value_info", "function_default_attribute", "graph_value_info"],
    )
    def test_check_model_annotation_data_type_requires_ir_version(
        self, location: str
    ) -> None:
        """Data types in function value_info, function attribute defaults and graph value_info are checked too."""
        # FLOAT4E2M1 was introduced in IR version 11.
        dtype = TensorProto.FLOAT4E2M1
        function_value_info = []
        attribute_protos = []
        graph_value_info = []
        if location == "function_value_info":
            function_value_info = [helper.make_tensor_value_info("fx", dtype, [1])]
        elif location == "function_default_attribute":
            attribute_protos = [
                helper.make_attribute("value", helper.make_tensor("v", dtype, [0], []))
            ]
        else:
            graph_value_info = [helper.make_tensor_value_info("y", dtype, [1])]

        function = helper.make_function(
            "local",
            "f",
            ["fx"],
            ["fy"],
            [helper.make_node("Identity", ["fx"], ["fy"])],
            [helper.make_opsetid("", 21)],
            attribute_protos=attribute_protos,
            value_info=function_value_info,
        )
        graph = helper.make_graph(
            [helper.make_node("f", ["x"], ["y"], domain="local")],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
            value_info=graph_value_info,
        )
        model = helper.make_model(
            graph,
            ir_version=10,
            opset_imports=[
                helper.make_opsetid("", 21),
                helper.make_opsetid("local", 1),
            ],
            functions=[function],
        )
        with pytest.raises(checker.ValidationError, match="requires IR version >= 11"):
            checker.check_model(model)

        model.ir_version = 11
        checker.check_model(model)

    def test_check_tensor_complex_data_too_small(self) -> None:
        """COMPLEX64/COMPLEX128 store 2 value-field entries (real, imag) per element."""
        tensor = TensorProto()
        tensor.data_type = TensorProto.COMPLEX64
        tensor.dims.extend([3])
        tensor.name = "t"
        tensor.float_data.extend([0.0] * 5)  # need 3 * 2 = 6
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)
        tensor.float_data.append(0.0)
        checker.check_tensor(tensor)

        tensor = TensorProto()
        tensor.data_type = TensorProto.COMPLEX128
        tensor.dims.extend([3])
        tensor.name = "t"
        tensor.double_data.extend([0.0] * 5)  # need 3 * 2 = 6
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)
        tensor.double_data.append(0.0)
        checker.check_tensor(tensor)

    def test_check_tensor_int64_uint64_data_too_small(self) -> None:
        """Reject INT64/UINT32/UINT64 tensors whose value field has too few entries."""
        tensor = TensorProto()
        tensor.data_type = TensorProto.INT64
        tensor.dims.extend([4])
        tensor.name = "t"
        tensor.int64_data.extend([0] * 3)  # 1 short
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)
        tensor.int64_data.append(0)
        checker.check_tensor(tensor)

        for dtype in (TensorProto.UINT32, TensorProto.UINT64):
            tensor = TensorProto()
            tensor.data_type = dtype
            tensor.dims.extend([4])
            tensor.name = "t"
            tensor.uint64_data.extend([0] * 3)  # 1 short
            with pytest.raises(checker.ValidationError):
                checker.check_tensor(tensor)
            tensor.uint64_data.append(0)
            checker.check_tensor(tensor)

    def test_check_tensor_string_data_too_small(self) -> None:
        """Reject STRING tensors whose string_data has too few entries."""
        tensor = TensorProto()
        tensor.data_type = TensorProto.STRING
        tensor.dims.extend([4])
        tensor.name = "t"
        tensor.string_data.extend([b"a", b"b", b"c"])  # 1 short
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)
        tensor.string_data.append(b"d")
        checker.check_tensor(tensor)

    def test_check_tensor_raw_data_regular_types_too_small(self) -> None:
        """Reject raw_data payloads too small for regular (non-packed) types."""
        # FLOAT: 4 bytes/element; 4 elements need 16 bytes.
        tensor = TensorProto()
        tensor.data_type = TensorProto.FLOAT
        tensor.dims.extend([4])
        tensor.name = "t"
        tensor.raw_data = b"\x00" * 15  # 1 byte short
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)
        tensor.raw_data = b"\x00" * 16
        checker.check_tensor(tensor)

        # INT64: 8 bytes/element; 4 elements need 32 bytes.
        tensor = TensorProto()
        tensor.data_type = TensorProto.INT64
        tensor.dims.extend([4])
        tensor.name = "t"
        tensor.raw_data = b"\x00" * 31  # 1 byte short
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)
        tensor.raw_data = b"\x00" * 32
        checker.check_tensor(tensor)

        # COMPLEX128: 16 bytes/element; 2 elements need 32 bytes.
        tensor = TensorProto()
        tensor.data_type = TensorProto.COMPLEX128
        tensor.dims.extend([2])
        tensor.name = "t"
        tensor.raw_data = b"\x00" * 31  # 1 byte short
        with pytest.raises(checker.ValidationError):
            checker.check_tensor(tensor)
        tensor.raw_data = b"\x00" * 32
        checker.check_tensor(tensor)

    def test_convtranspose_input_channels_must_be_divisible_by_group(self):
        node = helper.make_node("ConvTranspose", ["X", "W"], ["Y"], group=3)
        graph = helper.make_graph(
            [node],
            "test",
            [
                helper.make_tensor_value_info(
                    "X", TensorProto.FLOAT, ["N", 32, 14, 14]
                ),
                helper.make_tensor_value_info("W", TensorProto.FLOAT, [32, 64, 3, 3]),
            ],
            [
                helper.make_tensor_value_info(
                    "Y", TensorProto.FLOAT, ["N", None, None, None]
                )
            ],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=7
        )

        with pytest.raises(
            shape_inference.InferenceError,
            match=r"Input channels C must be divisible by group for ConvTranspose",
        ):
            checker.check_model(model, full_check=True)


class TestSummarizeOperators:
    @staticmethod
    def kinds(
        summary: checker.OperatorSummary,
    ) -> dict[tuple[str, str], tuple[checker.OperatorKind, int | None, int]]:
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
        summary = checker.summarize_operators(model)
        assert self.kinds(summary) == {
            ("", "Identity"): (checker.OperatorKind.STANDARD, 21, 1),
            ("", "Relu"): (checker.OperatorKind.STANDARD, 21, 2),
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
        ml_kind = (
            checker.OperatorKind.STANDARD
            if ml_schema_available
            else checker.OperatorKind.UNKNOWN
        )
        summary = checker.summarize_operators(model)
        # "ai.onnx" and "" both name the default domain.
        assert self.kinds(summary) == {
            ("", "Relu"): (checker.OperatorKind.STANDARD, 21, 1),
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
        summary = checker.summarize_operators(model)
        assert self.kinds(summary) == {
            ("", "Relu"): (checker.OperatorKind.STANDARD, 21, 1),
            ("com.example", "MyOp"): (checker.OperatorKind.UNKNOWN, 1, 1),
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
            summary = checker.summarize_operators(model)
        finally:
            onnx.defs.deregister_schema("MyOp", 1, "com.example")
        assert self.kinds(summary) == {
            ("com.example", "MyOp"): (checker.OperatorKind.CUSTOM, 1, 1),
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
        summary = checker.summarize_operators(model)
        assert self.kinds(summary) == {
            ("ai.onnx.preview.training", "Adagrad"): (
                checker.OperatorKind.PREVIEW,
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
        summary = checker.summarize_operators(model)
        assert self.kinds(summary) == {
            ("com.example", "Relu"): (checker.OperatorKind.UNKNOWN, None, 1),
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
        summary = checker.summarize_operators(model)
        assert self.kinds(summary) == {
            ("", "If"): (checker.OperatorKind.STANDARD, 21, 1),
            ("", "Relu"): (checker.OperatorKind.STANDARD, 21, 1),
            ("com.example", "MyOp"): (checker.OperatorKind.UNKNOWN, 1, 1),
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
        summary = checker.summarize_operators(model)
        # A called function's body is listed once; uncalled functions are left out.
        assert self.kinds(summary) == {
            ("", "Relu"): (checker.OperatorKind.STANDARD, 21, 1),
            ("local", "f"): (checker.OperatorKind.FUNCTION, 1, 2),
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
        summary = checker.summarize_operators(model)
        assert self.kinds(summary) == {
            ("local", "f"): (checker.OperatorKind.UNKNOWN, None, 1),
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
        summary = checker.summarize_operators(model)
        # Nodes in a function resolve against the function's opset imports.
        assert self.kinds(summary) == {
            ("com.example", "MyOp"): (checker.OperatorKind.UNKNOWN, 2, 1),
            ("local", "f"): (checker.OperatorKind.FUNCTION, 1, 1),
            ("local", "g"): (checker.OperatorKind.UNKNOWN, None, 1),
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
        summary = checker.summarize_operators(model)
        assert self.kinds(summary) == {
            ("local", "f"): (checker.OperatorKind.FUNCTION, 1, 2),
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
        summary = checker.summarize_operators(model)
        assert [(op.domain, op.op_type) for op in summary.operators] == [
            ("", "Identity"),
            ("", "Relu"),
            ("com.example", "A"),
            ("com.example", "B"),
        ]


_IDENTITY_MODEL = """
<ir_version: 10, opset_import: ["" : 21]>
agraph (float[2] x) => (float[2] y) {
    y = Identity(x)
}
"""


def _model_without_graph_name() -> ModelProto:
    model = onnx.parser.parse_model(_IDENTITY_MODEL)
    model.graph.name = ""
    return model


def _model_with_untyped_initializer() -> ModelProto:
    model = onnx.parser.parse_model(_IDENTITY_MODEL)
    model.graph.initializer.add(name="w")
    return model


def _model_with_ir_version(ir_version: int) -> ModelProto:
    model = onnx.parser.parse_model(_IDENTITY_MODEL)
    model.ir_version = ir_version
    return model


def _model_with_duplicate_metadata_key() -> ModelProto:
    model = onnx.parser.parse_model(_IDENTITY_MODEL)
    helper.set_model_props(model, {"key": "a"})
    model.metadata_props.add(key="key", value="b")
    return model


def _model_with_duplicate_attribute() -> ModelProto:
    model = onnx.parser.parse_model(_IDENTITY_MODEL)
    for _ in range(2):
        model.graph.node[0].attribute.append(helper.make_attribute("alpha", 1.0))
    return model


def _model_with_duplicate_initializer() -> ModelProto:
    model = onnx.parser.parse_model(_IDENTITY_MODEL)
    for _ in range(2):
        model.graph.initializer.append(
            numpy_helper.from_array(np.zeros(2, dtype=np.float32), "w")
        )
    return model


def _model_with_initializer_and_sparse_initializer_of_same_name() -> ModelProto:
    model = onnx.parser.parse_model(_IDENTITY_MODEL)
    model.graph.initializer.append(
        numpy_helper.from_array(np.zeros(2, dtype=np.float32), "w")
    )
    model.graph.sparse_initializer.append(
        helper.make_sparse_tensor(
            numpy_helper.from_array(np.ones(1, dtype=np.float32), "w"),
            numpy_helper.from_array(np.zeros(1, dtype=np.int64), "w_indices"),
            [2],
        )
    )
    return model


def _model_without_opset_import() -> ModelProto:
    model = onnx.parser.parse_model(_IDENTITY_MODEL)
    del model.opset_import[:]
    return model


def _model_with_newer_data_type() -> ModelProto:
    value = helper.make_tensor_value_info("x", TensorProto.FLOAT4E2M1, [2])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "g",
        [value],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT4E2M1, [2])],
    )
    return helper.make_model(
        graph, ir_version=10, opset_imports=[helper.make_opsetid("", 21)]
    )


class TestValidationErrorCode:
    @pytest.mark.parametrize(
        ("model_text", "code"),
        [
            (
                """
                <ir_version: 10, opset_import: ["" : 21]>
                agraph (float[2] x) => (float[2] z) {
                    z = Identity(y)
                    y = Identity(x)
                }
                """,
                "input-not-defined",
            ),
            (
                """
                <ir_version: 10, opset_import: ["" : 21]>
                agraph (float[2] x) => (float[2] y) {
                    y = Identity(x)
                    y = Identity(x)
                }
                """,
                "not-ssa",
            ),
            (
                """
                <ir_version: 10, opset_import: ["" : 21]>
                agraph (float[2] x) => (float[2] y) {
                    y = NoSuchOp(x)
                }
                """,
                "operator-not-registered",
            ),
            (
                """
                <ir_version: 10, opset_import: ["" : 21]>
                agraph (float[2] x) => (float[2] y) {
                    y = custom.Op(x)
                }
                """,
                "opset-import-missing",
            ),
            (
                """
                <ir_version: 10, opset_import: ["" : 21]>
                agraph (float[2] x) => (float[2] y) {
                    y = Add(x)
                }
                """,
                "node-schema-mismatch",
            ),
            (
                """
                <ir_version: 5, opset_import: ["" : 10]>
                agraph (float[1, 1, 2, 2] x, float[4] s) => (float[1, 1, 4, 4] y) {
                    y = Upsample(x, s)
                }
                """,
                "operator-deprecated",
            ),
            (
                """
                <ir_version: 10, opset_import: ["" : 21]>
                agraph (float[2] x) => (float[2] z) {
                    y = Identity(x)
                }
                """,
                "graph-output-not-produced",
            ),
            (
                """
                <ir_version: 10, opset_import: ["" : 21]>
                agraph (bool cond, float[2] x) => (float[2] y) {
                    y = If(cond) <
                        then_branch = g1 () => (float[2] t) { t = NoSuchOp(x) },
                        else_branch = g2 () => (float[2] e) { e = Identity(x) }
                    >
                }
                """,
                "operator-not-registered",
            ),
            (
                """
                <ir_version: 10, opset_import: ["" : 21, "local" : 1]>
                agraph (float[2] x) => (float[2] y) {
                    y = local.f(x)
                }
                <domain: "local", opset_import: ["" : 21]>
                f (a) => (b) {
                    b = Identity(c)
                    c = Identity(a)
                }
                """,
                "input-not-defined",
            ),
            (
                """
                <ir_version: 10, opset_import: ["" : 21]>
                agraph (float[2] x) => (float[2] y) {
                    y = Identity(typo)
                }
                """,
                "input-not-defined",
            ),
            (
                """
                <ir_version: 10, opset_import: ["" : 21, "local" : 1]>
                agraph (float[2] x) => (float[2] y) {
                    y = local.f(x)
                }
                <domain: "local", opset_import: ["" : 21]>
                f (a) => (b) {
                    b = custom.Op(a)
                }
                """,
                "opset-import-missing",
            ),
        ],
        ids=[
            "input_not_defined",
            "not_ssa",
            "operator_not_registered",
            "opset_import_missing",
            "node_schema_mismatch",
            "operator_deprecated",
            "graph_output_not_produced",
            "in_subgraph",
            "in_function",
            "input_never_defined",
            "opset_import_missing_in_function",
        ],
    )
    def test_parsed_model(self, model_text: str, code: str) -> None:
        model = onnx.parser.parse_model(model_text)
        with pytest.raises(checker.ValidationError) as excinfo:
            checker.check_model(model)
        assert excinfo.value.code == code

    @pytest.mark.parametrize(
        ("make_model", "code"),
        [
            (lambda: _model_with_ir_version(0), "ir-version-missing"),
            (lambda: _model_with_ir_version(-1), "ir-version-invalid"),
            (lambda: _model_with_ir_version(-(2**63)), "ir-version-invalid"),
            (
                lambda: _model_with_ir_version(onnx.IR_VERSION + 1),
                "ir-version-unsupported",
            ),
            (_model_with_duplicate_metadata_key, "metadata-props-duplicate-key"),
            (_model_without_opset_import, "opset-import-missing"),
            (_model_without_graph_name, "required-field-empty"),
            (_model_with_untyped_initializer, "required-field-missing"),
            (_model_with_newer_data_type, "data-type-requires-newer-ir-version"),
            (_model_with_duplicate_attribute, "node-schema-mismatch"),
            (_model_with_duplicate_initializer, "not-ssa"),
            (_model_with_initializer_and_sparse_initializer_of_same_name, "not-ssa"),
        ],
        ids=[
            "ir_version_missing",
            "ir_version_negative",
            "ir_version_int64_min",
            "ir_version_unsupported",
            "metadata_props_duplicate_key",
            "no_opset_import",
            "graph_name_empty",
            "initializer_data_type_missing",
            "data_type_requires_newer_ir_version",
            "duplicate_attribute",
            "duplicate_initializer",
            "initializer_and_sparse_initializer_of_same_name",
        ],
    )
    def test_built_model(self, make_model: Callable[[], ModelProto], code: str) -> None:
        with pytest.raises(checker.ValidationError) as excinfo:
            checker.check_model(make_model())
        assert excinfo.value.code == code

    @pytest.mark.parametrize(
        ("ir_version", "code"),
        [
            (0, "ir-version-missing"),
            (-1, "ir-version-invalid"),
            (-(2**63), "ir-version-invalid"),
        ],
    )
    def test_ir_version_not_positive_from_path(
        self, ir_version: int, code: str, tmp_path: Path
    ) -> None:
        model_path = tmp_path / "model.onnx"
        onnx.save(_model_with_ir_version(ir_version), model_path)
        with pytest.raises(checker.ValidationError) as excinfo:
            checker.check_model(model_path)
        assert excinfo.value.code == code

    @pytest.mark.parametrize("ir_version", [3, onnx.IR_VERSION])
    def test_ir_version_valid(self, ir_version: int) -> None:
        checker.check_model(_model_with_ir_version(ir_version), full_check=True)

    @pytest.mark.parametrize(
        ("external_data", "file_contents", "code"),
        [
            ({"location": "w.bin"}, None, "external-data-file-missing"),
            ({"location": "../w.bin"}, b"\x00" * 8, "external-data-location-invalid"),
            ({"location": "subdir"}, None, "external-data-location-invalid"),
            (
                {"location": "w.bin", "offset": "abc"},
                b"\x00" * 8,
                "external-data-entry-invalid",
            ),
            (
                {"location": "w.bin", "offset": "100"},
                b"\x00" * 8,
                "external-data-out-of-range",
            ),
            ({"location": "w.bin"}, b"\x00" * 4, "external-data-out-of-range"),
        ],
        ids=[
            "file_missing",
            "outside_model_directory",
            "directory",
            "offset_not_an_integer",
            "offset_past_end",
            "file_too_small",
        ],
    )
    def test_external_data(
        self,
        tmp_path: Path,
        external_data: dict[str, str],
        file_contents: bytes | None,
        code: str,
    ) -> None:
        (tmp_path / "subdir").mkdir()
        if file_contents is not None:
            (tmp_path / "w.bin").write_bytes(file_contents)
        model = onnx.parser.parse_model(_IDENTITY_MODEL)
        tensor = numpy_helper.from_array(np.zeros(2, dtype=np.float32), "w")
        tensor.ClearField("raw_data")
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in external_data.items():
            tensor.external_data.add(key=key, value=value)
        model.graph.initializer.append(tensor)
        model_path = tmp_path / "model.onnx"
        model_path.write_bytes(model.SerializeToString())
        with pytest.raises(checker.ValidationError) as excinfo:
            checker.check_model(model_path)
        assert excinfo.value.code == code

    def test_message_is_unchanged(self) -> None:
        model = onnx.parser.parse_model(_IDENTITY_MODEL)
        model.ir_version = 0
        with pytest.raises(
            checker.ValidationError,
            match=r"^The model does not have an ir_version set properly\.$",
        ):
            checker.check_model(model)

    def test_check_tensor(self) -> None:
        with pytest.raises(checker.ValidationError) as excinfo:
            checker.check_tensor(TensorProto(name="t"))
        assert excinfo.value.code == "required-field-missing"

    def test_rule_without_code(self) -> None:
        model = onnx.parser.parse_model(_IDENTITY_MODEL)
        model.ir_version = 2
        with pytest.raises(checker.ValidationError) as excinfo:
            checker.check_model(model)
        assert excinfo.value.code is None

    def test_raised_from_python(self) -> None:
        assert checker.ValidationError("message").code is None

    def test_infer_node_outputs(self) -> None:
        # Shape inference verifies the node against its schema the same way.
        with pytest.raises(checker.ValidationError) as excinfo:
            shape_inference.infer_node_outputs(
                onnx.defs.get_schema("Add", 21),
                helper.make_node("Add", ["x"], ["y"]),
                {"x": helper.make_tensor_type_proto(TensorProto.FLOAT, [2])},
            )
        assert excinfo.value.code == "node-schema-mismatch"


class TestCheckerUtf8Validation:
    @pytest.mark.parametrize(
        "corrupt_bytes",
        [
            b"os\xf3-fuzz",  # Invalid lead byte / truncated sequence
            b"os\x80-fuzz",  # Stray continuation byte
            b"o\xc0\xaf-fuzz",  # Overlong 2-byte encoding
            b"o\xe0\x80\xaf-fuzz",  # Overlong 3-byte encoding
            b"o\xed\xa0\x80fuzz",  # UTF-16 surrogate half
            b"o\xf0\x80\x80\xafz",  # Overlong 4-byte encoding
            b"o\xf4\x90\x80\x80z",  # Beyond U+10FFFF
        ],
    )
    def test_rejects_invalid_utf8_string_field(self, corrupt_bytes: bytes) -> None:
        model = onnx.parser.parse_model(_IDENTITY_MODEL)
        placeholder = "A" * len(corrupt_bytes)
        model.producer_name = placeholder
        raw = model.SerializeToString()
        corrupted = raw.replace(placeholder.encode("ascii"), corrupt_bytes, 1)
        assert corrupted != raw
        with pytest.raises(checker.ValidationError, match="invalid UTF-8"):
            checker.check_model(corrupted)

    def test_rejects_invalid_utf8_nested_field(self) -> None:
        model = onnx.parser.parse_model(_IDENTITY_MODEL)
        placeholder = "BADGRAPH"
        model.graph.name = placeholder
        raw = model.SerializeToString()
        corrupted = raw.replace(placeholder.encode("ascii"), b"BAD\xffRAPH", 1)
        with pytest.raises(checker.ValidationError, match=r"model\.graph\.name"):
            checker.check_model(corrupted)

    def test_rejects_invalid_utf8_repeated_string_field(self) -> None:
        model = onnx.parser.parse_model(_IDENTITY_MODEL)
        placeholder = "BADINPUT"
        model.graph.node[0].input[0] = placeholder
        raw = model.SerializeToString()
        corrupted = raw.replace(placeholder.encode("ascii"), b"BAD\x80NPUT", 1)
        with pytest.raises(checker.ValidationError, match=r"model\.graph\.node\.input"):
            checker.check_model(corrupted)

    def test_accepts_valid_utf8_and_bytes_fields(self) -> None:
        model = onnx.parser.parse_model(_IDENTITY_MODEL)
        model.producer_name = "模型-producer"
        model.graph.initializer.append(
            helper.make_tensor("raw_str", TensorProto.STRING, [1], [b"\xff\xfe"])
        )
        checker.check_model(model)
