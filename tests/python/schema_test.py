# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import ml_dtypes
import numpy as np
import pytest

import onnx
from onnx import AttributeProto, TensorProto, defs, helper, inliner
from onnx.backend.test.case.node import function_expand_helper, function_testcase_helper
from onnx.reference import ReferenceEvaluator

MOD_OPSET_13 = 13
MOD_OPSET_28 = 28
MVN_OPSET_9 = 9
MVN_LEGACY_OPSET = 13
MVN_OPSET_28 = 28

if TYPE_CHECKING:
    from collections.abc import Sequence

# Static function bodies of MeanVarianceNormalization-9 and -13 before #8920.
_MVN_OLD_BODY_REDUCE_MEAN_ATTRIBUTE = """{
    Exponent = Constant <value = float {2.0}>()
    Epsilon = Constant <value = float {1e-9}>()
    X_RM = ReduceMean <axes : ints = @axes> (X)
    EX_squared = Pow (X_RM, Exponent)
    X_squared = Pow (X, Exponent)
    E_Xsquared = ReduceMean <axes : ints = @axes> (X_squared)
    Variance = Sub (E_Xsquared, EX_squared)
    STD = Sqrt (Variance)
    X_variance = Sub (X, X_RM)
    Processed_STD = Add (STD, Epsilon)
    Y = Div (X_variance, Processed_STD)
}"""
_MVN_OLD_BODY_REDUCE_MEAN_INPUT = """{
    Exponent = Constant <value = float {2.0}>()
    Epsilon = Constant <value = float {1e-9}>()
    axes = Constant <value_ints: ints = @axes>()
    X_RM = ReduceMean (X, axes)
    EX_squared = Pow (X_RM, Exponent)
    X_squared = Pow (X, Exponent)
    E_Xsquared = ReduceMean (X_squared, axes)
    Variance = Sub (E_Xsquared, EX_squared)
    STD = Sqrt (Variance)
    X_variance = Sub (X, X_RM)
    Processed_STD = Add (STD, Epsilon)
    Y = Div (X_variance, Processed_STD)
}"""

# (rtol, atol) for comparing the function body with NumPy.
_MVN_TOLERANCE = {
    TensorProto.FLOAT: (1e-5, 1e-5),
    TensorProto.DOUBLE: (1e-12, 1e-12),
    TensorProto.FLOAT16: (1e-3, 4e-3),
    TensorProto.BFLOAT16: (1e-2, 4e-2),
}


def _mvn_model(opset: int, elem_type: int, axes: list[int] | None) -> onnx.ModelProto:
    attributes = {} if axes is None else {"axes": axes}
    node = helper.make_node("MeanVarianceNormalization", ["X"], ["Y"], **attributes)
    graph = helper.make_graph(
        [node],
        "mvn",
        [helper.make_tensor_value_info("X", elem_type, [2, 3, 4, 5])],
        [helper.make_tensor_value_info("Y", elem_type, [2, 3, 4, 5])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


def _mvn_older_opset_versions(x: np.ndarray, axes: list[int] | None) -> np.ndarray:
    """MeanVarianceNormalization-9 and -13; float16 and bfloat16 computed in float."""
    compute_x = (
        x.astype(np.float32)
        if x.dtype in (np.dtype(np.float16), np.dtype(ml_dtypes.bfloat16))
        else x
    )
    reduce_axes = tuple(axes) if axes is not None else (0, 2, 3)
    mean = np.mean(compute_x, axis=reduce_axes, keepdims=True)
    variance = np.mean(
        np.square(compute_x), axis=reduce_axes, keepdims=True
    ) - np.square(mean)
    epsilon = np.asarray(np.float32(1e-9), dtype=compute_x.dtype)
    return ((compute_x - mean) / (np.sqrt(variance) + epsilon)).astype(x.dtype)


class TestSchema:
    @staticmethod
    def _tensor_type_proto(elem_type: int) -> onnx.TypeProto:
        type_proto = onnx.TypeProto()
        type_proto.tensor_type.elem_type = elem_type
        return type_proto

    def test_get_schema(self) -> None:
        relu_schema = defs.get_schema("Relu")
        assert (
            relu_schema.node_determinism == defs.OpSchema.NodeDeterminism.Deterministic
        )

    def test_attr_default_value(self) -> None:
        v = defs.get_schema("BatchNormalization").attributes["epsilon"].default_value
        assert type(v) is onnx.AttributeProto
        assert v.type == onnx.AttributeProto.FLOAT

    def test_mean_variance_normalization_opset29_schema(self) -> None:
        opset = 29
        schema = defs.get_schema("MeanVarianceNormalization", opset)
        old_schema = defs.get_schema("MeanVarianceNormalization", opset - 1)

        assert schema.since_version == opset
        assert schema.attributes["epsilon"].default_value.f == pytest.approx(1e-9)
        assert tuple(schema.attributes["axes"].default_value.ints) == (0, 2, 3)
        assert schema.has_context_dependent_function
        assert schema.node_determinism == defs.OpSchema.NodeDeterminism.Deterministic
        assert "epsilon" not in old_schema.attributes

        node = helper.make_node(
            "MeanVarianceNormalization",
            ["X"],
            ["Y"],
            axes=[1, -1],
            epsilon=1e-5,
        )
        function_proto = onnx.FunctionProto()
        function_proto.ParseFromString(
            schema.get_context_dependent_function(
                node.SerializeToString(),
                [self._tensor_type_proto(TensorProto.DOUBLE).SerializeToString()],
            )
        )
        casts = {
            output: helper.get_attribute_value(n.attribute[0])
            for n in function_proto.node
            if n.op_type == "Cast"
            for output in n.output
        }
        assert casts == {
            "XCompute": TensorProto.DOUBLE,
            "Exponent": TensorProto.DOUBLE,
            "Epsilon": TensorProto.DOUBLE,
            "Y": TensorProto.DOUBLE,
        }
        epsilon_constant = next(
            n
            for n in function_proto.node
            if "EpsilonFloat" in n.output and n.op_type == "Constant"
        )
        assert epsilon_constant.attribute[0].ref_attr_name == "epsilon"

        linked_epsilon = helper.make_attribute_ref(
            "epsilon", AttributeProto.FLOAT, ref_attr_name="outer_epsilon"
        )
        linked_node = helper.make_node(
            "MeanVarianceNormalization", ["X"], ["Y"], axes=[0]
        )
        linked_node.attribute.append(linked_epsilon)
        linked_function = onnx.FunctionProto()
        linked_function.ParseFromString(
            schema.get_context_dependent_function(
                linked_node.SerializeToString(),
                [self._tensor_type_proto(TensorProto.FLOAT).SerializeToString()],
            )
        )
        linked_constant = next(
            n
            for n in linked_function.node
            if "EpsilonFloat" in n.output and n.op_type == "Constant"
        )
        assert linked_constant.attribute[0].ref_attr_name == "epsilon"

    @pytest.mark.parametrize("opset", [9, 13, 17, 18, 28])
    def test_mean_variance_normalization_older_opset_versions_schema(
        self, opset: int
    ) -> None:
        schema = defs.get_schema("MeanVarianceNormalization", opset)
        assert schema.since_version == (
            MVN_OPSET_9 if opset < MVN_LEGACY_OPSET else MVN_LEGACY_OPSET
        )
        # The function bodies are built for the input type (see #8920).
        assert not schema.has_function
        assert schema.has_context_dependent_function
        assert schema.node_determinism == defs.OpSchema.NodeDeterminism.Deterministic

    @pytest.mark.parametrize(
        ("schema_opset", "opset", "old_body"),
        [
            (9, 9, _MVN_OLD_BODY_REDUCE_MEAN_ATTRIBUTE),
            (13, 13, _MVN_OLD_BODY_REDUCE_MEAN_ATTRIBUTE),
            (28, 18, _MVN_OLD_BODY_REDUCE_MEAN_INPUT),
        ],
    )
    @pytest.mark.parametrize("set_axes", [True, False])
    def test_mean_variance_normalization_older_opset_versions_float_body(
        self, schema_opset: int, opset: int, old_body: str, set_axes: bool
    ) -> None:
        # For float inputs, the body is the static body of earlier releases. If the
        # node omits `axes`, the body uses the schema default instead of `@axes`.
        schema = defs.get_schema("MeanVarianceNormalization", schema_opset)
        node = helper.make_node("MeanVarianceNormalization", ["X"], ["Y"])
        if set_axes:
            node.attribute.append(helper.make_attribute("axes", [0, 2, 3]))
        else:
            old_body = old_body.replace("ints = @axes", "ints = [0, 2, 3]")
        function = onnx.FunctionProto.FromString(
            schema.get_context_dependent_function_with_opset_version(
                opset,
                node.SerializeToString(),
                [self._tensor_type_proto(TensorProto.FLOAT).SerializeToString()],
            )
        )
        expected = onnx.parser.parse_function(
            f'<domain: "", opset_import: ["" : {opset}]>\n'
            f"MeanVarianceNormalization <axes> (X) => (Y)\n{old_body}"
        )
        assert [onnx.printer.to_text(n) for n in function.node] == [
            onnx.printer.to_text(n) for n in expected.node
        ]
        assert function.opset_import[0].version == opset

    @pytest.mark.parametrize("opset", [9, 13, 17, 18, 28])
    @pytest.mark.parametrize(
        "elem_type",
        [
            TensorProto.FLOAT,
            TensorProto.FLOAT16,
            TensorProto.BFLOAT16,
            TensorProto.DOUBLE,
        ],
    )
    @pytest.mark.parametrize("axes", [None, [0, 2, 3], [1, -1]])
    def test_mean_variance_normalization_older_opset_versions(
        self, opset: int, elem_type: int, axes: list[int] | None
    ) -> None:
        if opset < MVN_LEGACY_OPSET and elem_type == TensorProto.BFLOAT16:
            pytest.skip("MeanVarianceNormalization-9 does not support bfloat16")
        if opset < MVN_LEGACY_OPSET and axes is not None and min(axes) < 0:
            pytest.skip("ReduceMean-1 does not support negative axes")
        model = _mvn_model(opset, elem_type, axes)
        onnx.checker.check_model(model, full_check=True)
        inferred = onnx.shape_inference.infer_shapes(
            model, check_type=True, strict_mode=True
        )
        assert inferred.graph.output[0].type == model.graph.output[0].type

        # Inline the function body, then check and run the result.
        inlined = inliner.inline_selected_functions(
            model, [("", "MeanVarianceNormalization")], inline_schema_functions=True
        )
        assert all(n.op_type != "MeanVarianceNormalization" for n in inlined.graph.node)
        onnx.checker.check_model(inlined, full_check=True)

        dtype = helper.tensor_dtype_to_np_dtype(elem_type)
        x = (
            np.random.default_rng(8920).standard_normal((2, 3, 4, 5)).astype(np.float32)
            + 3
        ).astype(dtype)
        got = ReferenceEvaluator(inlined).run(None, {"X": x})[0]
        kernel = ReferenceEvaluator(model).run(None, {"X": x})[0]
        assert got.dtype == x.dtype
        assert got.shape == x.shape
        rtol, atol = _MVN_TOLERANCE[elem_type]
        np.testing.assert_allclose(
            got.astype(np.float64),
            _mvn_older_opset_versions(x, axes).astype(np.float64),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            got.astype(np.float64),
            kernel.astype(np.float64),
            rtol=rtol,
            atol=atol,
        )

    @pytest.mark.parametrize("opset", [9, 13])
    def test_mvn_invalid_default_axes(self, opset: int) -> None:
        model = _mvn_model(opset, TensorProto.FLOAT, None)
        for value in (model.graph.input[0], model.graph.output[0]):
            del value.type.tensor_type.shape.dim[2:]
        with pytest.raises(
            onnx.shape_inference.InferenceError, match="axis 2 is out of range"
        ):
            onnx.shape_inference.infer_shapes(model, strict_mode=True)

    @pytest.mark.parametrize("opset", [9, 13, 18, 28])
    @pytest.mark.parametrize("axis", [4, -5])
    def test_mvn_invalid_axis(self, opset: int, axis: int) -> None:
        model = _mvn_model(opset, TensorProto.FLOAT, [axis])
        with pytest.raises(
            onnx.shape_inference.InferenceError, match=f"axis {axis} is out of range"
        ):
            onnx.shape_inference.infer_shapes(model, strict_mode=True)

    @pytest.mark.parametrize("opset", [9, 13, 18, 28])
    @pytest.mark.parametrize("elem_type", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
    def test_mean_variance_normalization_older_opset_versions_constant_input(
        self, opset: int, elem_type: int
    ) -> None:
        # float16 and bfloat16 are computed in float, where epsilon (1e-9) is not 0.
        # In float16, it would be 0, and a constant input would give 0 / 0.
        if opset < MVN_LEGACY_OPSET and elem_type == TensorProto.BFLOAT16:
            pytest.skip("MeanVarianceNormalization-9 does not support bfloat16")
        model = _mvn_model(opset, elem_type, [0, 2, 3])
        inlined = inliner.inline_selected_functions(
            model, [("", "MeanVarianceNormalization")], inline_schema_functions=True
        )
        x = np.full((2, 3, 4, 5), 1.5, dtype=helper.tensor_dtype_to_np_dtype(elem_type))
        variants = [model, inlined]
        if opset == MVN_OPSET_28:
            variants.append(onnx.version_converter.convert_version(model, 29))
        for variant in variants:
            onnx.checker.check_model(variant, full_check=True)
            got = ReferenceEvaluator(variant).run(None, {"X": x})[0]
            assert got.dtype == x.dtype
            np.testing.assert_array_equal(got.astype(np.float32), 0)

    @pytest.mark.parametrize("elem_type", [TensorProto.FLOAT, TensorProto.FLOAT16])
    def test_mean_variance_normalization_opset29_inline_default_axes(
        self, elem_type: int
    ) -> None:
        # The inliner binds only the attributes set on the node, so the body must not
        # reference an omitted `axes`.
        model = _mvn_model(29, elem_type, None)
        inlined = inliner.inline_selected_functions(
            model, [("", "MeanVarianceNormalization")], inline_schema_functions=True
        )
        onnx.checker.check_model(inlined, full_check=True)
        x = (
            np.random.default_rng(29).standard_normal((2, 3, 4, 5)).astype(np.float32)
        ).astype(helper.tensor_dtype_to_np_dtype(elem_type))
        got = ReferenceEvaluator(inlined).run(None, {"X": x})[0]
        expected = ReferenceEvaluator(model).run(None, {"X": x})[0]
        np.testing.assert_allclose(
            got.astype(np.float64), expected.astype(np.float64), rtol=1e-3, atol=1e-3
        )

    @pytest.mark.parametrize(
        ("requested_opset", "body_opset"), [(13, 13), (18, 18), (29, 18)]
    )
    @pytest.mark.parametrize("axes", [[1, -1], []])
    @pytest.mark.parametrize("epsilon", [None, 1e-5])
    @pytest.mark.parametrize(
        ("elem_type", "dtype"),
        [
            (TensorProto.FLOAT16, np.float16),
            (TensorProto.BFLOAT16, ml_dtypes.bfloat16),
            (TensorProto.FLOAT, np.float32),
            (TensorProto.DOUBLE, np.float64),
        ],
    )
    def test_mean_variance_normalization_function_opsets(
        self, requested_opset, body_opset, axes, epsilon, elem_type, dtype
    ) -> None:
        schema = defs.get_schema("MeanVarianceNormalization", 29)
        node = helper.make_node("MeanVarianceNormalization", ["X"], ["Y"])
        node.attribute.append(
            helper.make_attribute("axes", axes, attr_type=AttributeProto.INTS)
        )
        if epsilon is not None:
            node.attribute.append(helper.make_attribute("epsilon", epsilon))
        function = onnx.FunctionProto()
        input_types = [
            helper.make_tensor_type_proto(elem_type, [2, 3, 4]).SerializeToString()
        ]
        if requested_opset == 29:
            function_bytes = schema.get_context_dependent_function(
                node.SerializeToString(), input_types
            )
        else:
            function_bytes = schema.get_context_dependent_function_with_opset_version(
                requested_opset,
                node.SerializeToString(),
                input_types,
            )
        function.ParseFromString(function_bytes)
        assert function.opset_import[0].version == requested_opset
        onnx.checker.check_function(function)
        reductions = [n for n in function.node if n.op_type == "ReduceMean"]
        assert len(reductions) == 2
        assert all(len(n.input) == (1 if body_opset == 13 else 2) for n in reductions)

        attributes: dict[str, list[int] | float] = {"axes": axes}
        if epsilon is not None:
            attributes["epsilon"] = epsilon
        x = np.arange(24, dtype=dtype).reshape(2, 3, 4)
        got = ReferenceEvaluator(function).run(None, {"X": x}, attributes=attributes)[0]
        compute_x = (
            x.astype(np.float32)
            if elem_type in (TensorProto.FLOAT16, TensorProto.BFLOAT16)
            else x
        )
        reduce_axes = tuple(axes) or None
        centered = compute_x - np.mean(compute_x, axis=reduce_axes, keepdims=True)
        variance = np.mean(np.square(centered), axis=reduce_axes, keepdims=True)
        effective_epsilon = np.asarray(
            np.float32(1e-9 if epsilon is None else epsilon), dtype=compute_x.dtype
        )
        expected = (centered / (np.sqrt(variance) + effective_epsilon)).astype(dtype)
        assert got.dtype == x.dtype
        np.testing.assert_allclose(
            got.astype(np.float64), expected.astype(np.float64), rtol=1e-5, atol=1e-6
        )

    def test_function_body(self) -> None:
        selu_schema = defs.get_schema("Selu")
        assert type(selu_schema.function_body) is onnx.FunctionProto
        assert (
            selu_schema.node_determinism == defs.OpSchema.NodeDeterminism.Deterministic
        )

    @pytest.mark.parametrize(
        ("kernel", "dilation", "expected"),
        [(2, 2**63 - 1, False), (2, 2**63 - 2, True), (1, 2**63 - 1, True)],
    )
    def test_causal_conv_with_state_function_kernel_boundary(
        self, kernel: int, dilation: int, expected: bool
    ) -> None:
        node = helper.make_node(
            "CausalConvWithState", ["X", "W"], ["Y", "S"], dilation=dilation
        )
        input_types = [
            helper.make_tensor_type_proto(TensorProto.FLOAT, [1, 1, 0]),
            helper.make_tensor_type_proto(TensorProto.FLOAT, [1, 1, kernel]),
        ]
        function = defs.get_schema(
            "CausalConvWithState", 29
        ).get_context_dependent_function(
            node.SerializeToString(), [t.SerializeToString() for t in input_types]
        )
        assert bool(function) == expected

    @pytest.mark.parametrize("op_version", [23, 24])
    @pytest.mark.parametrize(
        "elem_type",
        [TensorProto.BFLOAT16, TensorProto.FLOAT16, TensorProto.DOUBLE],
    )
    def test_attention_context_dependent_function_with_typed_causal_mask(
        self, op_version: int, elem_type: int
    ) -> None:
        schema = defs.get_schema("Attention", op_version)
        assert schema.has_context_dependent_function
        node = helper.make_node(
            "Attention",
            ["Q", "K", "V", "attn_mask"],
            ["Y"],
            is_causal=1,
            q_num_heads=2,
            kv_num_heads=2,
        )

        input_types = [self._tensor_type_proto(elem_type)] * 4
        function_proto = onnx.FunctionProto()
        function_proto.ParseFromString(
            schema.get_context_dependent_function(
                node.SerializeToString(),
                [input_type.SerializeToString() for input_type in input_types],
            )
        )

        assert any(
            n.op_type == "CastLike"
            and tuple(n.input) == ("MaskTriFloat", "AttnBias")
            and tuple(n.output) == ("MaskTri",)
            for n in function_proto.node
        )
        output_types = onnx.shape_inference.infer_function_output_types(
            function_proto, input_types, list(node.attribute)
        )
        assert output_types[0].tensor_type.elem_type == elem_type

    @pytest.mark.parametrize(
        "elem_type",
        [TensorProto.BFLOAT16, TensorProto.FLOAT16, TensorProto.DOUBLE],
    )
    def test_attention_context_dependent_function_with_typed_padding_mask(
        self, elem_type: int
    ) -> None:
        schema = defs.get_schema("Attention", 24)
        assert schema.has_context_dependent_function
        node = helper.make_node(
            "Attention",
            ["Q", "K", "V", "attn_mask", "", "", "nonpad_kv_seqlen"],
            ["Y"],
            q_num_heads=2,
            kv_num_heads=2,
        )

        input_types = [self._tensor_type_proto(elem_type)] * 4 + [
            self._tensor_type_proto(TensorProto.UNDEFINED),
            self._tensor_type_proto(TensorProto.UNDEFINED),
            self._tensor_type_proto(TensorProto.INT64),
        ]
        function_proto = onnx.FunctionProto()
        function_proto.ParseFromString(
            schema.get_context_dependent_function(
                node.SerializeToString(),
                [input_type.SerializeToString() for input_type in input_types],
            )
        )

        assert any(
            n.op_type == "CastLike"
            and tuple(n.input) == ("PaddingMask4DFloat", "AttnBiasCausalOrNot")
            and tuple(n.output) == ("PaddingMask4D",)
            for n in function_proto.node
        )
        output_types = onnx.shape_inference.infer_function_output_types(
            function_proto, input_types, list(node.attribute)
        )
        assert output_types[0].tensor_type.elem_type == elem_type

    @pytest.mark.parametrize(
        ("elem_type", "computes_in_float32"),
        [
            (TensorProto.BFLOAT16, True),
            (TensorProto.FLOAT16, True),
            (TensorProto.FLOAT, False),
            (TensorProto.DOUBLE, False),
        ],
    )
    @pytest.mark.parametrize("approximate", [None, "none", "tanh"])
    def test_geglu_context_dependent_function_compute_type(
        self, elem_type: int, computes_in_float32: bool, approximate: str | None
    ) -> None:
        schema = defs.get_schema("GeGLU", 29)
        assert schema.has_context_dependent_function
        node = helper.make_node("GeGLU", ["A", "B"], ["Y"])
        if approximate is not None:
            node.attribute.append(helper.make_attribute("approximate", approximate))

        input_types = [self._tensor_type_proto(elem_type)] * 2
        function_proto = onnx.FunctionProto()
        function_proto.ParseFromString(
            schema.get_context_dependent_function(
                node.SerializeToString(),
                [input_type.SerializeToString() for input_type in input_types],
            )
        )

        gelu = next(n for n in function_proto.node if n.op_type == "Gelu")
        assert gelu.attribute[0] == helper.make_attribute_ref(
            "approximate", AttributeProto.STRING
        )
        assert [n.op_type for n in function_proto.node] == (
            ["Cast", "Cast", "Gelu", "Mul", "Cast"]
            if computes_in_float32
            else ["Gelu", "Mul"]
        )
        output_types = onnx.shape_inference.infer_function_output_types(
            function_proto, input_types, list(node.attribute)
        )
        assert output_types[0].tensor_type.elem_type == elem_type

        expanded_tests, _ = function_testcase_helper(node, input_types, "geglu")
        expanded_nodes, opset_imports = expanded_tests[0]
        gelu = next(n for n in expanded_nodes if n.op_type == "Gelu")
        assert (
            helper.get_attribute_value(gelu.attribute[0])
            == (approximate or "none").encode()
        )
        graph = helper.make_graph(
            expanded_nodes,
            "g",
            [
                helper.make_tensor_value_info(name, elem_type, [2, 3])
                for name in ("A", "B")
            ],
            [helper.make_tensor_value_info("Y", elem_type, [2, 3])],
        )
        model = helper.make_model(graph, opset_imports=opset_imports)
        onnx.checker.check_model(model, full_check=True)
        dtype = helper.tensor_dtype_to_np_dtype(elem_type)
        feeds = {
            "A": np.array([[-4, -3, -1], [0, 1, 3]], dtype=dtype),
            "B": np.array([[2, -1, 3], [4, -2, 0.5]], dtype=dtype),
        }
        expected = ReferenceEvaluator(node).run(None, feeds)[0]
        actual = ReferenceEvaluator(model).run(None, feeds)[0]
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(
            actual.astype(np.float64), expected.astype(np.float64), rtol=1e-3
        )

    @pytest.mark.parametrize("elem_type", [TensorProto.FLOAT, TensorProto.FLOAT16])
    @pytest.mark.parametrize("approximate", ["none", "tanh"])
    def test_geglu_unresolved_approximate_reference(
        self, elem_type: int, approximate: str
    ) -> None:
        schema = defs.get_schema("GeGLU", 29)
        input_types = [self._tensor_type_proto(elem_type)] * 2
        serialized_types = [t.SerializeToString() for t in input_types]
        node = helper.make_node("GeGLU", ["A", "B"], ["Y"])
        node.attribute.append(
            helper.make_attribute_ref(
                "approximate", onnx.AttributeProto.STRING, ref_attr_name="approx"
            )
        )
        function_proto = onnx.FunctionProto.FromString(
            schema.get_context_dependent_function(
                node.SerializeToString(), serialized_types
            )
        )
        assert function_proto.node
        expanded_nodes = function_expand_helper(node, function_proto, "geglu_")
        gelu = next(n for n in expanded_nodes if n.op_type == "Gelu")
        assert gelu.attribute[0] == helper.make_attribute_ref(
            "approximate", AttributeProto.STRING, ref_attr_name="approx"
        )

        function = helper.make_function(
            "custom",
            "WrapGeGLU",
            ["A", "B"],
            ["Y"],
            expanded_nodes,
            [helper.make_opsetid("", 29)],
            attributes=["approx"],
        )
        call = helper.make_node(
            "WrapGeGLU", ["A", "B"], ["Y"], domain="custom", approx=approximate
        )
        graph = helper.make_graph(
            [call],
            "g",
            [
                helper.make_tensor_value_info(name, elem_type, [2, 3])
                for name in ("A", "B")
            ],
            [helper.make_tensor_value_info("Y", elem_type, [2, 3])],
        )
        model = helper.make_model(
            graph,
            functions=[function],
            opset_imports=[
                helper.make_opsetid("", 29),
                helper.make_opsetid("custom", 1),
            ],
        )
        onnx.checker.check_model(model, full_check=True)
        inlined = inliner.inline_local_functions(model)
        gelu = next(n for n in inlined.graph.node if n.op_type == "Gelu")
        assert helper.get_attribute_value(gelu.attribute[0]) == approximate.encode()
        onnx.checker.check_model(inlined, full_check=True)
        dtype = helper.tensor_dtype_to_np_dtype(elem_type)
        feeds = {
            "A": np.array([[-4, -3, -1], [0, 1, 3]], dtype=dtype),
            "B": np.array([[2, -1, 3], [4, -2, 0.5]], dtype=dtype),
        }
        expected = ReferenceEvaluator(
            helper.make_node("GeGLU", ["A", "B"], ["Y"], approximate=approximate)
        ).run(None, feeds)[0]
        actual = ReferenceEvaluator(inlined).run(None, feeds)[0]
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(
            actual.astype(np.float64), expected.astype(np.float64), rtol=1e-3
        )

    def test_node_determinism(self) -> None:
        rand_schema = defs.get_schema("RandomNormalLike")
        assert (
            rand_schema.node_determinism
            == defs.OpSchema.NodeDeterminism.NonDeterministic
        )
        assert rand_schema.non_deterministic
        bn_schema = defs.get_schema("BatchNormalization")
        assert bn_schema.node_determinism == defs.OpSchema.NodeDeterminism.Deterministic
        assert not bn_schema.non_deterministic
        cast_like_schema = defs.get_schema("CastLike")
        assert (
            cast_like_schema.node_determinism
            == defs.OpSchema.NodeDeterminism.Deterministic
        )
        assert not cast_like_schema.non_deterministic
        range_schema = defs.get_schema("Range")
        assert (
            range_schema.node_determinism == defs.OpSchema.NodeDeterminism.Deterministic
        )
        assert not range_schema.non_deterministic
        if_schema = defs.get_schema("If")
        assert (
            if_schema.node_determinism == defs.OpSchema.NodeDeterminism.NonDeterministic
        )
        assert if_schema.non_deterministic

    def test_celu_type_constraints(self) -> None:
        def allowed(schema):
            return next(
                set(t.allowed_type_strs)
                for t in schema.type_constraints
                if t.type_param_str == "T"
            )

        celu28 = defs.get_schema("Celu", 28)
        assert allowed(celu28) == {
            "tensor(bfloat16)",
            "tensor(float16)",
            "tensor(float)",
            "tensor(double)",
        }
        assert celu28.has_function
        assert allowed(defs.get_schema("Celu", 12)) == {"tensor(float)"}

    def test_bitshift_type_constraints(self) -> None:
        def allowed(schema):
            return next(
                set(t.allowed_type_strs)
                for t in schema.type_constraints
                if t.type_param_str == "T"
            )

        unsigned = {
            "tensor(uint8)",
            "tensor(uint16)",
            "tensor(uint32)",
            "tensor(uint64)",
        }
        signed = {"tensor(int8)", "tensor(int16)", "tensor(int32)", "tensor(int64)"}

        bitshift28 = defs.get_schema("BitShift", 28)
        bitshift11 = defs.get_schema("BitShift", 11)
        assert allowed(bitshift28) == unsigned | signed
        assert allowed(bitshift11) == unsigned
        assert "right shift is an arithmetic shift" in bitshift28.doc
        assert "Y is negative" in bitshift28.doc
        assert "effectively decreased" in bitshift11.doc

    def test_mod_opset28_schema(self) -> None:
        mod13 = defs.get_schema("Mod", MOD_OPSET_13)
        mod28 = defs.get_schema("Mod", MOD_OPSET_28)

        assert mod13.since_version == MOD_OPSET_13
        assert mod28.since_version == MOD_OPSET_28
        assert "floating point" not in mod28.doc
        assert "A - floor(A / B) * B" in mod28.doc
        assert "A - trunc(A / B) * B" in mod28.doc

    def test_range_supported_types(self) -> None:
        """Test Range operator supports exactly the expected numeric types."""
        range_schema = defs.get_schema("Range")

        supported_types = set()
        for constraint in range_schema.type_constraints:
            if constraint.type_param_str == "T":
                supported_types.update(constraint.allowed_type_strs)

        expected_types = {
            "tensor(float16)",
            "tensor(bfloat16)",
            "tensor(float)",
            "tensor(double)",
            "tensor(int16)",
            "tensor(int32)",
            "tensor(int64)",
        }

        assert supported_types == expected_types

    def test_range_type_consistency(self) -> None:
        """Test Range operator type constraints are consistent."""
        range_schema = defs.get_schema("Range")

        # All inputs should use the same type constraint "T"
        expected_input_names = ["start", "limit", "delta"]
        assert len(range_schema.inputs) == len(expected_input_names)

        for i, expected_name in enumerate(expected_input_names):
            input_param = range_schema.inputs[i]
            assert input_param.name == expected_name
            assert input_param.type_str == "T", (
                f"Input '{expected_name}' should use type constraint 'T'"
            )

        assert len(range_schema.outputs) == 1
        output_param = range_schema.outputs[0]
        assert output_param.name == "output"
        assert output_param.type_str == "T", "Output should use type constraint 'T'"

        type_constraints = [
            c for c in range_schema.type_constraints if c.type_param_str == "T"
        ]
        assert len(type_constraints) == 1, (
            "Range should have exactly one type constraint 'T'"
        )

    def test_optional_type_constraints(self) -> None:
        def tensor(ts):
            return {f"tensor({t})" for t in ts}

        def seq(ts):
            return {f"seq({t})" for t in ts}

        def optional(ts):
            return {f"optional({t})" for t in ts}

        dtype15 = {
            "float",
            "uint8",
            "int8",
            "uint16",
            "int16",
            "int32",
            "int64",
            "string",
            "bool",
            "float16",
            "double",
            "uint32",
            "uint64",
            "complex64",
            "complex128",
        }
        dtype28 = dtype15 | {
            "bfloat16",
            "float8e4m3fn",
            "float8e4m3fnuz",
            "float8e5m2",
            "float8e5m2fnuz",
            "uint4",
            "int4",
            "float4e2m1",
            "float8e8m0",
            "uint2",
            "int2",
            "float6e2m3",
            "float6e3m2",
        }
        allowed_types = {
            15: tensor(dtype15) | seq(tensor(dtype15)),
            28: tensor(dtype28) | seq(tensor(dtype28)),
        }
        for version, types in allowed_types.items():
            op = defs.get_schema("Optional", version)
            tc = {t.type_param_str: t.allowed_type_strs for t in op.type_constraints}
            assert len(types) == len(tc["V"])
            assert all(t in tc["V"] for t in types)
            assert len(types) == len(tc["O"])
            assert all(t in tc["O"] for t in optional(types))

    def test_optional_docstrings(self) -> None:
        optional15 = defs.get_schema("Optional", 15).doc
        optional28 = defs.get_schema("Optional", 28).doc
        assert optional15
        assert optional15 == optional28

        has_element15 = defs.get_schema("OptionalHasElement", 15).doc
        has_element18 = defs.get_schema("OptionalHasElement", 18).doc
        has_element28 = defs.get_schema("OptionalHasElement", 28).doc
        assert has_element15 != has_element18
        assert has_element18 == has_element28
        assert "tensor or sequence type" not in has_element15
        assert "tensor or sequence type" in has_element18

        get_element15 = defs.get_schema("OptionalGetElement", 15).doc
        get_element18 = defs.get_schema("OptionalGetElement", 18).doc
        get_element28 = defs.get_schema("OptionalGetElement", 28).doc
        assert get_element15 != get_element18
        assert get_element18 == get_element28
        assert "returns the input" not in get_element15
        assert "returns the input" in get_element18

    def test_optional_has_element_type_constraints(self) -> None:
        def tensor(ts):
            return {f"tensor({t})" for t in ts}

        def seq(ts):
            return {f"seq({t})" for t in ts}

        def optional(ts):
            return {f"optional({t})" for t in ts}

        dtype15 = {
            "float",
            "uint8",
            "int8",
            "uint16",
            "int16",
            "int32",
            "int64",
            "string",
            "bool",
            "float16",
            "double",
            "uint32",
            "uint64",
            "complex64",
            "complex128",
        }
        dtype28 = dtype15 | {
            "bfloat16",
            "float8e4m3fn",
            "float8e4m3fnuz",
            "float8e5m2",
            "float8e5m2fnuz",
            "uint4",
            "int4",
            "float4e2m1",
            "float8e8m0",
            "uint2",
            "int2",
            "float6e2m3",
            "float6e3m2",
        }
        allowed_types = {
            15: tensor(dtype15) | seq(tensor(dtype15)),
            18: tensor(dtype15) | seq(tensor(dtype15)),
            28: tensor(dtype28) | seq(tensor(dtype28)),
        }
        for version, types in allowed_types.items():
            op = defs.get_schema("OptionalHasElement", version)
            tc = {
                t.type_param_str: set(t.allowed_type_strs) for t in op.type_constraints
            }
            o_allowed = optional(types)
            if version > min(allowed_types):
                o_allowed = o_allowed | types
            assert len(o_allowed) == len(tc["O"])
            assert all(t in tc["O"] for t in o_allowed)
            assert tc["B"] == {"tensor(bool)"}

    def test_optional_get_element_type_constraints(self) -> None:
        def tensor(ts):
            return {f"tensor({t})" for t in ts}

        def seq(ts):
            return {f"seq({t})" for t in ts}

        def optional(ts):
            return {f"optional({t})" for t in ts}

        dtype15 = {
            "float",
            "uint8",
            "int8",
            "uint16",
            "int16",
            "int32",
            "int64",
            "string",
            "bool",
            "float16",
            "double",
            "uint32",
            "uint64",
            "complex64",
            "complex128",
        }
        dtype28 = dtype15 | {
            "bfloat16",
            "float8e4m3fn",
            "float8e4m3fnuz",
            "float8e5m2",
            "float8e5m2fnuz",
            "uint4",
            "int4",
            "float4e2m1",
            "float8e8m0",
            "uint2",
            "int2",
            "float6e2m3",
            "float6e3m2",
        }
        allowed_types = {
            15: tensor(dtype15) | seq(tensor(dtype15)),
            18: tensor(dtype15) | seq(tensor(dtype15)),
            28: tensor(dtype28) | seq(tensor(dtype28)),
        }
        for version, types in allowed_types.items():
            op = defs.get_schema("OptionalGetElement", version)
            tc = {
                t.type_param_str: set(t.allowed_type_strs) for t in op.type_constraints
            }
            o_allowed = optional(types)
            if version > min(allowed_types):
                o_allowed = o_allowed | types
            assert len(o_allowed) == len(tc["O"])
            assert all(t in tc["O"] for t in o_allowed)
            assert len(types) == len(tc["V"])
            assert all(t in tc["V"] for t in types)

    def test_optional_ops_accept_ir14_sequence_type(self) -> None:
        sequence_input = helper.make_tensor_sequence_value_info(
            "sequence_input", TensorProto.FLOAT6E2M3, [2, 3]
        )
        sequence_output = helper.make_tensor_sequence_value_info(
            "sequence_output", TensorProto.FLOAT6E2M3, [2, 3]
        )
        has_element = helper.make_tensor_value_info("has_element", TensorProto.BOOL, [])
        graph = helper.make_graph(
            [
                helper.make_node("Optional", ["sequence_input"], ["optional_value"]),
                helper.make_node(
                    "OptionalHasElement", ["optional_value"], ["has_element"]
                ),
                helper.make_node(
                    "OptionalGetElement", ["optional_value"], ["sequence_output"]
                ),
            ],
            "optional_ir14_sequence",
            [sequence_input],
            [has_element, sequence_output],
        )
        model = helper.make_model(
            graph,
            ir_version=14,
            opset_imports=[helper.make_opsetid("", 28)],
        )

        onnx.checker.check_model(model, full_check=True)
        onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)


class TestOpSchema:
    def test_init_creates_multi_input_output_schema(self) -> None:
        expected_parameter_count = 2
        op_schema = defs.OpSchema(
            "test_op",
            "test_domain",
            1,
            inputs=[
                defs.OpSchema.FormalParameter("input1", "T"),
                defs.OpSchema.FormalParameter("input2", "T"),
            ],
            outputs=[
                defs.OpSchema.FormalParameter("output1", "T"),
                defs.OpSchema.FormalParameter("output2", "T"),
            ],
            type_constraints=[("T", ["tensor(int64)"], "")],
            attributes=[
                defs.OpSchema.Attribute(
                    "attr1", defs.OpSchema.AttrType.INTS, "attr1 description"
                )
            ],
        )
        assert len(op_schema.inputs) == expected_parameter_count
        assert op_schema.inputs[0].name == "input1"
        assert op_schema.inputs[0].type_str == "T"
        assert op_schema.inputs[1].name == "input2"
        assert op_schema.inputs[1].type_str == "T"
        assert len(op_schema.outputs) == expected_parameter_count
        assert op_schema.outputs[0].name == "output1"
        assert op_schema.outputs[0].type_str == "T"
        assert op_schema.outputs[1].name == "output2"
        assert op_schema.outputs[1].type_str == "T"
        assert len(op_schema.type_constraints) == 1
        assert op_schema.type_constraints[0].type_param_str == "T"
        assert op_schema.type_constraints[0].allowed_type_strs == ["tensor(int64)"]
        assert len(op_schema.attributes) == 1
        assert op_schema.attributes["attr1"].name == "attr1"
        assert op_schema.attributes["attr1"].type == defs.OpSchema.AttrType.INTS
        assert op_schema.attributes["attr1"].description == "attr1 description"

    def test_init_without_optional_arguments(self) -> None:
        op_schema = defs.OpSchema("test_op", "test_domain", 1)
        assert op_schema.name == "test_op"
        assert op_schema.domain == "test_domain"
        assert op_schema.since_version == 1
        assert len(op_schema.inputs) == 0
        assert len(op_schema.outputs) == 0
        assert len(op_schema.type_constraints) == 0
        assert op_schema.node_determinism == defs.OpSchema.NodeDeterminism.Deterministic

    def test_name(self):
        # Test that the name parameter is required and is a string
        with pytest.raises(TypeError):
            defs.OpSchema(domain="test_domain", since_version=1)
        with pytest.raises(TypeError):
            defs.OpSchema(123, "test_domain", 1)

    def test_domain(self):
        # Test that the domain parameter is required and is a string
        with pytest.raises(TypeError):
            defs.OpSchema(name="test_op", since_version=1)
        with pytest.raises(TypeError):
            defs.OpSchema("test_op", 123, 1)

    def test_since_version(self):
        # Test that the since_version parameter is required and is an integer
        with pytest.raises(TypeError):
            defs.OpSchema("test_op", "test_domain")

    def test_doc(self):
        schema = defs.OpSchema("test_op", "test_domain", 1, doc="test_doc")
        assert schema.doc == "test_doc"

    @pytest.mark.parametrize(
        ("type_str", "canonical"),
        [
            ("tensor(int64)", "tensor(int64)"),
            (
                " \tseq ( map ( int64 , optional ( tensor ( float ) ) ) ) \r\n",
                "seq(map(int64,optional(tensor(float))))",
            ),
            ("opaque ( domain , name )", "opaque(domain , name)"),
        ],
    )
    def test_inputs(self, type_str: str, canonical: str) -> None:
        # Test that the inputs parameter is optional and is a sequence of FormalParameter tuples
        inputs = [
            defs.OpSchema.FormalParameter(
                name="input1", type_str="T", description="The first input."
            )
        ]
        schema = defs.OpSchema(
            "test_op",
            "test_domain",
            1,
            inputs=inputs,
            type_constraints=[("T", [type_str], "")],
        )

        assert len(schema.inputs) == 1
        assert schema.inputs[0].name == "input1"
        assert schema.inputs[0].type_str == "T"
        assert schema.inputs[0].types == {canonical}
        assert schema.inputs[0].description == "The first input."

    def test_outputs(self):
        # Test that the outputs parameter is optional and is a sequence of FormalParameter tuples
        outputs = [
            defs.OpSchema.FormalParameter(
                name="output1", type_str="T", description="The first output."
            )
        ]

        schema = defs.OpSchema(
            "test_op",
            "test_domain",
            1,
            outputs=outputs,
            type_constraints=[("T", ["tensor(int64)"], "")],
        )
        assert len(schema.outputs) == 1
        assert schema.outputs[0].name == "output1"
        assert schema.outputs[0].type_str == "T"
        assert schema.outputs[0].description == "The first output."


class TestFormalParameter:
    def test_init(self):
        name = "input1"
        type_str = "tensor(float)"
        description = "The first input."
        param_option = defs.OpSchema.FormalParameterOption.Single
        is_homogeneous = True
        min_arity = 1
        differentiation_category = defs.OpSchema.DifferentiationCategory.Unknown
        formal_parameter = defs.OpSchema.FormalParameter(
            name,
            type_str,
            description,
            param_option=param_option,
            is_homogeneous=is_homogeneous,
            min_arity=min_arity,
            differentiation_category=differentiation_category,
        )

        assert formal_parameter.name == name
        assert formal_parameter.type_str == type_str
        assert isinstance(formal_parameter.types, set)
        assert formal_parameter.description == description
        assert formal_parameter.option == param_option
        assert formal_parameter.is_homogeneous == is_homogeneous
        assert formal_parameter.min_arity == min_arity
        assert formal_parameter.differentiation_category == differentiation_category


class TestTypeConstraintParam:
    @pytest.mark.parametrize(
        "allowed_types",
        [
            pytest.param(["tensor(float)"], id="list_single"),
            pytest.param(["tensor(float)", "tensor(int64)"], id="list_multiple"),
            pytest.param(("tensor(float)", "tensor(int64)"), id="tuple_multiple"),
        ],
    )
    def test_init(self, allowed_types: Sequence[str]) -> None:
        type_param_str = "T"
        description = "Test description"
        type_constraint = defs.OpSchema.TypeConstraintParam(
            type_param_str, allowed_types, description
        )
        assert type_constraint.description == description
        assert type_constraint.allowed_type_strs == list(allowed_types)
        assert type_constraint.type_param_str == type_param_str


class TestAttribute:
    def test_init(self):
        name = "test_attr"
        type_ = defs.OpSchema.AttrType.STRINGS
        description = "Test attribute"
        attribute = defs.OpSchema.Attribute(name, type_, description)

        assert attribute.name == name
        assert attribute.type == type_
        assert attribute.description == description

    def test_init_with_default_value(self):
        default_value = (
            defs.get_schema("BatchNormalization").attributes["epsilon"].default_value
        )
        assert isinstance(default_value, onnx.AttributeProto)
        attribute = defs.OpSchema.Attribute("attr1", default_value, "attr1 description")
        assert default_value == attribute.default_value
        assert attribute.name == "attr1"
        assert attribute.description == "attr1 description"


@pytest.mark.parametrize(
    ("op_type", "op_version", "op_domain", "trap_op_version"),
    [
        # register to exist domain
        ("CustomOp", 5, "", [1, 2, 6, 7]),
        # register to new domain
        ("CustomOp", 5, "test", [1, 2, 6, 7]),
    ],
)
class TestOpSchemaRegister:
    op_type: str
    op_version: int
    op_domain: str
    # register some fake schema to check behavior
    trap_op_version: list[int]

    @pytest.fixture(autouse=True)
    def _register_schema(self, op_type, op_version, op_domain, trap_op_version):
        self.op_type = op_type
        self.op_version = op_version
        self.op_domain = op_domain
        self.trap_op_version = trap_op_version
        # Ensure the schema is unregistered
        assert not onnx.defs.has(self.op_type, self.op_domain)
        yield
        # Clean up the registered schema
        for version in [*self.trap_op_version, self.op_version]:
            with contextlib.suppress(onnx.defs.SchemaError):
                onnx.defs.deregister_schema(self.op_type, version, self.op_domain)

    def test_register_multi_schema(self):
        for version in [*self.trap_op_version, self.op_version]:
            op_schema = defs.OpSchema(
                self.op_type,
                self.op_domain,
                version,
            )
            onnx.defs.register_schema(op_schema)
            assert onnx.defs.has(self.op_type, version, self.op_domain)
        for version in [*self.trap_op_version, self.op_version]:
            # Also make sure the `op_schema` is accessible after register
            registered_op = onnx.defs.get_schema(
                op_schema.name, version, op_schema.domain
            )
            op_schema = defs.OpSchema(
                self.op_type,
                self.op_domain,
                version,
            )
            assert str(registered_op) == str(op_schema)

    def test_using_the_specified_version_in_onnx_check(self):
        input = f"""
            <
                ir_version: 7,
                opset_import: [
                    "{self.op_domain}" : {self.op_version}
                ]
            >
            agraph (float[N, 128] X, int32 Y) => (float[N] Z)
            {{
                Z = {self.op_domain}.{self.op_type}<attr1=[1,2]>(X, Y)
            }}
           """
        model = onnx.parser.parse_model(input)
        op_schema = defs.OpSchema(
            self.op_type,
            self.op_domain,
            self.op_version,
            inputs=[
                defs.OpSchema.FormalParameter("input1", "T"),
                defs.OpSchema.FormalParameter("input2", "int32"),
            ],
            outputs=[
                defs.OpSchema.FormalParameter("output1", "T"),
            ],
            type_constraints=[("T", ["tensor(float)"], "")],
            attributes=[
                defs.OpSchema.Attribute(
                    "attr1", defs.OpSchema.AttrType.INTS, "attr1 description"
                )
            ],
        )
        with pytest.raises(onnx.checker.ValidationError):
            onnx.checker.check_model(model, check_custom_domain=True)
        onnx.defs.register_schema(op_schema)
        # The fake schema will raise check exception if selected in checker
        for version in self.trap_op_version:
            onnx.defs.register_schema(
                defs.OpSchema(
                    self.op_type,
                    self.op_domain,
                    version,
                    outputs=[
                        defs.OpSchema.FormalParameter("output1", "int32"),
                    ],
                )
            )
        onnx.checker.check_model(model, check_custom_domain=True)

    def test_register_schema_raises_error_when_registering_a_schema_twice(self):
        op_schema = defs.OpSchema(
            self.op_type,
            self.op_domain,
            self.op_version,
        )
        onnx.defs.register_schema(op_schema)
        with pytest.raises(onnx.defs.SchemaError):
            onnx.defs.register_schema(op_schema)

    def test_deregister_the_specified_schema(self):
        for version in [*self.trap_op_version, self.op_version]:
            op_schema = defs.OpSchema(
                self.op_type,
                self.op_domain,
                version,
            )
            onnx.defs.register_schema(op_schema)
            assert onnx.defs.has(op_schema.name, version, op_schema.domain)
        onnx.defs.deregister_schema(op_schema.name, self.op_version, op_schema.domain)
        for version in self.trap_op_version:
            assert onnx.defs.has(op_schema.name, version, op_schema.domain)
        # Maybe has lesser op version in trap list
        if onnx.defs.has(op_schema.name, self.op_version, op_schema.domain):
            schema = onnx.defs.get_schema(
                op_schema.name, self.op_version, op_schema.domain
            )
            assert schema.since_version < self.op_version

    def test_deregister_schema_raises_error_when_opschema_does_not_exist(self):
        with pytest.raises(onnx.defs.SchemaError):
            onnx.defs.deregister_schema(self.op_type, self.op_version, self.op_domain)

    def test_legacy_schema_accessible_after_deregister(self):
        op_schema = defs.OpSchema(
            self.op_type,
            self.op_domain,
            self.op_version,
        )
        onnx.defs.register_schema(op_schema)
        schema_a = onnx.defs.get_schema(
            op_schema.name, op_schema.since_version, op_schema.domain
        )
        schema_b = onnx.defs.get_schema(op_schema.name, op_schema.domain)

        def filter_schema(schemas):
            return [op for op in schemas if op.name == op_schema.name]

        schema_c = filter_schema(onnx.defs.get_all_schemas())
        schema_d = filter_schema(onnx.defs.get_all_schemas_with_history())
        assert len(schema_c) == 1
        assert len(schema_d) == 1
        # Avoid memory residue and access storage as much as possible
        assert str(schema_a) == str(op_schema)
        assert str(schema_b) == str(op_schema)
        assert str(schema_c[0]) == str(op_schema)
        assert str(schema_d[0]) == str(op_schema)
