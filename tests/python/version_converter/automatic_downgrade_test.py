# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import automatic_conversion_test_base
import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx import helper
from onnx.reference import ReferenceEvaluator

#####################################################################################
# Every test calls _test_op_conversion to downgrade a model from the most recent opset version
# to a early version and runs checker + shape inference on the downgraded model.
####################################################################################


class TestAutomaticDowngrade(automatic_conversion_test_base.TestAutomaticConversion):
    @pytest.mark.parametrize("has_bias", [False, True])
    def test_Gemm_29_to_28(self, has_bias) -> None:
        self._test_op_downgrade(
            "Gemm",
            from_opset=28,
            input_shapes=[[4, 5], [3, 4], [3]] if has_bias else [[4, 5], [3, 4]],
            output_shapes=[[5, 3]],
            attrs={"transA": 1, "transB": 1},
        )

    @pytest.mark.parametrize("shape", [[5], [2, 3, 5]])
    def test_Gemm_29_to_28_non_matrix_fails(self, shape) -> None:
        with pytest.raises(RuntimeError, match="known rank 2"):
            self._test_op_downgrade(
                "Gemm",
                from_opset=28,
                input_shapes=[shape, [5, 7]],
                output_shapes=[[*shape[:-1], 7]],
            )

    def test_Gemm_29_to_28_unknown_rank_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 14, opset_import: ["" : 29]>
            g (float[] A, float[5, 7] B) => (float[] Y) {
                Y = Gemm (A, B)
            }
        """)
        model.graph.input[0].type.tensor_type.ClearField("shape")
        model.graph.output[0].type.tensor_type.ClearField("shape")
        with pytest.raises(RuntimeError, match="known rank 2"):
            onnx.version_converter.convert_version(model, 28)

    def _test_op_downgrade(self, op: str, *args, **kwargs):
        strict_check = kwargs.pop("strict_check", False)
        mode = "strict_downgrade" if strict_check else "downgrade"
        self._test_op_conversion(op, *args, **kwargs, mode=mode)

    @pytest.mark.parametrize("ceil_mode", [None, 0])
    def test_average_pool_10_to_9(self, ceil_mode) -> None:
        attrs = {
            "kernel_shape": [2, 2],
            "strides": [2, 2],
            **({} if ceil_mode is None else {"ceil_mode": ceil_mode}),
        }
        graph = helper.make_graph(
            [helper.make_node("AveragePool", ["input"], ["output"], **attrs)],
            "average_pool",
            [
                helper.make_tensor_value_info(
                    "input", onnx.TensorProto.FLOAT, [1, 1, 4, 4]
                )
            ],
            [
                helper.make_tensor_value_info(
                    "output", onnx.TensorProto.FLOAT, [1, 1, 2, 2]
                )
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 10)])

        converted = onnx.version_converter.convert_version(model, 9)

        onnx.checker.check_model(converted, full_check=True)
        assert all(
            attribute.name != "ceil_mode"
            for attribute in converted.graph.node[0].attribute
        )

    def test_average_pool_10_to_9_rejects_ceil_mode(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 5, opset_import: ["" : 10]>
            average_pool (float[1, 1, 4, 4] input) => (float[1, 1, 2, 2] output) {
                output = AveragePool
                    <kernel_shape = [2, 2], strides = [2, 2], ceil_mode = 1>
                    (input)
            }
        """)

        with pytest.raises(RuntimeError, match="ceil_mode must have value 0"):
            onnx.version_converter.convert_version(model, 9)

    def test_Pack(self) -> None:
        self._test_op_downgrade(
            "Pack",
            29,
            [[2, 8]],
            [[2, 3]],
            [onnx.TensorProto.UINT8],
            [onnx.TensorProto.UINT8],
            attrs={"bits": 3},
        )

    def test_Unpack(self) -> None:
        self._test_op_downgrade(
            "Unpack",
            29,
            [[2, 3], []],
            [[2, 8]],
            [onnx.TensorProto.UINT8, onnx.TensorProto.INT64],
            [onnx.TensorProto.UINT8],
            attrs={"bits": 3},
        )

    @pytest.mark.parametrize("op", ["ScatterElements", "ScatterND"])
    @pytest.mark.parametrize("reduction", [None, "none", "add", "mul", "min", "max"])
    def test_scatter_29_to_28(self, op, reduction) -> None:
        self._test_op_downgrade(
            op,
            28,
            [[2], [2] if op == "ScatterElements" else [2, 1], [2]],
            [[2]],
            [onnx.TensorProto.FLOAT, onnx.TensorProto.INT64, onnx.TensorProto.FLOAT],
            [onnx.TensorProto.FLOAT],
            attrs={} if reduction is None else {"reduction": reduction},
            strict_check=True,
        )

    @pytest.mark.parametrize("op", ["ScatterElements", "ScatterND"])
    def test_scatter_mean_29_to_28_fails(self, op) -> None:
        index_shape = "2" if op == "ScatterElements" else "2, 1"
        self._test_model_conversion_fails(
            28,
            f"""
                <ir_version: 13, opset_import: ["" : 29]>
                scatter (float[2] data, int64[{index_shape}] indices,
                         float[2] updates) => (float[2] output) {{
                    output = {op}<reduction = "mean">(data, indices, updates)
                }}
            """,
        )

    def test_Expm1(self) -> None:
        self._test_op_downgrade("Expm1", 29)

    def test_Expm1_cannot_downgrade_to_28(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 10, opset_import: ["": 29]>
            expm1 (float[2] x) => (float[2] y) {
                y = Expm1(x)
            }
        """)
        self._test_model_conversion_fails(28, model)

    def test_dequantizepacked(self) -> None:
        self._test_op_downgrade(
            "DequantizePacked",
            29,
            [[18]],
            [[32]],
            input_types=[onnx.TensorProto.UINT8],
            attrs={"format": "gguf:q4_0", "shape": [32]},
        )

    def test_dequantizepacked_before_introduction_fails(self) -> None:
        self._test_model_conversion_fails(
            to_opset=28,
            model="""
                <ir_version: 13, opset_import: ["" : 29]>
                gguf (uint8[18] x) => (float[32] y) {
                    y = DequantizePacked<format="gguf:q4_0", shape=[32]>(x)
                }
            """,
        )

    def test_LogCumSumExp(self) -> None:
        self._test_op_downgrade(
            "LogCumSumExp", 29, [[2, 3]], [[2, 3]], attrs={"axis": -1}
        )

    def test_LogCumSumExp_downgrade_fails(self) -> None:
        self._test_model_conversion_fails(
            to_opset=28,
            model="""
                <ir_version: 13, opset_import: ["" : 29]>
                g (float[2, 3] X) => (float[2, 3] Y) {
                    Y = LogCumSumExp <axis = -1> (X)
                }
            """,
        )

    def test_Log1p(self) -> None:
        self._test_op_downgrade("Log1p", 29)

    def test_Log1p_cannot_downgrade_to_28(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 10, opset_import: ["": 29]>
            log1p (float[2] x) => (float[2] y) {
                y = Log1p(x)
            }
        """)
        self._test_model_conversion_fails(28, model)

    @pytest.mark.parametrize(
        "index_type", [onnx.TensorProto.INT32, onnx.TensorProto.INT64]
    )
    @pytest.mark.parametrize("op", ["GatherND", "ScatterND"])
    def test_nd_indices_29_to_28(self, op, index_type) -> None:
        scatter = op == "ScatterND"
        self._test_op_downgrade(
            op,
            from_opset=28,
            input_shapes=[[2, 3], [1, 1], *([[1, 3]] if scatter else [])],
            output_shapes=[[2, 3] if scatter else [1, 3]],
            input_types=[
                onnx.TensorProto.FLOAT,
                index_type,
                *([onnx.TensorProto.FLOAT] if scatter else []),
            ],
            strict_check=True,
        )

    @pytest.mark.parametrize("batch_dims", [None, 0])
    def test_gather_nd_12_to_11(self, batch_dims) -> None:
        attrs = {} if batch_dims is None else {"batch_dims": batch_dims}
        graph = helper.make_graph(
            [helper.make_node("GatherND", ["data", "indices"], ["output"], **attrs)],
            "gather_nd",
            [
                helper.make_tensor_value_info("data", onnx.TensorProto.FLOAT, [2, 3]),
                helper.make_tensor_value_info(
                    "indices", onnx.TensorProto.INT64, [1, 1]
                ),
            ],
            [helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 3])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])

        converted = onnx.version_converter.convert_version(model, 11)

        onnx.checker.check_model(converted, full_check=True)
        assert not converted.graph.node[0].attribute

    def test_gather_nd_12_to_11_rejects_nonzero_batch_dims(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 7, opset_import: ["" : 12]>
            gather_nd (float[2, 3] data, int64[2, 1] indices)
                => (float[2] output) {
                output = GatherND <batch_dims = 1> (data, indices)
            }
        """)

        onnx.checker.check_model(model, full_check=True)
        with pytest.raises(RuntimeError, match="batch_dims must have value 0"):
            onnx.version_converter.convert_version(model, 11)

    @pytest.mark.parametrize(
        "op",
        [
            "ReduceL1",
            "ReduceL2",
            "ReduceLogSum",
            "ReduceLogSumExp",
            "ReduceMean",
            "ReduceMax",
            "ReduceMin",
            "ReduceProd",
            "ReduceSum",
            "ReduceSumSquare",
        ],
    )
    def test_reduce_ops(self, op) -> None:
        # TODO: need to add test cases for missing axes input which depends on this pr:
        # https://github.com/onnx/onnx/pull/5613
        axes = helper.make_tensor(
            "b", onnx.TensorProto.INT64, dims=[3], vals=np.array([0, 1, 2])
        )
        # Axes must be constant to become an attribute. Listing "b" as a graph
        # input would make this initializer an overridable default instead.
        graph = helper.make_graph(
            [helper.make_node(op, ["a", "b"], ["c"])],
            op,
            [helper.make_tensor_value_info("a", onnx.TensorProto.FLOAT, [3, 4, 5])],
            [helper.make_tensor_value_info("c", onnx.TensorProto.FLOAT, [1, 1, 1])],
            [axes],
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", onnx.defs.onnx_opset_version())],
        )
        self._test_model_conversion(13, model)

    def test_constant_of_shape_20_to_19(self) -> None:
        self._test_model_conversion(
            to_opset=19,
            model="""
                <ir_version: 9, opset_import: [ "" : 20]>
                constant_of_shape (int64[2] shape) => (float[2, 3] output)
                {
                    output = ConstantOfShape (shape)
                }
            """,
        )

    def test_constant_of_shape_20_to_19_bfloat16_fails(self) -> None:
        self._test_model_conversion_fails(
            to_opset=19,
            model="""
                <ir_version: 9, opset_import: [ "" : 20]>
                constant_of_shape (int64[2] shape) => (bfloat16[2, 3] output)
                {
                    output = ConstantOfShape <value = bfloat16[1] {0}> (shape)
                }
            """,
        )

    def test_pad_18_to_17(self) -> None:
        self._test_model_conversion(
            to_opset=17,
            model="""
                <ir_version: 8, opset_import: [ "" : 18]>
                pad (
                    float[1, 1, 2, 2] data,
                    int64[8] pads,
                    float constant_value
                ) => (float[N, C, H, W] output)
                {
                    output = Pad (data, pads, constant_value)
                }
            """,
        )

    def test_pad_18_to_17_axes_fails(self) -> None:
        self._test_model_conversion_fails(
            to_opset=17,
            model="""
                <ir_version: 8, opset_import: [ "" : 18]>
                pad (
                    float[1, 1, 2, 2] data,
                    int64[4] pads,
                    int64[2] axes
                ) => (float[N, C, H, W] output)
                {
                    output = Pad (data, pads, "", axes)
                }
            """,
        )

    def test_pad_18_to_17_omitted_axes(self) -> None:
        self._test_model_conversion(
            to_opset=17,
            model="""
                <ir_version: 8, opset_import: [ "" : 18]>
                pad (
                    float[1, 1, 2, 2] data,
                    int64[8] pads
                ) => (float[N, C, H, W] output)
                {
                    output = Pad (data, pads, "", "")
                }
            """,
        )

    def test_pad_19_to_18(self) -> None:
        self._test_model_conversion(
            to_opset=18,
            model="""
                <ir_version: 9, opset_import: [ "" : 19]>
                pad (float[1, 1, 2, 2] data, int64[8] pads)
                    => (float[N, C, H, W] output)
                {
                    output = Pad <mode = "reflect"> (data, pads)
                }
            """,
        )

    def test_pad_19_to_18_wrap_fails(self) -> None:
        self._test_model_conversion_fails(
            to_opset=18,
            model="""
                <ir_version: 9, opset_import: [ "" : 19]>
                pad (float[1, 1, 2, 2] data, int64[8] pads)
                    => (float[N, C, H, W] output)
                {
                    output = Pad <mode = "wrap"> (data, pads)
                }
            """,
        )

    def test_pad_13_to_12(self) -> None:
        self._test_model_conversion(
            to_opset=12,
            model="""
                <ir_version: 7, opset_import: [ "" : 13]>
                pad (float[1, 1, 2, 2] data, int64[8] pads)
                    => (float[N, C, H, W] output)
                {
                    output = Pad (data, pads)
                }
            """,
        )

    @pytest.mark.parametrize(
        "tensor_type",
        ["bfloat16", "bool", "complex64", "complex128", "string"],
    )
    def test_pad_13_to_12_unsupported_type_fails(self, tensor_type: str) -> None:
        self._test_model_conversion_fails(
            to_opset=12,
            model=f"""
                <ir_version: 7, opset_import: [ "" : 13]>
                pad ({tensor_type}[1, 1, 2, 2] data, int64[8] pads)
                    => ({tensor_type}[N, C, H, W] output)
                {{
                    output = Pad (data, pads)
                }}
            """,
        )

    # Downgrades across a version whose only schema change widened the type
    # constraint; the element type used here is allowed at both versions.
    @pytest.mark.parametrize(
        ("op", "to_opset"),
        [("Add", 13), ("Sub", 13), ("Div", 13), ("Relu", 13), ("Erf", 12)],
    )
    def test_type_widening_downgrade(self, op: str, to_opset: int) -> None:
        n_inputs = 1 if op in {"Relu", "Erf"} else 2
        self._test_op_downgrade(op, to_opset, [[3, 4, 5]] * n_inputs, [[3, 4, 5]])

    def test_CumSum(self) -> None:
        self._test_op_downgrade(
            "CumSum",
            13,
            [[3, 4, 5], []],
            [[3, 4, 5]],
            input_types=[onnx.TensorProto.FLOAT, onnx.TensorProto.INT64],
        )

    def test_GlobalMaxPool(self) -> None:
        self._test_op_downgrade("GlobalMaxPool", 21, [[1, 3, 4, 4]], [[1, 3, 1, 1]])

    def test_NegativeLogLikelihoodLoss(self) -> None:
        self._test_op_downgrade(
            "NegativeLogLikelihoodLoss",
            12,
            [[2, 3, 4], [2, 4]],
            [[]],
            input_types=[onnx.TensorProto.FLOAT, onnx.TensorProto.INT64],
        )

    def test_resize_13_to_12_scales(self) -> None:
        self._test_model_conversion(
            to_opset=12,
            strict_check=True,
            model="""
                <ir_version: 7, opset_import: [ "" : 13]>
                resize_scales (float[1, 1, 2, 2] x, float[8] roi, float[4] scales)
                    => (float[1, 1, 4, 4] y)
                {
                    y = Resize <mode = "nearest"> (x, roi, scales)
                }
            """,
        )

    def test_resize_13_to_12_sizes(self) -> None:
        self._test_model_conversion(
            to_opset=12,
            strict_check=True,
            model="""
                <ir_version: 7, opset_import: [ "" : 13]>
                resize_sizes (float[1, 1, 2, 2] x, float[8] roi, int64[4] sizes)
                    => (float[1, 1, 4, 4] y)
                {
                    y = Resize <mode = "nearest"> (x, roi, "", sizes)
                }
            """,
        )

    def test_dft20_no_axis(self) -> None:
        self._test_model_conversion(
            to_opset=19,
            model="""
            <ir_version: 9, opset_import: [ "" : 20]>
            dft_no_axis (float[N, M, 1] x) => (float[N, M, 2] y)
            {
                y = DFT (x)
            }
        """,
        )

    def test_dft20_initializer_axis(self) -> None:
        self._test_model_conversion(
            to_opset=19,
            model="""
            <ir_version: 9, opset_import: [ "" : 20]>
            dft_no_axis (float[N, M, 1] x, int64 dft_length) => (float[N, K, 2] y)
            <int64 axis = {1}>
            {
                y = DFT (x, dft_length, axis)
            }
        """,
        )

    def test_dft20_constant_axis(self) -> None:
        self._test_model_conversion(
            to_opset=19,
            model="""
            <ir_version: 9, opset_import: [ "" : 20]>
            dft_no_axis (float[N, M, 1] x, int64 dft_length) => (float[N, K, 2] y)
            {
                axis = Constant <value = int64{1}>()
                y = DFT (x, dft_length, axis)
            }
        """,
        )

    def test_dft20_unknown_axis(self) -> None:
        self._test_model_conversion_fails(
            to_opset=19,
            model="""
            <ir_version: 9, opset_import: [ "" : 20]>
            dft_no_axis (float[N, M, 1] x, int64 dft_length, int64 axis) => (float[P, K, 2] y)
            {
                y = DFT (x, dft_length, axis)
            }
        """,
        )

    def test_Einsum(self) -> None:
        self._test_op_downgrade(
            "Einsum",
            12,
            [[3, 4, 5], [3, 5, 6]],
            [[3, 4, 6]],
            attrs={"equation": "bij, bjk -> bik"},
        )

    def test_attention_25_to_24_default_window(self) -> None:
        """Attention with disabled window bounds can be downgraded."""
        self._test_op_downgrade(
            "Attention",
            25,
            [[2, 3, 4, 8], [2, 3, 6, 8], [2, 3, 6, 8]],
            [[2, 3, 4, 8]],
            attrs={"left_window_size": -1, "right_window_size": -1},
        )

    @pytest.mark.parametrize(
        "window_attribute", ["left_window_size", "right_window_size"]
    )
    def test_attention_25_to_24_window_fails(self, window_attribute: str) -> None:
        """Attention with an enabled window bound cannot be downgraded."""
        model = onnx.parser.parse_model(
            f"""
            <ir_version: 10, opset_import: [ "" : 25]>
            attn (float[2, 3, 4, 8] Q, float[2, 3, 6, 8] K, float[2, 3, 6, 8] V)
                => (float[2, 3, 4, 8] Y)
            {{
                Y = Attention <{window_attribute} = 3> (Q, K, V)
            }}
            """
        )
        onnx.checker.check_model(model)
        with pytest.raises(
            RuntimeError,
            match=rf"{window_attribute} must be -1 .* got 3.*Windowed attention",
        ):
            onnx.version_converter.convert_version(model, 24)

    def test_LinearAttention_downgrade_fails(self) -> None:
        self._test_model_conversion_fails(
            to_opset=24,
            model="""
            <ir_version: 10, opset_import: [ "" : 27]>
            linear_attention (float[2, 4, 64] Q, float[2, 4, 64] K, float[2, 4, 64] V)
                => (float[2, 4, 64] output, float[2, 4, 16, 16] present_state)
            {
                output, present_state = LinearAttention <q_num_heads = 4, kv_num_heads = 4, update_rule = "linear"> (Q, K, V)
            }
        """,
        )

    @pytest.mark.parametrize("value_heads", [None, 0, 2])
    @pytest.mark.parametrize("empty_output", [False, True])
    @pytest.mark.parametrize("empty_inputs", [False, True])
    def test_linear_attention_29_to_28_compatible(
        self, value_heads, empty_output, empty_inputs
    ) -> None:
        value_heads_attr = "" if value_heads is None else f", v_num_heads={value_heads}"
        model = onnx.parser.parse_model(
            f"""
            <ir_version: 13, opset_import: ["" : 29]>
            g (float[1,3,8] Q, float[1,3,8] K, float[1,3,6] V)
                => (float[1,3,6] Y, float[1,2,4,3] S) {{
                Y, S = LinearAttention <
                    q_num_heads=2, kv_num_heads=2, update_rule="linear"{value_heads_attr}
                > (Q, K, V)
            }}
            """
        )
        if empty_output:
            model.graph.node[0].output.append("")
        if empty_inputs:
            model.graph.node[0].input.extend(["", "", ""])
        converted = onnx.version_converter.convert_version(model, 28)
        assert [(op.domain, op.version) for op in model.opset_import] == [("", 29)]
        assert [(op.domain, op.version) for op in converted.opset_import] == [("", 28)]
        assert list(converted.graph.node[0].output) == ["Y", "S"]
        assert {
            attr.name: helper.get_attribute_value(attr)
            for attr in converted.graph.node[0].attribute
        } == {"q_num_heads": 2, "kv_num_heads": 2, "update_rule": b"linear"}
        onnx.checker.check_model(converted, full_check=True)
        rng = np.random.default_rng(42)
        feeds = {
            name: rng.normal(size=shape).astype(np.float32)
            for name, shape in (("Q", (1, 3, 8)), ("K", (1, 3, 8)), ("V", (1, 3, 6)))
        }
        expected = ReferenceEvaluator(model).run(None, feeds)
        actual = ReferenceEvaluator(converted).run(None, feeds)
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(got, want)

    @pytest.mark.parametrize("value_heads", [None, 0, 2, 6])
    def test_linear_attention_29_trajectory_downgrade_fails(self, value_heads) -> None:
        attr = "" if value_heads is None else f", v_num_heads={value_heads}"
        heads = value_heads or 2
        model = onnx.parser.parse_model(
            f"""
            <ir_version: 13, opset_import: ["" : 29]>
            g (float[1,3,8] Q, float[1,3,8] K, float[1,3,{heads * 3}] V)
                => (float[1,3,{heads * 3}] Y, float[1,{heads},4,3] S,
                    float[1,3,{heads},4,3] States) {{
                Y, S, States = LinearAttention <
                    q_num_heads=2, kv_num_heads=2, update_rule="linear"{attr}
                > (Q, K, V)
            }}
            """
        )
        with pytest.raises(
            RuntimeError, match="state trajectories cannot be downgraded"
        ):
            onnx.version_converter.convert_version(model, 28)

    def test_linear_attention_29_expanded_downgrade_fails(self) -> None:
        self._test_model_conversion_fails(
            to_opset=28,
            model="""
            <ir_version: 13, opset_import: ["" : 29]>
            g (float[1,3,8] Q, float[1,3,8] K, float[1,3,18] V)
                => (float[1,3,18] Y, float[1,6,4,3] S) {
                Y, S = LinearAttention <
                    q_num_heads=2, kv_num_heads=2, v_num_heads=6, update_rule="linear"
                > (Q, K, V)
            }
            """,
        )

    def test_GroupedMatMul_downgrade_fails(self) -> None:
        self._test_model_conversion_fails(
            to_opset=28,
            model="""
            <ir_version: 13, opset_import: [ "" : 29]>
            grouped_matmul (
                float[4, 3] input,
                float[2, 3, 5] weights,
                int64[4, 2] group_indices
            ) => (float[4, 2, 5] output)
            {
                output = GroupedMatMul (input, weights, group_indices)
            }
        """,
        )

    def test_BitShift(self) -> None:
        self._test_op_downgrade(
            "BitShift",
            11,
            [[2, 3], [2, 3]],
            [[2, 3]],
            [onnx.TensorProto.UINT8, onnx.TensorProto.UINT8],
            [onnx.TensorProto.UINT8],
            attrs={"direction": "RIGHT"},
        )

    def test_mean_variance_normalization_default_epsilon(self) -> None:
        self._test_op_downgrade(
            "MeanVarianceNormalization",
            28,
            attrs={"axes": [1, 2], "epsilon": 1e-9},
        )

    def test_mean_variance_normalization_custom_epsilon(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 13, opset_import: [ "" : 29]>
            mvn (float16[4] X) => (float16[4] Y)
            {
                Y = MeanVarianceNormalization <axes = [0], epsilon = 0.5> (X)
            }
            """
        )
        onnx.checker.check_model(model)
        x = np.array([1000.0, 1001.0, 1002.0, 1003.0], dtype=np.float16)
        expected = ReferenceEvaluator(model).run(None, {"X": x})[0]

        converted = onnx.version_converter.convert_version(model, 28)
        onnx.checker.check_model(converted)
        assert all(
            node.op_type != "MeanVarianceNormalization" for node in converted.graph.node
        )
        got = ReferenceEvaluator(converted).run(None, {"X": x})[0]

        assert_allclose(got, expected)

    def test_BitShift_signed_downgrade_fails(self) -> None:
        # BitShift gained the signed integer types at opset 28. Downgrading a
        # signed BitShift below that must be rejected rather than silently
        # reinterpreted as an unsigned (logical) shift.
        self._test_model_conversion_fails(
            to_opset=27,
            model="""
            <ir_version: 10, opset_import: [ "" : 28]>
            bitshift (int32[2, 3] X, int32[2, 3] Y) => (int32[2, 3] Z)
            {
                Z = BitShift <direction = "RIGHT"> (X, Y)
            }
        """,
        )

    @pytest.mark.parametrize("attrs", [{}, {"dilation": 1}])
    def test_CausalConvWithState_unit_dilation_downgrade(self, attrs) -> None:
        self._test_op_downgrade(
            "CausalConvWithState",
            27,
            [[2, 4, 8], [4, 1, 4]],
            [[2, 4, 8], [2, 4, 3]],
            attrs=attrs,
        )

    def test_CausalConvWithState_dilated_downgrade_fails(self) -> None:
        self._test_model_conversion_fails(
            to_opset=28,
            model="""
            <ir_version: 10, opset_import: ["" : 29]>
            g (float[2,4,8] input, float[4,1,4] weight)
                => (float[2,4,8] output, float[2,4,6] present)
            {
                output, present = CausalConvWithState <dilation=2> (input, weight)
            }
            """,
        )

    def test_GeGLU(self) -> None:
        self._test_op_downgrade(
            "GeGLU", 29, [[2, 3], [2, 3]], [[2, 3]], attrs={"approximate": "tanh"}
        )

    def test_GeGLU_downgrade_fails(self) -> None:
        # GeGLU was introduced at opset 29; no decomposition adapter exists for
        # downgrading to an earlier opset. The version converter must raise.
        self._test_model_conversion_fails(
            to_opset=28,
            model="""
            <ir_version: 14, opset_import: [ "" : 29]>
            geglu (float[2, 3] A, float[2, 3] B) => (float[2, 3] Y)
            {
                Y = GeGLU <approximate = "tanh"> (A, B)
            }
        """,
        )

    def test_CausalConvWithState_downgrade_fails(self) -> None:
        # CausalConvWithState was introduced at opset 27; no decomposition
        # adapter exists for downgrading to opset 24. The version converter
        # must raise.
        self._test_model_conversion_fails(
            to_opset=24,
            model="""
            <ir_version: 10, opset_import: [ "" : 27]>
            causal_conv_with_state (float[2, 4, 8] input, float[4, 1, 4] weight)
                => (float[2, 4, 8] output, float[2, 4, 3] present_state)
            {
                output, present_state = CausalConvWithState (input, weight)
            }
        """,
        )

    def test_optional_downgrade(self) -> None:
        self._test_op_downgrade(
            "Optional",
            15,
            optional_outputs=(0,),
            strict_check=True,
        )

    def test_optional_has_element_downgrade_without_input(self) -> None:
        self._test_op_downgrade(
            "OptionalHasElement",
            18,
            input_shapes=(),
            output_shapes=((),),
            output_types=(onnx.TensorProto.BOOL,),
            strict_check=True,
        )

    def test_optional_get_element_downgrade(self) -> None:
        self._test_op_downgrade(
            "OptionalGetElement",
            18,
            strict_check=True,
        )

    def test_optional28_float6_attribute_downgrade_fails(self) -> None:
        element_type = helper.make_tensor_type_proto(
            onnx.TensorProto.FLOAT6E2M3, (3, 4, 5)
        )
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("Optional", [], ["output"], type=element_type)],
                "optional_float6",
                [],
                [
                    helper.make_value_info(
                        "output", helper.make_optional_type_proto(element_type)
                    )
                ],
            ),
            ir_version=14,
            opset_imports=[helper.make_opsetid("", 28)],
        )
        self._test_model_conversion_fails(to_opset=18, model=model)

    def test_optional_has_element18_downgrade_fails(self) -> None:
        # non-optional input is not allowed for OptionalHasElement-15
        self._test_model_conversion_fails(
            to_opset=15,
            model="""
                    <ir_version: 8, opset_import: [ "" : 18]>
                    optional_has_element (float[3, 4, 5] input)
                        => (bool output)
                    {
                        output = OptionalHasElement (input)
                    }
                """,
        )

    def test_optional_has_element18_without_input_downgrade_fails(self) -> None:
        self._test_model_conversion_fails(
            to_opset=15,
            model="""
                <ir_version: 8, opset_import: [ "" : 18]>
                optional_has_element () => (bool output)
                {
                    output = OptionalHasElement ()
                }
            """,
        )

    def test_optional_get_element18_downgrade_fails(self) -> None:
        # non-optional input is not allowed for OptionalGetElement-15
        self._test_model_conversion_fails(
            to_opset=15,
            model="""
                    <ir_version: 8, opset_import: [ "" : 18]>
                    optional_has_element (float[3, 4, 5] input)
                        => (float[3, 4, 5] output)
                    {
                        output = OptionalGetElement (input)
                    }
                """,
        )

    # bfloat16 is not supported for OptionalHasElement-18.
    # Adapter must reject all tensor and its container type:
    # tensor(bfloat16), seq(tensor(bfloat16)),
    # optional(tensor(bfloat16)), optional(seq(tensor(bfloat16)))
    def test_optional_has_element28_downgrade_fails_1(self) -> None:
        self._test_model_conversion_fails(
            to_opset=18,
            model="""
                <ir_version: 13, opset_import: [ "" : 28]>
                optional_has_element (bfloat16[3, 4, 5] input) => (bool output)
                {
                    output = OptionalHasElement (input)
                }
                """,
        )

    def test_optional_has_element28_downgrade_fails_2(self) -> None:
        self._test_model_conversion_fails(
            to_opset=18,
            model="""
                <ir_version: 13, opset_import: [ "" : 28]>
                optional_has_element (optional(bfloat16[3, 4, 5]) input)
                    => (bool output)
                {
                    output = OptionalHasElement (input)
                }
                """,
        )

    def test_optional_has_element28_downgrade_fails_3(self) -> None:
        self._test_model_conversion_fails(
            to_opset=18,
            model="""
                <ir_version: 13, opset_import: [ "" : 28]>
                optional_has_element (seq(bfloat16[3, 4, 5]) input)
                    => (bool output)
                {
                    output = OptionalHasElement (input)
                }
                """,
        )

    def test_optional_has_element28_downgrade_fails_4(self) -> None:
        self._test_model_conversion_fails(
            to_opset=18,
            model="""
                <ir_version: 13, opset_import: [ "" : 28]>
                optional_has_element (optional(seq(bfloat16[3, 4, 5])) input)
                    => (bool output)
                {
                    output = OptionalHasElement (input)
                }
                """,
        )

    # bfloat16 is not supported for OptionalGetElement-18.
    # Adapter must reject all tensor and its container type:
    # tensor(bfloat16), seq(tensor(bfloat16)),
    # optional(tensor(bfloat16)), optional(seq(tensor(bfloat16)))
    def test_optional_get_element28_downgrade_fails_1(self) -> None:
        self._test_model_conversion_fails(
            to_opset=18,
            model="""
                <ir_version: 13, opset_import: [ "" : 28]>
                optional_has_element (bfloat16[3, 4, 5] input)
                    => (bfloat16[3, 4, 5] output)
                {
                    output = OptionalGetElement (input)
                }
                """,
        )

    def test_optional_get_element28_downgrade_fails_2(self) -> None:
        self._test_model_conversion_fails(
            to_opset=18,
            model="""
                <ir_version: 13, opset_import: [ "" : 28]>
                optional_has_element (seq(bfloat16[3, 4, 5]) input)
                    => (seq(bfloat16[3, 4, 5]) output)
                {
                    output = OptionalGetElement (input)
                }
                """,
        )

    def test_optional_get_element28_downgrade_fails_3(self) -> None:
        self._test_model_conversion_fails(
            to_opset=18,
            model="""
                <ir_version: 13, opset_import: [ "" : 28]>
                optional_has_element (optional(bfloat16[3, 4, 5]) input)
                    => (bfloat16[3, 4, 5] output)
                {
                    output = OptionalGetElement (input)
                }
                """,
        )

    def test_optional_get_element28_downgrade_fails_4(self) -> None:
        self._test_model_conversion_fails(
            to_opset=18,
            model="""
                <ir_version: 13, opset_import: [ "" : 28]>
                optional_has_element (optional(seq(bfloat16[3, 4, 5])) input)
                    => (seq(bfloat16[3, 4, 5]) output)
                {
                    output = OptionalGetElement (input)
                }
                """,
        )

    def test_Reshape(self) -> None:
        self._test_op_downgrade(
            "Reshape",
            12,
            [[3, 4, 5], [3]],
            [[3, 10, 2]],
            input_types=[onnx.TensorProto.FLOAT, onnx.TensorProto.INT64],
            initializer=[
                helper.make_tensor("b", onnx.TensorProto.INT64, [3], [3, 10, 2])
            ],
        )

    def test_depth_to_space(self) -> None:
        self._test_op_downgrade(
            "DepthToSpace",
            28,
            [[1, 8, 3, 3]],
            [[1, 2, 6, 6]],
            attrs={"blocksize": 2, "mode": "CRD"},
        )

    @pytest.mark.parametrize("mode", [None, "DCR"])
    def test_depth_to_space_11_to_10(self, mode) -> None:
        attrs = {
            "blocksize": 2,
            **({} if mode is None else {"mode": mode}),
        }
        graph = helper.make_graph(
            [helper.make_node("DepthToSpace", ["input"], ["output"], **attrs)],
            "depth_to_space",
            [
                helper.make_tensor_value_info(
                    "input", onnx.TensorProto.FLOAT, [1, 4, 2, 2]
                )
            ],
            [
                helper.make_tensor_value_info(
                    "output", onnx.TensorProto.FLOAT, [1, 1, 4, 4]
                )
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        assert all(
            attribute.name != "mode" for attribute in converted.graph.node[0].attribute
        )

    def test_depth_to_space_11_to_10_rejects_crd(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            depth_to_space (float[1, 4, 2, 2] input) => (float[1, 1, 4, 4] output) {
                output = DepthToSpace <blocksize = 2, mode = "CRD"> (input)
            }
        """)

        with pytest.raises(RuntimeError, match="mode must have value DCR"):
            onnx.version_converter.convert_version(model, 10)

    def test_space_to_depth_dcr(self) -> None:
        self._test_op_downgrade(
            "SpaceToDepth",
            28,
            [[1, 2, 6, 6]],
            [[1, 8, 3, 3]],
            attrs={"blocksize": 2, "mode": "DCR"},
        )

    def test_space_to_depth_crd_downgrade_fails(self) -> None:
        model = onnx.parser.parse_model(
            """
            <ir_version: 10, opset_import: [ "" : 28]>
            space_to_depth_crd (float[1, 2, 6, 6] input) => (float[1, 8, 3, 3] output)
            {
                output = SpaceToDepth <blocksize = 2, mode = "CRD"> (input)
            }
            """
        )
        onnx.checker.check_model(model)
        with pytest.raises(RuntimeError, match="mode must have value DCR"):
            onnx.version_converter.convert_version(model, 27)

    @pytest.mark.parametrize(
        "attrs",
        [
            'mode = "nearest", coordinate_transformation_mode = "asymmetric", nearest_mode = "floor"',
            'mode = "linear", coordinate_transformation_mode = "asymmetric"',
        ],
    )
    def test_resize_11_to_10(self, attrs) -> None:
        model = onnx.parser.parse_model(f"""
            <ir_version: 6, opset_import: ["" : 11]>
            resize (float[1, 1, 2, 2] x) => (float[1, 1, 4, 4] y) {{
                roi = Constant <value = float[8] {{0, 0, 0, 0, 1, 1, 1, 1}}> ()
                scales = Constant <value = float[4] {{1, 1, 2, 2}}> ()
                y = Resize <{attrs}> (x, roi, scales)
            }}
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        resize = converted.graph.node[-1]
        assert len(resize.input) == 2
        assert [attribute.name for attribute in resize.attribute] == ["mode"]

    @pytest.mark.parametrize(
        ("attrs", "match"),
        [
            (
                'mode = "cubic", coordinate_transformation_mode = "asymmetric"',
                "nearest and linear",
            ),
            ('mode = "linear"', "asymmetric"),
            (
                'mode = "nearest", coordinate_transformation_mode = "asymmetric"',
                "floor",
            ),
        ],
    )
    def test_resize_11_to_10_unsupported_attributes_fail(self, attrs, match) -> None:
        model = onnx.parser.parse_model(f"""
            <ir_version: 6, opset_import: ["" : 11]>
            resize (float[1, 1, 2, 2] x) => (float[1, 1, 4, 4] y) {{
                roi = Constant <value = float[8] {{0, 0, 0, 0, 1, 1, 1, 1}}> ()
                scales = Constant <value = float[4] {{1, 1, 2, 2}}> ()
                y = Resize <{attrs}> (x, roi, scales)
            }}
        """)

        with pytest.raises(RuntimeError, match=match):
            onnx.version_converter.convert_version(model, 10)

    def test_resize_11_to_10_sizes_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            resize (float[1, 1, 2, 2] x) => (float[1, 1, 4, 4] y) {
                roi = Constant <value = float[8] {0, 0, 0, 0, 1, 1, 1, 1}> ()
                scales = Constant <value = float[0] {}> ()
                sizes = Constant <value = int64[4] {1, 1, 4, 4}> ()
                y = Resize <coordinate_transformation_mode = "asymmetric", nearest_mode = "floor"> (x, roi, scales, sizes)
            }
        """)

        with pytest.raises(RuntimeError, match="sizes"):
            onnx.version_converter.convert_version(model, 10)

    def test_resize_11_to_10_keeps_custom_domain_roi_producer(self) -> None:
        roi = helper.make_node(
            "Constant",
            [],
            ["roi", "extra"],
            domain="custom",
            value=onnx.numpy_helper.from_array(np.zeros(8, dtype=np.float32)),
        )
        scales = helper.make_node(
            "Constant",
            [],
            ["scales"],
            value=helper.make_tensor(
                "scales", onnx.TensorProto.FLOAT, [4], [1, 1, 2, 2]
            ),
        )
        resize = helper.make_node(
            "Resize",
            ["x", "roi", "scales"],
            ["y"],
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        )
        model = helper.make_model(
            helper.make_graph(
                [roi, scales, resize],
                "resize",
                [
                    helper.make_tensor_value_info(
                        "x", onnx.TensorProto.FLOAT, [1, 1, 2, 2]
                    )
                ],
                [
                    helper.make_tensor_value_info(
                        "y", onnx.TensorProto.FLOAT, [1, 1, 4, 4]
                    ),
                    helper.make_tensor_value_info(
                        "extra", onnx.TensorProto.FLOAT, None
                    ),
                ],
            ),
            opset_imports=[
                helper.make_opsetid("", 11),
                helper.make_opsetid("custom", 1),
            ],
        )

        converted = onnx.version_converter.convert_version(model, 10)

        assert [(node.op_type, node.domain) for node in converted.graph.node] == [
            ("Constant", "custom"),
            ("Constant", ""),
            ("Resize", ""),
        ]

    def test_topk_10_to_9(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 5, opset_import: ["" : 10]>
            topk (float[2, 3] x) => (float[2, 2] values, int64[2, 2] indices) {
                k = Constant <value = int64[1] {2}> ()
                values, indices = TopK (x, k)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 9)

        onnx.checker.check_model(converted, full_check=True)
        assert [node.op_type for node in converted.graph.node] == ["TopK"]
        assert list(converted.graph.node[0].input) == ["x"]
        x = np.array([[3, 1, 2], [0, 5, 4]], dtype=np.float32)
        for got, expected in zip(
            ReferenceEvaluator(converted).run(None, {"x": x}),
            ReferenceEvaluator(model).run(None, {"x": x}),
            strict=True,
        ):
            assert_allclose(got, expected)

    def test_topk_10_to_9_dynamic_k_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 5, opset_import: ["" : 10]>
            topk (float[2, 3] x, int64[1] k) => (float[2, N] values, int64[2, N] indices) {
                values, indices = TopK (x, k)
            }
        """)

        with pytest.raises(RuntimeError, match="must be a constant"):
            onnx.version_converter.convert_version(model, 9)

    def test_topk_10_to_9_custom_domain_constant_fails(self) -> None:
        k = helper.make_node(
            "Constant",
            [],
            ["k"],
            domain="custom",
            value=helper.make_tensor("k", onnx.TensorProto.INT64, [1], [2]),
        )
        model = helper.make_model(
            helper.make_graph(
                [k, helper.make_node("TopK", ["x", "k"], ["values", "indices"])],
                "topk",
                [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2, 3])],
                [
                    helper.make_tensor_value_info(
                        "values", onnx.TensorProto.FLOAT, None
                    ),
                    helper.make_tensor_value_info(
                        "indices", onnx.TensorProto.INT64, None
                    ),
                ],
            ),
            opset_imports=[
                helper.make_opsetid("", 10),
                helper.make_opsetid("custom", 1),
            ],
        )

        with pytest.raises(RuntimeError, match="must be a constant"):
            onnx.version_converter.convert_version(model, 9)

    def test_non_max_suppression_11_to_10(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            nms (float[1, 3, 4] boxes, float[1, 1, 3] scores) => (int64[N, 3] selected) {
                max_boxes = Constant <value = int64[1] {2}> ()
                selected = NonMaxSuppression (boxes, scores, max_boxes)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)

    @pytest.mark.parametrize("extra", [[], ["axes"], ["axes", "steps"]])
    def test_slice_10_to_9(self, extra) -> None:
        constants = {"starts": [1, 1], "ends": [3, 3], "axes": [0, 1], "steps": [1, 1]}
        names = ["starts", "ends", *extra]
        nodes = [
            helper.make_node(
                "Constant",
                [],
                [name],
                value=helper.make_tensor(
                    name, onnx.TensorProto.INT64, [2], constants[name]
                ),
            )
            for name in names
        ]
        nodes.append(helper.make_node("Slice", ["x", *names], ["y"]))
        graph = helper.make_graph(
            nodes,
            "slice",
            [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [3, 4])],
            [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 2])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 10)])

        converted = onnx.version_converter.convert_version(model, 9)

        onnx.checker.check_model(converted, full_check=True)
        assert [node.op_type for node in converted.graph.node] == ["Slice"]
        assert list(converted.graph.node[0].input) == ["x"]
        x = np.arange(12, dtype=np.float32).reshape(3, 4)
        assert_allclose(
            ReferenceEvaluator(converted).run(None, {"x": x})[0],
            ReferenceEvaluator(model).run(None, {"x": x})[0],
        )

    def test_slice_10_to_9_steps_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 5, opset_import: ["" : 10]>
            slice (float[3, 4] x) => (float[1, 2] y) {
                starts = Constant <value = int64[2] {1, 0}> ()
                ends = Constant <value = int64[2] {3, 4}> ()
                axes = Constant <value = int64[2] {0, 1}> ()
                steps = Constant <value = int64[2] {2, 2}> ()
                y = Slice (x, starts, ends, axes, steps)
            }
        """)

        with pytest.raises(RuntimeError, match="every step must be 1"):
            onnx.version_converter.convert_version(model, 9)

    def test_slice_10_to_9_dynamic_starts_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 5, opset_import: ["" : 10]>
            slice (float[3, 4] x, int64[2] starts) => (float[M, N] y) {
                ends = Constant <value = int64[2] {3, 3}> ()
                y = Slice (x, starts, ends)
            }
        """)

        with pytest.raises(RuntimeError, match="must be a constant"):
            onnx.version_converter.convert_version(model, 9)

    def test_slice_10_to_9_negative_axes(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 5, opset_import: ["" : 10]>
            slice (float[2, 3] x) => (float[2, 2] y) {
                starts = Constant <value = int64[1] {1}> ()
                ends = Constant <value = int64[1] {3}> ()
                axes = Constant <value = int64[1] {-1}> ()
                y = Slice (x, starts, ends, axes)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 9)

        onnx.checker.check_model(converted, full_check=True)
        axes = next(a for a in converted.graph.node[0].attribute if a.name == "axes")
        assert list(axes.ints) == [1]

    def test_slice_10_to_9_custom_domain_constant_fails(self) -> None:
        starts = helper.make_node(
            "Constant",
            [],
            ["starts"],
            domain="custom",
            value=helper.make_tensor("starts", onnx.TensorProto.INT64, [1], [1]),
        )
        ends = helper.make_node(
            "Constant",
            [],
            ["ends"],
            value=helper.make_tensor("ends", onnx.TensorProto.INT64, [1], [3]),
        )
        model = helper.make_model(
            helper.make_graph(
                [
                    starts,
                    ends,
                    helper.make_node("Slice", ["x", "starts", "ends"], ["y"]),
                ],
                "slice",
                [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [3])],
                [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)],
            ),
            opset_imports=[
                helper.make_opsetid("", 10),
                helper.make_opsetid("custom", 1),
            ],
        )

        with pytest.raises(RuntimeError, match="must be a constant"):
            onnx.version_converter.convert_version(model, 9)

    def test_slice_10_to_9_unloaded_external_steps_fails(self, tmp_path) -> None:
        initializers = [
            onnx.numpy_helper.from_array(np.array(values, dtype=np.int64), name)
            for name, values in (
                ("starts", [0]),
                ("ends", [4]),
                ("axes", [0]),
                ("steps", [2]),
            )
        ]
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "Slice", ["x", "starts", "ends", "axes", "steps"], ["y"]
                    )
                ],
                "slice",
                [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [4])],
                [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2])],
                initializers,
            ),
            opset_imports=[helper.make_opsetid("", 10)],
        )
        path = tmp_path / "model.onnx"
        onnx.save(model, path, save_as_external_data=True, size_threshold=0)
        model = onnx.load(path, load_external_data=False)

        with pytest.raises(RuntimeError, match="external data"):
            onnx.version_converter.convert_version(model, 9)

    @pytest.mark.parametrize("shared", [None, "node", "output"])
    def test_slice_10_to_9_initializers(self, shared) -> None:
        values = {"starts": [1, 1], "ends": [3, 3], "axes": [0, -1], "steps": [1, 1]}
        initializers = [
            helper.make_tensor(name, onnx.TensorProto.INT64, [2], value)
            for name, value in values.items()
        ]
        nodes = [helper.make_node("Slice", ["x", *values], ["y"])]
        outputs = [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 2])]
        # Another node or a graph output keeps starts and axes alive.
        kept = {"starts", "axes"} if shared else set()
        for name in sorted(kept):
            output = name
            if shared == "node":
                output = f"{name}_copy"
                nodes.append(helper.make_node("Identity", [name], [output]))
            outputs.append(
                helper.make_tensor_value_info(output, onnx.TensorProto.INT64, [2])
            )
        model = helper.make_model(
            helper.make_graph(
                nodes,
                "slice",
                [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [3, 4])],
                outputs,
                initializer=initializers,
            ),
            opset_imports=[helper.make_opsetid("", 10)],
        )

        converted = onnx.version_converter.convert_version(model, 9)

        onnx.checker.check_model(converted, full_check=True)
        slice_node = next(n for n in converted.graph.node if n.op_type == "Slice")
        assert list(slice_node.input) == ["x"]
        assert {
            a.name: helper.get_attribute_value(a) for a in slice_node.attribute
        } == {"starts": [1, 1], "ends": [3, 3], "axes": [0, 1]}
        assert {t.name for t in converted.graph.initializer} == kept
        x = np.arange(12, dtype=np.float32).reshape(3, 4)
        for actual, expected in zip(
            ReferenceEvaluator(converted).run(None, {"x": x}),
            ReferenceEvaluator(model).run(None, {"x": x}),
            strict=True,
        ):
            assert_allclose(actual, expected)

    @pytest.mark.parametrize("attrs", ["", ", ceil_mode = 0", ", dilations = [1, 1]"])
    def test_max_pool_10_to_9(self, attrs) -> None:
        model = onnx.parser.parse_model(f"""
            <ir_version: 5, opset_import: ["" : 10]>
            max_pool (float[1, 1, 4, 4] x) => (float[1, 1, 2, 2] y) {{
                y = MaxPool <kernel_shape = [2, 2], strides = [2, 2]{attrs}> (x)
            }}
        """)

        converted = onnx.version_converter.convert_version(model, 9)

        onnx.checker.check_model(converted, full_check=True)
        assert {attribute.name for attribute in converted.graph.node[0].attribute} == {
            "kernel_shape",
            "strides",
        }

    @pytest.mark.parametrize(
        ("attrs", "match"),
        [("ceil_mode = 1", "ceil_mode"), ("dilations = [2, 2]", "dilation")],
    )
    def test_max_pool_10_to_9_unsupported_fails(self, attrs, match) -> None:
        model = onnx.parser.parse_model(f"""
            <ir_version: 5, opset_import: ["" : 10]>
            max_pool (float[1, 1, 5, 5] x) => (float[1, 1, N, M] y) {{
                y = MaxPool <kernel_shape = [2, 2], strides = [2, 2], {attrs}> (x)
            }}
        """)

        with pytest.raises(RuntimeError, match=match):
            onnx.version_converter.convert_version(model, 9)

    @pytest.mark.parametrize("mode", ["constant", "reflect", "edge"])
    def test_pad_11_to_10(self, mode) -> None:
        value = (
            "value = Constant <value = float {1.5}> ()" if mode == "constant" else ""
        )
        pad_inputs = "x, pads, value" if mode == "constant" else "x, pads"
        model = onnx.parser.parse_model(f"""
            <ir_version: 6, opset_import: ["" : 11]>
            pad (float[2, 3] x) => (float[4, 5] y) {{
                pads = Constant <value = int64[4] {{1, 1, 1, 1}}> ()
                {value}
                y = Pad <mode = "{mode}"> ({pad_inputs})
            }}
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        assert [node.op_type for node in converted.graph.node] == ["Pad"]
        assert list(converted.graph.node[0].input) == ["x"]
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        assert_allclose(
            ReferenceEvaluator(converted).run(None, {"x": x})[0],
            ReferenceEvaluator(model).run(None, {"x": x})[0],
        )

    def test_pad_11_to_10_dynamic_pads_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            pad (float[2, 3] x, int64[4] pads) => (float[M, N] y) {
                y = Pad (x, pads)
            }
        """)

        with pytest.raises(RuntimeError, match="must be a constant"):
            onnx.version_converter.convert_version(model, 10)

    def test_pad_11_to_10_integer_data_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            pad (int32[2, 3] x) => (int32[4, 5] y) {
                pads = Constant <value = int64[4] {1, 1, 1, 1}> ()
                y = Pad (x, pads)
            }
        """)

        with pytest.raises(RuntimeError, match="float16, float and double"):
            onnx.version_converter.convert_version(model, 10)

    def test_pad_11_to_10_float16_value(self) -> None:
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "Constant",
                        [],
                        ["pads"],
                        value=helper.make_tensor(
                            "pads", onnx.TensorProto.INT64, [2], [1, 1]
                        ),
                    ),
                    helper.make_node(
                        "Constant",
                        [],
                        ["value"],
                        value=onnx.numpy_helper.from_array(
                            np.array(1.5, dtype=np.float16), "value"
                        ),
                    ),
                    helper.make_node("Pad", ["x", "pads", "value"], ["y"]),
                ],
                "pad",
                [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [2])],
                [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [4])],
            ),
            opset_imports=[helper.make_opsetid("", 11)],
        )

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        assert {
            a.name: a.f for a in converted.graph.node[0].attribute if a.name == "value"
        } == {"value": 1.5}

    def test_pad_11_to_10_inexact_double_value_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            pad (double[1] x) => (double[3] y) {
                pads = Constant <value = int64[2] {1, 1}> ()
                value = Constant <value = double {16777217}> ()
                y = Pad (x, pads, value)
            }
        """)

        with pytest.raises(RuntimeError, match="cannot be represented exactly"):
            onnx.version_converter.convert_version(model, 10)

    @pytest.mark.parametrize("shared", [None, "node", "output"])
    @pytest.mark.parametrize("source", ["constant", "initializer"])
    def test_pad_11_to_10_inputs_removed_only_when_unused(self, source, shared) -> None:
        tensors = [
            helper.make_tensor("pads", onnx.TensorProto.INT64, [4], [1, 1, 1, 1]),
            helper.make_tensor("value", onnx.TensorProto.FLOAT, [], [1.5]),
        ]
        nodes = []
        initializers = []
        if source == "constant":
            nodes = [
                helper.make_node("Constant", [], [t.name], value=t) for t in tensors
            ]
        else:
            initializers = tensors
        nodes.append(helper.make_node("Pad", ["x", "pads", "value"], ["y"]))
        outputs = [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [4, 5])]
        # Another node or a graph output keeps pads and value alive.
        for tensor in tensors if shared else []:
            output = tensor.name
            if shared == "node":
                output = f"{tensor.name}_copy"
                nodes.append(helper.make_node("Identity", [tensor.name], [output]))
            outputs.append(
                helper.make_tensor_value_info(output, tensor.data_type, tensor.dims)
            )
        model = helper.make_model(
            helper.make_graph(
                nodes,
                "pad",
                [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2, 3])],
                outputs,
                initializer=initializers,
            ),
            opset_imports=[helper.make_opsetid("", 11)],
        )

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        pad = next(node for node in converted.graph.node if node.op_type == "Pad")
        assert list(pad.input) == ["x"]
        assert {a.name: helper.get_attribute_value(a) for a in pad.attribute} == {
            "pads": [1, 1, 1, 1],
            "value": 1.5,
        }
        constants = {
            node.output[0]
            for node in converted.graph.node
            if node.op_type == "Constant"
        }
        remaining = constants | {t.name for t in converted.graph.initializer}
        assert remaining == (set() if shared is None else {"pads", "value"})
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        for actual, expected in zip(
            ReferenceEvaluator(converted).run(None, {"x": x}),
            ReferenceEvaluator(model).run(None, {"x": x}),
            strict=True,
        ):
            assert_allclose(actual, expected)

    @pytest.mark.parametrize(
        ("attrs", "expected_attrs"),
        [
            ({}, {}),
            ({"mode": "linear"}, {"mode": b"bilinear"}),
            ({"mode": "nearest"}, {"mode": b"nearest"}),
            (
                {"mode": "cubic", "padding_mode": "border", "align_corners": 1},
                {"mode": b"bicubic", "padding_mode": b"border", "align_corners": 1},
            ),
        ],
    )
    def test_grid_sample_20_to_19(self, attrs, expected_attrs) -> None:
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("GridSample", ["x", "grid"], ["y"], **attrs)],
                "grid_sample",
                [
                    helper.make_tensor_value_info(
                        "x", onnx.TensorProto.FLOAT, [1, 1, 4, 4]
                    ),
                    helper.make_tensor_value_info(
                        "grid", onnx.TensorProto.FLOAT, [1, 2, 3, 2]
                    ),
                ],
                [
                    helper.make_tensor_value_info(
                        "y", onnx.TensorProto.FLOAT, [1, 1, 2, 3]
                    )
                ],
            ),
            opset_imports=[helper.make_opsetid("", 20)],
        )

        converted = onnx.version_converter.convert_version(model, 19)

        onnx.checker.check_model(converted, full_check=True)
        converted_attrs = {
            a.name: helper.get_attribute_value(a)
            for a in converted.graph.node[0].attribute
        }
        assert converted_attrs == expected_attrs
        feeds = {
            "x": np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4) ** 2,
            "grid": np.linspace(-1.1, 0.9, 12, dtype=np.float32).reshape(1, 2, 3, 2),
        }
        assert_allclose(
            ReferenceEvaluator(converted).run(None, feeds)[0],
            ReferenceEvaluator(model).run(None, feeds)[0],
        )

    @pytest.mark.parametrize(
        ("x_type", "grid_type"),
        [
            ("float[1, 1, 4]", "float[1, 3, 1]"),
            ("float[1, 1, 4, 4, 4]", "float[1, 2, 2, 2, 3]"),
            ("float", "float[1, 2, 3, 2]"),
        ],
    )
    def test_grid_sample_20_to_19_requires_rank_4(self, x_type, grid_type) -> None:
        model = onnx.parser.parse_model(f"""
            <ir_version: 9, opset_import: ["" : 20]>
            grid_sample ({x_type} x, {grid_type} grid) => (float y) {{
                y = GridSample (x, grid)
            }}
        """)
        # "float" parses as a scalar here, so an unknown rank needs the shape cleared.
        model.graph.output[0].type.tensor_type.ClearField("shape")
        if x_type == "float":
            model.graph.input[0].type.tensor_type.ClearField("shape")

        with pytest.raises(RuntimeError, match="known rank 4"):
            onnx.version_converter.convert_version(model, 19)

    def test_grid_sample_20_to_19_without_inputs(self) -> None:
        # Shape inference rejects this at the top level, but not inside a branch.
        model = onnx.parser.parse_model("""
            <ir_version: 9, opset_import: ["" : 20]>
            g (bool c) => (float[1, 1, 2, 2] y) {
                y = If (c) <
                    then_branch = a () => (float[1, 1, 2, 2] t) { t = GridSample () },
                    else_branch = b () => (float[1, 1, 2, 2] e) { e = GridSample () }
                >
            }
        """)

        with pytest.raises(RuntimeError, match="two inputs"):
            onnx.version_converter.convert_version(model, 19)
