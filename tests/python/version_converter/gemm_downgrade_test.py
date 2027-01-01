# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx import helper
from onnx.reference import ReferenceEvaluator


class TestGemmDowngrade:
    @pytest.mark.parametrize("inputs", [["a", "b"], ["a", "b", ""], ["a", "b", "c"]])
    def test_gemm_11_to_10(self, inputs) -> None:
        graph = helper.make_graph(
            [helper.make_node("Gemm", inputs, ["y"], alpha=2.0)],
            "gemm",
            [
                helper.make_tensor_value_info("a", onnx.TensorProto.FLOAT, [2, 3]),
                helper.make_tensor_value_info("b", onnx.TensorProto.FLOAT, [3, 4]),
                helper.make_tensor_value_info("c", onnx.TensorProto.FLOAT, [4]),
            ],
            [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 4])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        gemm = converted.graph.node[-1]
        assert len(gemm.input) == 3
        assert all(gemm.input)
        feeds = {
            "a": np.arange(6, dtype=np.float32).reshape(2, 3),
            "b": np.arange(12, dtype=np.float32).reshape(3, 4),
            "c": np.arange(4, dtype=np.float32),
        }
        assert_allclose(
            ReferenceEvaluator(converted).run(None, feeds)[0],
            ReferenceEvaluator(model).run(None, feeds)[0],
        )

    def test_gemm_11_to_8(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            gemm (float[2, 3] a, float[3, 4] b) => (float[2, 4] y) {
                y = Gemm (a, b)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 8)

        onnx.checker.check_model(converted, full_check=True)
        assert [node.op_type for node in converted.graph.node] == ["Constant", "Gemm"]

    @pytest.mark.parametrize("inputs", [["a", "b"], ["a", "b", ""]])
    @pytest.mark.parametrize(
        "elem_type",
        [
            onnx.TensorProto.FLOAT16,
            onnx.TensorProto.FLOAT,
            onnx.TensorProto.DOUBLE,
            onnx.TensorProto.UINT32,
            onnx.TensorProto.UINT64,
            onnx.TensorProto.INT32,
            onnx.TensorProto.INT64,
        ],
    )
    def test_gemm_11_to_10_missing_c_types(self, elem_type, inputs) -> None:
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("Gemm", inputs, ["y"])],
                "gemm",
                [
                    helper.make_tensor_value_info("a", elem_type, [2, 3]),
                    helper.make_tensor_value_info("b", elem_type, [3, 4]),
                ],
                [helper.make_tensor_value_info("y", elem_type, [2, 4])],
            ),
            opset_imports=[helper.make_opsetid("", 11)],
        )

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        constant, gemm = converted.graph.node
        assert gemm.input[2] == constant.output[0]
        zero = constant.attribute[0].t
        assert zero.data_type == elem_type
        assert list(zero.dims) == []
        value = onnx.numpy_helper.to_array(zero)
        assert value.dtype == helper.tensor_dtype_to_np_dtype(elem_type)
        assert value.item() == 0
        assert not np.signbit(value)
        dtype = helper.tensor_dtype_to_np_dtype(elem_type)
        feeds = {
            "a": np.arange(6).reshape(2, 3).astype(dtype),
            "b": np.arange(12).reshape(3, 4).astype(dtype),
        }
        np.testing.assert_array_equal(
            ReferenceEvaluator(converted).run(None, feeds)[0],
            feeds["a"] @ feeds["b"],
        )
