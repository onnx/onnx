# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

import onnx
from onnx import helper


class TestIfDowngrade:
    def test_if_11_to_10(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            if_same (bool cond) => (float[2] y) {
                y = If (cond) <
                    then_branch = then_graph () => (float[2] a) {
                        a = Constant <value = float[2] {1, 2}> ()
                    },
                    else_branch = else_graph () => (float[2] b) {
                        b = Constant <value = float[2] {3, 4}> ()
                    }
                >
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)

    def test_if_11_to_10_different_branch_shapes_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            if_different (bool cond) => (float[N] y) {
                y = If (cond) <
                    then_branch = then_graph () => (float[2] a) {
                        a = Constant <value = float[2] {1, 2}> ()
                    },
                    else_branch = else_graph () => (float[3] b) {
                        b = Constant <value = float[3] {3, 4, 5}> ()
                    }
                >
            }
        """)

        with pytest.raises(RuntimeError, match="same shape"):
            onnx.version_converter.convert_version(model, 10)

    @staticmethod
    def _if_model(then_shape, else_shape, out_shape) -> onnx.ModelProto:
        def branch(name, shape):
            return helper.make_graph(
                [helper.make_node("Identity", [f"{name}_in"], [f"{name}_out"])],
                name,
                [],
                [
                    helper.make_tensor_value_info(
                        f"{name}_out", onnx.TensorProto.FLOAT, shape
                    )
                ],
            )

        node = helper.make_node(
            "If",
            ["cond"],
            ["y"],
            then_branch=branch("then", then_shape),
            else_branch=branch("else", else_shape),
        )
        return helper.make_model(
            helper.make_graph(
                [node],
                "if",
                [
                    helper.make_tensor_value_info("cond", onnx.TensorProto.BOOL, []),
                    helper.make_tensor_value_info(
                        "then_in", onnx.TensorProto.FLOAT, then_shape
                    ),
                    helper.make_tensor_value_info(
                        "else_in", onnx.TensorProto.FLOAT, else_shape
                    ),
                ],
                [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, out_shape)],
            ),
            opset_imports=[helper.make_opsetid("", 11)],
        )

    def test_if_11_to_10_different_branch_ranks_fails(self) -> None:
        model = self._if_model([], [1], None)

        with pytest.raises(RuntimeError, match="rank"):
            onnx.version_converter.convert_version(model, 10)

    @pytest.mark.parametrize(
        ("then_shape", "else_shape"),
        [(["N"], ["M"]), ([None], [2]), ([None], [None])],
    )
    def test_if_11_to_10_unchecked_shapes(self, then_shape, else_shape) -> None:
        model = self._if_model(then_shape, else_shape, None)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
