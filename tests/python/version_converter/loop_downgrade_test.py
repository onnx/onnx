# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

import onnx


class TestLoopDowngrade:
    def test_loop_11_to_10(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            loop (int64 m, bool cond, float[2] x) => (float[2] y) {
                y = Loop (m, cond, x) <
                    body = body_graph (int64 i, bool c, float[2] x_in) => (bool c_out, float[2] x_out) {
                        c_out = Identity (c)
                        x_out = Identity (x_in)
                    }
                >
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)

    def test_loop_11_to_10_without_carried_dependency_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            loop (int64 m, bool cond) => (float[N, 2] s) {
                s = Loop (m, cond) <
                    body = body_graph (int64 i, bool c) => (bool c_out, float[2] v) {
                        c_out = Identity (c)
                        v = Constant <value = float[2] {1, 2}> ()
                    }
                >
            }
        """)

        with pytest.raises(RuntimeError, match="loop-carried dependency"):
            onnx.version_converter.convert_version(model, 10)
