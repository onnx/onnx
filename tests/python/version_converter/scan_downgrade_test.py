# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

import onnx
from onnx import helper


class TestScanDowngrade:
    def test_scan_11_to_10_negative_axes(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            scan (float[2, 3] x) => (float[2, 3] y) {
                y = Scan (x) <
                    num_scan_inputs = 1,
                    scan_input_axes = [-1],
                    scan_output_axes = [-1],
                    body = body_graph (float[2] e) => (float[2] o) {
                        o = Identity (e)
                    }
                >
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        axes = {
            attribute.name: list(attribute.ints)
            for attribute in converted.graph.node[0].attribute
            if attribute.name.endswith("_axes")
        }
        assert axes == {"scan_input_axes": [1], "scan_output_axes": [1]}

    @pytest.mark.parametrize("attr", ["scan_input_axes", "scan_output_axes"])
    def test_scan_11_to_10_negative_axes_unknown_rank_fails(self, attr) -> None:
        body = helper.make_graph(
            [helper.make_node("Identity", ["e"], ["o"])],
            "body",
            [helper.make_tensor_value_info("e", onnx.TensorProto.FLOAT, None)],
            [helper.make_tensor_value_info("o", onnx.TensorProto.FLOAT, None)],
        )
        scan = helper.make_node(
            "Scan", ["x"], ["y"], num_scan_inputs=1, body=body, **{attr: [-1]}
        )
        model = helper.make_model(
            helper.make_graph(
                [scan],
                "scan",
                [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, None)],
                [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)],
            ),
            opset_imports=[helper.make_opsetid("", 11)],
        )

        with pytest.raises(
            RuntimeError, match="rank of each affected scan value is known"
        ):
            onnx.version_converter.convert_version(model, 10)
