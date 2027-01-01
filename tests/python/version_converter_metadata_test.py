# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import struct

import pytest

import onnx.version_converter
from onnx import TensorProto, checker, helper


class TestVersionConverter:
    @pytest.mark.parametrize("target_version", [13, 14, 15])
    def test_preserve_graph_and_node_metadata(self, target_version: int) -> None:
        branch = helper.make_graph(
            [
                helper.make_node("Add", ["X", "W"], ["A"]),
                helper.make_node("Abs", ["A"], ["B"]),
            ],
            "branch",
            [],
            [helper.make_tensor_value_info("B", TensorProto.FLOAT, [1])],
            [helper.make_tensor("W", TensorProto.FLOAT, [1], [1.0])],
            value_info=[helper.make_tensor_value_info("A", TensorProto.FLOAT, [1])],
        )
        helper.set_metadata_props(branch, {"branch": "graph"})
        helper.set_metadata_props(branch.node[0], {"branch": "node"})
        for obj in (branch.output[0], branch.value_info[0], branch.initializer[0]):
            helper.set_metadata_props(obj, {"branch": obj.name})
        graph = helper.make_graph(
            [
                helper.make_node(
                    "If", ["cond"], ["Y"], then_branch=branch, else_branch=branch
                )
            ],
            "metadata",
            [
                helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [1]),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])],
        )
        helper.set_metadata_props(graph, {"graph": "value"})
        helper.set_metadata_props(graph.node[0], {"node": "value"})
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
        converted = onnx.version_converter.convert_version(model, target_version)
        checker.check_model(converted)
        assert converted.graph.metadata_props == model.graph.metadata_props
        assert converted.graph.node[0].metadata_props == graph.node[0].metadata_props
        for attr in converted.graph.node[0].attribute:
            assert attr.g.metadata_props == branch.metadata_props
            assert attr.g.node[0].metadata_props == branch.node[0].metadata_props
            assert attr.g.output[0].metadata_props == branch.output[0].metadata_props
            assert (
                attr.g.value_info[0].metadata_props
                == branch.value_info[0].metadata_props
            )
            assert (
                attr.g.initializer[0].metadata_props
                == branch.initializer[0].metadata_props
            )

    def test_preserve_replaced_node_metadata(self) -> None:
        graph = helper.make_graph(
            [helper.make_node("Upsample", ["X", "scales"], ["Y"])],
            "replacement",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
            [helper.make_tensor("scales", TensorProto.FLOAT, [1], [2.0])],
        )
        helper.set_metadata_props(graph.node[0], {"origin": "upsample"})
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)])
        converted = onnx.version_converter.convert_version(model, 10)
        checker.check_model(converted)
        assert converted.graph.node[0].op_type == "Resize"
        assert converted.graph.node[0].metadata_props == graph.node[0].metadata_props

    @pytest.mark.parametrize("target_version", [17, 18, 19])
    @pytest.mark.parametrize("raw", [False, True])
    def test_preserve_value_and_initializer_metadata(
        self, target_version: int, raw: bool
    ) -> None:
        weight = helper.make_tensor("W", TensorProto.FLOAT, [1], [1.0], raw=False)
        if raw:
            weight = helper.make_tensor(
                "W", TensorProto.FLOAT, [1], struct.pack("<f", 1.0), raw=True
            )
        graph = helper.make_graph(
            [
                helper.make_node("Add", ["X", "W"], ["A"]),
                helper.make_node("Neg", ["A"], ["Y"]),
            ],
            "values",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])],
            [weight],
            value_info=[helper.make_tensor_value_info("A", TensorProto.FLOAT, [1])],
        )
        objects = [
            graph.input[0],
            graph.value_info[0],
            graph.output[0],
            graph.initializer[0],
        ]
        for index, obj in enumerate(objects):
            helper.set_metadata_props(obj, {"source": str(index), "another": "value"})
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        converted = onnx.version_converter.convert_version(model, target_version)
        checker.check_model(converted, full_check=True)
        result = [
            converted.graph.input[0],
            converted.graph.value_info[0],
            converted.graph.output[0],
            converted.graph.initializer[0],
        ]
        assert [list(obj.metadata_props) for obj in result] == [
            list(obj.metadata_props) for obj in objects
        ]

    def test_adapter_temporary_does_not_inherit_value_metadata(self) -> None:
        graph = helper.make_graph(
            [
                helper.make_node("Softmax", ["X"], ["Y"], axis=1),
                helper.make_node("Identity", ["Y"], ["Z"]),
            ],
            "softmax",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4])],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [2, 3, 4])],
            value_info=[
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, 4])
            ],
        )
        helper.set_metadata_props(graph.value_info[0], {"output": "original"})
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
        converted = onnx.version_converter.convert_version(model, 13)
        checker.check_model(converted, full_check=True)
        infos = {value.name: value for value in converted.graph.value_info}
        assert infos["Y"].metadata_props == graph.value_info[0].metadata_props
        assert all(
            not value.metadata_props for name, value in infos.items() if name != "Y"
        )

    def test_distinct_metadata_for_input_and_output_with_same_name(self) -> None:
        graph = helper.make_graph(
            [helper.make_node("Identity", ["X"], ["Y"])],
            "passthrough",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])],
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1]),
            ],
        )
        helper.set_metadata_props(graph.input[0], {"role": "input"})
        helper.set_metadata_props(graph.output[0], {"role": "output"})
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        converted = onnx.version_converter.convert_version(model, 18)
        checker.check_model(converted, full_check=True)
        assert converted.graph.input[0].metadata_props == graph.input[0].metadata_props
        assert (
            converted.graph.output[0].metadata_props == graph.output[0].metadata_props
        )

    def test_value_info_uses_shape_updated_by_adapter(self) -> None:
        model = onnx.parser.parse_model("""<ir_version: 6, opset_import: ["" : 9]>
            graph (float[2, 3] x) => (float[2, 3] y) {
                y = Scan (x) <num_scan_inputs = 1,
                    body = body_graph (float[3] e) => (float[3] o) { o = Identity (e) }>
            }""")
        value_info = model.graph.value_info.add()
        value_info.CopyFrom(model.graph.input[0])
        helper.set_metadata_props(value_info, {"source": "input"})
        checker.check_model(model, full_check=True)
        converted = onnx.version_converter.convert_version(model, 8)
        checker.check_model(converted, full_check=True)
        assert converted.graph.value_info[0].type == converted.graph.input[0].type
        assert converted.graph.value_info[0].metadata_props == value_info.metadata_props
