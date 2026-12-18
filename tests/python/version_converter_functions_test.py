# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

import onnx.version_converter
from onnx import TensorProto, checker, helper
from onnx.reference import ReferenceEvaluator


class TestVersionConverter:
    @pytest.mark.parametrize("model_domain", ["", "ai.onnx"])
    @pytest.mark.parametrize("target_version", [12, 14])
    def test_reject_incompatible_function_schemas(
        self, target_version: int, model_domain: str
    ) -> None:
        function = helper.make_function(
            "local",
            "IdentityFn",
            ["X"],
            ["Y"],
            [helper.make_node("Identity", ["X"], ["Y"])],
            [helper.make_opsetid("", 13)],
        )
        graph = helper.make_graph(
            [helper.make_node("IdentityFn", ["X"], ["Y"], domain="local")],
            "function_schema_boundary",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(
            graph,
            functions=[function],
            opset_imports=[
                helper.make_opsetid(model_domain, 13),
                helper.make_opsetid("local", 1),
            ],
        )
        checker.check_model(model)
        original = model.SerializeToString()
        with pytest.raises(
            onnx.version_converter.ConvertError,
            match="Cannot preserve model-local functions at the requested opset",
        ):
            onnx.version_converter.convert_version(model, target_version)
        assert model.SerializeToString() == original

    def test_nested_function_schema_boundary(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 9, opset_import: ["" : 17, "local" : 1]>
            main (bool cond, float[2] x) => (float[1] y) {
                y = local.ConditionalMean(cond, x)
            }
            <domain: "local", opset_import: ["" : 17]>
            ConditionalMean (cond, x) => (y) {
                y = If <then_branch: graph = then_graph () => (float[1] a) {
                    a = ReduceMean <axes: ints = [0]> (x)
                }, else_branch: graph = else_graph () => (float[1] b) {
                    b = ReduceMean <axes: ints = [0]> (x)
                }> (cond)
            }
        """)
        checker.check_model(model)
        converted = onnx.version_converter.convert_version(model, 16)
        assert list(converted.functions) == list(model.functions)
        with pytest.raises(onnx.version_converter.ConvertError, match="ReduceMean"):
            onnx.version_converter.convert_version(model, 18)

    def test_function_default_graph_attribute_boundary(self) -> None:
        # The default graph is reachable only through attribute_proto: no node
        # of the function body holds it.
        default_branch = helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    [],
                    ["c"],
                    value=helper.make_tensor("c", TensorProto.FLOAT, [2], [1.0, 3.0]),
                ),
                helper.make_node("ReduceMean", ["c"], ["m"], axes=[0]),
            ],
            "default_branch",
            [],
            [helper.make_tensor_value_info("m", TensorProto.FLOAT, [1])],
        )
        if_node = helper.make_node("If", ["cond"], ["y"])
        for branch in ("then_branch", "else_branch"):
            if_node.attribute.append(
                onnx.AttributeProto(
                    name=branch, ref_attr_name="branch", type=onnx.AttributeProto.GRAPH
                )
            )
        function = helper.make_function(
            "local",
            "DefaultBranch",
            ["cond"],
            ["y"],
            [if_node],
            [helper.make_opsetid("", 17)],
            attribute_protos=[helper.make_attribute("branch", default_branch)],
        )
        graph = helper.make_graph(
            [helper.make_node("DefaultBranch", ["cond"], ["y"], domain="local")],
            "default_graph_attribute",
            [helper.make_tensor_value_info("cond", TensorProto.BOOL, [])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(
            graph,
            functions=[function],
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid("local", 1),
            ],
        )
        checker.check_model(model)
        converted = onnx.version_converter.convert_version(model, 16)
        assert list(converted.functions) == list(model.functions)
        with pytest.raises(onnx.version_converter.ConvertError, match="ReduceMean"):
            onnx.version_converter.convert_version(model, 18)

    @pytest.mark.parametrize("sparse_indices", [False, True])
    def test_preserve_function_with_unloaded_external_constant(
        self, sparse_indices: bool
    ) -> None:
        tensor = TensorProto(
            name="c",
            data_type=TensorProto.INT64 if sparse_indices else TensorProto.FLOAT,
            dims=[1],
        )
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in (
            ("location", "not_in_working_directory.bin"),
            ("offset", "0"),
            ("length", "8" if sparse_indices else "4"),
        ):
            entry = tensor.external_data.add()
            entry.key = key
            entry.value = value
        if sparse_indices:
            values = helper.make_tensor("values", TensorProto.FLOAT, [1], [1.0])
            sparse = helper.make_sparse_tensor(values, tensor, [1])
            constant = helper.make_node("Constant", [], ["C"], sparse_value=sparse)
        else:
            constant = helper.make_node("Constant", [], ["C"], value=tensor)
        function = helper.make_function(
            "local",
            "ConstFn",
            ["X"],
            ["Y"],
            [
                constant,
                helper.make_node("Abs", ["C"], ["Y"]),
            ],
            [helper.make_opsetid("", 13)],
        )
        graph = helper.make_graph(
            [helper.make_node("ConstFn", ["X"], ["Y"], domain="local")],
            "external_constant_function",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(
            graph,
            functions=[function],
            opset_imports=[
                helper.make_opsetid("", 13),
                helper.make_opsetid("local", 1),
            ],
        )
        converted = onnx.version_converter.convert_version(model, 14)
        assert list(converted.functions) == list(model.functions)

    @pytest.mark.parametrize("target_version", [13, 14, 15])
    def test_preserve_local_functions(self, target_version: int) -> None:
        function = helper.make_function(
            "local",
            "AbsFn",
            ["X"],
            ["Y"],
            [helper.make_node("Abs", ["X"], ["Y"])],
            [helper.make_opsetid("", 13)],
        )
        graph = helper.make_graph(
            [helper.make_node("AbsFn", ["X"], ["Y"], domain="local")],
            "local_function",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(
            graph,
            functions=[function],
            opset_imports=[
                helper.make_opsetid("", 14),
                helper.make_opsetid("local", 1),
            ],
        )
        checker.check_model(model)
        converted = onnx.version_converter.convert_version(model, target_version)
        assert list(converted.functions) == list(model.functions)
        assert converted.opset_import[0].version == target_version
        checker.check_model(converted)
        feeds = {"X": np.array([2.0], dtype=np.float32)}
        np.testing.assert_array_equal(
            ReferenceEvaluator(converted).run(None, feeds)[0], feeds["X"]
        )
