# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx import helper
from onnx.reference import ReferenceEvaluator


class TestGatherDowngrade:
    def test_gather_11_to_10(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            gather (float[3, 4] data) => (float[2, 4] y) {
                indices = Constant <value = int64[2] {2, 0}> ()
                y = Gather <axis = 0> (data, indices)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        data = np.arange(12, dtype=np.float32).reshape(3, 4)
        assert_allclose(
            ReferenceEvaluator(converted).run(None, {"data": data})[0],
            ReferenceEvaluator(model).run(None, {"data": data})[0],
        )

    @pytest.mark.parametrize("dtype", ["int32", "int64"])
    @pytest.mark.parametrize("axis", [0, -2])
    @pytest.mark.parametrize("overridable", [False, True])
    def test_gather_11_to_10_dynamic_indices(self, dtype, axis, overridable) -> None:
        model = onnx.parser.parse_model(f"""
            <ir_version: 6, opset_import: ["" : 11]>
            gather (float[N, 4] data, {dtype}[2] indices) => (float[2, 4] y) {{
                y = Gather <axis = {axis}> (data, indices)
            }}
        """)
        if overridable:
            model.graph.initializer.append(
                onnx.numpy_helper.from_array(np.array([0, 1], dtype=dtype), "indices")
            )

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        # A permissive evaluator might also accept negative indices in Gather-1.
        # Check the actual indices reaching the final Gather.
        normalized = converted.graph.node[-1].input[1]
        assert normalized != "indices"
        converted.graph.output.append(
            helper.make_tensor_value_info(normalized, onnx.TensorProto.INT64, [2])
        )
        for length in (3, 5):
            data = np.arange(length * 4, dtype=np.float32).reshape(length, 4)
            indices = np.array([-1, 0], dtype=dtype)
            y, actual = ReferenceEvaluator(converted).run(
                None, {"data": data, "indices": indices}
            )
            np.testing.assert_array_equal(actual, [length - 1, 0])
            np.testing.assert_array_equal(y, data[indices])

    def test_gather_11_to_10_negative_indices_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            gather (float[3, 4] data) => (float[2, 4] y) {
                indices = Constant <value = int64[2] {0, -1}> ()
                y = Gather <axis = 0> (data, indices)
            }
        """)

        with pytest.raises(RuntimeError, match="negative indices"):
            onnx.version_converter.convert_version(model, 10)

    def test_gather_11_to_10_unloaded_external_indices_fails(self, tmp_path) -> None:
        indices = onnx.numpy_helper.from_array(
            np.array([0, -1], dtype=np.int64), "indices"
        )
        graph = helper.make_graph(
            [helper.make_node("Gather", ["data", "indices"], ["y"])],
            "gather",
            [helper.make_tensor_value_info("data", onnx.TensorProto.FLOAT, [3, 4])],
            [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 4])],
            [indices],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
        path = tmp_path / "model.onnx"
        onnx.save(model, path, save_as_external_data=True, size_threshold=0)
        model = onnx.load(path, load_external_data=False)

        with pytest.raises(RuntimeError, match="external data"):
            onnx.version_converter.convert_version(model, 10)

    @pytest.mark.parametrize("values", [[2, 0], [0, -1]])
    @pytest.mark.parametrize("raw", [False, True])
    @pytest.mark.parametrize("source", ["constant", "initializer"])
    @pytest.mark.parametrize(
        "elem_type", [onnx.TensorProto.INT32, onnx.TensorProto.INT64]
    )
    def test_gather_11_to_10_constant_indices(
        self, elem_type, source, raw, values
    ) -> None:
        if raw:
            indices = onnx.numpy_helper.from_array(
                np.array(values, dtype=helper.tensor_dtype_to_np_dtype(elem_type)),
                "indices",
            )
            assert indices.HasField("raw_data")
        else:
            indices = helper.make_tensor("indices", elem_type, [2], values)
        nodes = [helper.make_node("Gather", ["data", "indices"], ["y"])]
        initializers = []
        if source == "constant":
            nodes.insert(
                0, helper.make_node("Constant", [], ["indices"], value=indices)
            )
        else:
            initializers.append(indices)
        model = helper.make_model(
            helper.make_graph(
                nodes,
                "gather",
                [helper.make_tensor_value_info("data", onnx.TensorProto.FLOAT, [3, 4])],
                [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 4])],
                initializer=initializers,
            ),
            opset_imports=[helper.make_opsetid("", 11)],
        )

        if min(values) < 0:
            with pytest.raises(RuntimeError, match="negative indices"):
                onnx.version_converter.convert_version(model, 10)
            return
        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        data = np.arange(12, dtype=np.float32).reshape(3, 4)
        np.testing.assert_array_equal(
            ReferenceEvaluator(converted).run(None, {"data": data})[0], data[values]
        )
