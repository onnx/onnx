# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx.reference import ReferenceEvaluator


class TestSliceDowngrade:
    @pytest.mark.parametrize("overridable", [False, True])
    def test_slice_rejects_runtime_axes(self, overridable) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            slice (float[3,3] x, int64[1] axes) => (float[M,N] y) {
                starts = Constant <value = int64[1] {0}> ()
                ends = Constant <value = int64[1] {2}> ()
                y = Slice (x, starts, ends, axes)
            }
        """)
        if overridable:
            model.graph.initializer.append(
                onnx.helper.make_tensor("axes", onnx.TensorProto.INT64, [1], [0])
            )
        onnx.checker.check_model(model, full_check=True)
        with pytest.raises(RuntimeError, match="axes must be constant"):
            onnx.version_converter.convert_version(model, 10)

    @pytest.mark.parametrize("with_steps", [False, True])
    def test_slice_omitted_axes(self, with_steps) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            slice (float[4] x) => (float[2] y) {
                starts = Constant <value = int64[1] {0}> ()
                ends = Constant <value = int64[1] {2}> ()
                y = Slice (x, starts, ends)
            }
        """)
        if with_steps:
            model.graph.initializer.append(
                onnx.helper.make_tensor("steps", onnx.TensorProto.INT64, [1], [1])
            )
            model.graph.node[-1].input.extend(["", "steps"])
        converted = onnx.version_converter.convert_version(model, 10)
        onnx.checker.check_model(converted, full_check=True)
        assert list(converted.graph.node[-1].input) == list(model.graph.node[-1].input)

    @pytest.mark.parametrize("axes", ["-1", "1"])
    def test_slice_11_to_10(self, axes) -> None:
        model = onnx.parser.parse_model(f"""
            <ir_version: 6, opset_import: ["" : 11]>
            slice (float[2, 3] x) => (float[2, 2] y) {{
                starts = Constant <value = int64[1] {{1}}> ()
                ends = Constant <value = int64[1] {{3}}> ()
                axes = Constant <value = int64[1] {{{axes}}}> ()
                y = Slice (x, starts, ends, axes)
            }}
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        slice_node = converted.graph.node[-1]
        axes_node = next(
            node
            for node in converted.graph.node
            if node.output[0] == slice_node.input[3]
        )
        assert onnx.numpy_helper.to_array(axes_node.attribute[0].t).tolist() == [1]
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        assert_allclose(
            ReferenceEvaluator(converted).run(None, {"x": x})[0],
            ReferenceEvaluator(model).run(None, {"x": x})[0],
        )

    def test_slice_11_to_10_negative_axes_unknown_rank_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            slice (float[2, 3] x) => (float[2, 2] y) {
                starts = Constant <value = int64[1] {1}> ()
                ends = Constant <value = int64[1] {3}> ()
                axes = Constant <value = int64[1] {-1}> ()
                y = Slice (x, starts, ends, axes)
            }
        """)
        model.graph.input[0].type.tensor_type.ClearField("shape")
        model.graph.output[0].type.tensor_type.ClearField("shape")

        with pytest.raises(RuntimeError, match="data rank is known"):
            onnx.version_converter.convert_version(model, 10)
