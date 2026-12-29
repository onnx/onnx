# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx import helper
from onnx.reference import ReferenceEvaluator


class TestClipDowngrade:
    @pytest.mark.parametrize(
        "dtype", [onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE, None]
    )
    @pytest.mark.parametrize("bounds", [[], ["lo"], ["", "hi"]])
    def test_untyped_producer_with_omitted_bounds(self, dtype, bounds) -> None:
        nodes = [helper.make_node("Source", [], ["x"], domain="custom")]
        nodes.extend(
            helper.make_node(
                "Constant",
                [],
                [name],
                value=helper.make_tensor(
                    name, dtype or onnx.TensorProto.FLOAT, [], [0.0]
                ),
            )
            for name in bounds
            if name
        )
        nodes.append(helper.make_node("Clip", ["x", *bounds], ["y"]))
        if dtype is None:
            nodes.append(helper.make_node("Sink", ["y"], ["z"], domain="custom"))
        output = helper.make_tensor_value_info(
            "y" if dtype else "z", dtype or onnx.TensorProto.FLOAT, [2]
        )
        model = helper.make_model(
            helper.make_graph(nodes, "clip", [], [output]),
            opset_imports=[
                helper.make_opsetid("", 11),
                helper.make_opsetid("custom", 1),
            ],
        )
        if dtype == onnx.TensorProto.FLOAT16:
            converted = onnx.version_converter.convert_version(model, 10)
            clip = next(n for n in converted.graph.node if n.op_type == "Clip")
            assert {a.name: a.f for a in clip.attribute} == {
                "min": 0.0 if "lo" in bounds else -65504.0,
                "max": 0.0 if "hi" in bounds else 65504.0,
            }
        else:
            with pytest.raises(
                RuntimeError, match="both min and max" if dtype else "known data type"
            ):
                onnx.version_converter.convert_version(model, 10)

    @pytest.mark.parametrize("bounds", [("lo", "hi"), ("lo",), ("", "hi"), ()])
    def test_clip_11_to_10(self, bounds) -> None:
        nodes = []
        if "lo" in bounds:
            nodes.append(
                helper.make_node(
                    "Constant",
                    [],
                    ["lo"],
                    value=helper.make_tensor("lo", onnx.TensorProto.FLOAT, [], [-0.5]),
                )
            )
        if "hi" in bounds:
            nodes.append(
                helper.make_node(
                    "Constant",
                    [],
                    ["hi"],
                    value=helper.make_tensor("hi", onnx.TensorProto.FLOAT, [], [0.5]),
                )
            )
        nodes.append(helper.make_node("Clip", ["x", *bounds], ["y"]))
        graph = helper.make_graph(
            nodes,
            "clip",
            [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2, 3])],
            [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 3])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        assert [node.op_type for node in converted.graph.node] == ["Clip"]
        assert list(converted.graph.node[0].input) == ["x"]
        x = np.linspace(-1, 1, 6, dtype=np.float32).reshape(2, 3)
        assert_allclose(
            ReferenceEvaluator(converted).run(None, {"x": x})[0],
            ReferenceEvaluator(model).run(None, {"x": x})[0],
        )

    def test_clip_11_to_10_dynamic_bound_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            clip (float[2, 3] x, float lo) => (float[2, 3] y) {
                y = Clip (x, lo)
            }
        """)

        with pytest.raises(RuntimeError, match="must be a constant"):
            onnx.version_converter.convert_version(model, 10)

    @pytest.mark.parametrize("raw", [True, False])
    def test_clip_11_to_10_float16(self, raw) -> None:
        def bound(name, value):
            if raw:
                tensor = onnx.numpy_helper.from_array(
                    np.array(value, dtype=np.float16), name
                )
            else:
                tensor = helper.make_tensor(name, onnx.TensorProto.FLOAT16, [], [value])
            return helper.make_node("Constant", [], [name], value=tensor)

        model = helper.make_model(
            helper.make_graph(
                [
                    bound("lo", -0.5),
                    bound("hi", 0.5),
                    helper.make_node("Clip", ["x", "lo", "hi"], ["y"]),
                ],
                "clip",
                [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [4])],
                [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [4])],
            ),
            opset_imports=[helper.make_opsetid("", 11)],
        )

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        assert {a.name: a.f for a in converted.graph.node[0].attribute} == {
            "min": -0.5,
            "max": 0.5,
        }

    @pytest.mark.parametrize("bounds", [(), ("lo",), ("", "hi")])
    def test_clip_11_to_10_float16_omitted_bound(self, bounds) -> None:
        nodes = [
            helper.make_node(
                "Constant",
                [],
                [name],
                value=helper.make_tensor(name, onnx.TensorProto.FLOAT16, [], [value]),
            )
            for name, value in (("lo", -0.5), ("hi", 0.5))
            if name in bounds
        ]
        model = helper.make_model(
            helper.make_graph(
                [*nodes, helper.make_node("Clip", ["x", *bounds], ["y"])],
                "clip",
                [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [4])],
                [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [4])],
            ),
            opset_imports=[helper.make_opsetid("", 11)],
        )

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
        # Omitted Clip-11 bounds are the float16 limits, not infinities.
        lo = -0.5 if "lo" in bounds else -65504
        hi = 0.5 if "hi" in bounds else 65504
        assert {a.name: a.f for a in converted.graph.node[0].attribute} == {
            "min": lo,
            "max": hi,
        }
        x = np.array([-np.inf, -0.25, 0.25, np.inf], dtype=np.float16)
        np.testing.assert_array_equal(
            ReferenceEvaluator(converted).run(None, {"x": x})[0],
            np.array([lo, -0.25, 0.25, hi], dtype=np.float16),
        )

    def test_clip_11_to_10_double_omitted_bound_fails(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            clip (double[2] x) => (double[2] y) {
                lo = Constant <value = double {0}> ()
                y = Clip (x, lo)
            }
        """)

        with pytest.raises(RuntimeError, match="both min and max"):
            onnx.version_converter.convert_version(model, 10)

    def test_clip_11_to_10_inexact_double_bound_fails(self) -> None:
        bounds = [
            helper.make_node(
                "Constant",
                [],
                [name],
                value=helper.make_tensor(name, onnx.TensorProto.DOUBLE, [], [value]),
            )
            for name, value in (("lo", 1 + 2**-30), ("hi", 2.0))
        ]
        graph = helper.make_graph(
            [*bounds, helper.make_node("Clip", ["x", "lo", "hi"], ["y"])],
            "clip",
            [helper.make_tensor_value_info("x", onnx.TensorProto.DOUBLE, [2])],
            [helper.make_tensor_value_info("y", onnx.TensorProto.DOUBLE, [2])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])

        with pytest.raises(RuntimeError, match="cannot be represented exactly"):
            onnx.version_converter.convert_version(model, 10)
