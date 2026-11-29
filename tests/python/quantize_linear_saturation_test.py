# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator


def _quantize_model(x_type: int, y_type: int, zero_point) -> helper.ModelProto:
    node = helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"])
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("x", x_type, [None])],
        [helper.make_tensor_value_info("y", y_type, [None])],
        [
            helper.make_tensor("s", x_type, [], [1.0]),
            helper.make_tensor("zp", y_type, [], [zero_point]),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])


def test_quantize_linear_uint8_saturates_positive_overflow() -> None:
    # 3e9 is outside the int32 range and +inf cannot be cast at all: both must
    # saturate to the maximum of uint8, not fall back to the minimum.
    model = _quantize_model(TensorProto.FLOAT, TensorProto.UINT8, 128)
    x = np.array([np.inf, 3e9, 1e3, -np.inf, 7.5], dtype=np.float32)
    got = ReferenceEvaluator(model).run(None, {"x": x})[0]
    assert got.tolist() == [255, 255, 255, 0, 136]


def test_quantize_linear_float16_saturates_positive_overflow() -> None:
    model = _quantize_model(TensorProto.FLOAT16, TensorProto.UINT8, 128)
    with np.errstate(over="ignore"):
        x = np.array([np.inf, 70000, 1e3, -np.inf, 7.5], dtype=np.float16)
    got = ReferenceEvaluator(model).run(None, {"x": x})[0]
    assert got.tolist() == [255, 255, 255, 0, 136]


def test_quantize_linear_int8_saturates_both_ends() -> None:
    model = _quantize_model(TensorProto.FLOAT, TensorProto.INT8, 0)
    x = np.array([np.inf, -np.inf, 200.0, -200.0], dtype=np.float32)
    got = ReferenceEvaluator(model).run(None, {"x": x})[0]
    assert got.tolist() == [127, -128, 127, -128]


def test_quantize_linear_uint8_keeps_in_range_values() -> None:
    model = _quantize_model(TensorProto.FLOAT, TensorProto.UINT8, 128)
    x = np.array([-254.0, -128.5, 0.0, 127.4, 254.0], dtype=np.float32)
    got = ReferenceEvaluator(model).run(None, {"x": x})[0]
    assert got.tolist() == [0, 0, 128, 255, 255]

def test_quantize_linear_int8_negative_zero_point_positive_overflow() -> None:
    # -5 zero point would land on 122 for +inf if the clip ran after the add,
    # so this pins that saturation happens on the output range, not the add.
    model = _quantize_model(TensorProto.FLOAT, TensorProto.INT8, -5)
    x = np.array([np.inf, 1e9], dtype=np.float32)
    got = ReferenceEvaluator(model).run(None, {"x": x})[0]
    assert got.tolist() == [127, 127]
