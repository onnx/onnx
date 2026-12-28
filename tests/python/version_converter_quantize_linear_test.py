# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from onnx import TensorProto, checker, helper, version_converter
from onnx.reference import ReferenceEvaluator
from onnx.reference.ops.op_dequantize_linear import DequantizeLinear_25


class DequantizeLinear(DequantizeLinear_25):
    # The reference evaluator registers DequantizeLinear only from opset 19.
    # Its scalar uint8 path has the same semantics at opsets 12 and 13.
    op_domain = ""


def _make_model(
    op_type, scale_shape=(), *, scale_input=False, zero="scalar", axis=None
):
    quantize = op_type == "QuantizeLinear"
    x_type = TensorProto.FLOAT if quantize else TensorProto.UINT8
    y_type = TensorProto.UINT8 if quantize else TensorProto.FLOAT
    inputs = [helper.make_tensor_value_info("x", x_type, [4])]
    initializers = []
    names = ["x", "scale"]
    if scale_input:
        inputs.append(
            helper.make_tensor_value_info("scale", TensorProto.FLOAT, scale_shape)
        )
    else:
        scale = [0.5] if scale_shape == () else [0.25, 0.5, 1.0, 2.0]
        initializers.append(
            helper.make_tensor("scale", TensorProto.FLOAT, scale_shape, scale)
        )
    if zero == "empty":
        names.append("")
    elif zero != "absent":
        names.append("zero")
        if zero == "unknown":
            inputs.append(
                helper.make_tensor_value_info("zero", TensorProto.UINT8, None)
            )
        else:
            shape, values = ([], [7]) if zero == "scalar" else ([4], [7] * 4)
            initializers.append(
                helper.make_tensor("zero", TensorProto.UINT8, shape, values)
            )

    attrs = {} if axis is None else {"axis": axis}
    graph = helper.make_graph(
        [helper.make_node(op_type, names, ["y"], **attrs)],
        op_type,
        inputs,
        [helper.make_tensor_value_info("y", y_type, [4])],
        initializers,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7
    )


@pytest.mark.parametrize("op_type", ["QuantizeLinear", "DequantizeLinear"])
@pytest.mark.parametrize("axis", [None, 0])
@pytest.mark.parametrize("scale_input", [False, True])
@pytest.mark.parametrize("zero", ["absent", "empty", "scalar"])
def test_downgrade_per_tensor_to_12(op_type, axis, scale_input, zero):
    model = _make_model(op_type, scale_input=scale_input, zero=zero, axis=axis)
    checker.check_model(model, full_check=True)
    converted = version_converter.convert_version(model, 12)
    assert converted.opset_import[0].version == 12
    assert not converted.graph.node[0].attribute
    checker.check_model(converted, full_check=True)

    x = (
        np.array([-0.25, 0.75, 1.25, 512.0], dtype=np.float32)
        if op_type == "QuantizeLinear"
        else np.array([0, 5, 7, 255], dtype=np.uint8)
    )
    feed = {"x": x}
    if scale_input:
        feed["scale"] = np.array(0.5, dtype=np.float32)
    expected = ReferenceEvaluator(model, new_ops=[DequantizeLinear]).run(None, feed)[0]
    actual = ReferenceEvaluator(converted, new_ops=[DequantizeLinear]).run(None, feed)[
        0
    ]
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("op_type", ["QuantizeLinear", "DequantizeLinear"])
@pytest.mark.parametrize(
    ("scale_shape", "scale_input", "zero", "message"),
    [
        ((4,), False, "absent", "scale must be a known scalar"),
        (None, True, "absent", "scale must be a known scalar"),
        ((), False, "vector", "zero point must be a known scalar"),
        ((), False, "unknown", "zero point must be a known scalar"),
    ],
)
def test_reject_unsupported_13_to_12(op_type, scale_shape, scale_input, zero, message):
    model = _make_model(
        op_type, scale_shape, scale_input=scale_input, zero=zero, axis=0
    )
    with pytest.raises(RuntimeError, match=message):
        version_converter.convert_version(model, 12)
