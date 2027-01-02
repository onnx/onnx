# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pytest

import onnx
from onnx import helper, numpy_helper, version_converter
from onnx.reference import ReferenceEvaluator


def _upgrade(
    op_type: str, attributes: dict, dtype: np.dtype, output_shape: list[int]
) -> onnx.ModelProto:
    elem_type = helper.np_dtype_to_tensor_dtype(dtype)
    graph = helper.make_graph(
        [helper.make_node(op_type, ["x"], ["y"], **attributes)],
        "upgrade",
        [helper.make_tensor_value_info("x", elem_type, [4])],
        [helper.make_tensor_value_info("y", elem_type, output_shape)],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 10)], ir_version=5
    )
    onnx.checker.check_model(model, full_check=True)
    converted = version_converter.convert_version(model, 11)
    onnx.checker.check_model(converted, full_check=True)
    return converted


def _constants(model: onnx.ModelProto) -> list[np.ndarray]:
    return [
        numpy_helper.to_array(node.attribute[0].t)
        for node in model.graph.node
        if node.op_type == "Constant"
    ]


@pytest.mark.parametrize(
    "dtype", [np.dtype(t) for t in (np.float16, np.float32, np.float64)], ids=str
)
class TestClipPadUpgrade:
    @pytest.mark.parametrize(
        "attributes",
        [{"min": -0.1}, {"max": 6.0}, {"min": -0.1, "max": 6.0}],
        ids=["min", "max", "min_max"],
    )
    def test_clip_10_to_11(self, attributes: dict, dtype: np.dtype) -> None:
        converted = _upgrade("Clip", attributes, dtype, [4])
        assert all(constant.dtype == dtype for constant in _constants(converted))

        x = np.array([-100, -0.05, 5, 100], dtype=dtype)
        lower = np.float32(attributes.get("min", -np.inf)).astype(dtype)
        upper = np.float32(attributes.get("max", np.inf)).astype(dtype)
        (y,) = ReferenceEvaluator(converted).run(None, {"x": x})
        assert isinstance(y, np.ndarray)
        assert y.dtype == dtype
        np.testing.assert_array_equal(y, np.clip(x, lower, upper))

    @pytest.mark.parametrize("value", [None, 0.1])
    def test_pad_10_to_11(self, value: float | None, dtype: np.dtype) -> None:
        attributes = {"pads": [1, 2]} | ({} if value is None else {"value": value})
        converted = _upgrade("Pad", attributes, dtype, [7])

        x = np.array([1, 2, 3, 4], dtype=dtype)
        (y,) = ReferenceEvaluator(converted).run(None, {"x": x})
        assert isinstance(y, np.ndarray)
        assert y.dtype == dtype
        pad = np.float32(value or 0).astype(dtype)
        np.testing.assert_array_equal(y, np.pad(x, (1, 2), constant_values=pad))


@pytest.mark.parametrize(
    "value",
    [
        0.0,
        -0.0,
        0.1,
        1.0,
        -2.5,
        1 + 2**-11,  # tie, rounds down to even
        1 + 3 * 2**-11,  # tie, rounds up to even
        2 - 2**-12,  # rounds up to the next exponent
        65504.0,
        65519.0,
        65520.0,
        -3.4e38,
        2.0**-14,
        2.0**-14 - 2.0**-26,  # rounds up to the smallest normal value
        2.0**-24,
        2.0**-25,
        3 * 2.0**-25,
        np.inf,
        np.nan,
    ],
)
def test_pad_10_to_11_float16_rounding(value: float) -> None:
    dtype = np.dtype(np.float16)
    (constant,) = _constants(
        _upgrade("Pad", {"pads": [0, 1], "value": value}, dtype, [5])
    )
    with np.errstate(over="ignore"):
        expected = np.float32(value).astype(dtype)
    np.testing.assert_array_equal(constant, expected)
    assert np.signbit(constant) == np.signbit(expected)
