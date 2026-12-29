# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from onnx import TensorProto, checker, helper, numpy_helper, version_converter
from onnx.reference import ReferenceEvaluator


@pytest.mark.parametrize(
    ("ratio", "expected_ratio"), [(None, 0.5), (0.25, 0.25), (0.0, 0.0)]
)
def test_dropout_11_to_12_ratio_input(
    ratio: float | None, expected_ratio: float
) -> None:
    attrs = {} if ratio is None else {"ratio": ratio}
    node = helper.make_node("Dropout", ["X"], ["Y", "mask"], **attrs)
    graph = helper.make_graph(
        [node],
        "dropout_11",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])],
        [
            helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3]),
            helper.make_tensor_value_info("mask", TensorProto.BOOL, [2, 3]),
        ],
    )
    source = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    checker.check_model(source, full_check=True)

    converted = version_converter.convert_version(source, 12)
    checker.check_model(converted, full_check=True)
    assert converted.opset_import[0].version == 12
    constant, dropout = converted.graph.node
    assert constant.op_type == "Constant"
    assert dropout.op_type == "Dropout"
    assert list(dropout.input) == ["X", constant.output[0]]
    assert list(dropout.output) == ["Y", "mask"]
    assert all(attr.name != "ratio" for attr in dropout.attribute)
    value = helper.get_node_attr_value(constant, "value")
    assert value.data_type == TensorProto.FLOAT
    assert list(value.dims) == []
    np.testing.assert_array_equal(
        numpy_helper.to_array(value), np.array(expected_ratio, dtype=np.float32)
    )

    # Both opsets are inference-only here: the upgraded optional training_mode
    # input is omitted, so the output is unchanged and the mask is all True.
    x = np.array([[-3, -1, 0], [1, 2, 4]], dtype=np.float32)
    for model in (source, converted):
        y, mask = ReferenceEvaluator(model).run(None, {"X": x})
        np.testing.assert_array_equal(y, x)
        np.testing.assert_array_equal(mask, np.ones_like(x, dtype=bool))
