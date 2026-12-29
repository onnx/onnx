# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from onnx import ModelProto, TensorProto, checker, helper, version_converter
from onnx.reference import ReferenceEvaluator


def _make_attention_model(
    *, use_mask: bool = False, use_nonpad: bool = False
) -> ModelProto:
    inputs = [
        helper.make_tensor_value_info("Q", TensorProto.FLOAT, [1, 1, 1, 1]),
        helper.make_tensor_value_info("K", TensorProto.FLOAT, [1, 1, 2, 1]),
        helper.make_tensor_value_info("V", TensorProto.FLOAT, [1, 1, 2, 1]),
    ]
    node_inputs = ["Q", "K", "V"]
    if use_mask:
        inputs.append(helper.make_tensor_value_info("mask", TensorProto.BOOL, [1, 2]))
        node_inputs.append("mask")
    if use_nonpad:
        inputs.append(helper.make_tensor_value_info("length", TensorProto.INT64, [1]))
        node_inputs.extend(["", "", "", "length"])

    graph = helper.make_graph(
        [helper.make_node("Attention", node_inputs, ["Y"])],
        "attention",
        inputs,
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 1, 1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)])
    checker.check_model(model, full_check=True)
    return model


def _feeds() -> dict[str, np.ndarray]:
    return {
        "Q": np.zeros((1, 1, 1, 1), dtype=np.float32),
        "K": np.zeros((1, 1, 2, 1), dtype=np.float32),
        "V": np.array([[[[2.0], [6.0]]]], dtype=np.float32),
    }


@pytest.mark.parametrize(("use_mask", "expected_value"), [(False, 4.0), (True, 2.0)])
def test_attention_24_to_23_preserves_output(
    use_mask: bool, expected_value: float
) -> None:
    source = _make_attention_model(use_mask=use_mask)
    converted = version_converter.convert_version(source, 23)
    checker.check_model(converted, full_check=True)
    assert converted.opset_import[0].version == 23
    assert len(converted.graph.node) == 1
    assert converted.graph.node[0].op_type == "Attention"
    assert list(converted.graph.node[0].input) == list(source.graph.node[0].input)
    assert list(converted.graph.node[0].output) == ["Y"]

    # Zero queries and keys give equal attention scores. The unmasked case
    # averages both values; the masked case attends only to the first value.
    feeds = _feeds()
    if use_mask:
        feeds["mask"] = np.array([[True, False]])
    expected = np.array([[[[expected_value]]]], dtype=np.float32)
    for model in (source, converted):
        np.testing.assert_allclose(
            ReferenceEvaluator(model).run(None, feeds)[0], expected
        )


def test_attention_24_to_23_rejects_nonpad_kv_seqlen() -> None:
    source = _make_attention_model(use_nonpad=True)
    feeds = _feeds()
    feeds["length"] = np.array([1], dtype=np.int64)
    # Only the first key is valid, so the second value must not contribute.
    np.testing.assert_allclose(
        ReferenceEvaluator(source).run(None, feeds)[0],
        np.array([[[[2.0]]]], dtype=np.float32),
    )
    with pytest.raises(
        RuntimeError, match=r"nonpad_kv_seqlen input.*not supported in opset 23"
    ):
        version_converter.convert_version(source, 23)
