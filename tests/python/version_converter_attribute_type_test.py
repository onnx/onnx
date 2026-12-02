# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

from onnx import TensorProto, helper, version_converter


def _upsample_model(scales: list[int] | list[float]):
    node = helper.make_node("Upsample", ["X"], ["Y"])
    node.attribute.append(helper.make_attribute("scales", scales))
    graph = helper.make_graph(
        [node],
        "upsample-attribute-kind",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 2, 2])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 8)],
    )


def test_reject_mismatched_attribute_kind() -> None:
    model = _upsample_model([1, 1, 2, 2])

    with pytest.raises(
        RuntimeError,
        match=r"attribute 'scales' expected kind fs but found is",
    ):
        version_converter.convert_version(model, 9)


def test_accept_matching_attribute_kind() -> None:
    model = _upsample_model([1.0, 1.0, 2.0, 2.0])

    converted = version_converter.convert_version(model, 9)

    assert converted.opset_import[0].version == 9
    assert [node.op_type for node in converted.graph.node] == ["Constant", "Upsample"]
