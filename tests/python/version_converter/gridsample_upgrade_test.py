# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from onnx import TensorProto, checker, helper, version_converter
from onnx.reference import ReferenceEvaluator


@pytest.mark.parametrize(
    ("source_mode", "target_mode", "expected_value"),
    [
        ("bilinear", b"linear", 256.0),
        ("bicubic", b"cubic", 361.0),
        ("nearest", b"nearest", 0.0),
        (None, None, 256.0),
    ],
)
def test_gridsample_19_to_20_modes(
    source_mode: str | None, target_mode: bytes | None, expected_value: float
) -> None:
    attrs = {"align_corners": 1, "padding_mode": "zeros"}
    if source_mode is not None:
        attrs["mode"] = source_mode
    node = helper.make_node("GridSample", ["X", "grid"], ["Y"], **attrs)
    graph = helper.make_graph(
        [node],
        "grid_sample",
        [
            helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 4, 4]),
            helper.make_tensor_value_info("grid", TensorProto.FLOAT, [1, 1, 1, 2]),
        ],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 1, 1])],
    )
    source = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    checker.check_model(source, full_check=True)

    converted = version_converter.convert_version(source, 20)
    checker.check_model(converted, full_check=True)
    assert converted.opset_import[0].version == 20
    assert len(converted.graph.node) == 1
    converted_node = converted.graph.node[0]
    assert converted_node.op_type == "GridSample"
    converted_attrs = {
        attr.name: helper.get_attribute_value(attr) for attr in converted_node.attribute
    }
    assert converted_attrs.get("mode") == target_mode
    assert converted_attrs["align_corners"] == 1
    assert converted_attrs["padding_mode"] == b"zeros"

    # With align_corners=1, grid (0, 0) samples pixel coordinates (1.5, 1.5).
    # An impulse at (1, 1) contributes 1/4 for bilinear and (19/32)**2 for
    # bicubic (cubic coefficient -0.75). Nearest rounds to (2, 2).
    image = np.zeros((1, 1, 4, 4), dtype=np.float32)
    image[0, 0, 1, 1] = 1024
    feeds = {"X": image, "grid": np.zeros((1, 1, 1, 2), dtype=np.float32)}
    expected = np.array([[[[expected_value]]]], dtype=np.float32)
    for model in (source, converted):
        np.testing.assert_allclose(
            ReferenceEvaluator(model).run(None, feeds)[0], expected, rtol=0, atol=1e-5
        )
