# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Gemm opsets 7 to 13 check the inner dimensions of A and B and the shape of C,
as Gemm-29 does.
"""

from __future__ import annotations

import pytest

import onnx
from onnx import TensorProto, helper

VERSIONS = [7, 9, 11, 13]


def _infer(version, shapes, **attrs):
    names = ["a", "b", "c"][: len(shapes)]
    graph = helper.make_graph(
        [helper.make_node("Gemm", names, ["y"], **attrs)],
        "test",
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name, shape in zip(names, shapes, strict=False)
        ],
        [helper.make_empty_tensor_value_info("y")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", version)], ir_version=8
    )
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return [d.dim_value for d in inferred.graph.output[0].type.tensor_type.shape.dim]


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    ("a_shape", "b_shape", "attrs"),
    [
        ([2, 3], [5, 4], {}),
        ([2, 3], [4, 5], {"transB": 1}),
        ([2, 3], [3, 4], {"transA": 1}),
    ],
)
def test_rejects_incompatible_inner_dimensions(version, a_shape, b_shape, attrs):
    with pytest.raises(onnx.shape_inference.InferenceError):
        _infer(version, [a_shape, b_shape, [1]], **attrs)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("c_shape", [[1, 2, 4], [5], [3, 4], [2, 3]])
def test_rejects_c_that_does_not_broadcast_to_output(version, c_shape):
    with pytest.raises(onnx.shape_inference.InferenceError, match="input C must be"):
        _infer(version, [[2, 3], [3, 4], c_shape])


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("c_shape", [[], [1], [4], [1, 1], [2, 1], [1, 4], [2, 4]])
def test_accepts_c_that_broadcasts_to_output(version, c_shape):
    assert _infer(version, [[2, 3], [3, 4], c_shape]) == [2, 4]


@pytest.mark.parametrize("version", VERSIONS)
def test_accepts_transposed_inputs(version):
    assert _infer(version, [[3, 2], [4, 3], [2, 4]], transA=1, transB=1) == [2, 4]


@pytest.mark.parametrize("version", VERSIONS)
def test_unknown_dimensions_are_not_judged(version):
    assert _infer(version, [[2, "K"], [3, 4], ["P", "Q"]]) == [2, 4]
