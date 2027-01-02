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
    inputs = []
    nodes = []
    for name, shape in zip(names, shapes, strict=True):
        if shape is not None:
            inputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
            continue
        # A runtime Reshape leaves the intermediate tensor's rank unknown.
        data, target = f"{name}_data", f"{name}_shape"
        inputs.append(helper.make_tensor_value_info(data, TensorProto.FLOAT, [None]))
        inputs.append(helper.make_tensor_value_info(target, TensorProto.INT64, [None]))
        nodes.append(helper.make_node("Reshape", [data, target], [name]))
    nodes.append(helper.make_node("Gemm", names, ["y"], **attrs))
    graph = helper.make_graph(
        nodes,
        "test",
        inputs,
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, None])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", version)], ir_version=8
    )
    onnx.checker.check_model(model)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    dims = inferred.graph.output[0].type.tensor_type.shape.dim
    return [d.dim_value if d.HasField("dim_value") else None for d in dims]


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


@pytest.mark.parametrize("version", VERSIONS)
def test_symbolic_dimensions_do_not_hide_bias_mismatch(version):
    a_shape = ["M", 3]
    b_shape = ["K", 4]
    assert _infer(version, [a_shape, b_shape, [5, 4]]) == [None, 4]
    with pytest.raises(onnx.shape_inference.InferenceError, match="input C must be"):
        _infer(version, [a_shape, b_shape, [5, 5]])


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    ("a_shape", "b_shape", "c_shape", "attrs"),
    [
        (None, [3, 4], [5], {}),
        ([2, 3], None, [3, 1], {}),
        (None, [3, 4], [5], {"beta": 0.0}),
        (None, [4, 3], [3], {"transB": 1}),
        ([3, 2], None, [3, 1], {"transA": 1}),
        (None, None, [1, 2, 4], {}),
    ],
)
def test_rejects_invalid_c_with_unknown_matrix_shape(
    version, a_shape, b_shape, c_shape, attrs
):
    with pytest.raises(onnx.shape_inference.InferenceError, match="input C must be"):
        _infer(version, [a_shape, b_shape, c_shape], **attrs)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    ("a_shape", "b_shape", "c_shape"),
    [(None, [3, 4], [5, 4]), ([2, 3], None, [5]), (None, None, [5, 4])],
)
def test_c_does_not_constrain_unknown_output_dimensions(
    version, a_shape, b_shape, c_shape
):
    expected = _infer(version, [a_shape, b_shape, [1]])
    assert _infer(version, [a_shape, b_shape, c_shape]) == expected


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(("a_shape", "b_shape"), [([3], None), (None, [3])])
def test_known_input_must_be_a_matrix_when_other_shape_is_unknown(
    version, a_shape, b_shape
):
    with pytest.raises(onnx.shape_inference.InferenceError, match="rank 2"):
        _infer(version, [a_shape, b_shape, [1]])


@pytest.mark.parametrize("version", VERSIONS)
def test_zero_beta_still_requires_broadcastable_c(version):
    assert _infer(version, [[2, 3], [3, 4], [4]], beta=0.0) == [2, 4]
    with pytest.raises(onnx.shape_inference.InferenceError, match="input C must be"):
        _infer(version, [[2, 3], [3, 4], [5]], beta=0.0)
