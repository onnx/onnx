# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Shape inference checks the rank of constant inputs that the operator text
describes as 1-D (or as a single value) before reading their values.
"""

from __future__ import annotations

import numpy as np
import pytest

import onnx
from onnx import TensorProto, helper, numpy_helper


def _infer(
    op_type,
    version,
    x_shape,
    constants,
    *,
    shapeless_input=None,
    runtime_input=None,
    **attrs,
):
    names = ["x", *constants]
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, x_shape)]
    value_info = []
    if shapeless_input is not None:
        value_info.append(
            helper.make_tensor_value_info(shapeless_input, TensorProto.INT64, None)
        )
    if runtime_input is not None:
        inputs.append(
            helper.make_tensor_value_info(runtime_input, TensorProto.INT64, None)
        )
    graph = helper.make_graph(
        [helper.make_node(op_type, names, ["y"], **attrs)],
        "test",
        inputs,
        [helper.make_empty_tensor_value_info("y")],
        [
            numpy_helper.from_array(value, name)
            for name, value in constants.items()
            if value is not None
        ],
        value_info=value_info,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", version)], ir_version=10
    )
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return [
        d.dim_value if d.HasField("dim_value") else None
        for d in inferred.graph.output[0].type.tensor_type.shape.dim
    ]


def _i64(values, shape=None):
    array = np.array(values, dtype=np.int64)
    return array if shape is None else array.reshape(shape)


SLICE_VERSIONS = [10, 11, 13]
SQUEEZE_VERSIONS = [13, 21, 23, 24, 25, 30]
UNSQUEEZE_VERSIONS = [13, 21, 23, 24, 25, 30]
SPLIT_VERSIONS = [13, 18]


@pytest.mark.parametrize("version", SLICE_VERSIONS)
@pytest.mark.parametrize("name", ["starts", "ends", "axes", "steps"])
def test_slice_rejects_rank_2_input(version, name):
    constants = {
        "starts": _i64([0, 0]),
        "ends": _i64([2, 2]),
        "axes": _i64([0, 1]),
        "steps": _i64([1, 1]),
    }
    constants[name] = constants[name].reshape(1, 2)
    with pytest.raises(onnx.shape_inference.InferenceError, match=f"'{name}' must"):
        _infer("Slice", version, [4, 5], constants)


@pytest.mark.parametrize("version", SLICE_VERSIONS)
def test_slice_accepts_1d_inputs(version):
    constants = {
        "starts": _i64([1, 0]),
        "ends": _i64([3, 2]),
        "axes": _i64([0, 1]),
        "steps": _i64([1, 1]),
    }
    assert _infer("Slice", version, [4, 5], constants) == [2, 2]


@pytest.mark.parametrize("version", SLICE_VERSIONS)
@pytest.mark.parametrize("name", ["axes", "steps"])
@pytest.mark.parametrize("rank", [1, 2])
def test_slice_optional_initializer_without_declared_shape(version, name, rank):
    constants = {
        "starts": _i64([0]),
        "ends": _i64([4]),
        "axes": _i64([1]),
        "steps": _i64([2]),
    }
    if rank == 1:
        assert _infer("Slice", version, [4, 7], constants, shapeless_input=name) == [
            4,
            2,
        ]
        return
    constants[name] = constants[name].reshape(1, 1)
    with pytest.raises(onnx.shape_inference.InferenceError, match=f"'{name}' must"):
        _infer("Slice", version, [4, 7], constants, shapeless_input=name)


@pytest.mark.parametrize("version", SLICE_VERSIONS)
@pytest.mark.parametrize("name", ["axes", "steps"])
def test_slice_optional_runtime_input_without_declared_shape(version, name):
    constants = {"starts": _i64([0]), "ends": _i64([4]), "axes": _i64([1])}
    constants[name] = None
    assert _infer("Slice", version, [4, 7], constants, runtime_input=name) == [
        None,
        None,
    ]


@pytest.mark.parametrize("version", SLICE_VERSIONS)
def test_slice_omitted_axes_with_steps(version):
    constants = {"starts": _i64([0]), "ends": _i64([4]), "": None, "steps": _i64([2])}
    assert _infer("Slice", version, [4, 7], constants) == [2, 7]


@pytest.mark.parametrize("version", SLICE_VERSIONS)
def test_slice_still_accepts_scalar_inputs(version):
    # Rank 0 is outside the operator text but is read as one value today; left as is.
    constants = {"starts": _i64(1), "ends": _i64(3)}
    assert _infer("Slice", version, [4, 5], constants) == [2, 5]


@pytest.mark.parametrize("version", SQUEEZE_VERSIONS)
@pytest.mark.parametrize("shape", [(), (1, 1)])
def test_squeeze_rejects_axes_that_are_not_1d(version, shape):
    with pytest.raises(onnx.shape_inference.InferenceError, match="'axes' must"):
        _infer("Squeeze", version, [1, 3], {"axes": _i64([0], shape)})


@pytest.mark.parametrize("version", SQUEEZE_VERSIONS)
def test_squeeze_accepts_1d_axes(version):
    assert _infer("Squeeze", version, [1, 3], {"axes": _i64([0])}) == [3]


@pytest.mark.parametrize("version", UNSQUEEZE_VERSIONS)
def test_unsqueeze_rejects_rank_2_axes(version):
    with pytest.raises(onnx.shape_inference.InferenceError, match="'axes' must"):
        _infer("Unsqueeze", version, [3], {"axes": _i64([0], (1, 1))})


@pytest.mark.parametrize("version", UNSQUEEZE_VERSIONS)
@pytest.mark.parametrize("shape", [(), (1,)])
def test_unsqueeze_accepts_scalar_and_1d_axes(version, shape):
    assert _infer("Unsqueeze", version, [3], {"axes": _i64([0], shape)}) == [1, 3]


def test_center_crop_pad_rejects_rank_2_shape():
    with pytest.raises(onnx.shape_inference.InferenceError, match="'shape' must"):
        _infer("CenterCropPad", 18, [4, 5], {"shape": _i64([2, 3], (1, 2))})


def test_center_crop_pad_accepts_1d_shape():
    assert _infer("CenterCropPad", 18, [4, 5], {"shape": _i64([2, 3])}) == [2, 3]


@pytest.mark.parametrize("shape", [(2,), (1, 2), (0,)])
def test_trilu_rejects_k_with_more_or_less_than_one_value(shape):
    k = np.zeros(shape, dtype=np.int64)
    with pytest.raises(onnx.shape_inference.InferenceError, match="'k' must hold"):
        _infer("Trilu", 14, [3, 3], {"k": k})


@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_trilu_accepts_k_with_one_value(shape):
    assert _infer("Trilu", 14, [3, 3], {"k": _i64([1], shape)}) == [3, 3]


def _infer_split(
    version, x_shape, split, n_outputs, *, declare_split_without_shape=False
):
    outputs = [f"y{i}" for i in range(n_outputs)]
    graph = helper.make_graph(
        [helper.make_node("Split", ["x", "split"], outputs)],
        "test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, x_shape)],
        [helper.make_empty_tensor_value_info(name) for name in outputs],
        [numpy_helper.from_array(split, "split")],
    )
    if declare_split_without_shape:
        graph.value_info.append(
            helper.make_tensor_value_info("split", TensorProto.INT64, None)
        )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", version)], ir_version=10
    )
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return [
        [d.dim_value for d in output.type.tensor_type.shape.dim]
        for output in inferred.graph.output
    ]


@pytest.mark.parametrize("version", SPLIT_VERSIONS)
@pytest.mark.parametrize("shape", [(), (1, 2)])
def test_split_rejects_split_that_is_not_1d(version, shape):
    split = np.array([2, 2] if shape else 4, dtype=np.int64).reshape(shape)
    n_outputs = 2 if shape else 1
    with pytest.raises(
        onnx.shape_inference.InferenceError, match="expected to have rank 1"
    ):
        _infer_split(version, [4, 3], split, n_outputs)


@pytest.mark.parametrize("version", SPLIT_VERSIONS)
def test_split_accepts_1d_split(version):
    split = np.array([1, 3], dtype=np.int64)
    assert _infer_split(version, [4, 3], split, 2) == [[1, 3], [3, 3]]


@pytest.mark.parametrize("version", SPLIT_VERSIONS)
def test_split_rejects_rank_2_initializer_when_value_info_omits_shape(version):
    split = _i64([[2, 2]])
    with pytest.raises(
        onnx.shape_inference.InferenceError,
        match="Input 'split' must have rank 1 but has rank 2",
    ):
        _infer_split(version, [4, 3], split, 2, declare_split_without_shape=True)


@pytest.mark.parametrize("version", SPLIT_VERSIONS)
def test_split_accepts_vector_initializer_when_value_info_omits_shape(version):
    split = _i64([2, 2])
    shapes = _infer_split(version, [4, 3], split, 2, declare_split_without_shape=True)
    assert shapes == [[2, 3], [2, 3]]
