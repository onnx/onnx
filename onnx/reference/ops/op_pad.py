# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun

_MIN_REFLECT_AXIS_LENGTH = 2


def _is_bytes_array(arr: np.ndarray) -> bool:
    if arr.dtype.kind == "S":
        return True
    if arr.dtype.kind == "O" and arr.size > 0:
        return all(isinstance(el, bytes) for el in arr.flat)
    return False


def _is_string_array(arr: np.ndarray) -> bool:
    if arr.dtype.kind in ("U", "S"):
        return True
    if arr.dtype.kind == "O":
        return arr.size == 0 or any(isinstance(el, (str, bytes)) for el in arr.flat)
    return False


def _is_string_pad(data: np.ndarray, constant_values) -> bool:
    if data.dtype.kind in ("U", "S"):
        return True
    if data.dtype.kind == "O":
        if data.size > 0:
            return any(isinstance(el, (str, bytes)) for el in data.flat)
        if constant_values is None or isinstance(constant_values, (str, bytes)):
            return True
        if isinstance(constant_values, np.ndarray):
            return _is_string_array(constant_values)
        return False
    return isinstance(constant_values, (str, bytes)) or (
        isinstance(constant_values, np.ndarray) and _is_string_array(constant_values)
    )


def _default_constant_value(data: np.ndarray):
    if _is_bytes_array(data):
        return b""
    if _is_string_array(data):
        return ""
    if data.dtype == np.bool_:
        return False
    return 0


def _pad_impl(data, raw_pads, mode, constant_values=None, axes=None):
    if mode is None:
        mode = "constant"
    is_string = _is_string_pad(data, constant_values)
    if constant_values is None:
        constant_values = _default_constant_value(data)
    if is_string:
        data = data.astype(object)
        if mode == "constant":
            constant_values = (
                constant_values.astype(object)
                if isinstance(constant_values, np.ndarray)
                else np.array(constant_values, dtype=object)
            )

    input_rank = data.ndim
    if axes is None:
        axes = list(range(input_rank))
    else:
        axes = [axis if axis >= 0 else axis + input_rank for axis in axes]
    num_axes = len(axes)
    if num_axes * 2 != len(raw_pads):
        raise RuntimeError(
            "The number of elements in raw_pads should be 2 times the number of axes"
        )

    pad_width = [(0, 0)] * input_rank
    for i, axis in enumerate(axes):
        pad_begin = raw_pads[i]
        pad_end = raw_pads[num_axes + i]
        pad_width[axis] = (pad_begin, pad_end)

    output_shape = tuple(
        dim + int(begin) + int(end)
        for dim, (begin, end) in zip(data.shape, pad_width, strict=True)
    )
    if any(dim < 0 for dim in output_shape):
        raise ValueError(
            f"Padding results in a negative output dimension: {output_shape}"
        )

    # Negative pads crop; numpy.pad rejects them, so slice the crop out first.
    overcropped = any(
        max(-int(begin), 0) + max(-int(end), 0) > dim
        for dim, (begin, end) in zip(data.shape, pad_width, strict=True)
    )
    data = data[
        tuple(
            slice(-begin if begin < 0 else None, end if end < 0 else None)
            for begin, end in pad_width
        )
    ]
    pad_width = [(max(begin, 0), max(end, 0)) for begin, end in pad_width]

    if overcropped:
        if mode != "constant":
            raise ValueError(f"Mode {mode!r} cannot pad an overcropped input")
        return np.full(output_shape, constant_values, dtype=data.dtype)

    if mode == "reflect":
        for axis, (begin, end) in enumerate(pad_width):
            if (begin or end) and data.shape[axis] < _MIN_REFLECT_AXIS_LENGTH:
                raise ValueError(
                    "Reflect padding requires an axis length of at least 2 "
                    f"after cropping, but axis {axis} has length {data.shape[axis]}"
                )
            max_pad = data.shape[axis] - 1
            if begin > max_pad or end > max_pad:
                raise ValueError(
                    "Reflect padding cannot exceed the cropped axis length minus 1: "
                    f"axis {axis} has length {data.shape[axis]} and pads {(begin, end)}"
                )

    if mode == "constant":
        return np.pad(
            data, pad_width=pad_width, mode=mode, constant_values=constant_values
        ).astype(data.dtype)
    return np.pad(data, pad_width=pad_width, mode=mode).astype(data.dtype)


class Pad_1(OpRun):
    def _run(self, data, paddings=None, mode=None, value=None):
        if value is None or (
            _is_string_array(data)
            and all(a.name != "value" for a in self.onnx_node.attribute)
        ):
            value = _default_constant_value(data)
        return (_pad_impl(data, paddings, mode=mode, constant_values=value),)


class Pad_2(OpRun):
    def _run(self, data, pads=None, mode=None, value=None):
        if value is None or (
            _is_string_array(data)
            and all(a.name != "value" for a in self.onnx_node.attribute)
        ):
            value = _default_constant_value(data)
        return (_pad_impl(data, pads, mode=mode, constant_values=value),)


class Pad_11(OpRun):
    def _run(self, data, pads, constant_value=None, mode=None):
        if constant_value is None:
            constant_value = _default_constant_value(data)
        return (
            _pad_impl(data, pads, mode=mode, constant_values=constant_value, axes=None),
        )


class Pad_18(OpRun):
    def _run(self, data, pads, constant_value=None, axes=None, mode=None):
        if constant_value is None:
            constant_value = _default_constant_value(data)
        return (
            _pad_impl(data, pads, mode=mode, constant_values=constant_value, axes=axes),
        )
