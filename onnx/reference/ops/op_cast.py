# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from decimal import Decimal

import ml_dtypes
import numpy as np

import onnx
from onnx.reference.op_run import OpRun

# NumPy cannot cast the ml_dtypes types directly to or from strings, so such
# casts go through a built-in NumPy type that represents every value exactly.
_ML_DTYPES_VIA: dict[np.dtype, np.dtype] = {
    **{
        onnx.helper.tensor_dtype_to_np_dtype(t): np.dtype(np.int64)
        for t in (
            onnx.TensorProto.UINT4,
            onnx.TensorProto.INT4,
            onnx.TensorProto.UINT2,
            onnx.TensorProto.INT2,
        )
    },
    **{
        onnx.helper.tensor_dtype_to_np_dtype(t): np.dtype(np.float32)
        for t in (
            onnx.TensorProto.BFLOAT16,
            onnx.TensorProto.FLOAT8E4M3FN,
            onnx.TensorProto.FLOAT8E4M3FNUZ,
            onnx.TensorProto.FLOAT8E5M2,
            onnx.TensorProto.FLOAT8E5M2FNUZ,
            onnx.TensorProto.FLOAT8E8M0,
            onnx.TensorProto.FLOAT4E2M1,
            onnx.TensorProto.FLOAT6E2M3,
            onnx.TensorProto.FLOAT6E3M2,
        )
    },
}

_SATURATING_FLOAT8_TYPES = {
    onnx.TensorProto.FLOAT8E4M3FN,
    onnx.TensorProto.FLOAT8E4M3FNUZ,
    onnx.TensorProto.FLOAT8E5M2,
    onnx.TensorProto.FLOAT8E5M2FNUZ,
}


def _parse_low_precision_float_strings(
    x: np.ndarray,
    to: onnx.TensorProto.DataType,
    dtype: np.dtype,
    saturate: bool,
    round_mode: str,
) -> np.ndarray:
    parsed = x.astype(np.float64)

    def convert(values: np.ndarray) -> np.ndarray:
        if to == onnx.TensorProto.FLOAT8E8M0:
            return onnx.numpy_helper.to_float8e8m0(values, saturate, round_mode).astype(
                np.float64
            )
        if to in _SATURATING_FLOAT8_TYPES and saturate:
            return onnx.numpy_helper.saturate_cast(values, dtype).astype(np.float64)
        return values.astype(dtype).astype(np.float64)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if to == onnx.TensorProto.FLOAT8E8M0:
            boundary = parsed
            below = np.nextafter(boundary, -np.inf)
            above = np.nextafter(boundary, np.inf)
        else:
            # Some ml_dtypes builds cast float64 through float32.
            boundary = parsed.astype(np.float32)
            below = np.nextafter(boundary, np.float32(-np.inf)).astype(np.float64)
            above = np.nextafter(boundary, np.float32(np.inf)).astype(np.float64)
        lower = convert(below)
        upper = convert(above)

        # Compare against destination boundaries representable in the intermediate.
        different = (lower != upper) & ~(np.isnan(lower) & np.isnan(upper))
        if to == onnx.TensorProto.FLOAT8E8M0:
            significand, _ = np.frexp(np.abs(boundary))
            threshold = 0.75 if round_mode == "nearest" else 0.5
            at_boundary = significand == threshold
        else:
            finite_ends = np.isfinite(lower) & np.isfinite(upper)
            at_boundary = finite_ends & (boundary == lower / 2 + upper / 2)
            if np.any(~finite_ends & different):
                maximum = float(ml_dtypes.finfo(dtype).max)
                previous = float(
                    np.nextafter(
                        np.array(maximum, dtype=dtype),
                        np.array(-maximum, dtype=dtype),
                    )
                )
                overflow_boundary = maximum + (maximum - previous) / 2
                at_boundary |= ~finite_ends & (np.abs(boundary) == overflow_boundary)

        for index in np.ndindex(x.shape):
            if not (
                np.isfinite(parsed[index]) and different[index] and at_boundary[index]
            ):
                continue
            value = x[index]
            if isinstance(value, bytes):
                value = value.decode("ascii")
            if not isinstance(value, str):
                continue
            decimal_value = Decimal(value)
            if decimal_value.is_finite():
                binary_value = Decimal(float(boundary[index]))
                if decimal_value < binary_value:
                    parsed[index] = below[index]
                elif decimal_value > binary_value:
                    parsed[index] = above[index]
    return parsed


def cast_to(
    x: np.ndarray, to: onnx.TensorProto.DataType, saturate: bool, round_mode: str = "up"
):
    if to == onnx.TensorProto.STRING:
        via = _ML_DTYPES_VIA.get(x.dtype)
        if via is not None:
            x = x.astype(via)
        return x.astype(np.str_)

    dtype = onnx.helper.tensor_dtype_to_np_dtype(to)
    if x.dtype.kind in "OSU":
        via = _ML_DTYPES_VIA.get(dtype)
        if via is not None:
            # Parse the strings first, then apply the regular numeric cast rules.
            if via == np.dtype(np.float32):
                x = _parse_low_precision_float_strings(
                    x, to, dtype, saturate, round_mode
                )
            else:
                x = x.astype(via)
    if to in _SATURATING_FLOAT8_TYPES and saturate:
        return onnx.numpy_helper.saturate_cast(x, dtype)

    if to == onnx.TensorProto.FLOAT8E8M0:
        return onnx.numpy_helper.to_float8e8m0(x, saturate, round_mode).astype(dtype)

    return x.astype(dtype)


class Cast_1(OpRun):
    def _run(self, x, to=None):
        return (cast_to(x, to, saturate=True, round_mode="up"),)


class Cast_19(OpRun):
    def _run(self, x, to=None, saturate=None):
        return (cast_to(x, to, saturate, round_mode="up"),)


class Cast_24(OpRun):
    def _run(self, x, to=None, saturate=None, round_mode=None):
        return (cast_to(x, to, saturate, round_mode),)


class Cast_25(OpRun):
    def _run(self, x, to=None, saturate=None, round_mode=None):
        return (cast_to(x, to, saturate, round_mode),)
