# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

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
            x = x.astype(via)
    if (
        to
        in {
            onnx.TensorProto.FLOAT8E4M3FN,
            onnx.TensorProto.FLOAT8E4M3FNUZ,
            onnx.TensorProto.FLOAT8E5M2,
            onnx.TensorProto.FLOAT8E5M2FNUZ,
        }
        and saturate
    ):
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
