# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ml_dtypes
import numpy as np

from onnx.reference.op_run import OpRun

_LOW_PRECISION_FLOATS = (np.dtype(np.float16), np.dtype(ml_dtypes.bfloat16))


class CumProd(OpRun):
    def _run(self, x, axis, exclusive=None, reverse=None):
        axis = np.asarray(axis)
        if axis.ndim != 0:
            raise ValueError(f"Axis must be a rank-0 tensor, got `{axis.ndim}`.")
        orig_dtype = x.dtype
        # Accumulate float16/bfloat16 in float32 to avoid intermediate overflow,
        # underflow, and rounding drift when outputs are representable.
        work_x = x.astype(np.float32) if orig_dtype in _LOW_PRECISION_FLOATS else x
        if reverse:
            rev_indices = [slice(0, s) for s in work_x.shape]
            rev_indices[axis] = slice(None, None, -1)
            work_x = work_x[tuple(rev_indices)]
        if exclusive:
            indices_c = [slice(0, s) for s in work_x.shape]
            indices_d = [slice(0, s) for s in work_x.shape]
            indices_c[axis] = slice(0, -1)
            indices_d[axis] = slice(1, work_x.shape[axis])
            res = np.ones(work_x.shape, dtype=work_x.dtype)
            np.cumprod(work_x[tuple(indices_c)], axis=axis, out=res[tuple(indices_d)])
        else:
            res = np.cumprod(work_x, axis=axis, dtype=work_x.dtype)
        if reverse:
            res = res[tuple(rev_indices)]
        if orig_dtype in _LOW_PRECISION_FLOATS:
            res = res.astype(orig_dtype)
        return (res,)
