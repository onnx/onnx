# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ml_dtypes
import numpy as np

from onnx.reference.ops._op import OpRunReduceNumpy

_LOW_PRECISION_FLOATS = (np.dtype(np.float16), np.dtype(ml_dtypes.bfloat16))


def _reduce_prod(data, axes, keepdims):
    orig_dtype = data.dtype
    if orig_dtype in _LOW_PRECISION_FLOATS:
        # Accumulate float16/bfloat16 in float32 to avoid intermediate overflow
        # and rounding drift when the final product is representable.
        res = np.prod(
            data.astype(np.float32),
            axis=axes,
            keepdims=keepdims,
            dtype=np.float32,
        )
        res = np.asarray(res, dtype=orig_dtype)
    else:
        res = np.prod(data, axis=axes, keepdims=keepdims, dtype=orig_dtype)
    if not keepdims and not isinstance(res, np.ndarray):
        # The runtime must return a numpy array of a single float.
        res = np.array(res)
    return res


class ReduceProd_1(OpRunReduceNumpy):
    def _run(self, data, axes=None, keepdims=None):
        axes = tuple(axes) if axes is not None else None
        res = _reduce_prod(data, axes, keepdims)
        return (res,)


class ReduceProd_18(OpRunReduceNumpy):
    def _run(self, data, axes=None, keepdims=1, noop_with_empty_axes=0):
        axes = self.handle_axes(axes, noop_with_empty_axes)

        keepdims = keepdims != 0
        res = _reduce_prod(data, axes, keepdims)
        return (res,)
