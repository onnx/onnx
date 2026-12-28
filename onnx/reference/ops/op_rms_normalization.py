# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx import TensorProto
from onnx.helper import tensor_dtype_to_np_dtype
from onnx.reference.op_run import OpRun
from onnx.reference.ops.op_reduce_mean import _mean


def _rms_normalization(
    X: np.ndarray,
    W: np.ndarray,
    axis: int = -1,
    epsilon: float = 1e-5,
    stash_type: int = TensorProto.FLOAT,
) -> np.ndarray:
    shape = X.shape
    rank = len(shape)
    if axis < 0:
        # If axis = -1 and rank of X is 4,
        # the axis is changed to -1 + 4 = 3,
        # which means the last axis.
        axis = axis + rank

    # Match the casts of X and epsilon in the RMSNormalization function body.
    dtype = tensor_dtype_to_np_dtype(stash_type)
    x_stash = X.astype(dtype)
    axes = tuple(range(axis, rank))
    mean_square = _mean(x_stash * x_stash, axes=axes, keepdims=True)
    rms = np.sqrt(mean_square + np.asarray(epsilon, dtype=dtype))
    # The result has the type of the scale W, which may differ from X.
    y_mat = (x_stash / rms).astype(W.dtype)
    # W is linear coefficient.
    Y = y_mat * W

    return Y.astype(W.dtype)


class RMSNormalization(OpRun):
    def _run(self, X, Scale, axis=None, epsilon=None, stash_type=None):
        if stash_type not in (
            TensorProto.FLOAT,
            TensorProto.FLOAT16,
            TensorProto.BFLOAT16,
            TensorProto.DOUBLE,
        ):
            raise NotImplementedError(
                f"RMSNormalization not implemented for stash_type={stash_type}."
            )
        res = _rms_normalization(
            X, Scale, axis=axis, epsilon=epsilon, stash_type=stash_type
        )
        return (res,)
