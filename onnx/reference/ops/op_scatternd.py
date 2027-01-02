# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun
from onnx.reference.ops._scatter import scatter_mean


def _has_string_array(data: np.ndarray, updates: np.ndarray) -> bool:
    if data.dtype.kind in ("U", "S") or updates.dtype.kind in ("U", "S"):
        return True
    if data.dtype.kind == "O" or updates.dtype.kind == "O":
        non_empty = [
            arr for arr in (data, updates) if arr.dtype.kind == "O" and arr.size > 0
        ]
        if non_empty:
            return any(
                isinstance(el, (str, bytes)) for arr in non_empty for el in arr.flat
            )
        return True
    return False


def _scatter_nd_impl(data, indices, updates, reduction=None):
    if reduction == "mean":

        def update_pairs():
            for i in np.ndindex(indices.shape[:-1]):
                yield tuple(indices[i]), updates[i]

        return scatter_mean(data, update_pairs)
    is_string = _has_string_array(data, updates)
    if is_string:
        output = np.array(data, dtype=object, copy=True)
        updates = updates.astype(object, copy=False)
    else:
        output = np.copy(data)
    for i in np.ndindex(indices.shape[:-1]):
        idx = tuple(indices[i])
        if reduction == "add":
            output[idx] += updates[i]
        elif reduction == "mul":
            output[idx] *= updates[i]
        elif reduction == "max":
            if is_string:
                output[idx] = np.maximum(
                    np.asarray(output[idx], dtype=object),
                    np.asarray(updates[i], dtype=object),
                )
            else:
                output[idx] = np.maximum(output[idx], updates[i])
        elif reduction == "min":
            if is_string:
                output[idx] = np.minimum(
                    np.asarray(output[idx], dtype=object),
                    np.asarray(updates[i], dtype=object),
                )
            else:
                output[idx] = np.minimum(output[idx], updates[i])
        else:
            output[idx] = updates[i]
    return output


class ScatterND(OpRun):
    def _run(self, data, indices, updates, reduction=None):
        y = _scatter_nd_impl(data, indices, updates, reduction=reduction)
        return (y,)
