# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun
from onnx.reference.ops._scatter import scatter_accumulator, scatter_mean


def _scatter_nd_impl(data, indices, updates, reduction=None):
    if reduction == "mean":

        def update_pairs():
            for i in np.ndindex(indices.shape[:-1]):
                yield tuple(indices[i]), updates[i]

        return scatter_mean(data, update_pairs)
    output = scatter_accumulator(data, reduction)
    for i in np.ndindex(indices.shape[:-1]):
        if reduction == "add":
            output[tuple(indices[i])] += updates[i]
        elif reduction == "mul":
            output[tuple(indices[i])] *= updates[i]
        elif reduction == "max":
            output[tuple(indices[i])] = np.maximum(
                output[tuple(indices[i])], updates[i]
            )
        elif reduction == "min":
            output[tuple(indices[i])] = np.minimum(
                output[tuple(indices[i])], updates[i]
            )
        else:
            output[tuple(indices[i])] = updates[i]
    return output.astype(data.dtype, copy=False)


class ScatterND(OpRun):
    def _run(self, data, indices, updates, reduction=None):
        y = _scatter_nd_impl(data, indices, updates, reduction=reduction)
        return (y,)
