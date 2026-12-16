# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun
from onnx.reference.ops.op_matmul import numpy_matmul


class GroupedMatMul(OpRun):
    def _run(self, x, weights, group_indices, bias=None, transB=0):
        if transB:
            weights = weights.swapaxes(-1, -2)
        m, s = group_indices.shape
        groups, k, n = weights.shape
        if x.shape != (m, k):
            raise ValueError(f"Expected input shape {(m, k)}, got {x.shape}.")
        if bias is not None and bias.shape != (groups, n):
            raise ValueError(f"Expected bias shape {(groups, n)}, got {bias.shape}.")

        output = np.empty((m * s, n), dtype=x.dtype)
        if group_indices.size:
            # Group the selections by expert without gathering M*S weight matrices.
            indices = group_indices.ravel()
            order = np.argsort(indices)
            sorted_indices = indices[order]
            if sorted_indices[0] < 0 or sorted_indices[-1] >= groups:
                raise ValueError(f"Group indices must be in [0, {groups}).")
            boundaries = np.flatnonzero(sorted_indices[1:] != sorted_indices[:-1]) + 1
            for slots in np.split(order, boundaries):
                group = indices[slots[0]]
                # Preserve the one-row MatMul and its output dtype before adding bias.
                rows = x[slots // s, None, :]
                values = numpy_matmul(rows, weights[group])[:, 0, :]
                if bias is not None:
                    values += bias[group]
                output[slots] = values
        return (output.reshape(m, s, n),)
