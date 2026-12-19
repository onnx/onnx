# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun


def _gather_nd_impl(
    data: np.ndarray, indices: np.ndarray, batch_dims: int
) -> tuple[np.ndarray]:
    # Each component of the index tuples selects one non-batch data axis.
    # Keep the outer index dimensions intact, including empty dimensions.
    coordinates = tuple(indices[..., i] for i in range(indices.shape[-1]))
    if batch_dims:
        if data.shape[:batch_dims] != indices.shape[:batch_dims]:
            raise ValueError("GatherND batch dimensions must match.")
        # Broadcast sparse batch coordinates over the outer index dimensions.
        outer_rank = indices.ndim - batch_dims - 1
        batch_shape = indices.shape[:batch_dims] + (1,) * outer_rank
        batch = np.indices(batch_shape, sparse=True)[:batch_dims]
        coordinates = (*batch, *coordinates)
    # A single complete index tuple selects a scalar, not an ndarray.
    return (np.asarray(data[coordinates], dtype=data.dtype),)


class GatherND(OpRun):
    def _run(self, data, indices, batch_dims=None):
        return _gather_nd_impl(data, indices, batch_dims)
