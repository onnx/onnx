# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.ops._op import OpRunUnaryNum


class Swish(OpRunUnaryNum):
    def _run(self, x, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        # Keep the sigmoid and product in at least float32 until the final cast.
        work = x.astype(np.result_type(x.dtype, np.float32), copy=False)
        z = alpha * work
        # Use exp(z) / (1 + exp(z)) for negative z to avoid overflow.
        exp = np.exp(-np.abs(z))
        sigmoid = np.where(z >= 0, 1, exp) / (1 + exp)
        return ((work * sigmoid).astype(x.dtype),)
