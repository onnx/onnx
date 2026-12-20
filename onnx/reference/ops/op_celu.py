# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun


def _vcelu1(x: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    positive_input = np.maximum(0, x)
    negative_input = np.minimum(0, x)
    if alpha < 0 and np.isfinite(alpha):
        # expm1 can overflow before multiplication even if the result fits.
        scaled = negative_input.astype(np.float64) / alpha
        large = scaled > 700.0
        result = np.empty_like(scaled)
        result[~large] = alpha * np.expm1(scaled[~large])
        result[large] = -np.exp(scaled[large] + np.log(-float(alpha))) - alpha
    elif alpha > 0:
        # A quotient of -inf already gives the correct saturation at -alpha.
        with np.errstate(over="ignore"):
            scaled = negative_input / alpha
        result = alpha * np.expm1(scaled)
    else:
        result = alpha * np.expm1(negative_input / alpha)
    return positive_input + result


class Celu(OpRun):
    def _run(self, x, alpha=None):
        return (_vcelu1(x, alpha).astype(x.dtype),)
