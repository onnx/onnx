# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.ops._op import OpRunUnaryNum


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid implementation that supports scalars and nd-arrays."""
    # Both branches of np.where are evaluated, so keep the exponent nonpositive.
    z = np.exp(-np.abs(x))
    return np.where(x > 0, 1.0, z) / (1.0 + z)


class Sigmoid(OpRunUnaryNum):
    def __init__(self, onnx_node, run_params):
        OpRunUnaryNum.__init__(self, onnx_node, run_params)

    def _run(self, X):
        return (sigmoid(X).astype(X.dtype),)
