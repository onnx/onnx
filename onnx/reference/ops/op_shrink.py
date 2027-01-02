# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math

import numpy as np

from onnx.reference.op_run import OpRun


class Shrink(OpRun):
    def _run(self, x, bias=None, lambd=None):
        add = sub = bias
        if x.dtype.kind in "iu" and math.isfinite(bias) and math.isfinite(lambd):
            # Keep comparisons and arithmetic exact beyond float64's integer range.
            lambd = math.floor(lambd)
            # Truncate the result toward zero, not the bias before applying it.
            lo, hi = math.floor(bias), math.ceil(bias)
            if lo == hi:
                # Use the low bits even when the bias itself is out of range.
                bits = np.iinfo(x.dtype).bits
                add = sub = np.asarray(lo % (1 << bits)).astype(x.dtype)
            else:
                add = np.where(x < -lo, hi, lo).astype(x.dtype)
                sub = np.where(x > lo, hi, lo).astype(x.dtype)
        return (
            np.where(
                x < -lambd,
                x + add,
                np.where(x > lambd, x - sub, 0),
            ).astype(x.dtype),
        )
