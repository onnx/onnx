# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun


class Upsample(OpRun):
    def _run(self, x, scales, mode=None):
        # Upsample-7 passes scales as a FLOATS attribute, Upsample-9 as a tensor.
        scales = np.asarray(scales)
        if mode == "nearest" and np.array_equal(scales, scales.astype(np.int64)):
            r = x
            for axis, s in enumerate(scales):
                if s == 1:
                    continue
                r = np.repeat(r, int(s), axis=axis)
            return (r,)
        raise RuntimeError(f"Not implemented for mode={mode!r} and scale={scales!r}.")
