# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ml_dtypes
import numpy as np

from onnx.reference.op_run import OpRun

# Accumulate float16/bfloat16 in float32: np.einsum cannot accumulate with
# bfloat16 output and accumulates float16 in float16, causing premature
# overflow and precision saturation.
_ACCUMULATE_IN_FLOAT32 = (np.dtype(np.float16), np.dtype(ml_dtypes.bfloat16))


class Einsum(OpRun):
    def _run(self, *args, equation=None):
        if not isinstance(equation, str):
            raise TypeError(f"equation must be string but is {type(equation)!r}.")
        equation = equation.strip()
        if not equation:
            raise TypeError("equation is empty.")
        dtype = args[0].dtype
        if dtype in _ACCUMULATE_IN_FLOAT32:
            promoted = [arg.astype(np.float32) for arg in args]
            return (
                np.asarray(np.einsum(equation, *promoted, optimize=True)).astype(dtype),
            )
        try:
            return (np.einsum(equation, *args, optimize=True),)
        except TypeError:
            return (np.einsum(equation, *args),)
