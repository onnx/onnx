# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun


def _is_string_array(arr: np.ndarray) -> bool:
    if arr.dtype.kind in ("U", "S"):
        return True
    if arr.dtype.kind == "O":
        return arr.size == 0 or any(isinstance(el, (str, bytes)) for el in arr.flat)
    return False


class Where(OpRun):
    def _run(self, condition, x, y):
        if _is_string_array(x) and _is_string_array(y):
            return (np.where(condition, x.astype(object), y.astype(object)),)
        if x.dtype not in (y.dtype, object):
            raise RuntimeError(
                f"x and y should share the same dtype {x.dtype} != {y.dtype}"
            )
        return (np.where(condition, x, y).astype(x.dtype),)
