# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.ops.aionnxml._op_run_aionnxml import OpRunAiOnnxMl


class OneHotEncoder(OpRunAiOnnxMl):
    def _run(self, x, cats_int64s=None, cats_strings=None, zeros=None):
        if cats_int64s is not None and len(cats_int64s) > 0:
            classes = {v: i for i, v in enumerate(cats_int64s)}
        elif len(cats_strings) > 0:
            classes = {v: i for i, v in enumerate(cats_strings)}
        else:
            raise RuntimeError("No encoding was defined.")

        res = np.zeros((*x.shape, len(classes)), dtype=np.float32)
        for index, value in np.ndenumerate(x):
            category = classes.get(value)
            if category is not None:
                res[(*index, category)] = 1.0
            elif not zeros:
                raise RuntimeError(
                    f"One observation did not have any defined category at index {index}."
                )
        return (res,)
