# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.ops.aionnxml._op_run_aionnxml import OpRunAiOnnxMl


class CategoryMapper(OpRunAiOnnxMl):
    def _run(self, x, cats_int64s, cats_strings, default_int64, default_string):
        if x.dtype == np.int64:
            categories = dict(zip(cats_int64s, cats_strings, strict=True))
            default = default_string
            dtype = object
        else:
            categories = dict(zip(cats_strings, cats_int64s, strict=True))
            default = default_int64
            dtype = np.int64
        mapped = []
        for value in x.flat:
            key = value.decode("utf-8") if isinstance(value, bytes) else value
            mapped.append(categories.get(key, default))
        return (np.asarray(mapped, dtype=dtype).reshape(x.shape),)
