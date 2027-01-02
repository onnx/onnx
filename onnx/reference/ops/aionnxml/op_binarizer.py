# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.ops.aionnxml._op_run_aionnxml import OpRunAiOnnxMl


def compute_binarizer(
    x: np.ndarray, threshold: float | None = None
) -> tuple[np.ndarray]:
    return ((x > threshold).astype(x.dtype),)


class Binarizer(OpRunAiOnnxMl):
    def _run(
        self, x: np.ndarray, threshold: float | None = None
    ) -> tuple[np.ndarray]:
        return compute_binarizer(x, threshold)
