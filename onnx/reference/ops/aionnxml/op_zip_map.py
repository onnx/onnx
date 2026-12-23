# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.ops.aionnxml._op_run_aionnxml import OpRunAiOnnxMl


class ZipMap(OpRunAiOnnxMl):
    def _run(
        self,
        x: np.ndarray,
        classlabels_int64s: list[int] | None = None,
        classlabels_strings: list[str] | None = None,
    ) -> tuple[list[dict[int | str, float]]]:
        # Match schema shape inference (defs.cc) by treating empty label lists as unset.
        if bool(classlabels_int64s) == bool(classlabels_strings):
            raise ValueError(
                "ZipMap requires exactly one of 'classlabels_strings' or "
                "'classlabels_int64s' to be set."
            )
        if classlabels_int64s:
            labels: list[int] | list[str] = classlabels_int64s
        else:
            assert classlabels_strings is not None
            labels = classlabels_strings

        values = np.asarray(x)
        if values.dtype != np.float32:
            raise TypeError(
                f"ZipMap input must have dtype float32, got {values.dtype}."
            )
        if values.ndim == 1:
            rows = values.reshape(1, -1)
        elif values.ndim == 2:
            rows = values
        else:
            raise ValueError(f"ZipMap input must be 1-D or 2-D, got {values.ndim}-D.")
        if rows.shape[1] != len(labels):
            raise ValueError(
                f"ZipMap input has {rows.shape[1]} columns, expected {len(labels)} "
                f"to match the number of class labels."
            )
        result: list[dict[int | str, float]] = [
            dict(zip(labels, row.tolist(), strict=True)) for row in rows
        ]
        return (result,)
