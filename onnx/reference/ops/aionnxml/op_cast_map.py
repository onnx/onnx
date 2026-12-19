# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.ops.aionnxml._op_run_aionnxml import OpRunAiOnnxMl


class CastMap(OpRunAiOnnxMl):
    def _run(self, x, cast_to=None, map_form=None, max_map=None):
        dtypes = {"TO_FLOAT": np.float32, "TO_INT64": np.int64, "TO_STRING": object}
        if cast_to not in dtypes:
            raise ValueError(f"Unexpected cast_to={cast_to!r} for CastMap.")
        dtype = dtypes[cast_to]

        if map_form == "DENSE":
            result = np.empty(len(x), dtype=dtype)
            entries = enumerate(x[key] for key in sorted(x))
        elif map_form == "SPARSE":
            for key in x:
                if not 0 <= key < max_map:
                    raise ValueError(
                        f"CastMap sparse key {key} outside [0, {max_map})."
                    )
            # The schema doesn't specify the fill value. Use ONNX Runtime's padding.
            result = np.full(
                max_map, "0.f" if cast_to == "TO_STRING" else 0, dtype=dtype
            )
            entries = x.items()
        else:
            raise ValueError(f"Unexpected map_form={map_form!r} for CastMap.")

        for index, raw in entries:
            value = raw.item() if isinstance(raw, np.ndarray) else raw
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            if cast_to == "TO_STRING" and not isinstance(value, str):
                # Format the input as a float32, including six fractional digits.
                value = f"{np.float32(value):f}"
            result[index] = value
        return (result,)
