# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun


class ConstantOfShape(OpRun):
    def _run(self, data, value: np.ndarray | None = None):
        if value is None:
            fill = np.float32(0)
        else:
            if value.size != 1:
                raise ValueError(
                    f"Operator ConstantOfShape ({self.onnx_node.name!r}) expects a single element tensor as value, but the size of 'value' is {value.size}."
                )
            fill = value.flat[0]

        try:
            res = np.full(tuple(data), fill)
        except TypeError as e:
            raise RuntimeError(
                f"Unable to create a constant of shape {data!r} with value {fill!r} "
                f"(raw value={value!r})."
            ) from e
        return (res,)
