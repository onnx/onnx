# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from onnx.reference.ops._op import OpRunBinaryNumpy

if TYPE_CHECKING:
    from onnx.onnx_pb import NodeProto


class Sub(OpRunBinaryNumpy):
    def __init__(self, onnx_node: NodeProto, run_params: dict[str, Any]) -> None:
        OpRunBinaryNumpy.__init__(self, np.subtract, onnx_node, run_params)
