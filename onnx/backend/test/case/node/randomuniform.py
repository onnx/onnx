# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx import TensorProto, helper
from onnx.backend.test.case.base import Base
from onnx.backend.test.case.node import expect


class RandomUniform(Base):
    @staticmethod
    def export_keyed() -> None:
        state = np.array([0, 0], dtype=np.int64)
        output = np.ones(2, dtype=np.float32)
        node = helper.make_node(
            "RandomUniform",
            ["state"],
            ["output"],
            dtype=TensorProto.FLOAT,
            shape=[2],
            low=1.0,
            high=float(np.nextafter(np.float32(1.0), np.float32(2.0))),
        )
        expect(
            node,
            inputs=[state],
            outputs=[output],
            name="test_randomuniform_keyed",
        )
