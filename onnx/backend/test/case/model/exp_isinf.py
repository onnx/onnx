# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx import TensorProto, helper
from onnx.backend.test.case.base import Base
from onnx.backend.test.case.model import expect


class ExpIsInf(Base):
    @staticmethod
    def export() -> None:
        x = np.array([0, 80, np.inf, -np.inf, np.nan], dtype=np.float32)
        # Positive infinity stays infinite, but negative infinity maps to zero.
        y = np.array([False, False, True, False, False], dtype=np.bool_)
        graph = helper.make_graph(
            [
                helper.make_node("Exp", ["x"], ["exp"]),
                helper.make_node("IsInf", ["exp"], ["y"]),
            ],
            "exp_isinf_model",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)],
            [helper.make_tensor_value_info("y", TensorProto.BOOL, y.shape)],
        )
        model = helper.make_model_gen_version(
            graph,
            producer_name="backend-test",
            opset_imports=[helper.make_opsetid("", 20)],
        )
        expect(model, inputs=[x], outputs=[y], name="test_exp_isinf_model")
