# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.backend.test.case.base import Base
from onnx.backend.test.case.node import expect
from onnx.helper import make_node


class OneHotEncoder(Base):
    @staticmethod
    def export_integer_categories() -> None:
        categories = [7, 2, 5]
        node = make_node(
            "OneHotEncoder",
            ["X"],
            ["Y"],
            domain="ai.onnx.ml",
            cats_int64s=categories,
            zeros=0,
        )
        x = np.array([[5, 7], [2, 5]], dtype=np.int64)
        y = (x[..., None] == np.array(categories, dtype=np.int64)).astype(np.float32)
        expect(
            node,
            inputs=[x],
            outputs=[y],
            name="test_ai_onnx_ml_one_hot_encoder_integer_categories",
        )

    @staticmethod
    def export_string_categories_with_unknown() -> None:
        categories = ["red", "blue", "green"]
        node = make_node(
            "OneHotEncoder",
            ["X"],
            ["Y"],
            domain="ai.onnx.ml",
            cats_strings=categories,
            zeros=1,
        )
        x = np.array(["green", "unknown", "red", "blue"], dtype=object)
        y = (x[..., None] == np.array(categories, dtype=object)).astype(np.float32)
        expect(
            node,
            inputs=[x],
            outputs=[y],
            name="test_ai_onnx_ml_one_hot_encoder_string_categories_with_unknown",
        )
