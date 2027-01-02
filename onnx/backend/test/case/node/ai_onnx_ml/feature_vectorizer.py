# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.backend.test.case.base import Base
from onnx.backend.test.case.node import expect
from onnx.helper import make_node


class FeatureVectorizer(Base):
    @staticmethod
    def export_feature_vectorizer() -> None:
        node = make_node(
            "FeatureVectorizer",
            inputs=["X0", "X1", "X2"],
            outputs=["Y"],
            domain="ai.onnx.ml",
            inputdimensions=[2, 2, 3],
        )
        x0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        x1 = np.array([[7.0, 8.0], [9.0, 10.0]], dtype=np.float32)
        x2 = np.array([[11.0, 12.0], [13.0, 14.0]], dtype=np.float32)
        # Truncate x0 to 2 features, keep x1 at 2, and zero-pad x2 to 3.
        y = np.concatenate(
            [
                x0[:, :2],
                x1,
                np.pad(x2, ((0, 0), (0, 1))),
            ],
            axis=1,
        ).astype(np.float32)
        expect(
            node,
            inputs=[x0, x1, x2],
            outputs=[y],
            name="test_ai_onnx_ml_feature_vectorizer",
        )

    @staticmethod
    def export_int64() -> None:
        node = make_node(
            "FeatureVectorizer",
            inputs=["X0", "X1"],
            outputs=["Y"],
            domain="ai.onnx.ml",
            inputdimensions=[2, 2],
        )
        x0 = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
        x1 = np.array([[7], [8]], dtype=np.int64)
        # Outputs are always float32 even when inputs have an integer type.
        y = np.concatenate(
            [x0[:, :2], np.pad(x1, ((0, 0), (0, 1)))],
            axis=1,
        ).astype(np.float32)
        expect(
            node,
            inputs=[x0, x1],
            outputs=[y],
            name="test_ai_onnx_ml_feature_vectorizer_int64",
        )

    @staticmethod
    def export_1d_inputs() -> None:
        node = make_node(
            "FeatureVectorizer",
            inputs=["X0", "X1"],
            outputs=["Y"],
            domain="ai.onnx.ml",
            inputdimensions=[2, 3],
        )
        x0 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        x1 = np.array([4.0, 5.0], dtype=np.float32)
        # 1-D inputs are treated as shape [1, C] and concatenated along axis 1.
        y = np.concatenate(
            [x0.reshape(1, -1)[:, :2], np.pad(x1.reshape(1, -1), ((0, 0), (0, 1)))],
            axis=1,
        ).astype(np.float32)
        expect(
            node,
            inputs=[x0, x1],
            outputs=[y],
            name="test_ai_onnx_ml_feature_vectorizer_1d",
        )
