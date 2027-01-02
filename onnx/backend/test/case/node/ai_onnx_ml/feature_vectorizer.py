# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

import onnx
from onnx.backend.test.case.base import Base
from onnx.backend.test.case.node import expect


class FeatureVectorizer(Base):
    @staticmethod
    def export_feature_vectorizer_two_inputs() -> None:
        node = onnx.helper.make_node(
            "FeatureVectorizer",
            inputs=["X0", "X1"],
            outputs=["Y"],
            domain="ai.onnx.ml",
            inputdimensions=[2, 3],
        )
        x0 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        x1 = np.array([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]], dtype=np.float32)
        y = np.concatenate([x0, x1], axis=1).astype(np.float32)
        expect(
            node,
            inputs=[x0, x1],
            outputs=[y],
            name="test_ai_onnx_ml_feature_vectorizer_two_inputs",
        )

    @staticmethod
    def export_feature_vectorizer_three_inputs() -> None:
        node = onnx.helper.make_node(
            "FeatureVectorizer",
            inputs=["X0", "X1", "X2"],
            outputs=["Y"],
            domain="ai.onnx.ml",
            inputdimensions=[1, 2, 4],
        )
        x0 = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
        x1 = np.array([[4.0, 5.0], [6.0, 7.0], [8.0, 9.0]], dtype=np.float32)
        x2 = np.array(
            [
                [-1.0, -2.0, -3.0, -4.0],
                [0.5, 0.25, 0.125, 0.0],
                [10.0, 20.0, 30.0, 40.0],
            ],
            dtype=np.float32,
        )
        y = np.concatenate([x0, x1, x2], axis=1).astype(np.float32)
        expect(
            node,
            inputs=[x0, x1, x2],
            outputs=[y],
            name="test_ai_onnx_ml_feature_vectorizer_three_inputs",
        )

    @staticmethod
    def export_feature_vectorizer_inputdimensions_truncate_pad() -> None:
        node = onnx.helper.make_node(
            "FeatureVectorizer",
            inputs=["X0", "X1"],
            outputs=["Y"],
            domain="ai.onnx.ml",
            inputdimensions=[2, 4],
        )
        # X0 has more columns than inputdimensions[0] and is truncated;
        # X1 has fewer columns than inputdimensions[1] and is zero-padded.
        x0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        x1 = np.array([[7.0, 8.0], [9.0, 10.0]], dtype=np.float32)
        y = np.zeros((2, 6), dtype=np.float32)
        y[:, 0:2] = x0[:, 0:2]
        y[:, 2:4] = x1
        expect(
            node,
            inputs=[x0, x1],
            outputs=[y],
            name="test_ai_onnx_ml_feature_vectorizer_inputdimensions_truncate_pad",
        )
