# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

import onnx
from onnx.backend.test.case.base import Base
from onnx.backend.test.case.node import expect


class DictVectorizer(Base):
    @staticmethod
    def export_string_int64() -> None:
        string_vocabulary = ["a", "c", "b", "z"]
        node = onnx.helper.make_node(
            "DictVectorizer",
            inputs=["X"],
            outputs=["Y"],
            domain="ai.onnx.ml",
            string_vocabulary=string_vocabulary,
        )
        x = {"a": np.int64(4), "b": np.int64(-1), "c": np.int64(8)}
        # Y has shape [1, C], where C is the vocabulary size. Its values follow
        # the vocabulary order, and a vocabulary key missing from X gives 0.
        y = np.array([[4, 8, -1, 0]], dtype=np.int64)
        expect(
            node,
            inputs=[x],
            outputs=[y],
            name="test_ai_onnx_ml_dict_vectorizer_string_int64",
            input_type_protos=[
                onnx.helper.make_map_type_proto(
                    onnx.TensorProto.STRING,
                    onnx.helper.make_tensor_type_proto(onnx.TensorProto.INT64, []),
                )
            ],
        )

    @staticmethod
    def export_int64_float() -> None:
        int64_vocabulary = [1, 3, 5, 7]
        node = onnx.helper.make_node(
            "DictVectorizer",
            inputs=["X"],
            outputs=["Y"],
            domain="ai.onnx.ml",
            int64_vocabulary=int64_vocabulary,
        )
        x = {7: np.float32(0.25), 1: np.float32(2.5), 5: np.float32(-1.0)}
        y = np.array([[2.5, 0.0, -1.0, 0.25]], dtype=np.float32)
        expect(
            node,
            inputs=[x],
            outputs=[y],
            name="test_ai_onnx_ml_dict_vectorizer_int64_float",
            input_type_protos=[
                onnx.helper.make_map_type_proto(
                    onnx.TensorProto.INT64,
                    onnx.helper.make_tensor_type_proto(onnx.TensorProto.FLOAT, []),
                )
            ],
        )

    @staticmethod
    def export_int64_string() -> None:
        int64_vocabulary = [10, 20, 30]
        node = onnx.helper.make_node(
            "DictVectorizer",
            inputs=["X"],
            outputs=["Y"],
            domain="ai.onnx.ml",
            int64_vocabulary=int64_vocabulary,
        )
        x = {30: "thirty", 10: "ten"}
        # A vocabulary key missing from X gives an empty string.
        y = np.array([["ten", "", "thirty"]], dtype=object)
        expect(
            node,
            inputs=[x],
            outputs=[y],
            name="test_ai_onnx_ml_dict_vectorizer_int64_string",
            input_type_protos=[
                onnx.helper.make_map_type_proto(
                    onnx.TensorProto.INT64,
                    onnx.helper.make_tensor_type_proto(onnx.TensorProto.STRING, []),
                )
            ],
        )
