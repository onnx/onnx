# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import unittest

import ml_dtypes
import numpy as np
import parameterized

import onnx.helper
import onnx.reference


def _run_op(
    op_type: str,
    feeds: dict[str, np.ndarray],
    input_names: list[str],
    output_names: list[str],
    **attrs,
) -> list[np.ndarray]:
    node = onnx.helper.make_node(
        op_type,
        inputs=input_names,
        outputs=output_names,
        **attrs,
    )
    evaluator = onnx.reference.ReferenceEvaluator(node)
    return evaluator.run(None, feeds)


class TestRecurrentLowPrecision(unittest.TestCase):
    def test_rnn_float16_overflow_avoids_inf(self) -> None:
        # dot(x, W.T) = 40000 + 40000 overflows float16 before adding
        # dot(H_0, R.T) = -40000 and B = -40000.
        x = np.array([[[400.0, 400.0]]], dtype=np.float16)
        w = np.array([[[100.0, 100.0]]], dtype=np.float16)
        r = np.array([[[100.0]]], dtype=np.float16)
        b = np.array([[-40000.0, 0.0]], dtype=np.float16)
        h0 = np.array([[[-400.0]]], dtype=np.float16)

        y, yh = _run_op(
            "RNN",
            {"X": x, "W": w, "R": r, "B": b, "initial_h": h0},
            ["X", "W", "R", "B", "", "initial_h"],
            ["Y", "Y_h"],
            hidden_size=1,
        )

        self.assertEqual(y.dtype, np.dtype(np.float16))
        self.assertEqual(yh.dtype, np.dtype(np.float16))
        np.testing.assert_allclose(y.astype(np.float32), 0.0, atol=1e-3)
        np.testing.assert_allclose(yh.astype(np.float32), 0.0, atol=1e-3)

    @parameterized.parameterized.expand(
        [
            ("float16", np.float16),
            ("bfloat16", ml_dtypes.bfloat16),
        ]
    )
    def test_rnn_low_precision_rounding_before_bias(self, _name: str, dtype) -> None:
        x = np.array([[[2048.0, 1.0]]], dtype=dtype)
        w = np.array([[[1.0, 1.0]]], dtype=dtype)
        r = np.array([[[0.0]]], dtype=dtype)
        b = np.array([[-2048.0, 0.0]], dtype=dtype)

        y, yh = _run_op(
            "RNN",
            {"X": x, "W": w, "R": r, "B": b},
            ["X", "W", "R", "B"],
            ["Y", "Y_h"],
            hidden_size=1,
        )

        expected = np.tanh(1.0)
        self.assertEqual(y.dtype, np.dtype(dtype))
        self.assertEqual(yh.dtype, np.dtype(dtype))
        np.testing.assert_allclose(y.astype(np.float32), expected, atol=2e-2)
        np.testing.assert_allclose(yh.astype(np.float32), expected, atol=2e-2)

    def test_gru_float16_overflow_avoids_inf(self) -> None:
        # Gate z linear pre-activation: 40000 + 40000 - 40000 - 40000 = 0
        # -> z = sigmoid(0) = 0.5, h_cand = tanh(0) = 0, H_1 = 0.5 * (-400) = -200.
        # In float16 directly, 40000 + 40000 overflows to inf -> z = 1 -> H_1 = -400.
        x = np.array([[[400.0, 400.0]]], dtype=np.float16)
        w = np.zeros((1, 3, 2), dtype=np.float16)
        w[0, 0, :] = np.float16(100.0)
        r = np.zeros((1, 3, 1), dtype=np.float16)
        r[0, 0, 0] = np.float16(100.0)
        b = np.zeros((1, 6), dtype=np.float16)
        b[0, 0] = np.float16(-40000.0)
        h0 = np.array([[[-400.0]]], dtype=np.float16)

        y, yh = _run_op(
            "GRU",
            {"X": x, "W": w, "R": r, "B": b, "initial_h": h0},
            ["X", "W", "R", "B", "", "initial_h"],
            ["Y", "Y_h"],
            hidden_size=1,
        )

        self.assertEqual(y.dtype, np.dtype(np.float16))
        self.assertEqual(yh.dtype, np.dtype(np.float16))
        np.testing.assert_allclose(y.astype(np.float32), -200.0, atol=0.5)
        np.testing.assert_allclose(yh.astype(np.float32), -200.0, atol=0.5)

    @parameterized.parameterized.expand(
        [
            ("float16", np.float16),
            ("bfloat16", ml_dtypes.bfloat16),
        ]
    )
    def test_gru_low_precision_rounding_before_bias(self, _name: str, dtype) -> None:
        x = np.array([[[2048.0, 1.0]]], dtype=dtype)
        w = np.zeros((1, 3, 2), dtype=dtype)
        w[0, 0, :] = dtype(1.0)
        r = np.zeros((1, 3, 1), dtype=dtype)
        b = np.zeros((1, 6), dtype=dtype)
        b[0, 0] = dtype(-2048.0)
        h0 = np.ones((1, 1, 1), dtype=dtype)

        y, yh = _run_op(
            "GRU",
            {"X": x, "W": w, "R": r, "B": b, "initial_h": h0},
            ["X", "W", "R", "B", "", "initial_h"],
            ["Y", "Y_h"],
            hidden_size=1,
        )

        expected = 1.0 / (1.0 + np.exp(-1.0))
        self.assertEqual(y.dtype, np.dtype(dtype))
        self.assertEqual(yh.dtype, np.dtype(dtype))
        np.testing.assert_allclose(y.astype(np.float32), expected, atol=2e-2)
        np.testing.assert_allclose(yh.astype(np.float32), expected, atol=2e-2)

    def test_lstm_float16_overflow_avoids_inf(self) -> None:
        # Gate c linear pre-activation: 40000 + 40000 - 40000 - 40000 = 0
        # -> c = tanh(0) = 0 -> C_1 = 0 -> Y = 0.
        # In float16 directly, 40000 + 40000 overflows -> c = 1 -> Y > 0.
        x = np.array([[[400.0, 400.0]]], dtype=np.float16)
        w = np.zeros((1, 4, 2), dtype=np.float16)
        w[0, 3, :] = np.float16(100.0)
        r = np.zeros((1, 4, 1), dtype=np.float16)
        r[0, 3, 0] = np.float16(100.0)
        b = np.zeros((1, 8), dtype=np.float16)
        b[0, 3] = np.float16(-40000.0)
        h0 = np.array([[[-400.0]]], dtype=np.float16)
        c0 = np.zeros((1, 1, 1), dtype=np.float16)

        y, yh, yc = _run_op(
            "LSTM",
            {"X": x, "W": w, "R": r, "B": b, "initial_h": h0, "initial_c": c0},
            ["X", "W", "R", "B", "", "initial_h", "initial_c"],
            ["Y", "Y_h", "Y_c"],
            hidden_size=1,
        )

        self.assertEqual(y.dtype, np.dtype(np.float16))
        self.assertEqual(yh.dtype, np.dtype(np.float16))
        self.assertEqual(yc.dtype, np.dtype(np.float16))
        np.testing.assert_allclose(y.astype(np.float32), 0.0, atol=1e-3)
        np.testing.assert_allclose(yh.astype(np.float32), 0.0, atol=1e-3)
        np.testing.assert_allclose(yc.astype(np.float32), 0.0, atol=1e-3)

    @parameterized.parameterized.expand(
        [
            ("float16", np.float16),
            ("bfloat16", ml_dtypes.bfloat16),
        ]
    )
    def test_lstm_low_precision_rounding_before_bias(self, _name: str, dtype) -> None:
        # Gate i=0.5, o=0.5, f=0.5, c=tanh(1.0) -> C_1 = 0.5 * tanh(1.0),
        # H_1 = 0.5 * tanh(0.5 * tanh(1.0)).
        x = np.array([[[2048.0, 1.0]]], dtype=dtype)
        w = np.zeros((1, 4, 2), dtype=dtype)
        w[0, 3, :] = dtype(1.0)
        r = np.zeros((1, 4, 1), dtype=dtype)
        b = np.zeros((1, 8), dtype=dtype)
        b[0, 3] = dtype(-2048.0)

        y, yh, yc = _run_op(
            "LSTM",
            {"X": x, "W": w, "R": r, "B": b},
            ["X", "W", "R", "B"],
            ["Y", "Y_h", "Y_c"],
            hidden_size=1,
        )

        expected_c = 0.5 * np.tanh(1.0)
        expected_h = 0.5 * np.tanh(expected_c)
        self.assertEqual(y.dtype, np.dtype(dtype))
        self.assertEqual(yh.dtype, np.dtype(dtype))
        self.assertEqual(yc.dtype, np.dtype(dtype))
        np.testing.assert_allclose(y.astype(np.float32), expected_h, atol=2e-2)
        np.testing.assert_allclose(yh.astype(np.float32), expected_h, atol=2e-2)
        np.testing.assert_allclose(yc.astype(np.float32), expected_c, atol=2e-2)

    @parameterized.parameterized.expand(
        [
            ("RNN", "float32", np.float32),
            ("RNN", "float64", np.float64),
            ("GRU", "float32", np.float32),
            ("GRU", "float64", np.float64),
            ("LSTM", "float32", np.float32),
            ("LSTM", "float64", np.float64),
        ]
    )
    def test_other_dtypes_unchanged(self, op_type: str, _name: str, dtype) -> None:
        gates = {"RNN": 1, "GRU": 3, "LSTM": 4}[op_type]
        x = np.ones((1, 1, 2), dtype=dtype)
        w = np.ones((1, gates, 2), dtype=dtype)
        r = np.zeros((1, gates, 1), dtype=dtype)
        res = _run_op(
            op_type,
            {"X": x, "W": w, "R": r},
            ["X", "W", "R"],
            ["Y", "Y_h"],
            hidden_size=1,
        )
        self.assertEqual(res[0].dtype, np.dtype(dtype))
        self.assertEqual(res[1].dtype, np.dtype(dtype))


if __name__ == "__main__":
    unittest.main()
