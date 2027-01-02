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


def _run_deform_conv(
    x: np.ndarray,
    w: np.ndarray,
    offset: np.ndarray,
    b: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    *,
    kernel_shape: list[int],
    pads: list[int] | None = None,
    group: int = 1,
    offset_group: int = 1,
) -> np.ndarray:
    inputs = ["X", "W", "offset"]
    feeds: dict[str, np.ndarray] = {"X": x, "W": w, "offset": offset}
    if b is not None:
        inputs.append("B")
        feeds["B"] = b
    elif mask is not None:
        inputs.append("")
    if mask is not None:
        inputs.append("mask")
        feeds["mask"] = mask

    node = onnx.helper.make_node(
        "DeformConv",
        inputs=inputs,
        outputs=["Y"],
        kernel_shape=kernel_shape,
        pads=pads or [0, 0, 0, 0],
        group=group,
        offset_group=offset_group,
    )
    evaluator = onnx.reference.ReferenceEvaluator(node)
    return evaluator.run(None, feeds)[0]


class TestDeformConvLowPrecision(unittest.TestCase):
    def test_float16_channel_overflow_avoids_inf(self) -> None:
        x = np.zeros((1, 3, 2, 2), dtype=np.float16)
        x[0, :, 0, 0] = np.array([40000.0, 40000.0, -40000.0], dtype=np.float16)
        w = np.ones((1, 3, 1, 1), dtype=np.float16)
        offset = np.zeros((1, 2, 2, 2), dtype=np.float16)

        y = _run_deform_conv(x, w, offset, kernel_shape=[1, 1])

        self.assertEqual(y.dtype, np.dtype(np.float16))
        np.testing.assert_allclose(
            y[:, :, 0, 0].astype(np.float32),
            np.array([[40000.0]], dtype=np.float32),
            atol=1e-2,
        )

        # Bias + first channel overflowing float16 before second channel cancels.
        x_bias = x[:, [0, 2], :, :]
        w_bias = w[:, :2, :, :]
        b = np.array([40000.0], dtype=np.float16)

        y_bias = _run_deform_conv(x_bias, w_bias, offset, b=b, kernel_shape=[1, 1])
        self.assertEqual(y_bias.dtype, np.dtype(np.float16))
        np.testing.assert_allclose(
            y_bias[:, :, 0, 0].astype(np.float32),
            np.array([[40000.0]], dtype=np.float32),
            atol=1e-2,
        )

    @parameterized.parameterized.expand(
        [
            ("float16", np.float16),
            ("bfloat16", ml_dtypes.bfloat16),
        ]
    )
    def test_low_precision_channel_and_bias_rounding(self, _name: str, dtype) -> None:
        # Stepwise low-precision accumulation rounds 2048 + 1 -> 2048 before
        # subtracting 2048, returning 0 instead of 1.
        x = np.zeros((1, 3, 2, 2), dtype=dtype)
        x[0, :, 0, 0] = np.array([2048.0, 1.0, -2048.0], dtype=dtype)
        w = np.ones((1, 3, 1, 1), dtype=dtype)
        offset = np.zeros((1, 2, 2, 2), dtype=dtype)

        y = _run_deform_conv(x, w, offset, kernel_shape=[1, 1])
        self.assertEqual(y.dtype, np.dtype(dtype))
        np.testing.assert_allclose(
            y[:, :, 0, 0].astype(np.float32),
            np.ones((1, 1), dtype=np.float32),
            atol=1e-2,
        )

        # Bias cancellation must also happen in float32 before final cast.
        x_bias = x[:, :2, :, :]
        w_bias = w[:, :2, :, :]
        b = np.array([-2048.0], dtype=dtype)

        y_bias = _run_deform_conv(x_bias, w_bias, offset, b=b, kernel_shape=[1, 1])
        self.assertEqual(y_bias.dtype, np.dtype(dtype))
        np.testing.assert_allclose(
            y_bias[:, :, 0, 0].astype(np.float32),
            np.ones((1, 1), dtype=np.float32),
            atol=1e-2,
        )

    @parameterized.parameterized.expand(
        [
            ("float16", np.float16),
            ("bfloat16", ml_dtypes.bfloat16),
        ]
    )
    def test_low_precision_with_mask_and_bilinear_offset(
        self, _name: str, dtype
    ) -> None:
        # Spatial 2x2 input with kernel [1, 2] and offset sampling midpoint + bias.
        # At (0, 0): kernel pos (0, 0) samples X[0, 0, 0, 0.5] -> midpoint of
        # 256.0 and 260.0 = 258.0 weighted by mask 0.5 -> 129.0; kernel pos (0, 1)
        # samples 260.0 with mask 1.0 -> 260.0; sum = 389.0 (bfloat16 rounds to 388.0),
        # plus bias -388.0 -> 1.0.
        x = np.array([[256.0, 260.0], [0.0, 0.0]], dtype=dtype).reshape((1, 1, 2, 2))
        w = np.ones((1, 1, 1, 2), dtype=dtype)
        offset = np.zeros((1, 4, 2, 1), dtype=dtype)
        offset[0, 1, 0, 0] = dtype(0.5)
        mask = np.ones((1, 2, 2, 1), dtype=dtype)
        mask[0, 0, 0, 0] = dtype(0.5)
        b = np.array([-388.0], dtype=dtype)

        y = _run_deform_conv(
            x,
            w,
            offset,
            b=b,
            mask=mask,
            kernel_shape=[1, 2],
            pads=[0, 0, 0, 0],
        )

        self.assertEqual(y.dtype, np.dtype(dtype))
        np.testing.assert_allclose(
            y[0, 0, 0, 0].astype(np.float32),
            np.float32(1.0),
            atol=1e-2,
        )

    @parameterized.parameterized.expand(
        [
            ("float16", np.float16),
            ("bfloat16", ml_dtypes.bfloat16),
        ]
    )
    def test_low_precision_sampling_interpolation_rounding(
        self, _name: str, dtype
    ) -> None:
        # Interpolating [256, 258] at horizontal offset 0.0625 yields 256.125, which
        # rounds down to 256.0 in both float16 and bfloat16 if GridSample returns a
        # low-precision sample before mask scaling and bias cancellation.
        x = np.array([[256.0, 258.0], [0.0, 0.0]], dtype=dtype).reshape((1, 1, 2, 2))
        w = np.ones((1, 1, 1, 2), dtype=dtype)
        offset = np.zeros((1, 4, 2, 1), dtype=dtype)
        offset[0, 1, 0, 0] = dtype(0.0625)
        mask = np.ones((1, 2, 2, 1), dtype=dtype)
        mask[0, 0, 0, 0] = dtype(0.5)
        b = np.array([-386.0], dtype=dtype)

        y = _run_deform_conv(
            x,
            w,
            offset,
            b=b,
            mask=mask,
            kernel_shape=[1, 2],
            pads=[0, 0, 0, 0],
        )

        self.assertEqual(y.dtype, np.dtype(dtype))
        np.testing.assert_allclose(
            y[0, 0, 0, 0].astype(np.float32),
            np.float32(0.0625),
            atol=1e-4,
        )

    def test_low_precision_offset_coordinate_precision(self) -> None:
        # In bfloat16, 16 + 0.0625 rounds back to 16.0 (ULP at 16 is 0.125),
        # dropping the fractional offset unless offset is promoted to float32
        # before adding to integer spatial coordinates.
        dtype = ml_dtypes.bfloat16
        x = np.zeros((1, 1, 2, 18), dtype=dtype)
        x[0, 0, 0, 17] = dtype(16.0)
        w = np.ones((1, 1, 1, 1), dtype=dtype)
        offset = np.zeros((1, 2, 2, 18), dtype=dtype)
        offset[0, 1, 0, 16] = dtype(0.0625)

        y = _run_deform_conv(
            x,
            w,
            offset,
            kernel_shape=[1, 1],
            pads=[0, 0, 0, 0],
        )

        self.assertEqual(y.dtype, np.dtype(dtype))
        np.testing.assert_allclose(
            y[0, 0, 0, 16].astype(np.float32),
            np.float32(1.0),
            atol=1e-2,
        )

    @parameterized.parameterized.expand(
        [
            ("float32", np.float32),
            ("float64", np.float64),
        ]
    )
    def test_other_dtypes_unchanged(self, _name: str, dtype) -> None:
        x = np.arange(9, dtype=dtype).reshape((1, 1, 3, 3))
        w = np.ones((1, 1, 2, 2), dtype=dtype)
        offset = np.zeros((1, 8, 2, 2), dtype=dtype)
        offset[0, 0, 0, 0] = dtype(0.5)
        b = np.ones((1,), dtype=dtype)

        y = _run_deform_conv(x, w, offset, b=b, kernel_shape=[2, 2])
        self.assertEqual(y.dtype, np.dtype(dtype))
        expected = np.array([[[[10.5, 13.0], [21.0, 25.0]]]], dtype=dtype)
        np.testing.assert_allclose(y, expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
