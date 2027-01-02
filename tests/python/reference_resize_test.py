# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for the reference implementation of Resize."""

from __future__ import annotations

import itertools
from functools import partial
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from onnx.reference.ops import op_resize
from onnx.reference.ops.op_resize import Resize

ROI = np.array([0.1, -0.2, 0.8, 1.3])


def _nearest(mode: str, ratio: float, scale: float) -> np.ndarray:
    del scale  # Nearest coefficients do not depend on the scale.
    return op_resize._nearest_coeffs(ratio, mode=mode)


@pytest.mark.parametrize(
    "coordinate_transformation_mode",
    [
        "align_corners",
        "asymmetric",
        "half_pixel",
        "half_pixel_symmetric",
        "pytorch_half_pixel",
        "tf_crop_and_resize",
    ],
)
@pytest.mark.parametrize(
    ("get_coeffs", "exclude_outside"),
    [
        pytest.param(op_resize._linear_coeffs, False, id="linear"),
        pytest.param(op_resize._linear_coeffs_antialias, False, id="linear_antialias"),
        pytest.param(op_resize._cubic_coeffs, False, id="cubic"),
        pytest.param(op_resize._cubic_coeffs, True, id="cubic_exclude_outside"),
        pytest.param(op_resize._cubic_coeffs_antialias, False, id="cubic_antialias"),
        pytest.param(partial(_nearest, "floor"), False, id="nearest_floor"),
        pytest.param(partial(_nearest, "ceil"), False, id="nearest_ceil"),
    ],
)
@pytest.mark.parametrize("scales", [(2.0, 1.6), (0.5, 0.6), (0.25, 3.0)])
def test_vectorized_interpolation_matches_scalar_definition(
    coordinate_transformation_mode, get_coeffs, exclude_outside, scales
):
    data = np.random.default_rng(0).uniform(-1, 1, (4, 5))
    output_size = [int(s * d) for s, d in zip(scales, data.shape, strict=True)]
    kwargs: dict[str, Any] = {
        "roi": ROI if coordinate_transformation_mode == "tf_crop_and_resize" else None,
        "exclude_outside": exclude_outside,
        "coordinate_transformation_mode": coordinate_transformation_mode,
        "extrapolation_value": 10.0,
    }
    expected = np.empty(output_size)
    for index in itertools.product(*map(range, output_size)):
        expected[index] = op_resize._interpolate_nd_with_x(
            data, 2, list(scales), output_size, list(index), get_coeffs, **kwargs
        )

    actual = op_resize._interpolate_nd(
        data, get_coeffs, scale_factors=np.array(scales), **kwargs
    )

    assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("axes", "budget", "expected_calls"),
    [
        # A budget of 0 processes the 15 or 18 batch slices one by one.
        pytest.param([2, 3], 0, 15, id="contiguous_slices"),
        pytest.param([1, 3], 0, 18, id="permuted_slices"),
        # A budget of 20_000 allows 6 slices per chunk; 15 leaves a partial chunk.
        pytest.param([2, 3], 20_000, 3, id="contiguous_chunks"),
        pytest.param([1, 3], 20_000, 3, id="permuted_chunks"),
    ],
)
def test_axes_result_does_not_depend_on_chunking(
    monkeypatch, axes, budget, expected_calls
):
    x = np.random.default_rng(0).uniform(size=(3, 5, 6, 7)).astype(np.float32)
    sizes = np.array([9, 4], dtype=np.int64)
    expected = Resize.eval(x, None, None, sizes, mode="linear", axes=axes)

    monkeypatch.setattr(op_resize, "_AXES_INTERPOLATION_MEMORY_BUDGET", budget)
    monkeypatch.setattr(op_resize, "_MIN_AXES_INTERPOLATION_CHUNK_SIZE", 1)
    interpolate = Mock(wraps=op_resize._interpolate_nd)
    monkeypatch.setattr(op_resize, "_interpolate_nd", interpolate)
    actual = Resize.eval(x, None, None, sizes, mode="linear", axes=axes)

    assert interpolate.call_count == expected_calls
    assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("policy", "shape"), [("not_larger", (1, 4, 8)), ("not_smaller", (1, 6, 12))]
)
def test_axes_keep_aspect_ratio(policy, shape):
    x = np.arange(8, dtype=np.float32).reshape(1, 2, 4)
    sizes = np.array([6, 8], dtype=np.int64)
    y = Resize.eval(
        x,
        None,
        None,
        sizes,
        mode="nearest",
        axes=[1, 2],
        keep_aspect_ratio_policy=policy,
    )
    assert y.shape == shape


@pytest.mark.parametrize("axes", [None, [1]])
@pytest.mark.parametrize(
    ("attributes", "error", "match"),
    [
        ({"mode": "nearest", "antialias": 1}, RuntimeError, "is not supported"),
        ({"mode": "area"}, ValueError, "for mode"),
        ({"mode": "nearest", "nearest_mode": "up"}, ValueError, "'up'"),
        (
            {"mode": "linear", "coordinate_transformation_mode": "center"},
            ValueError,
            "Invalid coordinate_transformation_mode",
        ),
        (
            {"mode": "linear", "coordinate_transformation_mode": "tf_crop_and_resize"},
            ValueError,
            "roi cannot be None",
        ),
        (
            {"mode": "linear", "keep_aspect_ratio_policy": "fit"},
            ValueError,
            "Invalid keep_aspect_ratio_policy",
        ),
    ],
)
def test_invalid_attributes(axes, attributes, error, match):
    x = np.ones((2, 4), dtype=np.float32)
    sizes = np.array([3, 7] if axes is None else [7], dtype=np.int64)
    if axes is not None:
        attributes = {**attributes, "axes": axes}
    with pytest.raises(error, match=match):
        Resize.eval(x, None, None, sizes, **attributes)


@pytest.mark.parametrize("attributes", [{}, {"axes": [1]}])
def test_scales_or_sizes_are_required(attributes):
    x = np.ones((2, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="None"):
        Resize.eval(x, None, None, None, mode="linear", **attributes)
