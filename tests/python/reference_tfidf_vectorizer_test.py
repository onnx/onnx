# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for the pools, skips and input shapes of TfIdfVectorizer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator

# Unigrams 2, 3, 5, 4 use columns 0-3; bigrams (5, 6), (7, 8), (6, 7) use 4-6.
INT_POOL: dict[str, Any] = {
    "ngram_counts": [0, 4],
    "ngram_indexes": list(range(7)),
    "pool_int64s": [2, 3, 5, 4, 5, 6, 7, 8, 6, 7],
}


def _run(x: np.ndarray, elem_type: int = TensorProto.INT64, **attrs: Any) -> np.ndarray:
    attributes = {
        "mode": "TF",
        "min_gram_length": 1,
        "max_gram_length": 2,
        "max_skip_count": 0,
        **attrs,
    }
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("TfIdfVectorizer", ["X"], ["Y"], **attributes)],
            "tfidf",
            [helper.make_tensor_value_info("X", elem_type, None)],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)],
        ),
        opset_imports=[helper.make_opsetid("", 9)],
    )
    return ReferenceEvaluator(model).run(None, {"X": x})[0]


def test_string_pool_with_one_dimensional_input():
    y = _run(
        np.array(["a", "b", "c", "a"], dtype=object),
        TensorProto.STRING,
        ngram_counts=[0, 2],
        ngram_indexes=[0, 1, 2],
        pool_strings=["a", "b", "a", "b"],
    )
    assert_array_equal(y, np.array([2, 1, 1], dtype=np.float32))


def test_pool_without_unigrams():
    y = _run(
        np.array([5, 6, 5, 6], dtype=np.int64),
        ngram_counts=[0, 0],
        ngram_indexes=[0],
        pool_int64s=[5, 6],
    )
    assert_array_equal(y, np.array([2], dtype=np.float32))


@pytest.mark.parametrize(
    ("min_gram_length", "max_skip_count", "expected"),
    [
        (2, 0, [0, 0, 0, 0, 0, 0, 0]),
        # 5 and 6 are one item apart.
        (2, 1, [0, 0, 0, 0, 1, 0, 0]),
        # Skips do not count a unigram twice.
        (1, 1, [0, 0, 1, 0, 1, 0, 0]),
    ],
)
def test_skip_count(min_gram_length, max_skip_count, expected):
    y = _run(
        np.array([5, 1, 6], dtype=np.int64),
        min_gram_length=min_gram_length,
        max_skip_count=max_skip_count,
        **INT_POOL,
    )
    assert_array_equal(y, np.array(expected, dtype=np.float32))


@pytest.mark.parametrize(("shape", "expected"), [((0,), (7,)), ((2, 0), (2, 7))])
def test_empty_rows_give_zeros(shape, expected):
    y = _run(np.zeros(shape, dtype=np.int64), **INT_POOL)
    assert_array_equal(y, np.zeros(expected, dtype=np.float32))


@pytest.mark.parametrize("shape", [(0, 3), (1, 2, 3)])
def test_invalid_input_shape(shape):
    with pytest.raises(ValueError, match="Input shape must have either"):
        _run(np.zeros(shape, dtype=np.int64), **INT_POOL)
