# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from onnx.reference.ops._op_list import load_op
from onnx.reference.ops.op_attention import _compute_attention


def test_attention_reference_uses_versioned_implementations() -> None:
    assert load_op("", "Attention", 22).__name__ == "Attention_1"
    assert load_op("", "Attention", 23).__name__ == "Attention_23"
    assert load_op("", "Attention", 24).__name__ == "Attention_24"
    assert load_op("", "Attention", 25).__name__ == "Attention_25"


def test_attention_external_cache_rank3_mask_is_head_broadcast() -> None:
    batch_size, num_heads, q_len, kv_len, head_size = 2, 3, 2, 4, 2
    q = np.zeros((batch_size, num_heads, q_len, head_size), dtype=np.float32)
    k = np.zeros((batch_size, num_heads, kv_len, head_size), dtype=np.float32)
    v = np.arange(
        batch_size * num_heads * kv_len * head_size, dtype=np.float32
    ).reshape(batch_size, num_heads, kv_len, head_size)
    head_mask = np.zeros((num_heads, q_len, kv_len), dtype=np.float32)
    head_mask[1, :, 0] = 2.0
    nonpad_kv_seqlen = np.array([3, 4], dtype=np.int64)

    rank3_output, *_ = _compute_attention(
        q,
        k,
        v,
        attn_mask=head_mask,
        nonpad_kv_seqlen=nonpad_kv_seqlen,
        is_causal=True,
        left_window_size=2,
    )
    rank4_output, *_ = _compute_attention(
        q,
        k,
        v,
        attn_mask=head_mask[np.newaxis, ...],
        nonpad_kv_seqlen=nonpad_kv_seqlen,
        is_causal=True,
        left_window_size=2,
    )

    np.testing.assert_allclose(rank3_output, rank4_output)


def test_attention_asymmetric_bidirectional_window() -> None:
    q = np.zeros((1, 1, 5, 1), dtype=np.float32)
    k = np.zeros((1, 1, 5, 1), dtype=np.float32)
    v = np.arange(5, dtype=np.float32).reshape(1, 1, 5, 1)

    output, *_ = _compute_attention(
        q,
        k,
        v,
        left_window_size=1,
        right_window_size=2,
    )

    expected = np.array([1.0, 1.5, 2.5, 3.0, 3.5], dtype=np.float32)
    np.testing.assert_allclose(output.reshape(-1), expected)


@pytest.mark.parametrize(
    ("attribute", "value"),
    [("left_window_size", -2), ("right_window_size", -2)],
)
def test_attention_rejects_invalid_window_bounds(attribute, value) -> None:
    q = np.zeros((1, 1, 2, 1), dtype=np.float32)
    kwargs = {attribute: value}
    with pytest.raises(ValueError, match=rf"{attribute} must be -1 or nonnegative"):
        _compute_attention(q, q, q, **kwargs)


@pytest.mark.parametrize("left_window_size", [None, -1])
def test_attention_cache_validation_without_window(left_window_size) -> None:
    q = np.zeros((1, 2, 2, 4), dtype=np.float32)
    k = np.zeros((1, 2, 3, 4), dtype=np.float32)
    v = np.zeros((1, 2, 3, 4), dtype=np.float32)
    past_key = np.zeros((1, 2, 1, 4), dtype=np.float32)
    past_value = np.zeros((1, 2, 1, 4), dtype=np.float32)

    with pytest.raises(
        ValueError, match="past_key and past_value must be provided together"
    ):
        _compute_attention(
            q, k, v, past_key=past_key, left_window_size=left_window_size
        )

    with pytest.raises(
        ValueError,
        match="nonpad_kv_seqlen cannot be combined with past cache tensors",
    ):
        _compute_attention(
            q,
            k,
            v,
            past_key=past_key,
            past_value=past_value,
            nonpad_kv_seqlen=np.array([3], dtype=np.int64),
            left_window_size=left_window_size,
        )


def test_attention_cache_validation_is_preserved_for_older_opsets() -> None:
    q = np.zeros((1, 2, 2, 4), dtype=np.float32)
    attention_impl = load_op("", "Attention", 24)
    assert attention_impl._validate_attention25 is False
    with pytest.raises(
        ValueError, match="past_key and past_value must be provided together"
    ):
        _compute_attention(
            q,
            q,
            q,
            past_key=q,
            _validate_attention25=attention_impl._validate_attention25,
        )


@pytest.mark.parametrize("mask_shape", [(4,), (1, 4), (2, 1, 4), (2, 2, 1, 4)])
@pytest.mark.parametrize("mask_type", [np.bool_, np.float32])
@pytest.mark.parametrize("cache", ["none", "internal", "external"])
def test_attention_causal_broadcast_mask(mask_shape, mask_type, cache) -> None:
    # A singleton query axis (or no query axis) must not collapse the causal
    # frontier. The second query can see one more key than the first.
    batch_size, num_heads, q_len, kv_len = 2, 2, 2, 4
    q = np.zeros((batch_size, num_heads, q_len, 1), dtype=np.float32)
    k = np.zeros((batch_size, num_heads, kv_len, 1), dtype=np.float32)
    v = np.broadcast_to(np.arange(kv_len, dtype=np.float32), k.shape[:-1]).copy()[
        ..., None
    ]
    if mask_type == np.bool_:
        mask = np.ones(mask_shape, dtype=mask_type)
        mask[..., 0] = False
    else:
        mask = np.zeros(mask_shape, dtype=mask_type)
        mask[..., 0] = -np.inf
    kwargs = {}
    if cache == "internal":
        kwargs = {"past_key": k[:, :, :2], "past_value": v[:, :, :2]}
        k, v = k[:, :, 2:], v[:, :, 2:]
        expected = [[1.5, 2.0], [1.5, 2.0]]
    elif cache == "external":
        kwargs = {"nonpad_kv_seqlen": np.array([3, 4], dtype=np.int64)}
        expected = [[1.0, 1.5], [1.5, 2.0]]
    else:
        expected = [[0.0, 1.0], [0.0, 1.0]]

    output, *_ = _compute_attention(q, k, v, attn_mask=mask, is_causal=True, **kwargs)
    expected = np.broadcast_to(
        np.array(expected, dtype=np.float32)[:, None, :, None], q.shape
    )
    np.testing.assert_allclose(output, expected)
