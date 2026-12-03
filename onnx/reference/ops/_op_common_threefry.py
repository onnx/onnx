# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math

import numpy as np

_UINT32_MASK = (1 << 32) - 1
_KEY_PARITY = 0x1BD11BDA
_ROTATIONS = ((13, 15, 26, 6), (17, 29, 16, 24))


def _validate_state(state: np.ndarray) -> tuple[int, int]:
    state = np.asarray(state)
    if state.dtype != np.int64 or state.shape != (2,):
        raise ValueError(
            f"A Threefry2x32 PRNG state must be int64 with shape (2,), got "
            f"{state.dtype} with shape {state.shape}."
        )
    if np.any(state < 0) or np.any(state > _UINT32_MASK):
        raise ValueError("Each PRNG state word must be in the range [0, 2**32).")
    return int(state[0]), int(state[1])


def threefry_seed(seed: np.ndarray) -> np.ndarray:
    seed = np.asarray(seed)
    if seed.dtype != np.int64 or seed.shape != ():
        raise ValueError(
            f"A Threefry2x32 seed must be a scalar int64, got {seed.dtype} "
            f"with shape {seed.shape}."
        )
    seed_bits = int(seed) & ((1 << 64) - 1)
    return np.array([seed_bits >> 32, seed_bits & _UINT32_MASK], dtype=np.int64)


def _rotate_left(value: np.ndarray, distance: int) -> np.ndarray:
    return ((value << distance) | (value >> (32 - distance))) & _UINT32_MASK


def _threefry2x32_words(
    key0: int, key1: int, count0: np.ndarray, count1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    keys = (key0, key1, key0 ^ key1 ^ _KEY_PARITY)
    value0 = (count0 + keys[0]) & _UINT32_MASK
    value1 = (count1 + keys[1]) & _UINT32_MASK

    for injection in range(5):
        for rotation in _ROTATIONS[injection % 2]:
            value0 = (value0 + value1) & _UINT32_MASK
            value1 = _rotate_left(value1, rotation) ^ value0
        value0 = (value0 + keys[(injection + 1) % 3]) & _UINT32_MASK
        value1 = (value1 + keys[(injection + 2) % 3] + injection + 1) & _UINT32_MASK

    return value0, value1


def threefry_fold_in(state: np.ndarray, data: int) -> np.ndarray:
    key0, key1 = _validate_state(state)
    data_bits = int(data) & ((1 << 64) - 1)
    output0, output1 = _threefry2x32_words(
        key0,
        key1,
        np.asarray(data_bits >> 32, dtype=np.int64),
        np.asarray(data_bits & _UINT32_MASK, dtype=np.int64),
    )
    return np.array([int(output0), int(output1)], dtype=np.int64)


def threefry_split(state: np.ndarray, count: int) -> tuple[np.ndarray, ...]:
    key0, key1 = _validate_state(state)
    counters = np.arange(count, dtype=np.int64)
    output0, output1 = _threefry2x32_words(
        key0, key1, counters >> 32, counters & _UINT32_MASK
    )
    states = np.stack((output0, output1), axis=1).astype(np.int64, copy=False)
    return tuple(states)


def _threefry_mantissas(state: np.ndarray, count: int) -> np.ndarray:
    """One 53-bit integer per counter block, independent of output shape."""
    key0, key1 = _validate_state(state)
    if count < 0 or count > 1 << 64:
        raise ValueError("PRNG block count exceeds the 64-bit counter space.")
    counters = np.arange(count, dtype=np.uint64)
    word0, word1 = _threefry2x32_words(
        key0,
        key1,
        (counters >> np.uint64(32)).astype(np.int64),
        (counters & np.uint64(_UINT32_MASK)).astype(np.int64),
    )
    # Assemble unsigned 64-bit blocks before discarding the low eleven bits.
    return (
        (word0.astype(np.uint64) << np.uint64(32)) | word1.astype(np.uint64)
    ) >> np.uint64(11)


def threefry_sample(state, shape, dtype, *, normal, first, second):
    """Sample according to docs/PRNG.md, without modifying the input key."""
    dtype = np.dtype(dtype)
    if dtype.name not in ("float16", "bfloat16", "float32", "float64"):
        raise ValueError(f"Unsupported PRNG output dtype: {dtype}.")
    if any(d < 0 for d in shape):
        raise ValueError("Random output dimensions must be nonnegative.")
    size = math.prod(shape)
    if not np.isfinite(first) or not np.isfinite(second):
        raise ValueError("Random distribution parameters must be finite.")
    if normal:
        if second < 0:
            raise ValueError("Normal scale must be nonnegative.")
        mantissas = _threefry_mantissas(state, 2 * ((size + 1) // 2)).astype(np.float64)
        radius = np.sqrt(-2.0 * np.log((mantissas[0::2] + 1.0) * 2.0**-53))
        angle = (2.0 * np.pi) * (mantissas[1::2] * 2.0**-53)
        values = np.empty(radius.size * 2, dtype=np.float64)
        values[0::2] = radius * np.cos(angle)
        values[1::2] = radius * np.sin(angle)
        return (first + second * values[:size]).astype(dtype).reshape(shape)
    if first >= second:
        raise ValueError("Uniform bounds must satisfy low < high.")
    # Clamp after rounding so even low-precision dtypes respect [low, high).
    lower = np.asarray(first, dtype=dtype)
    upper = np.asarray(second, dtype=dtype)
    if float(lower) < first:
        lower = np.nextafter(lower, np.asarray(np.inf, dtype=dtype))
    if float(upper) >= second:
        upper = np.nextafter(upper, np.asarray(-np.inf, dtype=dtype))
    if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
        raise ValueError(
            "Uniform interval contains no finite value in the output dtype."
        )
    unit = _threefry_mantissas(state, size).astype(np.float64) * 2.0**-53
    values = (first + (second - first) * unit).astype(dtype)
    return np.clip(values, lower, upper).astype(dtype).reshape(shape)
