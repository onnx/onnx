# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from onnx.reference.ops._op_common_random import _CommonRandom
from onnx.reference.ops._op_common_threefry import threefry_sample


class RandomUniform_1(_CommonRandom):
    def _run(self, dtype=None, high=None, low=None, seed=None, shape=None):
        dtype = self._dtype(dtype=dtype)
        state = self._get_state(seed)
        res = state.rand(*shape).astype(dtype)
        res *= high - low
        res += low
        return (res.astype(dtype),)


class RandomUniform_29(RandomUniform_1):
    def _run(
        self,
        prng_state=None,
        dtype=None,
        high=None,
        low=None,
        seed=None,
        shape=None,
    ):
        if prng_state is None:
            return super()._run(dtype=dtype, high=high, low=low, seed=seed, shape=shape)
        if seed is not None:
            raise ValueError("seed and prng_state are mutually exclusive.")
        return (
            threefry_sample(
                prng_state,
                shape,
                self.numpy_type(dtype),
                normal=False,
                first=low,
                second=high,
            ),
        )
