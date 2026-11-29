# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from onnx.reference.ops._op_common_random import _CommonRandom
from onnx.reference.ops._op_common_threefry import threefry_sample


class RandomNormal_1(_CommonRandom):
    def _run(self, dtype=None, mean=None, scale=None, seed=None, shape=None):
        state = self._get_state(seed)
        numpy_type = self.numpy_type(dtype)
        res = state.randn(*shape).astype(numpy_type)
        res *= scale
        res += mean
        return (res.astype(numpy_type),)


class RandomNormal_29(RandomNormal_1):
    def _run(
        self,
        prng_state=None,
        dtype=None,
        mean=None,
        scale=None,
        seed=None,
        shape=None,
    ):
        if prng_state is None:
            return super()._run(
                dtype=dtype, mean=mean, scale=scale, seed=seed, shape=shape
            )
        if seed is not None:
            raise ValueError("seed and prng_state are mutually exclusive.")
        return (
            threefry_sample(
                prng_state,
                shape,
                self.numpy_type(dtype),
                normal=True,
                first=mean,
                second=scale,
            ),
        )
