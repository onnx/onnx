# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.helper import np_dtype_to_tensor_dtype
from onnx.reference.ops._op_common_random import _CommonRandom
from onnx.reference.ops._op_common_threefry import threefry_sample


class RandomNormalLike_1(_CommonRandom):
    def _run(self, x, dtype=None, mean=None, scale=None, seed=None):
        if dtype is None:
            dtype = np_dtype_to_tensor_dtype(x.dtype)
        dtype = self._dtype(x, dtype=dtype)
        state = self._get_state(seed)
        res = np.asarray(state.randn(*x.shape), dtype=dtype)
        res *= scale
        res += mean
        return (res.astype(dtype),)


class RandomNormalLike_29(RandomNormalLike_1):
    def _run(
        self,
        x,
        prng_state=None,
        dtype=None,
        mean=None,
        scale=None,
        seed=None,
    ):
        if prng_state is None:
            return super()._run(x, dtype=dtype, mean=mean, scale=scale, seed=seed)
        if seed is not None:
            raise ValueError("seed and prng_state are mutually exclusive.")
        if dtype is None:
            dtype = np_dtype_to_tensor_dtype(x.dtype)
        return (
            threefry_sample(
                prng_state,
                x.shape,
                self.numpy_type(dtype),
                normal=True,
                first=mean,
                second=scale,
            ),
        )
