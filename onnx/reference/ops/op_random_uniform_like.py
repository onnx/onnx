# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.helper import np_dtype_to_tensor_dtype
from onnx.reference.ops._op_common_random import _CommonRandom
from onnx.reference.ops._op_common_threefry import threefry_sample


class RandomUniformLike_1(_CommonRandom):
    def _run(self, x, dtype=None, high=None, low=None, seed=None):
        if dtype is None:
            dtype = np_dtype_to_tensor_dtype(x.dtype)
        dtype = self._dtype(x, dtype=dtype)
        state = self._get_state(seed)
        res = np.asarray(state.rand(*x.shape), dtype=dtype)
        res *= high - low
        res += low
        return (res.astype(dtype),)


class RandomUniformLike_29(RandomUniformLike_1):
    def _run(
        self,
        x,
        prng_state=None,
        dtype=None,
        high=None,
        low=None,
        seed=None,
    ):
        if prng_state is None:
            return super()._run(x, dtype=dtype, high=high, low=low, seed=seed)
        if seed is not None:
            raise ValueError("seed and prng_state are mutually exclusive.")
        if dtype is None:
            dtype = np_dtype_to_tensor_dtype(x.dtype)
        return (
            threefry_sample(
                prng_state,
                x.shape,
                self.numpy_type(dtype),
                normal=False,
                first=low,
                second=high,
            ),
        )
