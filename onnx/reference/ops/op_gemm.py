# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ml_dtypes
import numpy as np

from onnx.reference.op_run import OpRun

_LOW_PRECISION_FLOATS = (np.dtype(np.float16), np.dtype(ml_dtypes.bfloat16))


def _to_compute_dtype(a, b, c):
    # Accumulate float16/bfloat16 in float32 to avoid intermediate overflow and
    # rounding drift before scaling by alpha and adding beta * c.
    if a.dtype in _LOW_PRECISION_FLOATS:
        return (
            a.astype(np.float32),
            b.astype(np.float32),
            None if c is None else c.astype(np.float32),
        )
    return a, b, c


def _gemm00(a, b, c, alpha, beta):
    o = np.dot(a, b) * alpha
    if c is not None and beta != 0:
        o += c * beta
    return o


def _gemm01(a, b, c, alpha, beta):
    o = np.dot(a, b.T) * alpha
    if c is not None and beta != 0:
        o += c * beta
    return o


def _gemm10(a, b, c, alpha, beta):
    o = np.dot(a.T, b) * alpha
    if c is not None and beta != 0:
        o += c * beta
    return o


def _gemm11(a, b, c, alpha, beta):
    o = np.dot(a.T, b.T) * alpha
    if c is not None and beta != 0:
        o += c * beta
    return o


class Gemm_6(OpRun):
    def _run(
        self,
        a,
        b,
        c=None,
        alpha=None,
        beta=None,
        transA=None,
        transB=None,
        broadcast=None,
    ):
        orig_dtype = a.dtype
        a, b, c = _to_compute_dtype(a, b, c)
        if broadcast == 0:
            if transA:
                _meth = _gemm11 if transB else _gemm10
            else:
                _meth = _gemm01 if transB else _gemm00
            res = _meth(a, b, None, alpha, beta)
            if c is None:
                return (res.astype(orig_dtype),)
            if c.shape != res.shape:
                raise ValueError(
                    f"Unable to add shape {c.shape} to shape {res.shape} without broadcast."
                )
            if beta != 0:
                res = res + c * beta
            return (res.astype(orig_dtype),)
        if transA:
            _meth = _gemm11 if transB else _gemm10
        else:
            _meth = _gemm01 if transB else _gemm00
        return (_meth(a, b, c, alpha, beta).astype(orig_dtype),)


class Gemm_7(OpRun):
    def _run(self, a, b, c=None, alpha=None, beta=None, transA=None, transB=None):
        orig_dtype = a.dtype
        a, b, c = _to_compute_dtype(a, b, c)
        if transA:
            _meth = _gemm11 if transB else _gemm10
        else:
            _meth = _gemm01 if transB else _gemm00
        return (_meth(a, b, c, alpha, beta).astype(orig_dtype),)


class Gemm_29(OpRun):
    def _run(self, a, b, c=None, alpha=None, beta=None, transA=None, transB=None):
        orig_dtype = a.dtype
        a, b, c = _to_compute_dtype(a, b, c)
        if a.ndim < 1:
            raise ValueError(f"Gemm input A must have rank >= 1, got {a.ndim}.")
        if b.ndim != 2:
            raise ValueError(f"Gemm input B must have rank 2, got {b.ndim}.")
        if transA and a.ndim > 1:
            a = a.swapaxes(-1, -2)
        if transB:
            b = b.T
        result = np.matmul(a, b) * alpha
        if c is not None:
            if c.ndim > result.ndim or any(
                c_dim not in (1, y_dim)
                for c_dim, y_dim in zip(c.shape[::-1], result.shape[::-1], strict=False)
            ):
                raise ValueError(
                    f"Gemm input C shape {c.shape} cannot broadcast to {result.shape}."
                )
            if beta != 0:
                result += c * beta
        return (result.astype(orig_dtype),)
