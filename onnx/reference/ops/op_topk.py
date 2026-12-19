# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun


def topk_sorted_implementation(X, k, axis, largest):
    """See function `_kneighbors_reduce_func
    <https://github.com/scikit-learn/scikit-learn/blob/main/
    sklearn/neighbors/_base.py#L304>`_.
    """
    if isinstance(k, np.ndarray):
        if k.size != 1:
            raise RuntimeError(f"k must be an integer not {k!r}.")
        k = k[0]
    # This conversion is needed for distribution x86.
    k = int(k)
    if k <= 0:
        raise ValueError(f"k must be a single positive value, not {k!r}.")
    width = X.shape[axis]
    if (
        k == 1
        and width
        and X.dtype.kind in "iuf"
        and (largest or X.dtype.kind != "f" or not np.isnan(X).any())
    ):
        # Both reductions choose the first equal element. For smallest,
        # argmin would select a NaN before finite values, unlike sorting.
        reduce = np.argmax if largest else np.argmin
        indices = reduce(X, axis=axis, keepdims=True)
    else:
        # Stable sorting breaks ties by the lower index. For descending
        # order reverse the input as well as the result to preserve ties.
        data = np.flip(X, axis=axis) if largest else X
        order = np.argsort(data, axis=axis, kind="stable")
        if largest:
            order = np.flip(order, axis=axis)
        indices = np.take(order, np.arange(k), axis=axis)
        if largest:
            indices = width - 1 - indices
    return np.take_along_axis(X, indices, axis=axis), indices


class _CommonTopK(OpRun):
    def _common_run(self, data, ink, axis, largest=1):
        """Runtime for operator *TopK*.

        .. warning::
            ONNX specifications may be imprecise in case of negative value
            for axis. The implementation follows what `onnxruntime`
            does in `top_k.cc
            <https://github.com/Microsoft/onnxruntime/blob/main/onnxruntime/core/providers/cpu/math/top_k.cc#L63>`_.
        """
        k = ink[0]
        axis = axis if axis >= 0 else (axis + len(data.shape))
        sort, sorti = topk_sorted_implementation(data, k, axis, largest)
        return (sort, sorti.astype(np.int64))


class TopK_1(_CommonTopK):
    def _run(self, data, k=None, axis=None):
        """Runtime for operator *TopK*.

        .. warning::
            ONNX specifications may be imprecise in case of negative value
            for axis. The implementation follows what `onnxruntime`
            does in `top_k.cc
            <https://github.com/Microsoft/onnxruntime/blob/main/onnxruntime/core/providers/cpu/math/top_k.cc#L63>`_.
        """
        return _CommonTopK._common_run(self, data, [k], axis=axis)


class TopK_10(_CommonTopK):
    def _run(self, data, ink, axis=None):
        """Runtime for operator *TopK*.

        .. warning::
            ONNX specifications may be imprecise in case of negative value
            for axis. The implementation follows what `onnxruntime`
            does in `top_k.cc
            <https://github.com/Microsoft/onnxruntime/blob/main/onnxruntime/core/providers/cpu/math/top_k.cc#L63>`_.
        """
        return _CommonTopK._common_run(self, data, ink, axis=axis)


class TopK_11(_CommonTopK):
    def _run(
        self,
        data,
        ink,
        axis=None,
        largest=None,
        sorted=None,  # noqa: A002, ARG002
    ):
        """Runtime for operator *TopK*.


        .. warning::
            ONNX specifications may be imprecise in case of negative value
            for axis. The implementation follows what `onnxruntime`
            does in `top_k.cc
            <https://github.com/Microsoft/onnxruntime/blob/main/onnxruntime/core/providers/cpu/math/top_k.cc#L63>`_.
        """
        # sorted=0 means undefined order, so returning sorted output is conformant.
        return _CommonTopK._common_run(self, data, ink, axis=axis, largest=largest)
