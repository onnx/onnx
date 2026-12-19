# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from onnx.reference.ops._op import OpRunUnaryNum
from onnx.reference.ops._op_common_softmax import _log_softmax
from onnx.reference.ops.op_softmax import _run_on_2d


class LogSoftmax_13(OpRunUnaryNum):
    def _run(self, X, axis=None):
        return (_log_softmax(X, self.axis if axis is None else axis),)


class LogSoftmax_1(LogSoftmax_13):
    def _run(self, X, axis=None):
        return _run_on_2d(super()._run, X, self.axis if axis is None else axis)
