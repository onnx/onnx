# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun


def _batchnorm_test_mode(
    x: np.ndarray,
    s: np.ndarray,
    bias: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    epsilon: float = 1e-5,
    spatial: bool = True,
) -> np.ndarray:
    if spatial:
        # One value per channel, shape (C,).
        param_shape = (-1,) + (1,) * (len(x.shape) - 2)
    else:
        # Opset < 9 with spatial=0: one value per activation, shape (C, D1, ..., Dn).
        param_shape = x.shape[1:]
    s = s.reshape(param_shape)
    bias = bias.reshape(param_shape)
    mean = mean.reshape(param_shape)
    var = var.reshape(param_shape)
    y = s * (x - mean) / np.sqrt(var + epsilon) + bias
    return y.astype(x.dtype)


def _batchnorm_training_mode(
    x: np.ndarray,
    s: np.ndarray,
    bias: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    momentum: float = 0.9,
    epsilon: float = 1e-5,
    spatial: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # spatial=0 (opset < 9) reduces over the batch axis only.
    axis = tuple(np.delete(np.arange(len(x.shape)), 1)) if spatial else (0,)
    saved_mean = x.mean(axis=axis)
    saved_var = x.var(axis=axis)
    output_mean = mean * momentum + saved_mean * (1 - momentum)
    output_var = var * momentum + saved_var * (1 - momentum)
    y = _batchnorm_test_mode(
        x, s, bias, saved_mean, saved_var, epsilon=epsilon, spatial=spatial
    )
    return (
        y.astype(x.dtype),
        saved_mean.astype(x.dtype),
        saved_var.astype(x.dtype),
        output_mean.astype(x.dtype),
        output_var.astype(x.dtype),
    )


class BatchNormalization_6(OpRun):
    def _run(
        self,
        x,
        scale,
        bias,
        mean,
        var,
        epsilon=None,
        is_test=None,
        momentum=None,
        spatial=None,
    ):
        if is_test:
            res = _batchnorm_test_mode(
                x, scale, bias, mean, var, epsilon=epsilon, spatial=spatial
            )
            return (res,)
        res, saved_mean, saved_var, output_mean, output_var = _batchnorm_training_mode(
            x,
            scale,
            bias,
            mean,
            var,
            momentum=momentum,
            epsilon=epsilon,
            spatial=spatial,
        )
        return res, output_mean, output_var, saved_mean, saved_var


class BatchNormalization_7(OpRun):
    def _run(
        self, x, scale, bias, mean, var, epsilon=None, momentum=None, spatial=None
    ):
        # Opset 7 removed is_test: the node runs in training mode when any of the
        # optional outputs is present. An empty name marks an omitted output.
        if not any(self.onnx_node.output[1:]):
            res = _batchnorm_test_mode(
                x, scale, bias, mean, var, epsilon=epsilon, spatial=spatial
            )
            return (res,)
        res, saved_mean, saved_var, output_mean, output_var = _batchnorm_training_mode(
            x,
            scale,
            bias,
            mean,
            var,
            momentum=momentum,
            epsilon=epsilon,
            spatial=spatial,
        )
        return res, output_mean, output_var, saved_mean, saved_var


class BatchNormalization_9(OpRun):
    def _run(self, x, scale, bias, mean, var, epsilon=None, momentum=None):
        if len(self.onnx_node.output) == 1:
            res = _batchnorm_test_mode(x, scale, bias, mean, var, epsilon=epsilon)
            return (res,)
        res, saved_mean, saved_var, output_mean, output_var = _batchnorm_training_mode(
            x, scale, bias, mean, var, momentum=momentum, epsilon=epsilon
        )
        # The fifth output is the saved batch variance, as the opset-9 schema
        # names and documents it. Some runtimes return the inverse standard
        # deviation 1 / sqrt(var + epsilon) there instead; that convention is
        # not part of the specification.
        return res, output_mean, output_var, saved_mean, saved_var


class BatchNormalization_14(OpRun):
    def _run(
        self, x, scale, bias, mean, var, epsilon=None, momentum=None, training_mode=None
    ):
        if training_mode == 0:
            res = _batchnorm_test_mode(x, scale, bias, mean, var, epsilon=epsilon)
            return (res,)
        res, __, _, output_mean, output_var = _batchnorm_training_mode(
            x, scale, bias, mean, var, momentum, epsilon
        )
        return res, output_mean, output_var
