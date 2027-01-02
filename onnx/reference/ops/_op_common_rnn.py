# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import ml_dtypes
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_LOW_PRECISION_FLOATS = (np.dtype(np.float16), np.dtype(ml_dtypes.bfloat16))


def promote_low_precision_arrays(
    dtype: np.dtype, *arrays: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Promote float16 and bfloat16 recurrent inputs to float32 for accumulation."""
    if dtype not in _LOW_PRECISION_FLOATS:
        return arrays
    return tuple(arr.astype(np.float32) for arr in arrays)


def _relu(x, alpha, beta):  # noqa: ARG001
    return np.maximum(x, 0)


def _tanh(x, alpha, beta):  # noqa: ARG001
    return np.tanh(x)


def _sigmoid(x, alpha, beta):  # noqa: ARG001
    return 1 / (1 + np.exp(-x))


def _affine(x, alpha, beta):
    return alpha * x + beta


def _leaky_relu(x, alpha, beta):  # noqa: ARG001
    return np.where(x >= 0, x, alpha * x)


def _thresholded_relu(x, alpha, beta):  # noqa: ARG001
    # The RNN/GRU/LSTM spec defines this as "x if x >= alpha else 0", which
    # differs from the standalone ThresholdedRelu operator (x > alpha).
    return np.where(x >= alpha, x, 0)


def _scaled_tanh(x, alpha, beta):
    return alpha * np.tanh(beta * x)


def _hard_sigmoid(x, alpha, beta):
    return np.clip(alpha * x + beta, 0, 1)


def _elu(x, alpha, beta):  # noqa: ARG001
    return np.where(x >= 0, x, alpha * np.expm1(np.minimum(x, 0)))


def _softsign(x, alpha, beta):  # noqa: ARG001
    return x / (1 + np.abs(x))


def _softplus(x, alpha, beta):  # noqa: ARG001
    return np.logaddexp(0, x)


# The activation functions RNN, GRU and LSTM accept, with their default alpha
# and beta taken from the corresponding ONNX operators. None means the function
# does not take that parameter and consumes no value from activation_alpha or
# activation_beta.
_ACTIVATIONS = {
    "relu": (_relu, None, None),
    "tanh": (_tanh, None, None),
    "sigmoid": (_sigmoid, None, None),
    "affine": (_affine, 1.0, 0.0),
    "leakyrelu": (_leaky_relu, 0.01, None),
    "thresholdedrelu": (_thresholded_relu, 1.0, None),
    "scaledtanh": (_scaled_tanh, 1.0, 1.0),
    "hardsigmoid": (_hard_sigmoid, 0.2, 0.5),
    "elu": (_elu, 1.0, None),
    "softsign": (_softsign, None, None),
    "softplus": (_softplus, None, None),
}


def get_rnn_activations(
    op_type: str,
    activations: Sequence[str] | None,
    activation_alpha: Sequence[float] | None,
    activation_beta: Sequence[float] | None,
    default_activations: Sequence[str],
    num_directions: int,
) -> list[list[Callable[[np.ndarray], np.ndarray]]]:
    """Returns the activation functions of a recurrent operator, per direction.

    activation_alpha and activation_beta are consumed in the order of the
    activation functions, only by the functions which take that parameter.
    Functions without a value left use the default of the corresponding
    ONNX operator.
    """
    per_direction = len(default_activations)
    if not activations:
        activations = list(default_activations) * num_directions
    if len(activations) != per_direction * num_directions:
        raise RuntimeError(
            f"{op_type} expects {per_direction * num_directions} activation "
            f"functions for num_directions={num_directions} but got "
            f"{len(activations)}: {list(activations)}."
        )
    alphas = iter(activation_alpha or ())
    betas = iter(activation_beta or ())
    functions = []
    for name in activations:
        if name.lower() not in _ACTIVATIONS:
            raise RuntimeError(f"Unknown activation function {name!r}.")
        function, default_alpha, default_beta = _ACTIVATIONS[name.lower()]
        alpha = None if default_alpha is None else next(alphas, default_alpha)
        beta = None if default_beta is None else next(betas, default_beta)
        functions.append(functools.partial(function, alpha=alpha, beta=beta))
    return [
        functions[i * per_direction : (i + 1) * per_direction]
        for i in range(num_directions)
    ]
