# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

# Default values for the alpha and beta parameters of the activation
# functions used by the RNN, GRU and LSTM operators. They are the same as
# the defaults of the corresponding ONNX operators.
_DEFAULT_ALPHA = {
    "affine": 1.0,
    "leakyrelu": 0.01,
    "thresholdedrelu": 1.0,
    "scaledtanh": 1.0,
    "hardsigmoid": 0.2,
    "elu": 1.0,
}
_DEFAULT_BETA = {
    "affine": 0.0,
    "scaledtanh": 1.0,
    "hardsigmoid": 0.5,
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.asarray(np.maximum(x, 0))


def _affine(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return x * alpha + beta


def _leaky_relu(x: np.ndarray, alpha: float) -> np.ndarray:
    return np.where(x >= 0, x, alpha * x)


def _thresholded_relu(x: np.ndarray, alpha: float) -> np.ndarray:
    return np.where(x >= alpha, x, 0)


def _scaled_tanh(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return alpha * np.tanh(beta * x)


def _hard_sigmoid(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return np.clip(alpha * x + beta, 0, 1)


def _elu(x: np.ndarray, alpha: float) -> np.ndarray:
    result = x.copy()
    negative = x < 0
    result[negative] = alpha * (np.exp(x[negative]) - 1)
    return result


def _softsign(x: np.ndarray) -> np.ndarray:
    return x * (1 / (1 + np.abs(x)))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(x))


def get_rnn_activation_function(
    name: str, alpha: float | None = None, beta: float | None = None
) -> Callable[[np.ndarray], np.ndarray]:
    """Returns the activation function used by the RNN, GRU and LSTM operators.

    The supported functions are the ones listed in the specifications of
    these operators: Sigmoid, Tanh, Relu, Affine, LeakyRelu,
    ThresholdedRelu, ScaledTanh, HardSigmoid, Elu, Softsign and Softplus.
    When *alpha* or *beta* is not provided, the default value of the
    corresponding ONNX operator is used.

    Args:
        name: name of the activation function (case-insensitive).
        alpha: optional scaling value used by some activation functions.
        beta: optional scaling value used by some activation functions.

    Returns:
        The activation function.

    Raises:
        RuntimeError: if the activation function is unknown.
    """
    key = name.lower()
    if key == "sigmoid":
        func = _sigmoid
    elif key == "tanh":
        func = _tanh
    elif key == "relu":
        func = _relu
    elif key == "affine":
        func = partial(
            _affine,
            alpha=_DEFAULT_ALPHA["affine"] if alpha is None else alpha,
            beta=_DEFAULT_BETA["affine"] if beta is None else beta,
        )
    elif key == "leakyrelu":
        func = partial(
            _leaky_relu,
            alpha=_DEFAULT_ALPHA["leakyrelu"] if alpha is None else alpha,
        )
    elif key == "thresholdedrelu":
        func = partial(
            _thresholded_relu,
            alpha=_DEFAULT_ALPHA["thresholdedrelu"] if alpha is None else alpha,
        )
    elif key == "scaledtanh":
        func = partial(
            _scaled_tanh,
            alpha=_DEFAULT_ALPHA["scaledtanh"] if alpha is None else alpha,
            beta=_DEFAULT_BETA["scaledtanh"] if beta is None else beta,
        )
    elif key == "hardsigmoid":
        func = partial(
            _hard_sigmoid,
            alpha=_DEFAULT_ALPHA["hardsigmoid"] if alpha is None else alpha,
            beta=_DEFAULT_BETA["hardsigmoid"] if beta is None else beta,
        )
    elif key == "elu":
        func = partial(_elu, alpha=_DEFAULT_ALPHA["elu"] if alpha is None else alpha)
    elif key == "softsign":
        func = _softsign
    elif key == "softplus":
        func = _softplus
    else:
        raise RuntimeError(f"Unknown activation function {name!r}.")
    return func


def get_rnn_activation_functions(
    activations: list[str] | None,
    activation_alpha: list[float] | None,
    activation_beta: list[float] | None,
    num_activations_per_direction: int,
    default_activations: list[str],
) -> list[list[Callable[[np.ndarray], np.ndarray]]]:
    """Returns the activation functions of an RNN, GRU or LSTM node.

    The functions are grouped by direction: the returned list has one entry
    per direction, each holding the activation functions of that direction
    in the order they are applied by the operator (``f`` then ``g`` for GRU,
    ``f`` then ``g`` then ``h`` for LSTM). The *activation_alpha* and
    *activation_beta* values are consumed in the order of the activation
    functions.

    Args:
        activations: value of the ``activations`` attribute, or None if the
            attribute is not specified.
        activation_alpha: value of the ``activation_alpha`` attribute, or
            None if the attribute is not specified.
        activation_beta: value of the ``activation_beta`` attribute, or None
            if the attribute is not specified.
        num_activations_per_direction: number of activation functions per
            direction (1 for RNN, 2 for GRU, 3 for LSTM).
        default_activations: activation functions to use when the
            ``activations`` attribute is not specified, for all directions
            (for example ``["Sigmoid", "Tanh"]`` for a forward GRU and
            ``["Sigmoid", "Tanh", "Sigmoid", "Tanh"]`` for a bidirectional
            one).

    Returns:
        The activation functions, grouped by direction.

    Raises:
        RuntimeError: if the number of activation functions does not match
            the number of directions, or if the number of alpha or beta
            values does not match the number of activation functions.
    """
    if activations is None:
        activations = default_activations
    if len(activations) % num_activations_per_direction != 0:
        raise RuntimeError(
            f"The number of activations ({len(activations)}) must be a "
            f"multiple of the number of activations per direction "
            f"({num_activations_per_direction})."
        )
    num_directions = len(activations) // num_activations_per_direction
    if activation_alpha is not None and len(activation_alpha) != len(activations):
        raise RuntimeError(
            f"activation_alpha must have the same size as activations "
            f"({len(activations)}) but got {len(activation_alpha)}."
        )
    if activation_beta is not None and len(activation_beta) != len(activations):
        raise RuntimeError(
            f"activation_beta must have the same size as activations "
            f"({len(activations)}) but got {len(activation_beta)}."
        )
    return [
        [
            get_rnn_activation_function(
                activations[direction_index * num_activations_per_direction + i],
                (
                    activation_alpha[
                        direction_index * num_activations_per_direction + i
                    ]
                    if activation_alpha is not None
                    else None
                ),
                (
                    activation_beta[direction_index * num_activations_per_direction + i]
                    if activation_beta is not None
                    else None
                ),
            )
            for i in range(num_activations_per_direction)
        ]
        for direction_index in range(num_directions)
    ]
