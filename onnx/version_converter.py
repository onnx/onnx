# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
"""onnx version converter

This enables users to convert their models between different opsets within the
default domain ("" or "ai.onnx").
"""

from __future__ import annotations

import warnings

import onnx
import onnx.onnx_cpp2py_export.version_converter as C  # noqa: N812
from onnx import ModelProto


def convert_version(model: ModelProto, target_version: int) -> ModelProto:
    """Convert opset version of the ModelProto.

    Converting HammingWindow across opset 29 retains the node and switches to
    the target opset's coefficients (0.54/0.46 for opset 29 and later,
    25/46 and 21/46 for earlier opsets), emitting a ``UserWarning`` through
    Python's :mod:`warnings` module, so it can be captured or silenced with the
    standard warning filters.
    Expand the source HammingWindow function before conversion if its original
    behavior must be preserved.

    Arguments:
        model: Model.
        target_version: Target opset version.

    Returns:
        Converted model.

    Raises:
        RuntimeError when some necessary conversion is not supported.
        ConvertError when a graph contains unsupported sparse initializers.
    """
    if not isinstance(model, ModelProto):
        raise TypeError(
            f"VersionConverter only accepts ModelProto as model, incorrect type: {type(model)}"
        )
    if not isinstance(target_version, int):
        raise TypeError(
            f"VersionConverter only accepts int as target_version, incorrect type: {type(target_version)}"
        )
    model_str = model.SerializeToString()
    converted_model_str, conversion_warnings = C.convert_version(
        model_str, target_version
    )
    for message in conversion_warnings:
        warnings.warn(message, UserWarning, stacklevel=2)
    return onnx.load_from_string(converted_model_str)


ConvertError = C.ConvertError
