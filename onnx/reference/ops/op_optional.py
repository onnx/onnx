# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

import onnx
from onnx.helper import tensor_dtype_to_np_dtype
from onnx.reference.op_run import OnnxType, OpRun


def _dtype_matches(actual_dtype: np.dtype, expected_dtype: np.dtype) -> bool:
    if actual_dtype == expected_dtype:
        return True
    # The reference evaluator represents ONNX STRING tensors as NumPy Unicode
    # arrays, while tensor_dtype_to_np_dtype(STRING) returns object.
    return expected_dtype == np.dtype(object) and actual_dtype.kind == "U"


class Optional(OpRun):
    def _run(self, x=None, type=None):  # type: ignore[override]  # noqa: A002
        if x is not None and type is not None:
            tp = type.type_proto if isinstance(type, OnnxType) else type
            if isinstance(tp, onnx.TypeProto):
                if tp.HasField("tensor_type"):
                    if not isinstance(x, np.ndarray):
                        raise TypeError(
                            f"Input type {x.__class__} and parameter type_proto {tp} disagree"
                        )
                    dt = tensor_dtype_to_np_dtype(tp.tensor_type.elem_type)
                    if not _dtype_matches(x.dtype, dt):
                        raise TypeError(
                            f"Input dtype {x.dtype} ({dt}) and parameter type_proto {tp} disagree"
                        )
                elif tp.HasField("sequence_type"):
                    if not isinstance(x, list):
                        raise TypeError(
                            f"Input type {x.__class__} and parameter type_proto {tp} disagree"
                        )
                    elem_tp = tp.sequence_type.elem_type
                    if elem_tp.HasField("tensor_type"):
                        dt = tensor_dtype_to_np_dtype(elem_tp.tensor_type.elem_type)
                        for elem in x:
                            if not isinstance(elem, np.ndarray) or not _dtype_matches(
                                elem.dtype, dt
                            ):
                                raise TypeError(
                                    f"Sequence element {elem.__class__} and parameter type_proto {tp} disagree"
                                )
            else:
                dt = tensor_dtype_to_np_dtype(tp)
                if not _dtype_matches(x.dtype, dt):
                    raise TypeError(
                        f"Input dtype {x.dtype} ({dt}) and parameter type_proto {type} disagree"
                    )
        return (x,)
