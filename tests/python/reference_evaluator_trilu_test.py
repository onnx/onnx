# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from onnx import TensorProto, checker, helper
from onnx.reference import ReferenceEvaluator


@pytest.mark.parametrize("upper", [0, 1])
@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.bool_])
@pytest.mark.parametrize("shape", [(2, 3), (2, 2, 3), (0, 3), (3, 0)])
@pytest.mark.parametrize(
    "diagonal", [-(2**63), -(2**63) + 1, -(2**62), -3, -2, 0, 2, 3, 2**63 - 1]
)
def test_trilu_diagonal_range(upper, dtype, shape, diagonal):
    x = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
    tensor_type = helper.np_dtype_to_tensor_dtype(x.dtype)
    node = helper.make_node("Trilu", ["X", "K"], ["Y"], upper=upper)
    model = helper.make_model(
        helper.make_graph(
            [node],
            "trilu_diagonal_range",
            [
                helper.make_tensor_value_info("X", tensor_type, shape),
                helper.make_tensor_value_info("K", TensorProto.INT64, []),
            ],
            [helper.make_tensor_value_info("Y", tensor_type, shape)],
        ),
        opset_imports=[helper.make_opsetid("", 14)],
    )
    checker.check_model(model)

    rows, columns = np.indices(shape[-2:])
    keep = columns - rows >= diagonal if upper else columns - rows <= diagonal
    expected = np.where(keep, x, np.zeros((), dtype=dtype))

    (got,) = ReferenceEvaluator(model).run(
        None, {"X": x, "K": np.array(diagonal, dtype=np.int64)}
    )

    assert_array_equal(got, expected, strict=True)
