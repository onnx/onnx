# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

from onnx import TensorProto, checker, helper


@pytest.mark.parametrize(
    ("invalid_shape", "values"),
    [
        ([], [3]),
        ([1, 1], [3]),
        ([1, 2], [3, 5]),
        ([0, 1], []),
    ],
    ids=["scalar", "rank2-single", "rank2-multiple", "rank2-empty"],
)
def test_check_sparse_tensor_values_rank(
    invalid_shape: list[int], values: list[int]
) -> None:
    # Sparse values must be a one-dimensional array [NNZ], regardless of
    # the rank of the underlying dense tensor or the number of stored values.
    nnz = len(values)
    value_tensor = helper.make_tensor("values", TensorProto.INT64, [nnz], values)
    indices = helper.make_tensor("indices", TensorProto.INT64, [nnz], list(range(nnz)))
    sparse = helper.make_sparse_tensor(value_tensor, indices, [2, 3])
    checker.check_sparse_tensor(sparse)

    # Keep the values, data type, indices and dense shape unchanged, changing
    # only the rank of the values tensor. The dense TensorProto is valid by
    # itself, so the rejection specifically checks the sparse encoding rule.
    sparse.values.CopyFrom(
        helper.make_tensor("values", TensorProto.INT64, invalid_shape, values)
    )
    checker.check_tensor(sparse.values)
    with pytest.raises(
        checker.ValidationError,
        match=r"Sparse tensor values \(values\) must have rank 1",
    ):
        checker.check_sparse_tensor(sparse)
