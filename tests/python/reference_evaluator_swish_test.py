# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from onnx.helper import make_node
from onnx.reference import ReferenceEvaluator


@pytest.mark.parametrize("alpha", [1.0, -2.0])
def test_swish_float16_negative_tail(alpha):
    # At -12, exp(12) overflows float16. At -18, the sigmoid rounds to
    # zero in float16 even though the final product is representable.
    x = np.array([-100, -18, -12, 0, 2], dtype=np.float16) / alpha
    node = make_node("Swish", ["X"], ["Y"], alpha=alpha)
    with np.errstate(over="raise"):
        (result,) = ReferenceEvaluator(node).run(None, {"X": x})

    x64 = x.astype(np.float64)
    expected = x64 / (1 + np.exp(-alpha * x64))
    assert result.dtype == np.float16
    assert_array_equal(result, expected.astype(np.float16))
