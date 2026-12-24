# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator


@pytest.mark.parametrize(
    "values,stopwords,expected",
    [
        (["Ab", "", "cD"], None, ["ab", "", "cd"]),
        (["", "", ""], None, ["", "", ""]),
        (["a", "", "Stop"], ["stop"], ["a", ""]),
        (["Stop", "stop"], ["stop"], [""]),
        ([["Ab", "", "STOP"]], ["stop"], [["ab", ""]]),
        (["a", "", ""], [""], ["a"]),
        ([["a", "", ""]], [""], [["a"]]),
    ],
)
def test_string_normalizer_keeps_empty_strings(values, stopwords, expected):
    kwargs = {"case_change_action": "LOWER"}
    if stopwords is not None:
        kwargs["stopwords"] = stopwords
    graph = helper.make_graph(
        [helper.make_node("StringNormalizer", ["X"], ["Y"], **kwargs)],
        "string_normalizer_empty",
        [helper.make_tensor_value_info("X", TensorProto.STRING, None)],
        [helper.make_tensor_value_info("Y", TensorProto.STRING, None)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 10)])
    (result,) = ReferenceEvaluator(model).run(
        None, {"X": np.array(values, dtype=object)}
    )
    assert result.tolist() == expected
