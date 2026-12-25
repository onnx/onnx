# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import RuntimeTypeError


@pytest.mark.parametrize(
    "values,stops,action,sensitive,expected",
    [
        (["Monday", "monday", "Keep"], ["monday"], "LOWER", True, ["monday", "keep"]),
        (["the cat", "the", "Keep"], ["the"], "UPPER", False, ["THE CAT", "KEEP"]),
        (
            ["new york", "New York", "new", "york"],
            ["new york"],
            "NONE",
            False,
            ["new", "york"],
        ),
        (
            ["  the ", "the\tcat", "the\ncat", "the"],
            ["the"],
            "NONE",
            True,
            ["  the ", "the\tcat", "the\ncat"],
        ),
        (["", "Keep", ""], [""], "NONE", True, ["Keep"]),
        (["café", "cafe", "CAFÉ"], ["café"], "NONE", False, ["cafe"]),
        (["café", "naïve", ""], None, "NONE", False, ["café", "naïve", ""]),
        (["the", "the"], ["the", "the"], "UPPER", True, [""]),
        (["ß"], None, "UPPER", False, ["SS"]),
        (["İ"], None, "LOWER", True, ["i\u0307"]),
        (["\u03c2", "\u03c3", "\u03a3", "Keep"], ["\u03a3"], "NONE", False, ["Keep"]),
        (
            ["\u039f\u03a3", "\u03bf\u03c3", "Keep"],
            ["\u03bf\u03c3"],
            "NONE",
            False,
            ["Keep"],
        ),
        (["Straße", "STRASSE", "Keep"], ["strasse"], "NONE", False, ["Keep"]),
        (["STRASSE", "Keep"], ["Straße"], "LOWER", False, ["keep"]),
        (["Straße", "Keep"], ["other"], "NONE", False, ["Straße", "Keep"]),
        (["é", "e\u0301"], ["é"], "NONE", False, ["e\u0301"]),
        (["İ", "\u0131", "I", "i"], ["i"], "NONE", False, ["İ", "\u0131"]),
    ],
)
@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("dtype", [object, str])
def test_string_normalizer_elements(
    values, stops, action, sensitive, expected, matrix, dtype
):
    x = np.array(values, dtype=dtype)
    if matrix:
        x = x.reshape(1, -1)
        expected = [expected]
    original = x.copy()
    node = helper.make_node(
        "StringNormalizer",
        ["x"],
        ["y"],
        locale="C",
        stopwords=stops,
        case_change_action=action,
        is_case_sensitive=int(sensitive),
    )
    actual = ReferenceEvaluator(node, opsets={"": 10}).run(None, {"x": x})[0]
    assert actual.dtype.kind == x.dtype.kind
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize(
    "values,expected",
    [
        (["Keep", float("nan"), "", "the", np.float32("nan")], ["KEEP", ""]),
        ([float("nan")], [""]),
    ],
)
def test_string_normalizer_missing_values(values, expected):
    node = helper.make_node(
        "StringNormalizer",
        ["x"],
        ["y"],
        locale="C",
        stopwords=["THE"],
        case_change_action="UPPER",
    )
    x = np.array([values], dtype=object)
    actual = ReferenceEvaluator(node, opsets={"": 10}).run(None, {"x": x})[0]
    np.testing.assert_array_equal(actual, [expected])


def test_string_normalizer_preserves_unicode_width():
    node = helper.make_node("StringNormalizer", ["x"], ["y"], locale="C")
    x = np.array(["text"], dtype="U16")
    actual = ReferenceEvaluator(node, opsets={"": 10}).run(None, {"x": x})[0]
    assert actual.dtype == x.dtype
    np.testing.assert_array_equal(actual, x)


def test_string_normalizer_rejects_non_string():
    node = helper.make_node("StringNormalizer", ["x"], ["y"], locale="C")
    with pytest.raises(RuntimeTypeError, match="expects string elements"):
        ReferenceEvaluator(node, opsets={"": 10}).run(
            None, {"x": np.array([1], dtype=object)}
        )


@pytest.mark.parametrize("matrix", [False, True])
def test_string_normalizer_default_attributes(matrix):
    x = np.array(["Monday", "monday", "Keep", ""], dtype=object)
    expected = np.array(["Keep", ""], dtype=object)
    if matrix:
        x = x.reshape(1, -1)
        expected = expected.reshape(1, -1)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "StringNormalizer", ["x"], ["y"], stopwords=["monday"], locale="C"
                )
            ],
            "string_normalizer_defaults",
            [helper.make_tensor_value_info("x", TensorProto.STRING, list(x.shape))],
            [
                helper.make_tensor_value_info(
                    "y", TensorProto.STRING, [1, None] if matrix else [None]
                )
            ],
        ),
        opset_imports=[helper.make_opsetid("", 10)],
    )
    onnx.checker.check_model(model, full_check=True)
    np.testing.assert_array_equal(
        ReferenceEvaluator(model).run(None, {"x": x})[0], expected
    )


@pytest.mark.parametrize("shape", [(), (2, 2), (1, 1, 1)])
def test_string_normalizer_rejects_unsupported_shape(shape):
    node = helper.make_node("StringNormalizer", ["x"], ["y"], locale="C")
    evaluator = ReferenceEvaluator(node, opsets={"": 10})
    with pytest.raises(RuntimeTypeError, match=r"x must have shape \[C\] or \[1, C\]"):
        evaluator.run(None, {"x": np.full(shape, "Keep", dtype=object)})


def test_string_normalizer_rejects_unknown_case_action():
    node = helper.make_node(
        "StringNormalizer", ["x"], ["y"], case_change_action="INVALID", locale="C"
    )
    evaluator = ReferenceEvaluator(node, opsets={"": 10})
    with pytest.raises(RuntimeError, match="Unknown option for case_change_action"):
        evaluator.run(None, {"x": np.array(["Keep"], dtype=object)})
