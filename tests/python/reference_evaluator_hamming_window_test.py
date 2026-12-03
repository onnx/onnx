# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx import TensorProto, helper, version_converter
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRunExpand

LEGACY_ALPHA = 25 / 46
LEGACY_BETA = 21 / 46


class HammingWindow(OpRunExpand):
    op_domain = ""


def make_window_model(opset, size=None, **attributes):
    attributes = {
        name: value for name, value in attributes.items() if value is not None
    }
    node = helper.make_node("HammingWindow", ["size"], ["y"], **attributes)
    dtype = attributes.get("output_datatype", TensorProto.FLOAT)
    return helper.make_model(
        helper.make_graph(
            [node],
            "hamming",
            [helper.make_tensor_value_info("size", TensorProto.INT64, [])],
            [helper.make_tensor_value_info("y", dtype, [size])],
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )


def run_window(model, size, expand=False):
    runtime = ReferenceEvaluator(model, new_ops=[HammingWindow] if expand else None)
    return runtime.run(None, {"size": np.array(size, dtype=np.int64)})[0]


def expected_window(size, periodic, alpha, beta):
    denominator = size if periodic else size - 1
    return alpha - beta * np.cos(2 * np.pi * np.arange(size) / denominator)


@pytest.mark.parametrize(
    "opset,alpha,beta,expected_alpha,expected_beta",
    [
        (17, None, None, LEGACY_ALPHA, LEGACY_BETA),
        (28, None, None, LEGACY_ALPHA, LEGACY_BETA),
        (29, None, None, 0.54, 0.46),
        (29, 0.5, 0.5, 0.5, 0.5),
        (29, 0.5, None, 0.5, 0.46),
        (29, None, 0.25, 0.54, 0.25),
        (29, LEGACY_ALPHA, LEGACY_BETA, LEGACY_ALPHA, LEGACY_BETA),
    ],
)
@pytest.mark.parametrize("periodic", [0, 1])
@pytest.mark.parametrize(
    "dtype", [TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.DOUBLE]
)
@pytest.mark.parametrize("size", [2, 11])
@pytest.mark.parametrize("expand", [False, True])
def test_hamming_coefficients(
    opset, alpha, beta, expected_alpha, expected_beta, periodic, dtype, size, expand
):
    model = make_window_model(
        opset, size, periodic=periodic, output_datatype=dtype, alpha=alpha, beta=beta
    )
    onnx.checker.check_model(model, full_check=True)
    actual = run_window(model, size, expand)
    expected = expected_window(size, periodic, expected_alpha, expected_beta)
    output_dtype = helper.tensor_dtype_to_np_dtype(dtype)
    assert actual.dtype == output_dtype
    assert_allclose(
        actual,
        expected.astype(output_dtype),
        rtol=2e-3 if dtype == TensorProto.FLOAT16 else 1e-6,
        atol=1e-6,
    )


def convert_without_warnings(model, target):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return version_converter.convert_version(model, target)


@pytest.mark.parametrize("source", [17, 28])
@pytest.mark.parametrize("periodic", [0, 1, None])
@pytest.mark.parametrize("dtype", [None, TensorProto.FLOAT, TensorProto.DOUBLE])
def test_hamming_upgrade_preserves_legacy_coefficients(source, periodic, dtype):
    model = make_window_model(source, periodic=periodic, output_datatype=dtype)
    converted = convert_without_warnings(model, 29)
    onnx.checker.check_model(converted, full_check=True)
    assert converted.opset_import[0].version == 29
    (node,) = converted.graph.node
    attributes = {
        attr.name: helper.get_attribute_value(attr) for attr in node.attribute
    }
    assert attributes["alpha"] == np.float32(LEGACY_ALPHA)
    assert attributes["beta"] == np.float32(LEGACY_BETA)
    for size in (2, 7, 16):
        for expand in (False, True):
            # The attributes are FLOAT, so they round 25/46 and 21/46 slightly.
            assert_allclose(
                run_window(converted, size, expand),
                run_window(model, size, expand),
                rtol=1e-6,
                atol=1e-7,
            )


@pytest.mark.parametrize("target", [17, 28])
def test_hamming_round_trip_through_opset_29(target):
    model = make_window_model(target, periodic=0)
    upgraded = convert_without_warnings(model, 29)
    downgraded = convert_without_warnings(upgraded, target)
    onnx.checker.check_model(downgraded, full_check=True)
    assert downgraded.graph.node == model.graph.node


@pytest.mark.parametrize("target", [17, 28])
def test_hamming_downgrade_accepts_legacy_coefficients(target):
    model = make_window_model(
        29, periodic=1, alpha=LEGACY_ALPHA, beta=LEGACY_BETA, output_datatype=11
    )
    converted = convert_without_warnings(model, target)
    onnx.checker.check_model(converted, full_check=True)
    assert converted.opset_import[0].version == target
    (node,) = converted.graph.node
    assert {attr.name for attr in node.attribute} == {"periodic", "output_datatype"}
    for size in (2, 7, 16):
        assert_allclose(
            run_window(converted, size), run_window(model, size), rtol=1e-6, atol=1e-7
        )


@pytest.mark.parametrize(
    "alpha,beta",
    [
        (None, None),
        (LEGACY_ALPHA, None),
        (None, LEGACY_BETA),
        (0.54, 0.46),
        (0.5, 0.5),
        (LEGACY_ALPHA, 0.46),
    ],
)
def test_hamming_downgrade_rejects_other_coefficients(alpha, beta):
    model = make_window_model(29, alpha=alpha, beta=beta)
    model.graph.node[0].name = "window"
    with pytest.raises(
        RuntimeError,
        match=r"HammingWindow 29->28 downgrade: node 'window' has alpha=.*"
        r"opset 28 only supports alpha=25/46 and beta=21/46",
    ):
        version_converter.convert_version(model, 28)


@pytest.mark.parametrize("source,target", [(28, 29), (29, 28)])
def test_hamming_conversion_in_subgraph(source, target):
    legacy = {} if source < 29 else {"alpha": LEGACY_ALPHA, "beta": LEGACY_BETA}
    window = make_window_model(source, periodic=0, **legacy)
    branch = helper.make_graph(
        [*window.graph.node], "window", [], [*window.graph.output]
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "If",
                    ["condition"],
                    ["result"],
                    then_branch=branch,
                    else_branch=branch,
                )
            ],
            "nested",
            [
                *window.graph.input,
                helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
            ],
            [helper.make_tensor_value_info("result", TensorProto.FLOAT, [None])],
        ),
        opset_imports=[helper.make_opsetid("", source)],
    )
    converted = convert_without_warnings(model, target)
    onnx.checker.check_model(converted, full_check=True)
    for branch_name in ("then_branch", "else_branch"):
        (window_node,) = helper.get_attribute_value(
            next(
                attr
                for attr in converted.graph.node[0].attribute
                if attr.name == branch_name
            )
        ).node
        assert window_node.op_type == "HammingWindow"
        names = {attr.name for attr in window_node.attribute}
        assert ({"alpha", "beta"} <= names) == (target >= 29)
    feeds = {"size": np.array(7, dtype=np.int64), "condition": np.array(True)}
    assert_allclose(
        ReferenceEvaluator(converted).run(None, feeds)[0],
        ReferenceEvaluator(model).run(None, feeds)[0],
        rtol=1e-6,
        atol=1e-7,
    )
