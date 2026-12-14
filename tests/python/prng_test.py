# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math

import numpy as np
import pytest

import onnx
from onnx import TensorProto, checker, helper, shape_inference, version_converter
from onnx.reference import ReferenceEvaluator
from onnx.reference.ops import _op_common_threefry
from onnx.reference.ops._op_common_threefry import (
    _threefry2x32_words,
    _threefry_mantissas,
)


@pytest.mark.parametrize("seed", [0, -1, -(1 << 63), (1 << 63) - 1])
def test_prng_chain(seed):
    nodes = [
        helper.make_node("InitPRNG", ["seed"], ["state"]),
        helper.make_node("SplitPRNG", ["state"], ["a", "b"]),
        helper.make_node("SplitPRNG", ["state", "data"], ["c", "d"]),
        helper.make_node("SplitPRNG", ["a"], ["child"]),
    ]
    graph = helper.make_graph(
        nodes,
        "prng_chain",
        [
            helper.make_tensor_value_info("seed", TensorProto.INT64, []),
            helper.make_tensor_value_info("data", TensorProto.INT64, [2]),
        ],
        [
            helper.make_tensor_value_info(name, TensorProto.INT64, [2])
            for name in ("a", "b", "c", "d", "child")
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 29)])
    shape_inference.infer_shapes(model, strict_mode=True)
    evaluator = ReferenceEvaluator(model)
    feeds = {
        "seed": np.array(seed, dtype=np.int64),
        "data": np.array([0, 1], dtype=np.int64),
    }
    a, b, c, d, child = evaluator.run(None, feeds)
    np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(b, d)
    assert not np.array_equal(a, b)
    assert child.shape == (2,)
    for result, repeated in zip(
        (a, b, c, d, child), evaluator.run(None, feeds), strict=False
    ):
        np.testing.assert_array_equal(result, repeated)
        assert result.dtype == np.int64
        assert np.all((result >= 0) & (result < 1 << 32))


OPS = ("RandomUniform", "RandomNormal", "RandomUniformLike", "RandomNormalLike")


def _sampling_model(
    op, shape=(2, 3), dtype=TensorProto.FLOAT, *, version=29, keyed=True, **attrs
):
    like = op.endswith("Like")
    inputs = []
    names = []
    if like:
        inputs.append(helper.make_tensor_value_info("x", dtype, shape))
        names.append("x")
    elif shape:
        attrs["shape"] = shape
    if keyed:
        inputs.append(helper.make_tensor_value_info("state", TensorProto.INT64, [2]))
        names.append("state")
    node = helper.make_node(op, names, ["y"], dtype=dtype, **attrs)
    if not like and not shape:
        node.attribute.append(
            helper.make_attribute("shape", [], attr_type=onnx.AttributeProto.INTS)
        )
    return helper.make_model(
        helper.make_graph(
            [node],
            "sampling",
            inputs,
            [helper.make_tensor_value_info("y", dtype, shape)],
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )


def _sample(op, shape=(2, 3), dtype=TensorProto.FLOAT, *, state=None, **attrs):
    model = _sampling_model(op, shape, dtype, **attrs)
    feeds = {"state": np.array([0, 0], dtype=np.int64) if state is None else state}
    if op.endswith("Like"):
        feeds["x"] = np.zeros(shape, dtype=helper.tensor_dtype_to_np_dtype(dtype))
    return ReferenceEvaluator(model).run(None, feeds)[0]


@pytest.mark.parametrize(
    ("counter", "key", "expected"),
    [
        ((0, 0), (0, 0), (0x6B200159, 0x99BA4EFE)),
        ((0xFFFFFFFF, 0xFFFFFFFF), (0xFFFFFFFF, 0xFFFFFFFF), (0x1CB996FC, 0xBB002BE7)),
        ((0x243F6A88, 0x85A308D3), (0x13198A2E, 0x03707344), (0xC4923A9C, 0x483DF7A0)),
    ],
)
def test_threefry_known_answers(counter, key, expected):
    # Independent Random123 vectors, including the high counter word:
    # https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors

    actual = _threefry2x32_words(*key, *counter)
    assert tuple(int(word) for word in actual) == expected


def test_prng_operator_word_order():
    # The asymmetric Random123 vector exercises both halves of the seed and ID.
    graph = helper.make_graph(
        [
            helper.make_node("InitPRNG", ["seed"], ["key"]),
            helper.make_node("SplitPRNG", ["key", "ids"], ["child"]),
        ],
        "prng_word_order",
        [
            helper.make_tensor_value_info("seed", TensorProto.INT64, []),
            helper.make_tensor_value_info("ids", TensorProto.INT64, [1]),
        ],
        [
            helper.make_tensor_value_info("key", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("child", TensorProto.INT64, [2]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 29)])
    checker.check_model(model, full_check=True)
    key, child = ReferenceEvaluator(model).run(
        None,
        {
            "seed": np.array(0x13198A2E03707344, dtype=np.int64),
            "ids": np.array([0x243F6A8885A308D3], dtype=np.int64),
        },
    )
    np.testing.assert_array_equal(
        key, np.array([0x13198A2E, 0x03707344], dtype=np.int64), strict=True
    )
    np.testing.assert_array_equal(
        child, np.array([0xC4923A9C, 0x483DF7A0], dtype=np.int64), strict=True
    )


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3), (1,), (5,), (2, 3)])
@pytest.mark.parametrize(
    "dtype",
    [TensorProto.FLOAT16, TensorProto.BFLOAT16, TensorProto.FLOAT, TensorProto.DOUBLE],
)
def test_keyed_sampling_shapes_types_and_replay(op, shape, dtype):
    state = np.array([123, 456], dtype=np.int64)
    before = state.copy()
    actual = _sample(op, shape, dtype, state=state)
    assert actual.shape == shape
    assert actual.dtype == helper.tensor_dtype_to_np_dtype(dtype)
    assert np.all(np.isfinite(actual))
    np.testing.assert_array_equal(actual, _sample(op, shape, dtype, state=state))
    np.testing.assert_array_equal(state, before)
    if "Uniform" in op:
        assert np.all(actual >= 0) and np.all(actual < 1)


@pytest.mark.parametrize("op", ["RandomUniform", "RandomNormal"])
def test_like_uses_only_shape_and_dtype(op):
    expected = _sample(op)
    model = _sampling_model(op + "Like")
    evaluator = ReferenceEvaluator(model)
    for x in (
        np.zeros((2, 3), dtype=np.float32),
        np.full((2, 3), np.nan, dtype=np.float32),
    ):
        np.testing.assert_array_equal(
            expected,
            evaluator.run(None, {"state": np.zeros(2, dtype=np.int64), "x": x})[0],
        )


def test_uniform_conversion_known_answer():
    # The reference sampler converts published Threefry words to a uniform sample.
    expected = (((0x6B200159 << 32) | 0x99BA4EFE) >> 11) * 2.0**-53
    actual = _sample("RandomUniform", (1,), TensorProto.DOUBLE)
    np.testing.assert_array_equal(actual, [expected])


def test_reference_normal_box_muller_known_answer():
    # This verifies the reference sampler's Box-Muller transform; other
    # implementations may use a different normal-distribution transform.
    # Counter 0 is Random123's zero vector; counter 1 is the split node fixture.
    m0 = ((0x6B200159 << 32) | 0x99BA4EFE) >> 11
    m1 = ((928981903 << 32) | 3453687069) >> 11
    radius = math.sqrt(-2 * math.log((m0 + 1) * 2.0**-53))
    theta = 2 * math.pi * (m1 * 2.0**-53)
    expected = [radius * math.cos(theta), radius * math.sin(theta)]
    np.testing.assert_allclose(
        _sample("RandomNormal", (2,), TensorProto.DOUBLE),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        _sample("RandomNormal", (1,)), _sample("RandomNormal", (2,))[:1]
    )


@pytest.mark.parametrize("op", OPS)
def test_split_draws_survive_reordering_and_unrelated_work(op):
    """Explicit data dependencies make replay independent of scheduling."""
    like = op.endswith("Like")
    root = helper.make_node("InitPRNG", ["seed"], ["root"])
    split = helper.make_node("SplitPRNG", ["root"], ["a", "b"])
    attrs = {} if like else {"shape": [16]}

    def draw(key, output):
        return helper.make_node(op, ["x", key] if like else [key], [output], **attrs)

    a, b = draw("a", "ya"), draw("b", "yb")
    inputs = [helper.make_tensor_value_info("seed", TensorProto.INT64, [])]
    feeds = {"seed": np.array(42, dtype=np.int64)}
    if like:
        inputs.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [16]))
        feeds["x"] = np.zeros(16, dtype=np.float32)

    def run(nodes):
        model = helper.make_model(
            helper.make_graph(
                nodes,
                "split_replay",
                inputs,
                [
                    helper.make_tensor_value_info(n, TensorProto.FLOAT, [16])
                    for n in ("ya", "yb")
                ],
            ),
            opset_imports=[helper.make_opsetid("", 29)],
        )
        evaluator = ReferenceEvaluator(model)
        result = evaluator.run(None, feeds)
        for original, repeated in zip(result, evaluator.run(None, feeds), strict=True):
            np.testing.assert_array_equal(original, repeated)
        return result

    expected = run([root, split, a, b])
    extra_split = helper.make_node("SplitPRNG", ["a"], ["extra_key"])
    for result in (
        run([root, split, b, a]),
        run([root, split, extra_split, draw("extra_key", "unused"), a, b]),
    ):
        for original, changed in zip(expected, result, strict=True):
            np.testing.assert_array_equal(original, changed)
    assert not np.array_equal(*expected)


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize(
    "state",
    [
        np.zeros(3, dtype=np.int64),
        np.zeros((1, 2), dtype=np.int64),
        np.zeros(2, dtype=np.int32),
        np.array([-1, 0], dtype=np.int64),
        np.array([0, 1 << 32], dtype=np.int64),
    ],
)
def test_invalid_sampling_state(op, state):
    with pytest.raises(ValueError, match="PRNG state"):
        _sample(op, state=state)


@pytest.mark.parametrize("op", OPS)
def test_seed_and_state_conflict(op):
    model = _sampling_model(op, seed=1.0)
    with pytest.raises(shape_inference.InferenceError, match="mutually exclusive"):
        shape_inference.infer_shapes(model, strict_mode=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        _sample(op, seed=1.0)


@pytest.mark.parametrize("op", OPS)
def test_legacy_seed_behavior_and_conversion(op):

    model = _sampling_model(op, keyed=False, version=22, seed=7.0)
    feeds = {"x": np.zeros((2, 3), dtype=np.float32)} if op.endswith("Like") else {}
    expected = ReferenceEvaluator(model).run(None, feeds)[0]
    upgraded = version_converter.convert_version(model, 29)
    checker.check_model(upgraded)
    np.testing.assert_array_equal(
        expected, ReferenceEvaluator(upgraded).run(None, feeds)[0]
    )
    downgraded = version_converter.convert_version(upgraded, 28)
    checker.check_model(downgraded)
    np.testing.assert_array_equal(
        expected, ReferenceEvaluator(downgraded).run(None, feeds)[0]
    )
    with pytest.raises(RuntimeError, match="Cannot downgrade explicit PRNG"):
        version_converter.convert_version(_sampling_model(op), 28)


@pytest.mark.parametrize("op", ["RandomUniform", "RandomUniformLike"])
@pytest.mark.parametrize("dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
def test_uniform_low_precision_excludes_high(op, dtype):
    samples = _sample(op, (10000,), dtype, low=-0.1, high=0.3).astype(np.float64)
    assert np.all(samples >= float(np.float32(-0.1)))
    assert np.all(samples < float(np.float32(0.3)))


@pytest.mark.parametrize("op", ["RandomNormal", "RandomNormalLike"])
def test_normal_distribution_and_zero_scale(op):
    samples = _sample(op, (100000,), mean=2.0, scale=3.0)
    assert abs(float(samples.mean()) - 2.0) < 0.04
    assert abs(float(samples.std()) - 3.0) < 0.04
    np.testing.assert_array_equal(
        _sample(op, mean=2.0, scale=0.0), np.full((2, 3), 2.0, dtype=np.float32)
    )


@pytest.mark.parametrize(
    ("op", "attrs"),
    [
        ("RandomUniform", {"low": 1.0, "high": 1.0}),
        ("RandomUniform", {"high": float("inf")}),
        ("RandomNormal", {"scale": -1.0}),
        ("RandomNormal", {"mean": float("nan")}),
    ],
)
def test_invalid_distribution_parameters(op, attrs):
    with pytest.raises(ValueError):
        _sample(op, **attrs)


@pytest.mark.parametrize("op", ["RandomUniformLike", "RandomNormalLike"])
@pytest.mark.parametrize(
    "dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16, TensorProto.DOUBLE]
)
def test_like_infers_dtype_and_allows_override(op, dtype):
    model = _sampling_model(op, dtype=dtype)
    node = model.graph.node[0]
    node.attribute.remove(next(a for a in node.attribute if a.name == "dtype"))
    inferred = shape_inference.infer_shapes(model, strict_mode=True)
    assert inferred.graph.output[0].type.tensor_type.elem_type == dtype
    feeds = {
        "state": np.zeros(2, dtype=np.int64),
        "x": np.zeros((2, 3), dtype=helper.tensor_dtype_to_np_dtype(dtype)),
    }
    actual = ReferenceEvaluator(model).run(None, feeds)[0]
    np.testing.assert_array_equal(actual, _sample(op.removesuffix("Like"), dtype=dtype))
    node.attribute.append(helper.make_attribute("dtype", TensorProto.FLOAT))
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT
    actual = ReferenceEvaluator(model).run(None, feeds)[0]
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, _sample(op.removesuffix("Like")))


@pytest.mark.parametrize("op", OPS)
def test_explicit_state_does_not_touch_global_rng(op):
    before = np.random.get_state()
    _sample(op)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_uniform_clamps_rounded_endpoints(monkeypatch):

    monkeypatch.setattr(
        _op_common_threefry,
        "_threefry_mantissas",
        lambda _state, _count: np.array([0, (1 << 53) - 1], dtype=np.uint64),
    )
    for dtype in (
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
    ):
        samples = _sample("RandomUniform", (2,), dtype, low=-0.1, high=0.3).astype(
            np.float64
        )
        assert np.all(samples >= float(np.float32(-0.1)))
        assert np.all(samples < float(np.float32(0.3)))


def test_normal_endpoints_are_finite(monkeypatch):

    monkeypatch.setattr(
        _op_common_threefry,
        "_threefry_mantissas",
        lambda _state, _count: np.array(
            [0, 0, (1 << 53) - 1, (1 << 53) - 1], dtype=np.uint64
        ),
    )
    assert np.all(np.isfinite(_sample("RandomNormal", (4,), TensorProto.DOUBLE)))


def test_counter_exhaustion_is_rejected():

    with pytest.raises(ValueError, match="counter space"):
        _threefry_mantissas(np.zeros(2, dtype=np.int64), (1 << 64) + 1)


@pytest.mark.parametrize("op", OPS)
def test_empty_optional_state_preserves_legacy_behavior(op):
    model = _sampling_model(op, keyed=False, seed=7.0)
    feeds = {"x": np.zeros((2, 3), dtype=np.float32)} if op.endswith("Like") else {}
    expected = ReferenceEvaluator(model).run(None, feeds)[0]
    model.graph.node[0].input.append("")
    checker.check_model(model, full_check=True)
    np.testing.assert_array_equal(
        expected, ReferenceEvaluator(model).run(None, feeds)[0]
    )
    downgraded = version_converter.convert_version(model, 28)
    checker.check_model(downgraded, full_check=True)
    np.testing.assert_array_equal(
        expected, ReferenceEvaluator(downgraded).run(None, feeds)[0]
    )


@pytest.mark.parametrize("op", OPS)
def test_reshape_preserves_flat_stream(op):
    np.testing.assert_array_equal(_sample(op, (6,)), _sample(op, (2, 3)).reshape(-1))


@pytest.mark.parametrize("op", ["RandomUniform", "RandomUniformLike"])
def test_uniform_distribution(op):
    samples = _sample(op, (100000,), low=-2.0, high=4.0)
    assert abs(float(samples.mean()) - 1.0) < 0.03
    assert abs(float(samples.var()) - 3.0) < 0.03


@pytest.mark.parametrize("op", OPS)
def test_structured_split_preserves_draws_when_identifiers_are_reordered(op):
    """Stable iteration or layer IDs preserve draws when other IDs are inserted."""
    like = op.endswith("Like")

    def run(identifiers):
        keys = [f"key_{i}" for i in range(len(identifiers))]
        outputs = [f"draw_{i}" for i in range(len(identifiers))]
        nodes = [
            helper.make_node("InitPRNG", ["seed"], ["root"]),
            helper.make_node("SplitPRNG", ["root", "ids"], keys),
        ]
        for key, output in zip(keys, outputs, strict=True):
            nodes.append(
                helper.make_node(
                    op,
                    ["x", key] if like else [key],
                    [output],
                    **({} if like else {"shape": [16]}),
                )
            )
        inputs = [
            helper.make_tensor_value_info("seed", TensorProto.INT64, []),
            helper.make_tensor_value_info("ids", TensorProto.INT64, [len(identifiers)]),
        ]
        feeds = {
            "seed": np.array(42, dtype=np.int64),
            "ids": np.array(identifiers, dtype=np.int64),
        }
        if like:
            inputs.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [16]))
            feeds["x"] = np.zeros(16, dtype=np.float32)
        model = helper.make_model(
            helper.make_graph(
                nodes,
                "draws_by_identifier",
                inputs,
                [
                    helper.make_tensor_value_info(name, TensorProto.FLOAT, [16])
                    for name in outputs
                ],
            ),
            opset_imports=[helper.make_opsetid("", 29)],
        )
        checker.check_model(model, full_check=True)
        draws = ReferenceEvaluator(model).run(None, feeds)
        return dict(zip(identifiers, draws, strict=True))

    expected = run([7, 42])
    for identifiers in ([42, 7], [99, 7, 42], [42, 99, 7]):
        actual = run(identifiers)
        for identifier, draw in expected.items():
            np.testing.assert_array_equal(draw, actual[identifier])
