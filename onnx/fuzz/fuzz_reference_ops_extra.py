# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
"""Atheris fuzz harness for the remaining reference kernels with shape contracts.

fuzz_reference_ops.py covers the large spatial, recurrent and traditional-ML
operators. This harness builds well-formed single-node models for the rest of
the operators whose kernels reject operands that are drawn independently of
each other: LinearAttention, RotaryEmbedding, AffineGrid, Gemm, the
normalization operators, MaxUnpool, ScatterElements, DFT, MelWeightMatrix,
StringNormalizer, Unique, BitShift, Squeeze/Unsqueeze, ReduceLogSumExp,
LinearClassifier, ArrayFeatureExtractor, the training operators Adam, Momentum
and Adagrad, Constant with each of its value attributes, a model-local function
with an attribute reference, and the control-flow operators If and Loop with a
small body graph.

The first input byte selects the operator. Everything else comes from
FuzzedDataProvider: tensor shapes, attribute values and tensor contents.
Attribute values are drawn from ranges that include invalid combinations, so
operators that reject them still raise, and those ordinary Python exceptions
are expected and ignored. A report means a hang, an out-of-memory condition or
an interpreter-level fault. All dimensions are small to bound the cost of a run.
"""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING

import atheris

# numpy is imported outside instrument_imports(): it refuses to be loaded
# twice, which instrumentation can trigger for C-extension packages.
import numpy as np

if TYPE_CHECKING:
    from typing import Any

# Imported before instrument_imports(): protobuf 7.37 and later load this
# large generated module while onnx registers its descriptors, and
# instrumenting it adds about 1.4 GB to the harness's memory under ASan.
importlib.import_module("google.protobuf.descriptor_pb2")

with atheris.instrument_imports():
    from onnx import AttributeProto, TensorProto, defs, helper
    from onnx.reference import ReferenceEvaluator

    # Load every kernel module while instrumentation is active: the evaluator
    # otherwise imports them lazily, after the import hook has been removed.
    for _module in (
        "onnx.reference.ops",
        "onnx.reference.ops.aionnxml",
        "onnx.reference.ops.aionnx_preview_training",
    ):
        importlib.import_module(_module)


def _int(fdp, low: int, high: int) -> int:
    return int(fdp.ConsumeIntInRange(low, high))


def _pick(fdp, options):
    return options[fdp.ConsumeIntInRange(0, len(options) - 1)]


def _floats(fdp, shape, low: float = -4.0, high: float = 4.0) -> np.ndarray:
    size = int(np.prod(shape, dtype=np.int64))
    values = [fdp.ConsumeFloatInRange(low, high) for _ in range(size)]
    return np.array(values, dtype=np.float32).reshape(shape)


def _ints(fdp, shape, low: int, high: int, dtype=np.int64) -> np.ndarray:
    size = int(np.prod(shape, dtype=np.int64))
    values = [fdp.ConsumeIntInRange(low, high) for _ in range(size)]
    return np.array(values, dtype=dtype).reshape(shape)


def _maybe(fdp, value):
    """Return value or None, so that an optional input can be left out."""
    return value if fdp.ConsumeBool() else None


def _optional_attrs(fdp, candidates: dict[str, Any]) -> dict[str, Any]:
    """Keep each candidate attribute with probability one half."""
    return {k: v for k, v in candidates.items() if fdp.ConsumeBool()}


def _opsets(op_type: str, domain: str):
    opsets = [helper.make_opsetid("", defs.onnx_opset_version())]
    if domain:
        version = defs.get_schema(op_type, domain=domain).since_version
        opsets.append(helper.make_opsetid(domain, version))
    return opsets


def _value_info(name: str, array: np.ndarray):
    return helper.make_tensor_value_info(
        name, helper.np_dtype_to_tensor_dtype(array.dtype), list(array.shape)
    )


def _build(op_type: str, inputs, attrs: dict[str, Any], n_outputs: int, domain=""):
    """Assemble a one-node model from operand arrays (None omits an input)."""
    names: list[str] = []
    graph_inputs = []
    feeds: dict[str, np.ndarray] = {}
    for i, array in enumerate(inputs):
        if array is None:
            names.append("")
            continue
        name = f"x{i}"
        names.append(name)
        feeds[name] = array
        graph_inputs.append(_value_info(name, array))
    while names and names[-1] == "":
        names.pop()
    outputs = [f"y{i}" for i in range(n_outputs)]
    node = helper.make_node(op_type, names, outputs, domain=domain, **attrs)
    graph = helper.make_graph(
        [node],
        "g",
        graph_inputs,
        [helper.make_empty_tensor_value_info(n) for n in outputs],
    )
    model = helper.make_model(graph, opset_imports=_opsets(op_type, domain))
    return model, feeds


# --- attention and embeddings ------------------------------------------------


def _linear_attention(fdp):
    # Drawn first: the data runs out quickly once the tensors are consumed.
    wrong = fdp.ConsumeIntInRange(0, 7) == 0
    rule = _pick(fdp, ("linear", "gated", "delta", "gated_delta"))
    batch, steps = _int(fdp, 1, 2), _int(fdp, 1, 4)
    kv_heads = _int(fdp, 1, 2)
    q_heads = kv_heads * _int(fdp, 1, 2)
    d_k, d_v = _int(fdp, 1, 3), _int(fdp, 1, 3)
    query = _floats(fdp, [batch, steps, q_heads * d_k])
    key = _floats(fdp, [batch, steps, kv_heads * d_k])
    value = _floats(fdp, [batch, steps, kv_heads * d_v])
    past = _maybe(fdp, _floats(fdp, [batch, kv_heads, d_k, d_v]))
    # The decay and beta inputs must match the update rule; sometimes they
    # are supplied anyway, to reach the validation branches.
    gating = rule in ("gated", "gated_delta")
    delta = rule in ("delta", "gated_delta")
    decay_width = _pick(fdp, (kv_heads, kv_heads * d_k))
    decay = _floats(fdp, [batch, steps, decay_width], -2.0, 0.0)
    beta = _floats(fdp, [batch, steps, _pick(fdp, (1, kv_heads))], 0.0, 1.0)
    attrs = {"q_num_heads": q_heads, "kv_num_heads": kv_heads, "update_rule": rule}
    attrs.update(
        _optional_attrs(
            fdp, {"scale": fdp.ConsumeFloatInRange(-2.0, 2.0), "chunk_size": 2}
        )
    )
    inputs = [
        query,
        key,
        value,
        past,
        decay if gating != wrong else None,
        beta if delta != wrong else None,
    ]
    return _build("LinearAttention", inputs, attrs, 2)


def _rotary_embedding(fdp):
    batch, steps = _int(fdp, 1, 2), _int(fdp, 1, 3)
    heads, head_size = _int(fdp, 1, 2), 2 * _int(fdp, 1, 3)
    if fdp.ConsumeBool():
        x = _floats(fdp, [batch, heads, steps, head_size])
        attrs: dict[str, Any] = {}
    else:
        x = _floats(fdp, [batch, steps, heads * head_size])
        attrs = {"num_heads": heads}
    # Zero means full rotation; smaller even sizes leave an unrotated suffix.
    rotary_dim = _pick(fdp, (0, 2 * _int(fdp, 1, head_size // 2)))
    attrs.update(_optional_attrs(fdp, {"interleaved": _int(fdp, 0, 1)}))
    if rotary_dim:
        attrs["rotary_embedding_dim"] = rotary_dim
    half = (rotary_dim or head_size) // 2
    if fdp.ConsumeBool():
        max_position = _int(fdp, 1, 4)
        caches = [_floats(fdp, [max_position, half], -1.0, 1.0) for _ in range(2)]
        position_ids = _ints(fdp, [batch, steps], 0, max_position - 1)
    else:
        caches = [_floats(fdp, [batch, steps, half], -1.0, 1.0) for _ in range(2)]
        position_ids = None
    return _build("RotaryEmbedding", [x, *caches, position_ids], attrs, 1)


def _affine_grid(fdp):
    rank = _pick(fdp, (2, 3))
    batch = _int(fdp, 1, 2)
    theta = _floats(fdp, [batch, rank, rank + 1])
    size = [batch, _int(fdp, 1, 2)] + [_int(fdp, 1, 4) for _ in range(rank)]
    attrs = _optional_attrs(fdp, {"align_corners": _int(fdp, 0, 1)})
    return _build("AffineGrid", [theta, np.array(size, dtype=np.int64)], attrs, 1)


# --- linear algebra and normalization ----------------------------------------


def _gemm(fdp):
    m, k, n = _int(fdp, 1, 4), _int(fdp, 1, 4), _int(fdp, 1, 4)
    trans_a, trans_b = _int(fdp, 0, 1), _int(fdp, 0, 1)
    a = _floats(fdp, [k, m] if trans_a else [m, k])
    b = _floats(fdp, [n, k] if trans_b else [k, n])
    c_shape = _pick(fdp, ([m, n], [1, n], [m, 1], [n], [1], []))
    attrs = {"transA": trans_a, "transB": trans_b}
    attrs.update(
        _optional_attrs(
            fdp,
            {
                "alpha": fdp.ConsumeFloatInRange(-2.0, 2.0),
                "beta": fdp.ConsumeFloatInRange(-2.0, 2.0),
            },
        )
    )
    return _build("Gemm", [a, b, _maybe(fdp, _floats(fdp, c_shape))], attrs, 1)


def _layer_normalization(fdp):
    rank = _int(fdp, 1, 3)
    shape = [_int(fdp, 1, 3) for _ in range(rank)]
    axis = _int(fdp, -rank - 1, rank)
    start = axis if axis >= 0 else axis + rank
    norm_shape = shape[start:] if 0 <= start <= rank else shape
    scale = _floats(fdp, _pick(fdp, (norm_shape, shape[-1:])))
    bias = _maybe(fdp, _floats(fdp, norm_shape))
    attrs = {"axis": axis}
    attrs.update(
        _optional_attrs(
            fdp,
            {
                "epsilon": fdp.ConsumeFloatInRange(0.0, 0.1),
                "stash_type": _int(fdp, 0, 1),
            },
        )
    )
    n_outputs = _int(fdp, 1, 3)
    return _build(
        "LayerNormalization", [_floats(fdp, shape), scale, bias], attrs, n_outputs
    )


def _batch_normalization(fdp):
    rank = _int(fdp, 1, 4)
    shape = [_int(fdp, 1, 3) for _ in range(rank)]
    channels = shape[1] if rank > 1 else shape[0]
    stats = [
        _floats(fdp, [channels], 0.0 if i == 4 else -2.0, 3.0) for i in range(1, 5)
    ]
    training = _int(fdp, 0, 1)
    attrs: dict[str, Any] = {"training_mode": training}
    attrs.update(
        _optional_attrs(
            fdp,
            {
                "epsilon": fdp.ConsumeFloatInRange(0.0, 0.1),
                "momentum": fdp.ConsumeFloatInRange(0.0, 1.0),
            },
        )
    )
    return _build(
        "BatchNormalization", [_floats(fdp, shape), *stats], attrs, 3 if training else 1
    )


def _max_unpool(fdp):
    n = _int(fdp, 1, 2)
    kernel = [_int(fdp, 1, 3) for _ in range(n)]
    strides = [_int(fdp, 1, 3) for _ in range(n)]
    spatial = [_int(fdp, 1, 3) for _ in range(n)]
    out_spatial = [
        (s - 1) * st + k for s, st, k in zip(spatial, strides, kernel, strict=False)
    ]
    x = _floats(fdp, [1, 1, *spatial])
    limit = int(np.prod(out_spatial)) - 1
    indices = _ints(fdp, [1, 1, *spatial], 0, limit)
    attrs: dict[str, Any] = {"kernel_shape": kernel}
    attrs.update(
        _optional_attrs(
            fdp, {"strides": strides, "pads": [_int(fdp, 0, 1) for _ in range(2 * n)]}
        )
    )
    shape = _maybe(fdp, np.array([1, 1, *out_spatial], dtype=np.int64))
    return _build("MaxUnpool", [x, indices, shape], attrs, 1)


def _scatter_elements(fdp):
    rank = _int(fdp, 1, 3)
    shape = [_int(fdp, 1, 4) for _ in range(rank)]
    axis = _int(fdp, -rank, rank - 1)
    idx_shape = [_int(fdp, 1, dim) for dim in shape]
    dim = shape[axis]
    indices = _ints(fdp, idx_shape, -dim, dim - 1)
    updates = _floats(fdp, idx_shape)
    attrs = {"axis": axis}
    attrs.update(
        _optional_attrs(
            fdp, {"reduction": _pick(fdp, ("none", "add", "mul", "min", "max"))}
        )
    )
    return _build("ScatterElements", [_floats(fdp, shape), indices, updates], attrs, 1)


def _reduce_log_sum_exp(fdp):
    rank = _int(fdp, 1, 3)
    shape = [_int(fdp, 1, 3) for _ in range(rank)]
    axes = _ints(fdp, [_int(fdp, 0, 2)], -rank, rank - 1)
    attrs = _optional_attrs(
        fdp, {"keepdims": _int(fdp, 0, 1), "noop_with_empty_axes": _int(fdp, 0, 1)}
    )
    return _build("ReduceLogSumExp", [_floats(fdp, shape), _maybe(fdp, axes)], attrs, 1)


# --- signal processing -------------------------------------------------------


def _dft(fdp):
    rank = _int(fdp, 2, 3)
    shape = [_int(fdp, 1, 2)] + [_int(fdp, 1, 6) for _ in range(rank - 2)]
    shape.append(_pick(fdp, (1, 2)))
    length = _maybe(fdp, np.array(_int(fdp, 1, 8), dtype=np.int64))
    axis = _maybe(fdp, np.array(_int(fdp, -rank, rank - 1), dtype=np.int64))
    attrs = _optional_attrs(
        fdp, {"inverse": _int(fdp, 0, 1), "onesided": _int(fdp, 0, 1)}
    )
    return _build("DFT", [_floats(fdp, shape), length, axis], attrs, 1)


def _mel_weight_matrix(fdp):
    inputs = [
        np.array(_int(fdp, 0, 6), dtype=np.int64),
        np.array(_int(fdp, 0, 16), dtype=np.int64),
        np.array(_int(fdp, 0, 16000), dtype=np.int64),
        np.array(fdp.ConsumeFloatInRange(0.0, 4000.0), dtype=np.float32),
        np.array(fdp.ConsumeFloatInRange(0.0, 8000.0), dtype=np.float32),
    ]
    dtype = _pick(fdp, (TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.INT32))
    attrs = _optional_attrs(fdp, {"output_datatype": dtype})
    return _build("MelWeightMatrix", inputs, attrs, 1)


# --- tensor manipulation -----------------------------------------------------

_WORDS = ("The", "quick", "brown", "FOX", "fox", "the", "a", "", "É", "straße")


def _string_normalizer(fdp):
    count = _int(fdp, 1, 5)
    words = [_pick(fdp, _WORDS) for _ in range(count)]
    x = np.array(words, dtype=object)
    x = x.reshape([1, count]) if fdp.ConsumeBool() else x
    attrs = _optional_attrs(
        fdp,
        {
            "case_change_action": _pick(fdp, ("LOWER", "UPPER", "NONE", "OTHER")),
            "is_case_sensitive": _int(fdp, 0, 1),
            "stopwords": [_pick(fdp, _WORDS) for _ in range(_int(fdp, 1, 3))],
            "locale": _pick(fdp, ("en_US", "", "de_DE")),
        },
    )
    return _build("StringNormalizer", [x], attrs, 1)


def _unique(fdp):
    rank = _int(fdp, 1, 3)
    shape = [_int(fdp, 1, 4) for _ in range(rank)]
    x = _ints(fdp, shape, 0, 3)
    attrs = _optional_attrs(
        fdp, {"axis": _int(fdp, -rank, rank - 1), "sorted": _int(fdp, 0, 1)}
    )
    return _build("Unique", [x], attrs, 4)


def _bit_shift(fdp):
    dtype = _pick(fdp, (np.uint8, np.uint16, np.uint32, np.uint64))
    shape = [_int(fdp, 1, 3) for _ in range(_int(fdp, 0, 2))]
    high = int(np.iinfo(dtype).max)
    x = _ints(fdp, shape, 0, high, dtype)
    y = _ints(fdp, shape, 0, 8 * np.dtype(dtype).itemsize, dtype)
    return _build("BitShift", [x, y], {"direction": _pick(fdp, ("LEFT", "RIGHT"))}, 1)


def _squeeze_unsqueeze(fdp):
    op = _pick(fdp, ("Squeeze", "Unsqueeze"))
    rank = _int(fdp, 0, 3)
    shape = [_pick(fdp, (1, 1, 2)) for _ in range(rank)]
    out_rank = rank + (_int(fdp, 1, 2) if op == "Unsqueeze" else 0)
    axes = _ints(fdp, [_int(fdp, 0, 3)], -out_rank - 1, out_rank)
    optional = _maybe(fdp, axes) if op == "Squeeze" else axes
    return _build(op, [_floats(fdp, shape), optional], {}, 1)


def _array_feature_extractor(fdp):
    shape = [_int(fdp, 1, 3) for _ in range(_int(fdp, 1, 3))]
    last = shape[-1]
    indices = _ints(fdp, [_int(fdp, 1, 3)], 0, last)
    return _build(
        "ArrayFeatureExtractor",
        [_floats(fdp, shape), indices],
        {},
        1,
        domain="ai.onnx.ml",
    )


def _linear_classifier(fdp):
    n, features, classes = _int(fdp, 1, 3), _int(fdp, 1, 4), _int(fdp, 1, 4)
    coefficients = [
        fdp.ConsumeFloatInRange(-2.0, 2.0) for _ in range(classes * features)
    ]
    attrs: dict[str, Any] = {
        "coefficients": coefficients,
        "intercepts": [fdp.ConsumeFloatInRange(-1.0, 1.0) for _ in range(classes)],
        "post_transform": _pick(
            fdp, ("NONE", "SOFTMAX", "LOGISTIC", "SOFTMAX_ZERO", "PROBIT")
        ),
        "multi_class": _int(fdp, 0, 1),
    }
    if fdp.ConsumeIntInRange(0, 7):
        attrs["classlabels_ints"] = list(range(classes))
    else:
        attrs["classlabels_strings"] = [f"c{i}" for i in range(classes)]
    x = _floats(fdp, [n, features])
    return _build("LinearClassifier", [x], attrs, 2, domain="ai.onnx.ml")


# --- control flow ------------------------------------------------------------


def _branch(fdp, name: str, shape):
    """A subgraph with no inputs that returns a constant tensor."""
    value = helper.make_tensor("v", TensorProto.FLOAT, shape, _floats(fdp, shape))
    node = helper.make_node("Constant", [], ["out"], value=value)
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, shape)
    return helper.make_graph([node], name, [], [out])


def _if(fdp):
    shape = [_int(fdp, 1, 3)]
    same = fdp.ConsumeBool()
    then_graph = _branch(fdp, "then", shape)
    else_graph = _branch(fdp, "else", shape if same else [shape[0] + 1])
    node = helper.make_node(
        "If", ["cond"], ["y"], then_branch=then_graph, else_branch=else_graph
    )
    cond = np.array(fdp.ConsumeBool(), dtype=np.bool_)
    graph = helper.make_graph(
        [node],
        "g",
        [_value_info("cond", cond)],
        [helper.make_empty_tensor_value_info("y")],
    )
    model = helper.make_model(graph, opset_imports=_opsets("If", ""))
    return model, {"cond": cond}


def _loop(fdp):
    scan = _int(fdp, 0, 2)
    carried = _int(fdp, 0 if scan else 1, 2)
    body_nodes = []
    body_inputs = [
        helper.make_tensor_value_info("i", TensorProto.INT64, []),
        helper.make_tensor_value_info("c", TensorProto.BOOL, []),
    ]
    body_outputs = []
    # The loop condition is passed through, or turned off by a comparison
    # against the iteration number, so that early exits are exercised.
    limit = helper.make_tensor("limit", TensorProto.INT64, [], [_int(fdp, 0, 4)])
    body_nodes.append(helper.make_node("Constant", [], ["limit"], value=limit))
    body_nodes.append(helper.make_node("Less", ["i", "limit"], ["keep"]))
    body_outputs.append(helper.make_tensor_value_info("keep", TensorProto.BOOL, []))
    feeds: dict[str, np.ndarray] = {}
    inputs = ["trip", "cond"]
    for j in range(carried):
        body_inputs.append(
            helper.make_tensor_value_info(f"s{j}", TensorProto.FLOAT, [1])
        )
        body_nodes.append(helper.make_node("Add", [f"s{j}", f"s{j}"], [f"t{j}"]))
        body_outputs.append(
            helper.make_tensor_value_info(f"t{j}", TensorProto.FLOAT, [1])
        )
        feeds[f"init{j}"] = _floats(fdp, [1])
        inputs.append(f"init{j}")
    for j in range(scan):
        body_nodes.append(
            helper.make_node("Cast", ["i"], [f"o{j}"], to=TensorProto.FLOAT)
        )
        body_outputs.append(
            helper.make_tensor_value_info(f"o{j}", TensorProto.FLOAT, [])
        )
    body = helper.make_graph(body_nodes, "body", body_inputs, body_outputs)
    outputs = [f"f{j}" for j in range(carried)] + [f"z{j}" for j in range(scan)]
    node = helper.make_node("Loop", inputs, outputs, body=body)
    trip = _maybe(fdp, np.array(_int(fdp, 0, 4) or 2, dtype=np.int64))
    cond = _maybe(fdp, np.array(_int(fdp, 0, 3) != 0, dtype=np.bool_))
    # An absent trip count and condition together would never terminate.
    if trip is None and cond is None:
        trip = np.array(2, dtype=np.int64)
    graph_inputs = []
    for name, array in (("trip", trip), ("cond", cond)):
        if array is None:
            node.input[0 if name == "trip" else 1] = ""
        else:
            feeds[name] = array
    for name, array in feeds.items():
        graph_inputs.append(_value_info(name, array))
    graph = helper.make_graph(
        [node],
        "g",
        graph_inputs,
        [helper.make_empty_tensor_value_info(n) for n in outputs]
        or [helper.make_empty_tensor_value_info("none")],
    )
    model = helper.make_model(graph, opset_imports=_opsets("Loop", ""))
    return model, feeds


# --- training operators, constants and functions -----------------------------

_TRAINING = "ai.onnx.preview.training"


def _optimizer(fdp):
    op = _pick(fdp, ("Adam", "Momentum", "Adagrad"))
    count = _int(fdp, 1, 2)
    shapes = [[_int(fdp, 1, 3) for _ in range(_int(fdp, 1, 2))] for _ in range(count)]
    # Adam keeps two accumulators per tensor, Momentum and Adagrad one.
    groups = 4 if op == "Adam" else 3
    state_groups = {"Adam": 2, "Momentum": 1, "Adagrad": 1}[op]
    inputs = [
        np.array(fdp.ConsumeFloatInRange(0.0, 1.0), dtype=np.float32),
        np.array(_int(fdp, 0, 5), dtype=np.int64),
    ]
    for group in range(groups):
        low = 0.0 if group == groups - 1 else -2.0
        inputs.extend(_floats(fdp, shape, low) for shape in shapes)
    attrs = _optional_attrs(
        fdp,
        {
            "epsilon": fdp.ConsumeFloatInRange(0.0, 0.1),
            "decay_factor": fdp.ConsumeFloatInRange(0.0, 1.0),
            "norm_coefficient_post": fdp.ConsumeFloatInRange(0.0, 1.0),
        },
    )
    attrs["alpha"] = fdp.ConsumeFloatInRange(0.0, 1.0)
    attrs["beta"] = fdp.ConsumeFloatInRange(0.0, 1.0)
    attrs["norm_coefficient"] = fdp.ConsumeFloatInRange(0.0, 1.0)
    attrs["mode"] = _pick(fdp, ("standard", "nesterov"))
    # Only the attributes that the chosen operator declares are kept.
    declared = defs.get_schema(op, domain=_TRAINING).attributes
    attrs = {k: v for k, v in attrs.items() if k in declared}
    n_outputs = count * (1 + state_groups)
    return _build(op, inputs, attrs, n_outputs, domain=_TRAINING)


def _constant(fdp):
    kind = _pick(
        fdp,
        (
            "value_float",
            "value_floats",
            "value_int",
            "value_ints",
            "value_string",
            "value_strings",
            "value",
            "sparse_value",
        ),
    )
    if kind == "value_float":
        value: Any = fdp.ConsumeFloatInRange(-4.0, 4.0)
    elif kind == "value_floats":
        value = [fdp.ConsumeFloatInRange(-4.0, 4.0) for _ in range(_int(fdp, 1, 3))]
    elif kind == "value_int":
        value = _int(fdp, -5, 5)
    elif kind == "value_ints":
        value = [_int(fdp, -5, 5) for _ in range(_int(fdp, 1, 3))]
    elif kind == "value_string":
        value = _pick(fdp, _WORDS).encode()
    elif kind == "value_strings":
        value = [_pick(fdp, _WORDS).encode() for _ in range(_int(fdp, 1, 3))]
    elif kind == "value":
        shape = [_int(fdp, 1, 3) for _ in range(_int(fdp, 0, 2))]
        array = _floats(fdp, shape)
        value = helper.make_tensor("t", TensorProto.FLOAT, shape, array)
    else:
        size = _int(fdp, 1, 4)
        count = _int(fdp, 0, size)
        values = helper.make_tensor(
            "v", TensorProto.FLOAT, [count], _floats(fdp, [count])
        )
        indices = helper.make_tensor(
            "i", TensorProto.INT64, [count], list(range(count))
        )
        value = helper.make_sparse_tensor(values, indices, [size])
    return _build("Constant", [], {kind: value}, 1)


def _function(fdp):
    # F(x) = x * alpha + x, where alpha is an attribute of the function that the
    # body forwards to a Constant node through a reference attribute.
    ref = AttributeProto()
    ref.name = "value_float"
    ref.type = AttributeProto.FLOAT
    ref.ref_attr_name = "alpha"
    constant = helper.make_node("Constant", [], ["c"])
    constant.attribute.append(ref)
    body = [
        constant,
        helper.make_node("Mul", ["x", "c"], ["m"]),
        helper.make_node("Add", ["m", "x"], ["y"]),
    ]
    opset = helper.make_opsetid("", defs.onnx_opset_version())
    function = helper.make_function(
        "custom", "F", ["x"], ["y"], body, [opset], attributes=["alpha"]
    )
    shape = [_int(fdp, 1, 3) for _ in range(_int(fdp, 1, 2))]
    x = _floats(fdp, shape)
    calls = []
    previous = "x0"
    for i in range(_int(fdp, 1, 2)):
        out = f"y{i}"
        attrs = {"alpha": fdp.ConsumeFloatInRange(-2.0, 2.0)}
        if fdp.ConsumeIntInRange(0, 7) == 0:
            attrs = {}
        calls.append(helper.make_node("F", [previous], [out], domain="custom", **attrs))
        previous = out
    graph = helper.make_graph(
        calls,
        "g",
        [_value_info("x0", x)],
        [helper.make_empty_tensor_value_info(previous)],
    )
    model = helper.make_model(
        graph,
        opset_imports=[opset, helper.make_opsetid("custom", 1)],
        functions=[function],
    )
    return model, {"x0": x}


_BUILDERS = (
    _linear_attention,
    _rotary_embedding,
    _affine_grid,
    _gemm,
    _layer_normalization,
    _batch_normalization,
    _max_unpool,
    _scatter_elements,
    _reduce_log_sum_exp,
    _dft,
    _mel_weight_matrix,
    _string_normalizer,
    _unique,
    _bit_shift,
    _squeeze_unsqueeze,
    _array_feature_extractor,
    _linear_classifier,
    _if,
    _loop,
    _optimizer,
    _constant,
    _function,
)


def TestOneInput(data: bytes) -> None:
    if len(data) < 2:
        return
    fdp = atheris.FuzzedDataProvider(data)
    builder = _BUILDERS[fdp.ConsumeIntInRange(0, len(_BUILDERS) - 1)]
    try:
        model, feeds = builder(fdp)
    except Exception:
        return
    try:
        ReferenceEvaluator(model).run(None, feeds, intermediate=fdp.ConsumeBool())
    except Exception:
        return


def main() -> None:
    atheris.instrument_all()
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
