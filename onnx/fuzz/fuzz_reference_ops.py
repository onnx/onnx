# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
"""Atheris fuzz harness for the reference kernels that need structured operands.

fuzz_reference_evaluator.py draws operands independently of each other, which
rarely satisfies the shape contracts of the larger operators. This harness
builds well-formed single-node models for those operators instead, so that
the kernels are executed past input validation: convolution and pooling,
Resize, GridSample, RoiAlign, NonMaxSuppression, the recurrent operators
(LSTM, GRU, RNN), Attention, STFT, Col2Im, DeformConv, TfIdfVectorizer and the
traditional-ML SVM and tree-ensemble classifiers and regressors.

The first input byte selects the operator family. Everything else comes from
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
    from collections.abc import Callable
    from typing import Any

# Imported before instrument_imports(): protobuf 7.37 and later load this
# large generated module while onnx registers its descriptors, and
# instrumenting it adds about 1.4 GB to the harness's memory under ASan.
importlib.import_module("google.protobuf.descriptor_pb2")

with atheris.instrument_imports():
    from onnx import defs, helper
    from onnx.reference import ReferenceEvaluator

    # Load every kernel module while instrumentation is active: the evaluator
    # otherwise imports them lazily, after the import hook has been removed.
    for _module in ("onnx.reference.ops", "onnx.reference.ops.aionnxml"):
        importlib.import_module(_module)

_AUTO_PAD = ("NOTSET", "NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID")


def _int(fdp, low: int, high: int) -> int:
    return int(fdp.ConsumeIntInRange(low, high))


def _pick(fdp, options):
    return options[fdp.ConsumeIntInRange(0, len(options) - 1)]


def _floats(fdp, shape, low: float = -4.0, high: float = 4.0) -> np.ndarray:
    size = int(np.prod(shape, dtype=np.int64))
    values = [fdp.ConsumeFloatInRange(low, high) for _ in range(size)]
    return np.array(values, dtype=np.float32).reshape(shape)


def _ints(fdp, shape, low: int, high: int) -> np.ndarray:
    size = int(np.prod(shape, dtype=np.int64))
    values = [fdp.ConsumeIntInRange(low, high) for _ in range(size)]
    return np.array(values, dtype=np.int64).reshape(shape)


def _scalar_i64(value: int) -> np.ndarray:
    return np.array(value, dtype=np.int64)


def _maybe(fdp, value):
    """Return value or None, so that an optional input can be left out."""
    return value if fdp.ConsumeBool() else None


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
        graph_inputs.append(
            helper.make_tensor_value_info(
                name, helper.np_dtype_to_tensor_dtype(array.dtype), list(array.shape)
            )
        )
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
    opsets = [helper.make_opsetid("", defs.onnx_opset_version())]
    if domain:
        version = defs.get_schema(op_type, domain=domain).since_version
        opsets.append(helper.make_opsetid(domain, version))
    return helper.make_model(graph, opset_imports=opsets), feeds


def _optional_attrs(fdp, candidates: dict[str, Any]) -> dict[str, Any]:
    """Keep each candidate attribute with probability one half."""
    return {k: v for k, v in candidates.items() if fdp.ConsumeBool()}


def _spatial_params(fdp, n: int) -> dict[str, Any]:
    return {
        "strides": [_int(fdp, 1, 2) for _ in range(n)],
        "dilations": [_int(fdp, 1, 2) for _ in range(n)],
        "pads": [_int(fdp, 0, 2) for _ in range(2 * n)],
        "auto_pad": _pick(fdp, _AUTO_PAD),
    }


# --- convolution and pooling -------------------------------------------------


def _conv(fdp):
    op = _pick(fdp, ("Conv", "ConvTranspose"))
    n = _int(fdp, 1, 3)
    batch = _int(fdp, 1, 2)
    group = _int(fdp, 1, 2)
    cpg = _int(fdp, 1, 2)
    mpg = _int(fdp, 1, 2)
    channels, maps = group * cpg, group * mpg
    top = 4 if n < 3 else 3
    spatial = [_int(fdp, 1, top) for _ in range(n)]
    kernel = [_int(fdp, 1, 3) for _ in range(n)]
    x = _floats(fdp, [batch, channels, *spatial])
    if op == "Conv":
        w = _floats(fdp, [maps, cpg, *kernel])
    else:
        w = _floats(fdp, [channels, mpg, *kernel])
    bias = _maybe(fdp, _floats(fdp, [maps]))
    candidates = _spatial_params(fdp, n)
    candidates["kernel_shape"] = kernel
    candidates["group"] = group
    if op == "ConvTranspose":
        candidates["output_padding"] = [_int(fdp, 0, 1) for _ in range(n)]
        candidates["output_shape"] = [_int(fdp, 1, 8) for _ in range(n)]
    return _build(op, [x, w, bias], _optional_attrs(fdp, candidates), 1)


def _pool(fdp):
    op = _pick(fdp, ("MaxPool", "AveragePool", "LpPool"))
    n = _int(fdp, 1, 3)
    top = 5 if n < 3 else 3
    x = _floats(
        fdp, [_int(fdp, 1, 2), _int(fdp, 1, 2), *[_int(fdp, 1, top) for _ in range(n)]]
    )
    attrs = {"kernel_shape": [_int(fdp, 1, 3) for _ in range(n)]}
    candidates = _spatial_params(fdp, n)
    candidates["ceil_mode"] = _int(fdp, 0, 1)
    if op == "MaxPool":
        candidates["storage_order"] = _int(fdp, 0, 1)
    elif op == "AveragePool":
        candidates["count_include_pad"] = _int(fdp, 0, 1)
    else:
        candidates["p"] = _int(fdp, 1, 3)
    attrs.update(_optional_attrs(fdp, candidates))
    n_outputs = _int(fdp, 1, 2) if op == "MaxPool" else 1
    return _build(op, [x], attrs, n_outputs)


def _deform_conv(fdp):
    batch = _int(fdp, 1, 2)
    group = _int(fdp, 1, 2)
    offset_group = _int(fdp, 1, 2)
    cpg = offset_group  # input channels must divide by both group counts
    channels = group * cpg
    maps = group * _int(fdp, 1, 2)
    height, width = _int(fdp, 2, 5), _int(fdp, 2, 5)
    kh, kw = _int(fdp, 1, 3), _int(fdp, 1, 3)
    strides = [_int(fdp, 1, 2), _int(fdp, 1, 2)]
    dilations = [_int(fdp, 1, 2), _int(fdp, 1, 2)]
    pads = [_int(fdp, 0, 1) for _ in range(4)]
    out_h = max(
        1, (height + pads[0] + pads[2] - dilations[0] * (kh - 1) - 1) // strides[0] + 1
    )
    out_w = max(
        1, (width + pads[1] + pads[3] - dilations[1] * (kw - 1) - 1) // strides[1] + 1
    )
    x = _floats(fdp, [batch, channels, height, width])
    w = _floats(fdp, [maps, channels // group, kh, kw])
    offset = _floats(fdp, [batch, 2 * offset_group * kh * kw, out_h, out_w], -2.0, 2.0)
    bias = _maybe(fdp, _floats(fdp, [maps]))
    mask = _maybe(
        fdp, _floats(fdp, [batch, offset_group * kh * kw, out_h, out_w], 0.0, 1.0)
    )
    attrs = {
        "kernel_shape": [kh, kw],
        "strides": strides,
        "dilations": dilations,
        "pads": pads,
        "group": group,
        "offset_group": offset_group,
    }
    return _build("DeformConv", [x, w, offset, bias, mask], attrs, 1)


# --- resampling and vision ---------------------------------------------------


def _resize(fdp):
    rank = _int(fdp, 1, 4)
    shape = [_int(fdp, 1, 5) for _ in range(rank)]
    x = _floats(fdp, shape)
    # Choose the axes first: roi, scales and sizes cover only those axes when
    # the attribute is given. Occasionally use the full rank anyway, so that a
    # length mismatch is still exercised.
    axes = None
    if fdp.ConsumeBool():
        axes = sorted({_int(fdp, 0, rank - 1) for _ in range(_int(fdp, 1, rank))})
    covered = len(axes) if axes is not None and _int(fdp, 0, 7) else rank
    roi = _maybe(fdp, _floats(fdp, [2 * covered], 0.0, 1.0))
    if fdp.ConsumeBool():
        scales = _floats(fdp, [covered], 0.25, 3.0)
        sizes = None
    else:
        scales = None
        sizes = _ints(fdp, [covered], 1, 8)
    candidates: dict[str, Any] = {
        "mode": _pick(fdp, ("nearest", "linear", "cubic")),
        "coordinate_transformation_mode": _pick(
            fdp,
            (
                "half_pixel",
                "half_pixel_symmetric",
                "pytorch_half_pixel",
                "align_corners",
                "asymmetric",
                "tf_crop_and_resize",
            ),
        ),
        "nearest_mode": _pick(
            fdp, ("round_prefer_floor", "round_prefer_ceil", "floor", "ceil")
        ),
        "cubic_coeff_a": fdp.ConsumeFloatInRange(-1.0, 0.0),
        "exclude_outside": _int(fdp, 0, 1),
        "antialias": _int(fdp, 0, 1),
        "extrapolation_value": fdp.ConsumeFloatInRange(-1.0, 1.0),
        "keep_aspect_ratio_policy": _pick(
            fdp, ("stretch", "not_larger", "not_smaller")
        ),
    }
    attrs = _optional_attrs(fdp, candidates)
    if axes is not None:
        attrs["axes"] = axes
    return _build("Resize", [x, roi, scales, sizes], attrs, 1)


def _grid_sample(fdp):
    batch, channels = _int(fdp, 1, 2), _int(fdp, 1, 2)
    h, w = _int(fdp, 1, 5), _int(fdp, 1, 5)
    out_h, out_w = _int(fdp, 1, 4), _int(fdp, 1, 4)
    x = _floats(fdp, [batch, channels, h, w])
    grid = _floats(fdp, [batch, out_h, out_w, 2], -1.5, 1.5)
    attrs = _optional_attrs(
        fdp,
        {
            "mode": _pick(fdp, ("linear", "nearest", "cubic")),
            "padding_mode": _pick(fdp, ("zeros", "border", "reflection")),
            "align_corners": _int(fdp, 0, 1),
        },
    )
    return _build("GridSample", [x, grid], attrs, 1)


def _roi_align(fdp):
    batch, channels = _int(fdp, 1, 2), _int(fdp, 1, 2)
    h, w = _int(fdp, 1, 6), _int(fdp, 1, 6)
    rois_count = _int(fdp, 1, 3)
    x = _floats(fdp, [batch, channels, h, w])
    rois = _floats(fdp, [rois_count, 4], 0.0, float(max(h, w)))
    batch_indices = _ints(fdp, [rois_count], 0, batch - 1)
    attrs = _optional_attrs(
        fdp,
        {
            "mode": _pick(fdp, ("avg", "max")),
            "output_height": _int(fdp, 1, 3),
            "output_width": _int(fdp, 1, 3),
            "sampling_ratio": _int(fdp, 0, 2),
            "spatial_scale": fdp.ConsumeFloatInRange(0.25, 2.0),
            "coordinate_transformation_mode": _pick(
                fdp, ("half_pixel", "output_half_pixel")
            ),
        },
    )
    return _build("RoiAlign", [x, rois, batch_indices], attrs, 1)


def _nms(fdp):
    batch, classes, spatial = _int(fdp, 1, 2), _int(fdp, 1, 2), _int(fdp, 1, 6)
    boxes = _floats(fdp, [batch, spatial, 4], 0.0, 4.0)
    scores = _floats(fdp, [batch, classes, spatial], 0.0, 1.0)
    # The reference kernel dereferences every optional input, so all are given.
    optional = [
        np.array([_int(fdp, 0, 4)], dtype=np.int64),
        np.array([fdp.ConsumeFloatInRange(0.0, 1.0)], dtype=np.float32),
        np.array([fdp.ConsumeFloatInRange(0.0, 1.0)], dtype=np.float32),
    ]
    inputs = [boxes, scores, *optional]
    attrs = _optional_attrs(fdp, {"center_point_box": _int(fdp, 0, 1)})
    return _build("NonMaxSuppression", inputs, attrs, 1)


# --- sequence and attention operators ----------------------------------------


def _recurrent(fdp):
    op = _pick(fdp, ("LSTM", "GRU", "RNN"))
    gates = {"LSTM": 4, "GRU": 3, "RNN": 1}[op]
    direction = _pick(fdp, ("forward", "reverse", "bidirectional"))
    dirs = 2 if direction == "bidirectional" else 1
    seq, batch = _int(fdp, 1, 4), _int(fdp, 1, 3)
    input_size, hidden = _int(fdp, 1, 3), _int(fdp, 1, 3)
    layout = _int(fdp, 0, 1)
    if layout == 0:
        x = _floats(fdp, [seq, batch, input_size])
        state_shape = [dirs, batch, hidden]
    else:
        x = _floats(fdp, [batch, seq, input_size])
        state_shape = [batch, dirs, hidden]
    w = _floats(fdp, [dirs, gates * hidden, input_size])
    r = _floats(fdp, [dirs, gates * hidden, hidden])
    b = _maybe(fdp, _floats(fdp, [dirs, 2 * gates * hidden]))
    lens = _maybe(fdp, _ints(fdp, [batch], 1, seq).astype(np.int32))
    initial_h = _maybe(fdp, _floats(fdp, state_shape))
    inputs = [x, w, r, b, lens, initial_h]
    if op == "LSTM":
        inputs.append(_maybe(fdp, _floats(fdp, state_shape)))
        inputs.append(_maybe(fdp, _floats(fdp, [dirs, 3 * hidden])))
    candidates: dict[str, Any] = {
        "clip": fdp.ConsumeFloatInRange(0.5, 4.0),
        "layout": layout,
    }
    if op == "GRU":
        candidates["linear_before_reset"] = _int(fdp, 0, 1)
    if op == "LSTM":
        candidates["input_forget"] = _int(fdp, 0, 1)
    attrs = {"hidden_size": hidden, "direction": direction}
    attrs.update(_optional_attrs(fdp, candidates))
    attrs["layout"] = layout
    n_outputs = _int(fdp, 1, 3 if op == "LSTM" else 2)
    return _build(op, inputs, attrs, n_outputs)


def _attention(fdp):
    batch = _int(fdp, 1, 2)
    kv_heads = _int(fdp, 1, 2)
    q_heads = kv_heads * _int(fdp, 1, 2)
    q_len, kv_len = _int(fdp, 1, 4), _int(fdp, 1, 4)
    head, v_head = _int(fdp, 1, 4), _int(fdp, 1, 4)
    past_len = _int(fdp, 1, 3) if fdp.ConsumeBool() else 0
    attrs = _optional_attrs(
        fdp,
        {
            "is_causal": _int(fdp, 0, 1),
            "scale": fdp.ConsumeFloatInRange(0.1, 2.0),
            "softcap": fdp.ConsumeFloatInRange(0.0, 4.0),
            "qk_matmul_output_mode": _int(fdp, 0, 3),
            "left_window_size": _int(fdp, 0, 4),
            "right_window_size": _int(fdp, 0, 4),
        },
    )
    if fdp.ConsumeBool():  # 4-D layout: [batch, heads, sequence, head_size]
        q = _floats(fdp, [batch, q_heads, q_len, head])
        k = _floats(fdp, [batch, kv_heads, kv_len, head])
        v = _floats(fdp, [batch, kv_heads, kv_len, v_head])
    else:  # 3-D layout: heads are folded into the last dimension
        q = _floats(fdp, [batch, q_len, q_heads * head])
        k = _floats(fdp, [batch, kv_len, kv_heads * head])
        v = _floats(fdp, [batch, kv_len, kv_heads * v_head])
        attrs["q_num_heads"] = q_heads
        attrs["kv_num_heads"] = kv_heads
    total = kv_len + past_len
    mask = None
    if fdp.ConsumeBool():
        if fdp.ConsumeBool():
            mask = _floats(fdp, [q_len, total])
        else:
            mask = _ints(fdp, [q_len, total], 0, 1).astype(np.bool_)
    past_k = past_v = None
    if past_len:
        past_k = _floats(fdp, [batch, kv_heads, past_len, head])
        past_v = _floats(fdp, [batch, kv_heads, past_len, v_head])
    nonpad = None
    if not past_len and fdp.ConsumeBool():
        nonpad = _ints(fdp, [batch], 0, kv_len)
    inputs = [q, k, v, mask, past_k, past_v, nonpad]
    return _build("Attention", inputs, attrs, _int(fdp, 1, 4))


def _stft(fdp):
    batch, length = _int(fdp, 1, 2), _int(fdp, 2, 12)
    signal = _floats(fdp, [batch, length, _pick(fdp, (1, 2))])
    step = _scalar_i64(_int(fdp, 1, 4))
    window_len = _int(fdp, 1, 6)
    window = _maybe(fdp, _floats(fdp, [window_len]))
    frame_length = _maybe(
        fdp, _scalar_i64(window_len if window is not None else _int(fdp, 1, 6))
    )
    attrs = _optional_attrs(fdp, {"onesided": _int(fdp, 0, 1)})
    return _build("STFT", [signal, step, window, frame_length], attrs, 1)


def _col2im(fdp):
    n = 2
    image = [_int(fdp, 2, 6) for _ in range(n)]
    block = [_int(fdp, 1, min(3, image[d])) for d in range(n)]
    candidates = {
        "strides": [_int(fdp, 1, 2) for _ in range(n)],
        # Keep the dilated block inside the image so that most draws are valid.
        "dilations": [
            _int(fdp, 1, max(1, (image[d] - 1) // max(1, block[d] - 1)))
            for d in range(n)
        ],
        "pads": [_int(fdp, 0, 1) for _ in range(2 * n)],
    }
    attrs = _optional_attrs(fdp, candidates)
    # Omitted attributes take their defaults, so size the columns from the
    # effective values.
    strides = attrs.get("strides", [1] * n)
    dilations = attrs.get("dilations", [1] * n)
    pads = attrs.get("pads", [0] * (2 * n))
    columns = 1
    for d in range(n):
        span = image[d] + pads[d] + pads[d + n] - (dilations[d] * (block[d] - 1) + 1)
        columns *= max(1, span // strides[d] + 1)
    channels = _int(fdp, 1, 2)
    data = _floats(fdp, [_int(fdp, 1, 2), channels * block[0] * block[1], columns])
    return _build(
        "Col2Im",
        [data, np.array(image, dtype=np.int64), np.array(block, dtype=np.int64)],
        attrs,
        1,
    )


# --- text and traditional ML -------------------------------------------------


def _tfidf(fdp):
    max_gram = _int(fdp, 1, 3)
    counts = [_int(fdp, 1, 3) for _ in range(max_gram)]
    pool: list[int] = []
    starts: list[int] = []
    for gram, count in enumerate(counts, start=1):
        starts.append(len(pool))
        pool.extend(_int(fdp, 0, 3) for _ in range(gram * count))
    total = sum(counts)
    order = list(range(total))
    for i in range(total - 1, 0, -1):  # fuzzer-controlled shuffle
        j = _int(fdp, 0, i)
        order[i], order[j] = order[j], order[i]
    attrs: dict[str, Any] = {
        "mode": _pick(fdp, ("TF", "IDF", "TFIDF")),
        "min_gram_length": _int(fdp, 1, max_gram),
        "max_gram_length": max_gram,
        "max_skip_count": _int(fdp, 0, 2),
        "ngram_counts": starts,
        "ngram_indexes": order,
    }
    strings = fdp.ConsumeBool()
    if strings:
        words = ("a", "b", "c", "d")
        attrs["pool_strings"] = [words[v] for v in pool]
    else:
        attrs["pool_int64s"] = pool
    if attrs["mode"] != "TF" or fdp.ConsumeBool():
        attrs["weights"] = [float(_int(fdp, 1, 4)) for _ in range(total)]
    shape = _pick(fdp, ([_int(fdp, 1, 8)], [_int(fdp, 1, 2), _int(fdp, 1, 6)]))
    if strings:
        flat = [
            ("a", "b", "c", "d")[_int(fdp, 0, 3)] for _ in range(int(np.prod(shape)))
        ]
        x = np.array(flat, dtype=object).reshape(shape)
    else:
        x = _ints(fdp, shape, 0, 3)
    return _build("TfIdfVectorizer", [x], attrs, 1)


def _svm_classifier(fdp):
    classes = _int(fdp, 2, 3)
    per_class = [_int(fdp, 1, 2) for _ in range(classes)]
    supports, features = sum(per_class), _int(fdp, 1, 3)
    pairs = classes * (classes - 1) // 2
    attrs: dict[str, Any] = {
        "kernel_type": _pick(fdp, ("LINEAR", "POLY", "RBF", "SIGMOID")),
        "kernel_params": [
            fdp.ConsumeFloatInRange(0.1, 1.0),
            fdp.ConsumeFloatInRange(-1.0, 1.0),
            float(_int(fdp, 1, 3)),
        ],
        "vectors_per_class": per_class,
        "support_vectors": _floats(fdp, [supports * features]).tolist(),
        "coefficients": _floats(fdp, [(classes - 1) * supports]).tolist(),
        "rho": _floats(fdp, [pairs]).tolist(),
        "classlabels_ints": list(range(classes)),
        "post_transform": _pick(fdp, ("NONE", "SOFTMAX", "LOGISTIC", "PROBIT")),
    }
    if fdp.ConsumeBool():
        attrs["prob_a"] = _floats(fdp, [pairs]).tolist()
        attrs["prob_b"] = _floats(fdp, [pairs]).tolist()
    x = _floats(fdp, [_int(fdp, 1, 3), features])
    return _build("SVMClassifier", [x], attrs, 2, domain="ai.onnx.ml")


def _tree_nodes(fdp, trees: int, features: int):
    """Stump trees: one branch on a feature with two leaf children each."""
    tree_ids: list[int] = []
    node_ids: list[int] = []
    feature_ids: list[int] = []
    values: list[float] = []
    modes: list[str] = []
    true_ids: list[int] = []
    false_ids: list[int] = []
    branch_modes = (
        "BRANCH_LEQ",
        "BRANCH_LT",
        "BRANCH_GTE",
        "BRANCH_GT",
        "BRANCH_EQ",
        "BRANCH_NEQ",
    )
    for tree in range(trees):
        tree_ids += [tree] * 3
        node_ids += [0, 1, 2]
        feature_ids += [_int(fdp, 0, features - 1), 0, 0]
        values += [fdp.ConsumeFloatInRange(-2.0, 2.0), 0.0, 0.0]
        modes += [_pick(fdp, branch_modes), "LEAF", "LEAF"]
        true_ids += [1, 0, 0]
        false_ids += [2, 0, 0]
    return {
        "nodes_treeids": tree_ids,
        "nodes_nodeids": node_ids,
        "nodes_featureids": feature_ids,
        "nodes_values": values,
        "nodes_modes": modes,
        "nodes_truenodeids": true_ids,
        "nodes_falsenodeids": false_ids,
    }


def _tree_ensemble(fdp):
    trees, features = _int(fdp, 1, 3), _int(fdp, 1, 3)
    attrs: dict[str, Any] = _tree_nodes(fdp, trees, features)
    leaves = [(t, leaf) for t in range(trees) for leaf in (1, 2)]
    x = _floats(fdp, [_int(fdp, 1, 3), features])
    if fdp.ConsumeBool():
        classes = _int(fdp, 2, 3)
        attrs["class_treeids"] = [t for t, _ in leaves]
        attrs["class_nodeids"] = [n for _, n in leaves]
        attrs["class_ids"] = [_int(fdp, 0, classes - 1) for _ in leaves]
        attrs["class_weights"] = _floats(fdp, [len(leaves)], 0.0, 2.0).tolist()
        attrs["classlabels_int64s"] = list(range(classes))
        attrs["post_transform"] = _pick(fdp, ("NONE", "SOFTMAX", "LOGISTIC"))
        if fdp.ConsumeBool():
            attrs["base_values"] = _floats(fdp, [classes]).tolist()
        return _build("TreeEnsembleClassifier", [x], attrs, 2, domain="ai.onnx.ml")
    targets = _int(fdp, 1, 2)
    attrs["n_targets"] = targets
    attrs["target_treeids"] = [t for t, _ in leaves]
    attrs["target_nodeids"] = [n for _, n in leaves]
    attrs["target_ids"] = [_int(fdp, 0, targets - 1) for _ in leaves]
    attrs["target_weights"] = _floats(fdp, [len(leaves)]).tolist()
    attrs["aggregate_function"] = _pick(fdp, ("SUM", "AVERAGE", "MIN", "MAX"))
    attrs["post_transform"] = _pick(fdp, ("NONE", "SOFTMAX", "LOGISTIC"))
    if fdp.ConsumeBool():
        attrs["base_values"] = _floats(fdp, [targets]).tolist()
    return _build("TreeEnsembleRegressor", [x], attrs, 1, domain="ai.onnx.ml")


_BUILDERS: tuple[Callable[..., Any], ...] = (
    _conv,
    _pool,
    _deform_conv,
    _resize,
    _grid_sample,
    _roi_align,
    _nms,
    _recurrent,
    _attention,
    _stft,
    _col2im,
    _tfidf,
    _svm_classifier,
    _tree_ensemble,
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
        ReferenceEvaluator(model).run(None, feeds)
    except Exception:
        return


def main() -> None:
    atheris.instrument_all()
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
