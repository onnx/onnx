# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
"""Atheris fuzz harness for the pure-Python helper layers of the onnx package.

The existing harnesses stop at the C++ checker, parser, shape inference and
version converter. This one covers the Python code that sits around them and
that applications call directly on untrusted or generated input:

* numpy_helper: TensorProto <-> numpy conversion for every data type (including
  packed 4-bit and 8-bit floating-point types), sequences, maps and optionals,
  and the saturating casts.
* helper: tensor, attribute and type construction, plus the printable_*
  renderers and attribute accessors applied to arbitrary protobuf messages.
* serialization: every registered format (protobuf, textproto, json, onnxtxt)
  on arbitrary bytes, and a round trip of whatever parses.
* utils.Extractor, tools.update_model_dims and tools.replace_constants on small
  generated models with fuzzer-chosen names, dimensions and thresholds.

The first byte selects the target and the rest feeds FuzzedDataProvider, which
also supplies the bytes parsed by the serialization targets. These APIs raise
ordinary Python exceptions for invalid input, so the harness ignores Exception:
a report means a hang, an out-of-memory condition or an interpreter-level
fault. All sizes are small to bound each run.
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
    from onnx import (
        AttributeProto,
        GraphProto,
        ModelProto,
        NodeProto,
        TensorProto,
        TypeProto,
        ValueInfoProto,
        helper,
        numpy_helper,
        serialization,
    )
    from onnx.tools import replace_constants, update_model_dims
    from onnx.utils import Extractor

_MAX_DIM = 4
_MAX_RANK = 3
_FORMATS = ("protobuf", "textproto", "json", "onnxtxt")
_TENSOR_DTYPES = tuple(sorted(helper.get_all_tensor_dtypes()))


def _int(fdp, low: int, high: int) -> int:
    return int(fdp.ConsumeIntInRange(low, high))


def _shape(fdp) -> list[int]:
    return [_int(fdp, 0, _MAX_DIM) for _ in range(_int(fdp, 0, _MAX_RANK))]


def _numel(shape) -> int:
    return int(np.prod(shape, dtype=np.int64))


# --- numpy_helper ------------------------------------------------------------


def _tensor_values(fdp, dtype: int, count: int) -> Any:
    if dtype == TensorProto.STRING:
        return [fdp.ConsumeBytes(_int(fdp, 0, 4)) for _ in range(count)]
    if dtype == TensorProto.BOOL:
        return [fdp.ConsumeBool() for _ in range(count)]
    if dtype in (TensorProto.COMPLEX64, TensorProto.COMPLEX128):
        return [
            complex(
                fdp.ConsumeFloatInRange(-4.0, 4.0), fdp.ConsumeFloatInRange(-4.0, 4.0)
            )
            for _ in range(count)
        ]
    if dtype in (
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
        TensorProto.FLOAT8E4M3FN,
        TensorProto.FLOAT8E4M3FNUZ,
        TensorProto.FLOAT8E5M2,
        TensorProto.FLOAT8E5M2FNUZ,
    ):
        return [fdp.ConsumeFloat() for _ in range(count)]
    return [_int(fdp, -128, 255) for _ in range(count)]


def _tensor_roundtrip(fdp) -> None:
    dtype = _TENSOR_DTYPES[_int(fdp, 0, len(_TENSOR_DTYPES) - 1)]
    dims = _shape(fdp)
    count = _numel(dims)
    if fdp.ConsumeBool():
        # Usually the exact size for the type, sometimes packed or arbitrary.
        try:
            itemsize = helper.tensor_dtype_to_np_dtype(dtype).itemsize
        except Exception:
            itemsize = 1
        size = (count * itemsize, (count + 1) // 2, _int(fdp, 0, 4 * count + 2))[
            _int(fdp, 0, 2)
        ]
        vals: Any = fdp.ConsumeBytes(size)
        raw = True
    else:
        vals = _tensor_values(fdp, dtype, count)
        raw = False
    tensor = helper.make_tensor("t", dtype, dims, vals, raw=raw)
    array = numpy_helper.to_array(tensor)
    helper.printable_tensor_proto(tensor)
    numpy_helper.from_array(array, "t2")
    numpy_helper.tobytes_little_endian(array)


def _containers(fdp) -> None:
    kind = _int(fdp, 0, 2)
    count = _int(fdp, 0, 3)
    if kind == 0:
        values = [
            numpy_helper.from_array(
                np.array([_int(fdp, -3, 3)] * _int(fdp, 0, 3), dtype=np.int64)
            )
            for _ in range(count)
        ]
        seq = numpy_helper.from_list([numpy_helper.to_array(v) for v in values], "s")
        numpy_helper.to_list(seq)
    elif kind == 1:
        keys = [_int(fdp, -3, 3) for _ in range(count)]
        values = [fdp.ConsumeFloat() for _ in range(count)]
        numpy_helper.to_dict(
            numpy_helper.from_dict(dict(zip(keys, values, strict=False)), "m")
        )
    else:
        opt = None if fdp.ConsumeBool() else [_int(fdp, -3, 3) for _ in range(count)]
        numpy_helper.to_optional(numpy_helper.from_optional(opt, "o"))


_FLOAT_TARGETS = tuple(
    d
    for d in _TENSOR_DTYPES
    if d
    in (
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
        TensorProto.FLOAT8E4M3FN,
        TensorProto.FLOAT8E4M3FNUZ,
        TensorProto.FLOAT8E5M2,
        TensorProto.FLOAT8E5M2FNUZ,
        TensorProto.FLOAT4E2M1,
        TensorProto.INT8,
        TensorProto.UINT8,
        TensorProto.INT16,
        TensorProto.INT32,
        TensorProto.INT4,
        TensorProto.UINT4,
    )
)
_INT_TARGETS = tuple(
    d
    for d in _TENSOR_DTYPES
    if d
    in (
        TensorProto.INT8,
        TensorProto.UINT8,
        TensorProto.INT16,
        TensorProto.UINT16,
        TensorProto.INT32,
        TensorProto.UINT32,
        TensorProto.INT64,
        TensorProto.UINT64,
    )
)


def _casts(fdp) -> None:
    shape = _shape(fdp)
    values = [fdp.ConsumeFloat() for _ in range(_numel(shape))]
    array = np.array(values, dtype=np.float32).reshape(shape)
    target = helper.tensor_dtype_to_np_dtype(
        _FLOAT_TARGETS[_int(fdp, 0, len(_FLOAT_TARGETS) - 1)]
    )
    helper.tensor_dtype_to_string(_TENSOR_DTYPES[_int(fdp, 0, len(_TENSOR_DTYPES) - 1)])
    numpy_helper.saturate_cast(array, target)
    rounding = ("up", "down", "nearest")[_int(fdp, 0, 2)]
    numpy_helper.to_float8e8m0(array, fdp.ConsumeBool(), rounding)
    integer = helper.tensor_dtype_to_np_dtype(
        _INT_TARGETS[_int(fdp, 0, len(_INT_TARGETS) - 1)]
    )
    numpy_helper.create_random_int((_int(fdp, 1, 6),), integer, _int(fdp, 0, 9))


# --- helper and serialization on arbitrary bytes -----------------------------


def _inspect(proto: Any) -> None:
    """Exercise the printing and accessor helpers that accept any message."""
    if isinstance(proto, TensorProto):
        helper.printable_tensor_proto(proto)
        numpy_helper.to_array(proto)
    elif isinstance(proto, ModelProto):
        helper.printable_graph(proto.graph)
        helper.find_min_ir_version_for(proto.opset_import, ignore_unknown=True)
        helper.strip_doc_string(proto)
    elif isinstance(proto, GraphProto):
        helper.printable_graph(proto)
        helper.strip_doc_string(proto)
    elif isinstance(proto, NodeProto):
        helper.printable_node(proto, subgraphs=True)
        helper.printable_node(proto, prefix="  ")
        for attr in proto.attribute:
            helper.get_node_attr_value(proto, attr.name)
    elif isinstance(proto, AttributeProto):
        helper.printable_attribute(proto, subgraphs=True)
        helper.get_attribute_value(proto)
    elif isinstance(proto, ValueInfoProto):
        helper.printable_value_info(proto)
    elif isinstance(proto, TypeProto):
        helper.printable_type(proto)


def _mutate(fdp, payload: bytes) -> bytes:
    """Flip a few fuzzer-chosen bytes of a valid encoding.

    Random bytes almost never parse as a message, so starting from a valid one
    keeps most inputs inside the code under test.
    """
    data = bytearray(payload)
    for _ in range(_int(fdp, 0, 4)):
        if data:
            data[_int(fdp, 0, len(data) - 1)] = _int(fdp, 0, 255)
    return bytes(data)


def _parse_and_inspect(fdp) -> None:
    model, _ = _small_model(fdp)
    model.graph.node[0].attribute.append(helper.make_attribute("a", [1.0, 2.0]))
    seeds: tuple[Any, ...] = (
        model.graph.initializer[0] if model.graph.initializer else TensorProto(),
        model,
        model.graph,
        model.graph.node[0],
        model.graph.node[0].attribute[0],
        model.graph.input[0],
        model.graph.input[0].type,
    )
    seed = seeds[_int(fdp, 0, len(seeds) - 1)]
    payload = (
        _mutate(fdp, seed.SerializeToString())
        if fdp.ConsumeBool()
        else fdp.ConsumeBytes(fdp.remaining_bytes())
    )
    proto = type(seed)()
    proto.ParseFromString(payload)
    _inspect(proto)
    # Serialization must reproduce a message that parses back.
    type(proto)().ParseFromString(proto.SerializeToString())


def _serialization(fdp) -> None:
    fmt = _FORMATS[_int(fdp, 0, len(_FORMATS) - 1)]
    serializer = serialization.registry.get(fmt)
    if fdp.ConsumeBool():
        model, _ = _small_model(fdp)
        encoded = serializer.serialize_proto(model)
        payload = _mutate(fdp, encoded) if isinstance(encoded, bytes) else encoded
        if isinstance(encoded, str) and fdp.ConsumeBool():
            payload = _mutate(fdp, encoded.encode()).decode("utf-8", "replace")
    else:
        payload = fdp.ConsumeBytes(fdp.remaining_bytes())
    parsed = serializer.deserialize_proto(payload, ModelProto())
    for other in _FORMATS:
        # A model that parsed must serialize in every format.
        back = serialization.registry.get(other)
        back.deserialize_proto(back.serialize_proto(parsed), ModelProto())


# --- utils and tools on generated models -------------------------------------


def _small_model(fdp):
    """A chain of elementwise nodes over one input, with optional initializer."""
    dims = [_int(fdp, 1, _MAX_DIM) for _ in range(_int(fdp, 1, 2))]
    names = ["x"]
    nodes = []
    initializers = []
    for i in range(_int(fdp, 1, 4)):
        op = ("Add", "Mul", "Relu", "Identity")[_int(fdp, 0, 3)]
        inputs = [names[-1]]
        if op in ("Add", "Mul"):
            constant = f"c{i}"
            initializers.append(
                numpy_helper.from_array(
                    np.ones(dims, dtype=np.float32) * _int(fdp, 0, 3), constant
                )
            )
            inputs.append(constant)
        out = f"t{i}"
        nodes.append(helper.make_node(op, inputs, [out], name=f"n{i}"))
        names.append(out)
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, dims)],
        [helper.make_tensor_value_info(names[-1], TensorProto.FLOAT, dims)],
        initializer=initializers,
        value_info=[
            helper.make_tensor_value_info(n, TensorProto.FLOAT, dims)
            for n in names[1:-1]
        ],
    )
    return helper.make_model(graph), names


def _dim_value(fdp, existing: int) -> Any:
    kind = _int(fdp, 0, 7)
    if kind == 0:
        return "d" + str(_int(fdp, 0, 3))
    if kind == 1:
        return _int(fdp, -2, 8)
    # Usually the dimension already there, which the tool accepts.
    return existing


def _extractor(fdp) -> None:
    model, names = _small_model(fdp)
    # Mostly names that exist, so extraction itself is reached.
    pool = names if _int(fdp, 0, 7) else [*names, "missing"]
    picks = [pool[_int(fdp, 0, len(pool) - 1)] for _ in range(_int(fdp, 1, 2))]
    outs = [pool[_int(fdp, 0, len(pool) - 1)] for _ in range(_int(fdp, 1, 2))]
    Extractor(model).extract_model(picks, outs)


def _update_dims(fdp) -> None:
    model, names = _small_model(fdp)
    rank = len(model.graph.input[0].type.tensor_type.shape.dim)
    # Usually the right rank, so the dimensions are actually applied.
    count = rank if _int(fdp, 0, 3) else _int(fdp, 0, rank + 1)
    dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    inputs = {"x": [_dim_value(fdp, dims[i % rank]) for i in range(count)]}
    outputs = {names[-1]: [_dim_value(fdp, dims[i % rank]) for i in range(count)]}
    update_model_dims.update_inputs_outputs_dims(model, inputs, outputs)


def _replace_constants(fdp) -> None:
    model, _ = _small_model(fdp)
    replace_constants.replace_initializer_by_constant_of_shape(
        model,
        threshold=_int(fdp, 0, 8),
        ir_version=_int(fdp, 3, 12) if fdp.ConsumeBool() else None,
        use_range=fdp.ConsumeBool(),
        value_constant_of_shape=float(_int(fdp, -2, 2)),
    )


_TARGETS: tuple[Callable[[Any], None], ...] = (
    _tensor_roundtrip,
    _containers,
    _casts,
    _extractor,
    _update_dims,
    _replace_constants,
    _parse_and_inspect,
    _serialization,
)


def TestOneInput(data: bytes) -> None:
    if len(data) < 3:
        return
    fdp = atheris.FuzzedDataProvider(data)
    target = _TARGETS[_int(fdp, 0, len(_TARGETS) - 1)]
    try:
        target(fdp)
    except Exception:
        return


def main() -> None:
    atheris.instrument_all()
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
