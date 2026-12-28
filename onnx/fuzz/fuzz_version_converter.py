# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
"""Atheris fuzz harness for onnx.version_converter.

Valid serialized models always take the raw path. If parsing fails, a
fuzzer-controlled toggle byte at the tail can select the structured fallback:

* Raw bytes  -> onnx.load_model_from_string -> convert_version
  Catches protobuf parser bugs and bugs reachable only through crafted
  serialized models the structured builder will not produce.

* Structured -> helper.make_model from FuzzedDataProvider -> convert_version
  Builds valid and near-valid models from registered default-domain operator
  schemas across all historical opset versions, with typed inputs, constant
  initializers, optional/omitted inputs, and schema-derived attributes, then
  converts across adjacent and fuzzer-chosen target opsets.

Besides crashes, a conversion is a finding when converting a model that passes
``checker.check_model(full_check=True)`` succeeds but produces a model that
fails ``check_model(full_check=True)`` or does not carry the target opset.
"""

from __future__ import annotations

import importlib
import math
import sys
from typing import TYPE_CHECKING

import atheris

if TYPE_CHECKING:
    from typing import Any

# Imported before instrument_imports(): protobuf 7.37 and later load this
# large generated module while onnx registers its descriptors, and
# instrumenting it adds about 1.4 GB to the harness's memory under ASan.
importlib.import_module("google.protobuf.descriptor_pb2")

with atheris.instrument_imports():
    import onnx
    from onnx import TensorProto, defs, helper, shape_inference, version_converter

_SCHEMAS = tuple(
    schema for schema in defs.get_all_schemas_with_history() if schema.domain == ""
)
_ELEM_TYPES = tuple(
    value for value in TensorProto.DataType.values() if value != TensorProto.UNDEFINED
)
_DTYPE_NAMES = {value: name.lower() for name, value in TensorProto.DataType.items()}
_DTYPE_VALUES = {name: value for value, name in _DTYPE_NAMES.items()}

_TYPED, _INITIALIZER, _OMITTED, _PRODUCED = range(4)
_MAX_EXTRA_INPUTS = 2
_MAX_NODES = 3
_MAX_RANK = 4

_INT_EDGES = (-(2**31), -2, -1, 0, 1, 2, 3, 4, 2**31 - 1)
_FLOAT_EDGES = (-1.0, 0.0, 0.5, 1.0, 2.0, math.inf, -math.inf, math.nan)
_STRINGS = (
    "",
    "constant",
    "reflect",
    "edge",
    "nearest",
    "linear",
    "cubic",
    "half_pixel",
    "asymmetric",
    "align_corners",
    "zeros",
    "border",
    "reflection",
    "SAME_UPPER",
    "VALID",
    "none",
    "add",
    "mul",
)


def _make_shape(fdp) -> list[int | str | None] | None:
    rank = fdp.ConsumeIntInRange(-1, _MAX_RANK)
    if rank < 0:
        return None
    shape: list[int | str | None] = []
    for i in range(rank):
        kind = fdp.ConsumeIntInRange(0, 2)
        if kind == 0:
            shape.append(fdp.ConsumeIntInRange(1, 4))
        elif kind == 1:
            shape.append(f"d{i}")
        else:
            shape.append(None)
    return shape


def _type_from_str(text: str) -> onnx.TypeProto:
    """Convert a schema type string such as ``seq(tensor(float))``."""
    kind, _, inner = text[:-1].partition("(")
    if kind == "tensor":
        return helper.make_tensor_type_proto(_DTYPE_VALUES[inner], None)
    if kind == "sparse_tensor":
        return helper.make_sparse_tensor_type_proto(_DTYPE_VALUES[inner], None)
    if kind == "seq":
        return helper.make_sequence_type_proto(_type_from_str(inner))
    if kind == "optional":
        return helper.make_optional_type_proto(_type_from_str(inner))
    if kind == "map":
        key, _, value = inner.partition(",")
        return helper.make_map_type_proto(_DTYPE_VALUES[key], _type_from_str(value))
    raise ValueError(f"Unsupported type string {text!r}")


def _pick_type_str(fdp, param, bound: dict[str, str]) -> str:
    if param.is_homogeneous and param.type_str in bound:
        return bound[param.type_str]
    allowed = sorted(param.types)
    if allowed:
        chosen = str(allowed[fdp.ConsumeIntInRange(0, len(allowed) - 1)])
    else:
        chosen = "tensor(float)"
    if param.is_homogeneous:
        bound[param.type_str] = chosen
    return chosen


def _make_schema_type(fdp, param, bound: dict[str, str]) -> onnx.TypeProto:
    type_proto = _type_from_str(_pick_type_str(fdp, param, bound))
    shape = _make_shape(fdp)
    if shape is not None and (
        type_proto.HasField("tensor_type") or type_proto.HasField("sparse_tensor_type")
    ):
        target = (
            type_proto.tensor_type.shape
            if type_proto.HasField("tensor_type")
            else type_proto.sparse_tensor_type.shape
        )
        target.SetInParent()
        for dim in shape:
            proto = target.dim.add()
            if isinstance(dim, int):
                proto.dim_value = dim
            elif isinstance(dim, str):
                proto.dim_param = dim
    return type_proto


def _make_tensor_for_dtype(fdp, name: str, elem_type: int) -> TensorProto:
    if elem_type == TensorProto.INT64:
        values: list[Any] = [
            fdp.ConsumeIntInRange(-2, 4) for _ in range(fdp.ConsumeIntInRange(0, 4))
        ]
        dims = [] if len(values) == 1 and fdp.ConsumeBool() else [len(values)]
        return helper.make_tensor(name, TensorProto.INT64, dims, values)
    dims = [fdp.ConsumeIntInRange(1, 3) for _ in range(fdp.ConsumeIntInRange(0, 2))]
    count = math.prod(dims)
    val = fdp.ConsumeIntInRange(0, 1)
    if elem_type == TensorProto.STRING:
        values = [_STRINGS[val]] * count
    elif elem_type in (TensorProto.COMPLEX64, TensorProto.COMPLEX128):
        values = [complex(val)] * count
    elif elem_type == TensorProto.BOOL:
        values = [bool(val)] * count
    else:
        values = [val] * count
    return helper.make_tensor(name, elem_type, dims, values)


def _make_initializer(fdp, name: str, param, bound: dict[str, str]) -> TensorProto:
    type_str = _pick_type_str(fdp, param, bound)
    if type_str.startswith("tensor(") and type_str.endswith(")"):
        dtype_name = type_str[len("tensor(") : -1]
        elem_type = _DTYPE_VALUES.get(dtype_name, TensorProto.FLOAT)
    else:
        elem_type = _ELEM_TYPES[fdp.ConsumeIntInRange(0, len(_ELEM_TYPES) - 1)]
    try:
        return _make_tensor_for_dtype(fdp, name, elem_type)
    except Exception:
        return _make_tensor_for_dtype(fdp, name, TensorProto.FLOAT)


def _small_ints(fdp) -> list[int]:
    return [fdp.ConsumeIntInRange(-2, 4) for _ in range(fdp.ConsumeIntInRange(0, 4))]


def _make_int(fdp) -> int:
    kind = fdp.ConsumeIntInRange(0, 2)
    if kind == 0:
        return int(fdp.ConsumeIntInRange(-2, 4))
    if kind == 1:
        return int(fdp.ConsumeIntInRange(1, max(_ELEM_TYPES)))
    return _INT_EDGES[fdp.ConsumeIntInRange(0, len(_INT_EDGES) - 1)]


def _make_float(fdp) -> float:
    if fdp.ConsumeBool():
        return _FLOAT_EDGES[fdp.ConsumeIntInRange(0, len(_FLOAT_EDGES) - 1)]
    return float(fdp.ConsumeIntInRange(-2, 4))


def _make_string(fdp, default: bytes | None) -> bytes | str:
    if default is not None and fdp.ConsumeBool():
        return default
    return _STRINGS[fdp.ConsumeIntInRange(0, len(_STRINGS) - 1)]


def _make_schema_subgraph(fdp, name: str) -> onnx.GraphProto:
    """Build a graph with one node of any schema, possibly with too few inputs.

    Shape inference rejects such a node in the main graph but tolerates it in a
    subgraph, so only here does it reach the version converter adapters.
    """
    schema = _SCHEMAS[fdp.ConsumeIntInRange(0, len(_SCHEMAS) - 1)]
    n_inputs = fdp.ConsumeIntInRange(
        0, min(schema.max_input, schema.min_input + _MAX_EXTRA_INPUTS)
    )
    bound: dict[str, str] = {}
    inputs = []
    for i in range(n_inputs):
        param = schema.inputs[min(i, len(schema.inputs) - 1)]
        type_proto = _make_schema_type(fdp, param, bound)
        inputs.append(helper.make_value_info(f"sub_in_{i}", type_proto))
    node = helper.make_node(schema.name, [i.name for i in inputs], ["sub_out_0"])
    node.attribute.extend(_schema_attributes(fdp, schema))
    out_type = helper.make_tensor_type_proto(TensorProto.FLOAT, None)
    if schema.outputs:
        out_type = _type_from_str(_pick_type_str(fdp, schema.outputs[0], bound))
    outputs = [helper.make_value_info("sub_out_0", out_type)]
    return helper.make_graph([node], name, inputs, outputs)


def _make_subgraph(fdp, name: str) -> onnx.GraphProto:
    kind = fdp.ConsumeIntInRange(0, 3)
    if kind == 3:
        return _make_schema_subgraph(fdp, name)
    if kind == 0:
        return helper.make_graph([], name, [], [])
    if kind == 1:
        const = helper.make_tensor("sub_c", TensorProto.FLOAT, [2], [0.0, 1.0])
        return helper.make_graph(
            [helper.make_node("Constant", [], ["sub_out_0"], value=const)],
            name,
            [],
            [helper.make_tensor_value_info("sub_out_0", TensorProto.FLOAT, [2])],
        )
    n_inputs = fdp.ConsumeIntInRange(1, 2)
    inputs = [
        helper.make_tensor_value_info(f"sub_in_{i}", TensorProto.FLOAT, [2])
        for i in range(n_inputs)
    ]
    outputs = [
        helper.make_tensor_value_info("sub_out_0", TensorProto.FLOAT, [2]),
    ]
    nodes = [helper.make_node("Identity", ["sub_in_0"], ["sub_out_0"])]
    return helper.make_graph(nodes, name, inputs, outputs)


def _make_attribute(fdp, name: str, attr_type, default=None):
    t = defs.OpSchema.AttrType
    if attr_type == t.INT:
        value: Any = _make_int(fdp)
    elif attr_type == t.INTS:
        value = _small_ints(fdp)
    elif attr_type == t.FLOAT:
        value = _make_float(fdp)
    elif attr_type == t.FLOATS:
        value = [float(v) for v in _small_ints(fdp)]
    elif attr_type == t.STRING:
        value = _make_string(fdp, default)
    elif attr_type == t.STRINGS:
        value = [_make_string(fdp, default) for _ in range(fdp.ConsumeIntInRange(0, 3))]
    elif attr_type == t.TENSOR:
        value = _make_tensor_for_dtype(fdp, name, TensorProto.FLOAT)
    elif attr_type == t.GRAPH:
        value = _make_subgraph(fdp, name)
    elif attr_type == t.GRAPHS:
        value = [
            _make_subgraph(fdp, f"{name}_{i}")
            for i in range(fdp.ConsumeIntInRange(0, 2))
        ]
    else:
        return None
    return helper.make_attribute(name, value, attr_type=int(attr_type))


def _schema_attributes(fdp, schema) -> list[onnx.AttributeProto]:
    attrs = []
    for name, attr in sorted(schema.attributes.items()):
        if attr.required or fdp.ConsumeBool():
            default = attr.default_value
            proto = _make_attribute(
                fdp,
                name,
                attr.type,
                default.s if default.type == default.STRING else None,
            )
            if proto is not None:
                attrs.append(proto)
    return attrs


def _build_model(fdp) -> onnx.ModelProto:
    """Build a structured default-domain model from registered op schemas."""
    nodes = []
    graph_inputs = []
    graph_outputs = []
    initializers: list[TensorProto] = []
    produced: list[str] = []
    min_opset = 1

    for k in range(_MAX_NODES):
        schema = _SCHEMAS[fdp.ConsumeIntInRange(0, len(_SCHEMAS) - 1)]
        min_opset = max(min_opset, schema.since_version)
        n_inputs = fdp.ConsumeIntInRange(
            schema.min_input,
            min(schema.max_input, schema.min_input + _MAX_EXTRA_INPUTS),
        )
        n_outputs = fdp.ConsumeIntInRange(
            max(1, schema.min_output),
            min(max(1, schema.max_output), max(1, schema.min_output) + 1),
        )
        prefix = "" if k == 0 else f"N{k}_"
        bound: dict[str, str] = {}
        inputs: list[str] = []
        for i in range(n_inputs):
            param = schema.inputs[min(i, len(schema.inputs) - 1)]
            name = f"{prefix}X{i}"
            max_kind = _PRODUCED if produced else _OMITTED
            kind = fdp.ConsumeIntInRange(_TYPED, max_kind)
            if kind == _OMITTED and i < schema.min_input:
                kind = _TYPED
            if kind == _TYPED:
                type_proto = _make_schema_type(fdp, param, bound)
                graph_inputs.append(helper.make_value_info(name, type_proto))
                inputs.append(name)
            elif kind == _INITIALIZER:
                initializers.append(_make_initializer(fdp, name, param, bound))
                inputs.append(name)
            elif kind == _OMITTED:
                inputs.append("")
            else:
                inputs.append(produced[fdp.ConsumeIntInRange(0, len(produced) - 1)])

        outputs = [f"{prefix}Y{i}" for i in range(n_outputs)]
        node = helper.make_node(schema.name, inputs, outputs)
        node.attribute.extend(_schema_attributes(fdp, schema))
        nodes.append(node)
        produced.extend(outputs)

        more = k + 1 < _MAX_NODES and fdp.ConsumeBool()
        if not more:
            for i, out_name in enumerate(outputs):
                if schema.outputs:
                    param = schema.outputs[min(i, len(schema.outputs) - 1)]
                    out_type = _type_from_str(_pick_type_str(fdp, param, bound))
                else:
                    out_type = helper.make_tensor_type_proto(TensorProto.FLOAT, None)
                graph_outputs.append(helper.make_value_info(out_name, out_type))
            break

    latest = defs.onnx_opset_version()
    if fdp.ConsumeBool() and min_opset < latest:
        opset = fdp.ConsumeIntInRange(min_opset, latest)
    else:
        opset = min_opset
    graph = helper.make_graph(
        nodes,
        "vc_fuzz_graph",
        graph_inputs,
        graph_outputs,
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset)],
    )
    try:
        return shape_inference.infer_shapes(model)
    except Exception:
        return model


def _default_opset_version(model) -> int | None:
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            return int(opset.version)
    return None


def _candidate_target_versions(model, extra_target: int | None = None) -> list[int]:
    current = _default_opset_version(model)
    latest = defs.onnx_opset_version()
    if current is None:
        return [latest]

    targets: list[int] = []
    if current > 1:
        targets.append(current - 1)
    if current < latest:
        targets.append(current + 1)
    if latest not in targets and current != latest:
        targets.append(latest)
    if (
        extra_target is not None
        and 1 <= extra_target <= latest
        and extra_target != current
        and extra_target not in targets
    ):
        targets.append(extra_target)
    return targets


def _is_valid(model) -> bool:
    try:
        onnx.checker.check_model(model, full_check=True)
    except Exception:
        return False
    return True


def TestOneInput(data: bytes) -> None:
    if len(data) < 2:
        return
    toggles = data[-1]
    use_extra_target = bool(toggles & 0x01)
    use_structured = bool(toggles & 0x04)

    extra_target: int | None = None
    try:
        model = onnx.load_model_from_string(data)
    except Exception:
        if not use_structured:
            return
        try:
            fdp = atheris.FuzzedDataProvider(data[:-1])
            model = _build_model(fdp)
            if use_extra_target:
                extra_target = fdp.ConsumeIntInRange(1, defs.onnx_opset_version())
        except Exception:
            return

    valid = _is_valid(model)
    for target_version in _candidate_target_versions(model, extra_target):
        try:
            converted = version_converter.convert_version(model, target_version)
        except Exception:
            # Refusing a conversion is fine; producing an invalid model is not.
            continue
        if valid:
            converted_opset = _default_opset_version(converted)
            assert converted_opset == target_version, (
                f"Converted model has opset {converted_opset}, expected {target_version}"
            )
            try:
                onnx.checker.check_model(converted, full_check=True)
            except Exception as error:
                raise AssertionError(
                    f"Converting a valid model to opset {target_version} "
                    f"produced an invalid model: {error}"
                ) from error


def main() -> None:
    atheris.instrument_all()
    atheris.Setup(sys.argv, TestOneInput, enable_python_coverage=True)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
