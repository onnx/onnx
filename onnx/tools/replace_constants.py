# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

import numpy as np
from google.protobuf.message import Message

from onnx import (
    AttributeProto,
    FunctionProto,
    GraphProto,
    ModelProto,
    NodeProto,
    TensorProto,
)
from onnx.helper import (
    make_attribute,
    make_node,
    make_tensor,
    make_tensor_value_info,
    tensor_dtype_to_np_dtype,
)
from onnx.numpy_helper import from_array

if TYPE_CHECKING:
    from collections.abc import Iterable

_Proto = TypeVar("_Proto", bound=Message)
_Graph = TypeVar("_Graph", bound=GraphProto | FunctionProto)


def _copy_proto(onx: _Proto, exclude: set[str]) -> _Proto:
    """Copy present fields without allocating fields that will be replaced."""
    return type(onx)(
        **{
            field.name: value
            for field, value in onx.ListFields()
            if field.name not in exclude
        }
    )


def _unique_name(prefix: str, names: set[str]) -> str:
    name = prefix
    suffix = 2
    while name in names:
        name = f"{prefix}_{suffix}"
        suffix += 1
    names.add(name)
    return name


def _subgraphs(attributes: Iterable[AttributeProto]):
    for attr in attributes:
        if attr.type == AttributeProto.GRAPH and attr.HasField("g"):
            yield attr.g
        elif attr.type == AttributeProto.GRAPHS:
            yield from attr.graphs


def _value_names(onx: GraphProto | FunctionProto) -> set[str]:
    if isinstance(onx, GraphProto):
        names = {value.name for value in (*onx.input, *onx.output, *onx.value_info)}
        names.update(init.name for init in onx.initializer)
        names.update(init.values.name for init in onx.sparse_initializer)
    else:
        names = {*onx.input, *onx.output}
        for graph in _subgraphs(onx.attribute_proto):
            names.update(_value_names(graph))
    for node in onx.node:
        names.update(node.input, node.output)
        for graph in _subgraphs(node.attribute):
            names.update(_value_names(graph))
    return names


def _constant_of_shape_type(node: NodeProto) -> tuple[str, int]:
    value = next((attr for attr in node.attribute if attr.name == "value"), None)
    if value is None:
        return "", TensorProto.FLOAT
    if value.ref_attr_name:
        raise NotImplementedError(
            "Cannot determine ConstantOfShape dtype from a referenced attribute."
        )
    return value.t.name, value.t.data_type


def _replace_constant(
    node: NodeProto, threshold: int, value_constant_of_shape: float, names: set[str]
) -> list[NodeProto]:
    """Replaces a Constant node with a large tensor (with more than threshold elements) by a sequence of nodes that produces a dummy constant of same shape as original tensor."""
    if node.op_type != "Constant":
        raise TypeError(f"Node type must be 'Constant' not {node.op_type!r}.")
    for att in node.attribute:
        if att.name == "sparse_value":
            raise NotImplementedError(
                f"This feature is not yet implemented for a sparse constant "
                f"(node name={node.name!r})."
            )
        if att.name == "value":
            value = att.t
            dims = value.dims
            size = np.prod(dims, dtype=np.int64)
            if size <= threshold:
                return [node]
            new_name = _unique_name(f"{node.output[0]}__SHAPE", names)
            init = from_array(np.array(dims, dtype=np.int64), name=new_name)
            dtype = tensor_dtype_to_np_dtype(value.data_type)
            node_shape = make_node(
                "Constant",
                [],
                [new_name],
                value=init,
            )
            replacement = _copy_proto(node, {"input", "attribute"})
            replacement.op_type = "ConstantOfShape"
            replacement.input.append(new_name)
            replacement.attribute.append(
                make_attribute(
                    "value",
                    from_array(np.array([value_constant_of_shape], dtype=dtype)),
                )
            )
            return [node_shape, replacement]
        raise NotImplementedError(
            f"Replacement of constant with attribute {att.name!r}"
        )
    return [node]


def _replace_constant_of_shape_with_range(
    onx: GraphProto | FunctionProto,
    names: set[str],
) -> None:
    """Replace ConstantOfShape nodes in a copied graph or function in place."""

    def _find_name(prefix):
        return _unique_name(prefix, names)

    cst0 = make_node("Constant", [], [_find_name("zero")], value_int=0)
    cst1 = make_node("Constant", [], [_find_name("one")], value_int=1)
    nodes = [cst0, cst1]
    for node in onx.node:
        if node.domain not in ("", "ai.onnx") or node.op_type != "ConstantOfShape":
            nodes.append(node)
            continue
        shape = node.input[0]

        n = make_node("ReduceProd", [shape], [_find_name(f"{shape}_N")])
        a = make_node(
            "Range",
            [cst0.output[0], n.output[0], cst1.output[0]],
            [_find_name(f"{shape}_RANGE")],
        )
        _, to = _constant_of_shape_type(node)
        ac = make_node("Cast", [a.output[0]], [_find_name(f"{shape}_RANGEf")], to=to)
        cl = make_node("Cast", [n.output[0]], [_find_name(f"{shape}_Nf")], to=to)
        d = make_node(
            "Div", [ac.output[0], cl.output[0]], [_find_name(f"{shape}_FLAT")]
        )
        node.op_type = "Reshape"
        del node.input[:]
        node.input.extend([d.output[0], shape])
        del node.attribute[:]
        nodes.extend([n, a, ac, cl, d, node])

    del onx.node[:]
    onx.node.extend(nodes)


def _replace_constant_of_shape_value(
    onx: GraphProto | FunctionProto, value_constant_of_shape: float
) -> None:
    """Set fill values on a copied graph or function in place."""
    for node in onx.node:
        if node.domain not in ("", "ai.onnx") or node.op_type != "ConstantOfShape":
            continue
        name, data_type = _constant_of_shape_type(node)
        new_tensor = make_tensor(name, data_type, [1], [value_constant_of_shape])
        del node.attribute[:]
        node.attribute.append(make_attribute("value", new_tensor))


def replace_initializer_by_constant_of_shape(
    onx: FunctionProto | GraphProto | ModelProto,
    threshold: int = 128,
    ir_version: int | None = None,
    use_range: bool = False,
    value_constant_of_shape: float = 0.5,
):
    """Replace initializers or constant node by nodes *ConstantOfShape* to reduce the size.

    This reduce the cost to write a unit test about a specific graph structure.

    Args:
        onx: ModelProto
        threshold: every initializer under this threshold is not
            impacted
        ir_version: initializer must be specified as input for
            `ir_version <= 3`, this must be specified if onx is
            :class:`FunctionProto` or :class:`GraphProto`
        use_range: if uses operator *Range* instead of *ConstantOfShape*
            to avoid constant tensors
        value_constant_of_shape: fill value for both newly generated and existing
            standard-domain *ConstantOfShape* nodes, including in subgraphs and
            local functions. This includes the value 1. Ignored when use_range
            is True. A high value may produce nan or inf predictions.

    Returns:
        onx, modified ModelProto

    The function is designed so that the function can be reapplied on a modified model
    and either replace *ConstantOfShape* with *Range* operators, either replace the fill value
    for every *ConstantOfShape*.

    Initializers targeted by training bindings retain their original values.
    """
    if not isinstance(onx, ModelProto | GraphProto | FunctionProto):
        raise TypeError(
            f"Expected a ModelProto, GraphProto or FunctionProto, got {type(onx)}."
        )

    if isinstance(onx, ModelProto):
        for opset in onx.opset_import:
            if opset.domain not in ("", "ai.onnx"):
                continue
            if opset.version < 11 and use_range:  # noqa: PLR2004
                raise RuntimeError(
                    f"Range was introduced in opset 11 but opset is {opset.version}."
                )
            if opset.version < 9:  # noqa: PLR2004
                raise RuntimeError(
                    f"ConstantOfShape was introduced in opset 9 but opset is {opset.version}."
                )

        result = _copy_proto(onx, {"graph", "functions"})
        if ir_version is not None:
            result.ir_version = ir_version
        bound_initializers = {
            binding.key
            for training in onx.training_info
            for binding in (*training.initialization_binding, *training.update_binding)
        }
        names = _value_names(onx.graph)
        # Training algorithms share the inference graph's value namespace.
        for training in onx.training_info:
            names.update(_value_names(training.algorithm))
        result.graph.CopyFrom(
            _replace_graph(
                onx.graph,
                threshold,
                result.ir_version,
                use_range,
                value_constant_of_shape,
                names,
                bound_initializers,
            )
        )
        result.functions.extend(
            _replace_graph(
                function,
                threshold,
                result.ir_version,
                use_range,
                value_constant_of_shape,
                _value_names(function),
            )
            for function in onx.functions
        )
        return result

    return _replace_graph(
        onx,
        threshold,
        ir_version,
        use_range,
        value_constant_of_shape,
        _value_names(onx),
    )


def _replace_graph(
    onx: _Graph,
    threshold: int,
    ir_version: int | None,
    use_range: bool,
    value_constant_of_shape: float,
    names: set[str],
    bound_initializers: set[str] | None = None,
) -> _Graph:
    """Build a transformed copy without copying tensor payloads to be discarded."""

    def replace_attribute(attr: AttributeProto) -> AttributeProto:
        if attr.type not in (AttributeProto.GRAPH, AttributeProto.GRAPHS):
            return attr
        copied = _copy_proto(attr, {"g", "graphs"})
        for graph in _subgraphs([attr]):
            transformed = _replace_graph(
                graph,
                threshold,
                ir_version,
                use_range,
                value_constant_of_shape,
                names,
            )
            if attr.type == AttributeProto.GRAPH:
                copied.g.CopyFrom(transformed)
            else:
                copied.graphs.append(transformed)
        return copied

    result = _copy_proto(onx, {"node", "initializer", "attribute_proto"})
    if isinstance(onx, FunctionProto):
        assert isinstance(result, FunctionProto)
        result.attribute_proto.extend(
            replace_attribute(attr) for attr in onx.attribute_proto
        )

    # Share reserved names throughout a graph tree so generated values cannot
    # shadow outer-scope values, even ones the original body does not capture.
    new_nodes: list[NodeProto] = []
    # Range replacement does not use a fill value. Use a representable placeholder
    # so ignored values such as infinity do not fail an integer conversion.
    fill = 0 if use_range else value_constant_of_shape
    if isinstance(onx, GraphProto):
        assert isinstance(result, GraphProto)
        removed = set()
        additional_inputs = []
        for init in onx.initializer:
            if (bound_initializers and init.name in bound_initializers) or np.prod(
                init.dims, dtype=np.int64
            ) <= threshold:
                result.initializer.append(init)
                continue
            shape_name = _unique_name(f"{init.name}__SHAPE", names)
            result.initializer.append(
                from_array(np.array(init.dims, dtype=np.int64), name=shape_name)
            )
            dtype = tensor_dtype_to_np_dtype(init.data_type)
            new_nodes.append(
                make_node(
                    "ConstantOfShape",
                    [shape_name],
                    [init.name],
                    value=from_array(np.array([fill], dtype=dtype)),
                )
            )
            removed.add(init.name)
            if ir_version is not None and ir_version <= 3:  # noqa: PLR2004
                additional_inputs.append(
                    make_tensor_value_info(
                        shape_name, TensorProto.INT64, [len(init.dims)]
                    )
                )
        for sparse_init in onx.sparse_initializer:
            if np.prod(sparse_init.dims, dtype=np.int64) > threshold:
                raise NotImplementedError(
                    "This feature is not yet implemented for a sparse initializer "
                    f"(indices.name={sparse_init.indices.name!r}, values.name={sparse_init.values.name!r})."
                )
        del result.input[:]
        result.input.extend(value for value in onx.input if value.name not in removed)
        result.input.extend(additional_inputs)

    for node in onx.node:
        if node.domain in ("", "ai.onnx") and node.op_type == "Constant":
            new_nodes.extend(_replace_constant(node, threshold, fill, names))
        else:
            copied = _copy_proto(node, {"attribute"})
            copied.attribute.extend(replace_attribute(attr) for attr in node.attribute)
            new_nodes.append(copied)
    result.node.extend(new_nodes)
    if use_range:
        _replace_constant_of_shape_with_range(result, names)
    else:
        _replace_constant_of_shape_value(result, value_constant_of_shape)
    return result
