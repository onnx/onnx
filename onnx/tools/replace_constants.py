# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy

import numpy as np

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


def _unique_name(prefix: str, names: set[str]) -> str:
    name = prefix
    suffix = 2
    while name in names:
        name = f"{prefix}_{suffix}"
        suffix += 1
    names.add(name)
    return name


def _value_names(onx: GraphProto | FunctionProto) -> set[str]:
    if isinstance(onx, GraphProto):
        names = {value.name for value in (*onx.input, *onx.output, *onx.value_info)}
        names.update(init.name for init in onx.initializer)
        names.update(init.values.name for init in onx.sparse_initializer)
    else:
        names = set(onx.input) | set(onx.output)
    for node in onx.node:
        names.update(node.input)
        names.update(node.output)
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                names.update(_value_names(attr.g))
            elif attr.type == AttributeProto.GRAPHS:
                for graph in attr.graphs:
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
            new_name = _unique_name(f"{node.output[0]}__SHAPE", names)
            dims = value.dims
            size = np.prod(dims, dtype=np.int64)
            if size <= threshold:
                return [node]
            init = from_array(np.array(list(dims), dtype=np.int64), name=new_name)
            dtype = tensor_dtype_to_np_dtype(value.data_type)
            node_shape = make_node(
                "Constant",
                [],
                [new_name],
                value=init,
            )
            new_node = copy.deepcopy(node)
            new_node.op_type = "ConstantOfShape"
            del new_node.input[:]
            new_node.input.append(new_name)
            del new_node.attribute[:]
            new_node.attribute.append(
                make_attribute(
                    "value",
                    from_array(np.array([value_constant_of_shape], dtype=dtype)),
                )
            )
            return [node_shape, new_node]
        raise NotImplementedError(
            f"Replacement of constant with attribute {att.name!r}"
        )
    return [node]


def _replace_constant_of_shape_with_range(
    onx: GraphProto | FunctionProto,
    names: set[str] | None = None,
) -> GraphProto | FunctionProto:
    """Replaces all *ConstantOfShape* by node *Range* to avoid constant tensors.

    The function is not recursive. The recursivity is done by
    *replace_initializer_by_constant_of_shape*.
    """
    if isinstance(onx, (GraphProto, FunctionProto)):
        nodes = list(onx.node)
    else:
        raise TypeError(f"Not implemented for type {type(onx)}.")

    existing_names = _value_names(onx) if names is None else names

    def _find_name(prefix):
        return _unique_name(prefix, existing_names)

    cst0 = make_node("Constant", [], [_find_name("zero")], value_int=0)
    cst1 = make_node("Constant", [], [_find_name("one")], value_int=1)
    update = {}
    for inode, node in enumerate(nodes):
        if node.domain not in ("", "ai.onnx") or node.op_type != "ConstantOfShape":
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
        resh = copy.deepcopy(node)
        resh.op_type = "Reshape"
        del resh.input[:]
        resh.input.extend([d.output[0], shape])
        del resh.attribute[:]
        update[inode] = [n, a, ac, cl, d, resh]

    for inode, up in sorted(update.items(), reverse=True):
        nodes[inode : inode + 1] = up
    nodes.insert(0, cst0)
    nodes.insert(1, cst1)

    result = copy.deepcopy(onx)
    del result.node[:]
    result.node.extend(nodes)
    return result


def _replace_constant_of_shape_value(
    onx: GraphProto | FunctionProto, value_constant_of_shape: float
) -> GraphProto | FunctionProto:
    """Replaces all fill value of all nodes *ConstantOfShape*."""
    if isinstance(onx, (GraphProto, FunctionProto)):
        nodes = list(onx.node)
    else:
        raise TypeError(f"Not implemented for type {type(onx)}.")

    update = {}
    for inode, node in enumerate(nodes):
        if node.domain not in ("", "ai.onnx") or node.op_type != "ConstantOfShape":
            continue
        name, data_type = _constant_of_shape_type(node)
        new_tensor = make_tensor(name, data_type, [1], [value_constant_of_shape])
        new_node = copy.deepcopy(node)
        del new_node.attribute[:]
        new_node.attribute.append(make_attribute("value", new_tensor))
        update[inode] = new_node

    for inode, up in update.items():
        nodes[inode] = up

    result = copy.deepcopy(onx)
    del result.node[:]
    result.node.extend(nodes)
    return result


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
    """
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
        model = copy.deepcopy(onx)
        if ir_version is not None:
            model.ir_version = ir_version
        model.graph.CopyFrom(
            replace_initializer_by_constant_of_shape(
                onx.graph,
                threshold,
                model.ir_version,
                use_range,
                value_constant_of_shape,
            )
        )
        del model.functions[:]
        model.functions.extend(
            replace_initializer_by_constant_of_shape(
                function,
                threshold,
                model.ir_version,
                use_range,
                value_constant_of_shape,
            )
            for function in onx.functions
        )
        return model

    if not isinstance(onx, (GraphProto, FunctionProto)):
        raise TypeError(
            f"Expected a ModelProto, GraphProto or FunctionProto, got {type(onx)}."
        )

    return _replace_graph(
        onx,
        threshold,
        ir_version,
        use_range,
        value_constant_of_shape,
        _value_names(onx),
    )


def _replace_graph(
    onx: GraphProto | FunctionProto,
    threshold: int,
    ir_version: int | None,
    use_range: bool,
    value_constant_of_shape: float,
    names: set[str],
) -> GraphProto | FunctionProto:
    # Share reserved names throughout a graph tree so generated values cannot
    # shadow outer-scope values, even ones the original body does not capture.
    result = copy.deepcopy(onx)
    new_nodes: list[NodeProto] = []
    # Range replacement does not use a fill value. Use a representable placeholder
    # so ignored values such as infinity do not fail an integer conversion.
    fill = 0 if use_range else value_constant_of_shape
    if isinstance(result, GraphProto):
        assert isinstance(onx, GraphProto)
        removed = set()
        new_inits: list[TensorProto] = []
        additional_inputs = []
        for init in onx.initializer:
            if np.prod(init.dims, dtype=np.int64) <= threshold:
                new_inits.append(init)
                continue
            shape_name = _unique_name(f"{init.name}__SHAPE", names)
            new_inits.append(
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
        for init in onx.sparse_initializer:
            if np.prod(init.dims, dtype=np.int64) > threshold:
                raise NotImplementedError(
                    "This feature is not yet implemented for a sparse initializer "
                    f"(indices.name={init.indices.name!r}, values.name={init.values.name!r})."
                )
        del result.initializer[:]
        result.initializer.extend(new_inits)
        del result.input[:]
        result.input.extend(value for value in onx.input if value.name not in removed)
        result.input.extend(additional_inputs)

    for original in onx.node:
        node = copy.deepcopy(original)
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                attr.g.CopyFrom(
                    _replace_graph(
                        attr.g,
                        threshold,
                        ir_version,
                        use_range,
                        value_constant_of_shape,
                        names,
                    )
                )
            elif attr.type == AttributeProto.GRAPHS:
                for graph in attr.graphs:
                    graph.CopyFrom(
                        _replace_graph(
                            graph,
                            threshold,
                            ir_version,
                            use_range,
                            value_constant_of_shape,
                            names,
                        )
                    )
        if node.domain in ("", "ai.onnx") and node.op_type == "Constant":
            new_nodes.extend(_replace_constant(node, threshold, fill, names))
        else:
            new_nodes.append(node)
    del result.node[:]
    result.node.extend(new_nodes)
    if use_range:
        return _replace_constant_of_shape_with_range(result, names)
    return _replace_constant_of_shape_value(result, value_constant_of_shape)
