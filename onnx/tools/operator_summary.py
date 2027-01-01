# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""List the operators a model depends on and how each is defined."""

from __future__ import annotations

__all__ = [
    "OperatorKind",
    "OperatorSummary",
    "OperatorUsage",
    "summarize_operators",
]

import collections
import dataclasses
import enum
from typing import TYPE_CHECKING

import onnx
import onnx.defs

if TYPE_CHECKING:
    from collections.abc import Iterable


class OperatorKind(enum.Enum):
    """How the operator a node refers to is defined. See :func:`summarize_operators`."""

    STANDARD = "standard"
    """An operator with a schema registered in the current process in the
    ``ai.onnx`` or ``ai.onnx.ml`` domain."""
    PREVIEW = "preview"
    """An operator of a preview domain, such as ``ai.onnx.preview.training``."""
    FUNCTION = "function"
    """A model-local function, which the model defines itself."""
    CUSTOM = "custom"
    """An operator of another domain whose schema is registered in this process,
    for example with :func:`onnx.defs.register_schema`."""
    UNKNOWN = "unknown"
    """Neither a registered schema nor a model-local function defines the operator,
    or the model does not import an opset for its domain. This includes schemas
    unavailable in the current build."""


@dataclasses.dataclass(frozen=True)
class OperatorUsage:
    """An operator used by a model, and how often."""

    domain: str
    """The operator's domain; ``""`` for ``ai.onnx``."""
    op_type: str
    overload: str
    """The overload of a model-local function; usually ``""``."""
    opset_version: int | None
    """The opset version imported for the domain where the operator is used, or
    None if none is imported."""
    kind: OperatorKind
    count: int
    """The number of nodes that use the operator."""


@dataclasses.dataclass(frozen=True)
class OperatorSummary:
    """The operators a model uses. See :func:`summarize_operators`."""

    operators: tuple[OperatorUsage, ...]

    @property
    def uses_only_standard_operators(self) -> bool:
        """True if every operator the model uses is a standard operator or a
        model-local function, which is itself built only from standard operators.
        """
        return all(
            op.kind in (OperatorKind.STANDARD, OperatorKind.FUNCTION)
            for op in self.operators
        )

    @property
    def all_operators_defined(self) -> bool:
        """True if a registered schema or a model-local function defines every
        operator the model uses.
        """
        return all(op.kind is not OperatorKind.UNKNOWN for op in self.operators)


_STANDARD_DOMAINS = frozenset({onnx.defs.ONNX_DOMAIN, onnx.defs.ONNX_ML_DOMAIN})
_PREVIEW_DOMAINS = frozenset(
    {onnx.defs.AI_ONNX_PREVIEW_DOMAIN, onnx.defs.AI_ONNX_PREVIEW_TRAINING_DOMAIN}
)


def _normalize_domain(domain: str) -> str:
    # "ai.onnx" and "" both name the default domain.
    return onnx.defs.ONNX_DOMAIN if domain == "ai.onnx" else domain


def _opset_versions(opset_import: Iterable[onnx.OperatorSetIdProto]) -> dict[str, int]:
    return {_normalize_domain(opset.domain): opset.version for opset in opset_import}


def _subgraphs(attr: onnx.AttributeProto) -> list[onnx.GraphProto]:
    return [attr.g, *attr.graphs] if attr.HasField("g") else list(attr.graphs)


def _referenced_attributes(nodes: Iterable[onnx.NodeProto]) -> set[str]:
    # The names of the enclosing function's attributes that nodes, or nodes in
    # their subgraphs, refer to.
    names: set[str] = set()
    pending = [nodes]
    while pending:
        for node in pending.pop():
            for attr in node.attribute:
                if attr.ref_attr_name:
                    names.add(attr.ref_attr_name)
                pending.extend(graph.node for graph in _subgraphs(attr))
    return names


def _referenced_graph_defaults(
    function: onnx.FunctionProto,
) -> dict[str, list[onnx.GraphProto]]:
    # The graph-valued attribute defaults the function's body refers to, directly
    # or through another default it refers to, by attribute name.
    defaults = {
        attr.name: graphs
        for attr in function.attribute_proto
        if (graphs := _subgraphs(attr))
    }
    referenced: dict[str, list[onnx.GraphProto]] = {}
    names = _referenced_attributes(function.node)
    while names:
        name = names.pop()
        if name in defaults and name not in referenced:
            referenced[name] = defaults[name]
            for graph in defaults[name]:
                names |= _referenced_attributes(graph.node)
    return referenced


def _schema_kind(op_type: str, domain: str, opset_version: int | None) -> OperatorKind:
    if opset_version is None or not onnx.defs.has(op_type, opset_version, domain):
        return OperatorKind.UNKNOWN
    if domain in _STANDARD_DOMAINS:
        return OperatorKind.STANDARD
    if domain in _PREVIEW_DOMAINS:
        return OperatorKind.PREVIEW
    return OperatorKind.CUSTOM


def summarize_operators(model: onnx.ModelProto) -> OperatorSummary:
    """List the operators a model uses and how each is defined.

    :func:`onnx.checker.check_model` accepts operators of any domain the model imports, so a
    valid model may still depend on operators that only a particular runtime
    implements. This summary shows which operators those are. It does not check
    the model; use :func:`onnx.checker.check_model` for that.

    Every node is classified as an :class:`OperatorKind`: a standard operator,
    a preview operator, a model-local function, an operator of another domain
    whose schema is registered in this process (see
    :func:`onnx.defs.register_schema`), or an unknown operator. Nodes in
    subgraphs are included. The bodies of model-local functions the model calls
    are included once each, so a function counts as standard only if its body
    is. Functions the model never calls are left out. A graph-valued attribute
    default of a function is included only if the function's body refers to the
    attribute and some call leaves it unset.

    Classification reflects the schema registry of the current process. An
    operator whose schema is unavailable in the current build is unknown; for
    example, this applies to ``ai.onnx.ml`` operators in a build configured with
    ``ONNX_ML=0``.

    Args:
        model: The model to summarize.

    Returns:
        The operators, with the number of nodes using each, sorted by domain,
        operator, overload and opset version.
    """
    functions = {
        (_normalize_domain(f.domain), f.name, f.overload): f for f in model.functions
    }
    counts: collections.Counter[tuple[str, str, str, int | None, OperatorKind]] = (
        collections.Counter()
    )
    # For each called function: its opset versions and the graph-valued
    # attribute defaults its body refers to.
    called: dict[
        tuple[str, str, str], tuple[dict[str, int], dict[str, list[onnx.GraphProto]]]
    ] = {}
    traversed_defaults: set[tuple[tuple[str, str, str], str]] = set()
    # Each entry is a list of nodes and the opset versions they resolve against.
    pending: list[tuple[Iterable[onnx.NodeProto], dict[str, int]]] = [
        (model.graph.node, _opset_versions(model.opset_import))
    ]
    while pending:
        nodes, opset_versions = pending.pop()
        for node in nodes:
            domain = _normalize_domain(node.domain)
            opset_version = opset_versions.get(domain)
            key = (domain, node.op_type, node.overload)
            function = functions.get(key)
            if function is not None and opset_version is not None:
                kind = OperatorKind.FUNCTION
                if key not in called:
                    called[key] = (
                        _opset_versions(function.opset_import),
                        _referenced_graph_defaults(function),
                    )
                    pending.append((function.node, called[key][0]))
                function_opsets, graph_defaults = called[key]
                # A graph-valued default runs, in the function's scope, only for
                # a call that leaves the attribute unset. An attribute that
                # refers to an enclosing function's attribute may be unset too.
                bound = {attr.name for attr in node.attribute if not attr.ref_attr_name}
                for name, graphs in graph_defaults.items():
                    if name not in bound and (key, name) not in traversed_defaults:
                        traversed_defaults.add((key, name))
                        pending.extend(
                            (graph.node, function_opsets) for graph in graphs
                        )
            else:
                kind = _schema_kind(node.op_type, domain, opset_version)
            counts[(domain, node.op_type, node.overload, opset_version, kind)] += 1
            for attr in node.attribute:
                pending.extend(
                    (graph.node, opset_versions) for graph in _subgraphs(attr)
                )

    operators = (
        OperatorUsage(domain, op_type, overload, opset_version, kind, count)
        for (domain, op_type, overload, opset_version, kind), count in counts.items()
    )
    return OperatorSummary(
        tuple(
            sorted(
                operators,
                key=lambda op: (
                    op.domain,
                    op.op_type,
                    op.overload,
                    -1 if op.opset_version is None else op.opset_version,
                    op.kind.value,
                ),
            )
        )
    )
