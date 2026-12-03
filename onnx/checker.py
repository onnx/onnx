# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Graph utilities for checking whether an ONNX proto message is legal."""

from __future__ import annotations

__all__ = [
    "check_attribute",
    "check_function",
    "check_graph",
    "check_model",
    "check_node",
    "check_sparse_tensor",
    "check_tensor",
    "check_value_info",
    "DEFAULT_CONTEXT",
    "LEXICAL_SCOPE_CONTEXT",
    "ValidationError",
    "C",
    "MAXIMUM_PROTOBUF",
]

import os
from typing import TYPE_CHECKING

import onnx.defs
import onnx.onnx_cpp2py_export.checker as C  # noqa: N812
from onnx import _lineage
from onnx.onnx_pb import IR_VERSION

if TYPE_CHECKING:
    from google.protobuf.message import Message

# Maximum single-protobuf size; matches the C++ parser limit in proto_utils.h (2 GiB - 1 byte)
MAXIMUM_PROTOBUF = 2147483647


# NB: Please don't edit this context!
DEFAULT_CONTEXT = C.CheckerContext()
DEFAULT_CONTEXT.ir_version = IR_VERSION
# TODO: Maybe ONNX-ML should also be defaulted?
DEFAULT_CONTEXT.opset_imports = {"": onnx.defs.onnx_opset_version()}

LEXICAL_SCOPE_CONTEXT = C.LexicalScopeContext()


def _ensure_proto_type(proto: Message, proto_type: type[Message]) -> None:
    if not isinstance(proto, proto_type):
        raise TypeError(
            f"The proto message needs to be of type '{proto_type.__name__}'"
        )


def check_value_info(
    value_info: onnx.ValueInfoProto, ctx: C.CheckerContext = DEFAULT_CONTEXT
) -> None:
    _ensure_proto_type(value_info, onnx.ValueInfoProto)
    return C.check_value_info(value_info.SerializeToString(), ctx)


def check_tensor(
    tensor: onnx.TensorProto, ctx: C.CheckerContext = DEFAULT_CONTEXT
) -> None:
    _ensure_proto_type(tensor, onnx.TensorProto)
    return C.check_tensor(tensor.SerializeToString(), ctx)


def check_attribute(
    attr: onnx.AttributeProto,
    ctx: C.CheckerContext = DEFAULT_CONTEXT,
    lexical_scope_ctx: C.LexicalScopeContext = LEXICAL_SCOPE_CONTEXT,
) -> None:
    _ensure_proto_type(attr, onnx.AttributeProto)
    return C.check_attribute(attr.SerializeToString(), ctx, lexical_scope_ctx)


def check_node(
    node: onnx.NodeProto,
    ctx: C.CheckerContext = DEFAULT_CONTEXT,
    lexical_scope_ctx: C.LexicalScopeContext = LEXICAL_SCOPE_CONTEXT,
) -> None:
    _ensure_proto_type(node, onnx.NodeProto)
    return C.check_node(node.SerializeToString(), ctx, lexical_scope_ctx)


def check_function(
    function: onnx.FunctionProto,
    ctx: C.CheckerContext | None = None,
    lexical_scope_ctx: C.LexicalScopeContext = LEXICAL_SCOPE_CONTEXT,
) -> None:
    _ensure_proto_type(function, onnx.FunctionProto)
    if ctx is None:
        ctx = C.CheckerContext()
        ctx.ir_version = onnx.helper.find_min_ir_version_for(
            function.opset_import, ignore_unknown=True
        )
        ctx.opset_imports = {
            domain_version.domain: domain_version.version
            for domain_version in function.opset_import
        }
    C.check_function(function.SerializeToString(), ctx, lexical_scope_ctx)


def check_graph(
    graph: onnx.GraphProto,
    ctx: C.CheckerContext = DEFAULT_CONTEXT,
    lexical_scope_ctx: C.LexicalScopeContext = LEXICAL_SCOPE_CONTEXT,
) -> None:
    _ensure_proto_type(graph, onnx.GraphProto)
    return C.check_graph(graph.SerializeToString(), ctx, lexical_scope_ctx)


def check_sparse_tensor(
    sparse: onnx.SparseTensorProto, ctx: C.CheckerContext = DEFAULT_CONTEXT
) -> None:
    _ensure_proto_type(sparse, onnx.SparseTensorProto)
    C.check_sparse_tensor(sparse.SerializeToString(), ctx)


def check_model(
    model: onnx.ModelProto | str | bytes | os.PathLike,
    full_check: bool = False,
    skip_opset_compatibility_check: bool = False,
    check_custom_domain: bool = False,
    check_external_data_files: bool = True,
) -> None:
    """Check the consistency of a model.

    An exception will be raised if the model's ir_version is not set
    properly or is higher than checker's ir_version, or if the model
    has duplicate keys in metadata_props.

    If the model has an ``onnx.lineage`` metadata property, its value must be
    a valid tool lineage (see docs/MetadataProps.md#model-lineage). This rule
    is checked in Python, so it applies to ``onnx.checker.check_model`` but not
    to the C++ checker, and it is skipped for model files larger than 2GiB.

    If IR version >= 3, the model must specify opset_import.
    If IR version < 3, the model cannot have any opset_import specified.

    Args:
        model: Model to check. If model is a path, the function checks model
            path first. If the model bytes size is larger than 2GB, function
            should be called using model path.
        full_check: If True, the function also runs shape inference check.
        skip_opset_compatibility_check: If True, the function skips the check for
            opset compatibility.
        check_custom_domain: If True, the function will check all domains. Otherwise
            only check built-in domains.
        check_external_data_files: If False, the function does not access external
            data files. External data references are still validated from the
            model alone: each externally stored tensor has a location that is a
            relative path naming a file inside the model directory, offset and
            length are non-negative integers, an explicit length is large
            enough for the tensor's shape and type, and the data they describe
            fits in a file of the largest possible size. Whether the files
            exist, are regular files and hold that data is not checked. Use this
            with a model path to check a model whose external data is not
            available; a model checked in memory cannot have its external data
            locations resolved in either mode. The checker never reads external
            data, so for sparse indices stored externally only the type, rank
            and dimensions are checked, and that there are no more of them than
            the dense tensor has elements; with the default True, such indices
            are rejected. full_check is not affected: shape inference cannot
            read external data either, so in both modes it fails for an
            operator that needs the value of a constant input stored
            externally, such as the repeats of Tile.

    Raises:
        ValidationError: If the model is invalid. Its ``code`` attribute names the
            rule that failed, such as ``"input-not-defined"``, or is None for
            rules that have no code yet. Codes are stable across releases; messages
            are not. See ``docs/CheckerErrorCodes.md``.
    """
    # If model is a path instead of ModelProto
    if isinstance(model, (str, os.PathLike)):
        path = os.fspath(model)
        C.check_model_path(
            path,
            full_check,
            skip_opset_compatibility_check,
            check_custom_domain,
            check_external_data_files,
        )
        if os.path.getsize(path) <= MAXIMUM_PROTOBUF and _file_contains(
            path, _LINEAGE_KEY_BYTES
        ):
            _check_lineage(onnx.load_model(path, load_external_data=False))
    else:
        protobuf_string = (
            model if isinstance(model, bytes) else model.SerializeToString()
        )
        # If the protobuf is larger than 2GiB,
        # remind users should use the model path to check
        if len(protobuf_string) > MAXIMUM_PROTOBUF:
            raise ValueError(
                "This protobuf of onnx model is too large (>2GiB). Call check_model with model path instead."
            )
        C.check_model(
            protobuf_string,
            full_check,
            skip_opset_compatibility_check,
            check_custom_domain,
            check_external_data_files,
        )
        if isinstance(model, bytes):
            if _LINEAGE_KEY_BYTES in model:
                _check_lineage(onnx.ModelProto.FromString(model))
        else:
            _check_lineage(model)


# The lineage rule is checked in Python only when the serialized model contains
# the key, so models without a lineage are not parsed a second time.
_LINEAGE_KEY_BYTES = _lineage.LINEAGE_KEY.encode()
_FILE_SCAN_CHUNK_SIZE = 1 << 24


def _file_contains(path: str, needle: bytes) -> bool:
    overlap = len(needle) - 1
    with open(path, "rb") as f:
        tail = b""
        while chunk := f.read(_FILE_SCAN_CHUNK_SIZE):
            if needle in tail + chunk:
                return True
            tail = chunk[-overlap:]
    return False


def _check_lineage(model: onnx.ModelProto) -> None:
    for entry in model.metadata_props:
        if entry.key == _lineage.LINEAGE_KEY:
            try:
                _lineage.parse(entry.value)
            except ValueError as e:
                error = ValidationError(str(e))
                error.code = "metadata-lineage-invalid"
                raise error from None


ValidationError = C.ValidationError
