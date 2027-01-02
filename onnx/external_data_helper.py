# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import re
import uuid
import warnings
from itertools import chain
from typing import IO, TYPE_CHECKING

import onnx.checker as onnx_checker
import onnx.onnx_cpp2py_export.checker as c_checker
from onnx import _mapping, helper
from onnx.onnx_pb import (
    AttributeProto,
    FunctionProto,
    GraphProto,
    ModelProto,
    TensorProto,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


def _open_external_data_fd(
    base_dir: str,
    location: str,
    tensor_name: str,
    read_only: bool,
    base_dir_fd: int | None = None,
) -> int:
    """Open external data via C++ and return a CRT file descriptor.

    If ``base_dir_fd`` is given, open the file for reading relative to that
    directory descriptor instead of looking up ``base_dir`` again.
    """
    if base_dir_fd is not None:
        return c_checker._open_external_data_at(base_dir_fd, location, tensor_name)
    return c_checker._open_external_data(base_dir, location, tensor_name, read_only)


# Security: 3-layer defense against malicious external_data entries (GHSA-538c-55jv-c5g9)
#
# Layer 1 (here) — Attribute whitelist: Only spec-defined keys are accepted.
#   Unknown keys are warned and ignored, preventing arbitrary attribute injection (CWE-915).
#
# Layer 2 (ExternalDataInfo.__init__) — Bounds validation: offset and length must be
#   non-negative integers. Catches invalid values at parse time (CWE-400).
#
# Layer 3 (load_external_data_for_tensor) — File-size validation: offset and length are
#   checked against actual file size before reading. This is the critical safety net that
#   prevents memory exhaustion regardless of how the model was constructed (CWE-400).
#
# 'basepath' is included because set_external_data() and model_container
# write it to protobuf entries; it must survive save/load round-trips.
_ALLOWED_EXTERNAL_DATA_KEYS = frozenset(
    {"location", "offset", "length", "checksum", "basepath"}
)
_SORTED_ALLOWED_KEYS = sorted(_ALLOWED_EXTERNAL_DATA_KEYS)
_MAX_UNKNOWN_KEYS_IN_WARNING = 10
_MAX_KEY_DISPLAY_LENGTH = 100

# Largest alignment boundary offsets may use; see `ExternalData.md`
_MAX_EXTERNAL_DATA_PADDING = 64 * 1024


class ExternalDataInfo:
    def __init__(self, tensor: TensorProto) -> None:
        self.location = ""
        self.offset = None
        self.length = None
        self.checksum = None
        self.basepath = ""

        unknown_keys: set[str] = set()
        unknown_key_count = 0
        for entry in tensor.external_data:
            # Layer 1: reject unknown keys (CWE-915 defense-in-depth)
            if entry.key in _ALLOWED_EXTERNAL_DATA_KEYS:
                setattr(self, entry.key, entry.value)
            else:
                unknown_key_count += 1
                if len(unknown_keys) < _MAX_UNKNOWN_KEYS_IN_WARNING:
                    truncated = entry.key[:_MAX_KEY_DISPLAY_LENGTH]
                    if len(entry.key) > _MAX_KEY_DISPLAY_LENGTH:
                        truncated += "..."
                    unknown_keys.add(truncated)

        if unknown_keys:
            shown = sorted(unknown_keys)
            extra = unknown_key_count - len(shown)
            key_list = repr(shown)
            if extra > 0:
                key_list += f" and {extra} more"
            warnings.warn(
                f"Ignoring unknown external data key(s) {key_list} "
                f"for tensor {tensor.name!r}. "
                f"Allowed keys: {_SORTED_ALLOWED_KEYS}",
                stacklevel=2,
            )

        if self.offset is not None:
            self.offset = int(self.offset)
            if self.offset < 0:
                raise ValueError(
                    f"External data offset must be non-negative, got {self.offset} "
                    f"for tensor {tensor.name!r}"
                )

        if self.length is not None:
            self.length = int(self.length)
            if self.length < 0:
                raise ValueError(
                    f"External data length must be non-negative, got {self.length} "
                    f"for tensor {tensor.name!r}"
                )


def _open_directory_for_lookup(base_dir: str) -> int | None:
    """Open a directory only to look up files in it.

    O_PATH and O_SEARCH do not require read permission on the directory. Returns
    None if the platform has neither and the directory is not readable. Callers
    then look up the paths instead.
    """
    flags = (
        getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY))
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        return os.open(base_dir, flags)
    except PermissionError:
        return None


def _validate_external_data_file_bounds(
    data_file: IO[bytes],
    info: ExternalDataInfo,
    tensor_name: str,
) -> bytes:
    """Validate offset/length against actual file size and read data.

    Layer 3 defense-in-depth (CWE-400): prevents memory exhaustion even if the
    model was crafted via direct protobuf APIs that bypass Python parsing.

    Returns the raw bytes read from the file.
    """
    file_size = os.fstat(data_file.fileno()).st_size

    if info.offset is not None:
        if info.offset > file_size:
            raise ValueError(
                f"External data offset ({info.offset}) exceeds file size "
                f"({file_size}) for tensor {tensor_name!r}"
            )
        data_file.seek(info.offset)

    if info.length is not None:
        read_start = info.offset if info.offset is not None else 0
        available = file_size - read_start
        if info.length > available:
            raise ValueError(
                f"External data length ({info.length}) exceeds available data "
                f"({available} bytes from offset {read_start}) "
                f"for tensor {tensor_name!r}"
            )
        return data_file.read(info.length)
    return data_file.read()


def _read_external_data_bytes(
    tensor: TensorProto, base_dir: str, base_dir_fd: int | None = None
) -> bytes:
    """Reads and returns the raw bytes stored in the external file for tensor.

    Unlike load_external_data_for_tensor, this does not mutate tensor: the
    tensor's data_location and external_data fields are left untouched, so
    the tensor still faithfully describes where its data lives on disk.

    Arguments:
        tensor: a TensorProto object.
        base_dir: directory that contains the external data.
        base_dir_fd: descriptor of the directory pinned when the model was opened.

    Returns:
        The raw bytes read from the external data file.
    """
    info = ExternalDataInfo(tensor)
    fd = _open_external_data_fd(base_dir, info.location, tensor.name, True, base_dir_fd)
    with os.fdopen(fd, "rb") as data_file:
        return _validate_external_data_file_bounds(data_file, info, tensor.name)


def load_external_data_for_tensor(
    tensor: TensorProto, base_dir: str, *, _base_dir_fd: int | None = None
) -> None:
    """Loads data from an external file for tensor and converts it to an in-memory tensor.
    Ideally TensorProto should not hold any raw data but if it does it will be ignored.

    After this call, tensor.raw_data holds the loaded bytes and tensor no longer
    describes external data: data_location is reset to DEFAULT and external_data is
    cleared. If the data is too short for a fixed-width tensor, a ValueError
    is raised before the tensor is modified.

    Arguments:
        tensor: a TensorProto object.
        base_dir: directory that contains the external data.
    """
    data = _read_external_data_bytes(tensor, base_dir, _base_dir_fd)
    dtype = _mapping.TENSOR_TYPE_MAP.get(tensor.data_type)
    if dtype is not None and tensor.data_type != TensorProto.STRING:
        required = helper._raw_data_size(tensor, dtype.np_dtype)
        if len(data) < required:
            raise ValueError(
                f"External data for tensor {tensor.name!r} is too small: "
                f"expected at least {required} bytes, got {len(data)}"
            )
    tensor.raw_data = data
    tensor.data_location = TensorProto.DEFAULT
    del tensor.external_data[:]


def load_external_data_for_model(
    model: ModelProto, base_dir: str, *, _base_dir_fd: int | None = None
) -> None:
    """Loads external tensors into model

    Arguments:
        model: ModelProto to load external data to
        base_dir: directory that contains external data
    """
    for tensor in _get_all_tensors(model, include_sparse_values=True):
        if uses_external_data(tensor):
            load_external_data_for_tensor(tensor, base_dir, _base_dir_fd=_base_dir_fd)


def set_external_data(
    tensor: TensorProto,
    location: str,
    offset: int | None = None,
    length: int | None = None,
    checksum: str | None = None,
    basepath: str | None = None,
) -> None:
    if not tensor.HasField("raw_data"):
        raise ValueError(
            f"Tensor {tensor.name} does not have raw_data field. Cannot set external data for this tensor."
        )

    _set_external_data(tensor, location, offset, length, checksum, basepath)


def _set_external_data(
    tensor: TensorProto,
    location: str,
    offset: int | None = None,
    length: int | None = None,
    checksum: str | None = None,
    basepath: str | None = None,
) -> None:
    del tensor.external_data[:]
    tensor.data_location = TensorProto.EXTERNAL
    for k, v in {
        "location": location,
        "offset": int(offset) if offset is not None else None,
        "length": int(length) if length is not None else None,
        "checksum": checksum,
        "basepath": basepath,
    }.items():
        if v is not None:
            entry = tensor.external_data.add()
            entry.key = k
            entry.value = str(v)


def convert_model_to_external_data(
    model: ModelProto,
    all_tensors_to_one_file: bool = True,
    location: str | None = None,
    size_threshold: int = 1024,
    convert_attribute: bool = False,
) -> None:
    """Call to set all tensors with raw data as external data. This call should precede 'save_model'.
    'save_model' saves all the tensors data as external data after calling this function.

    Arguments:
        model (ModelProto): Model to be converted.
        all_tensors_to_one_file (bool): If true, save all tensors to one external file specified by location.
            If false, save each tensor to a file named with the tensor name.
        location: specify the external file relative to the model that all tensors to save to.
            Path is relative to the model path.
            If not specified, will use the model name.
        size_threshold: Threshold for size of data. Only when tensor's data is >= the size_threshold
            it will be converted to external data. To convert every tensor with raw data to external data set size_threshold=0.
        convert_attribute (bool): If true, convert all tensors to external data
                       If false, convert only non-attribute tensors to external data

    Raise:
        ValueError: If location is not a relative path.
        FileExistsError: If a file already exists in location.
    """
    tensors = _get_initializer_tensors(model)
    if convert_attribute:
        tensors = _get_all_tensors(model)

    if all_tensors_to_one_file:
        file_name = str(uuid.uuid1()) + ".data"
        if location:
            if os.path.isabs(location):
                raise ValueError(
                    "location must be a relative path that is relative to the model path."
                )
            if os.path.exists(location):
                raise FileExistsError(f"External data file exists in {location}.")
            file_name = location
        for tensor in tensors:
            if tensor.HasField("raw_data") and len(tensor.raw_data) >= size_threshold:
                set_external_data(tensor, file_name)
    else:
        for tensor in tensors:
            if tensor.HasField("raw_data") and len(tensor.raw_data) >= size_threshold:
                tensor_location = tensor.name
                if not _is_valid_filename(tensor_location):
                    tensor_location = str(uuid.uuid1())
                set_external_data(tensor, tensor_location)


def convert_model_from_external_data(model: ModelProto) -> None:
    """Call to set all tensors which use external data as embedded data.
    save_model saves all the tensors data as embedded data after
    calling this function.

    Arguments:
        model (ModelProto): Model to be converted.
    """
    for tensor in _get_all_tensors(model):
        if uses_external_data(tensor):
            if not tensor.HasField("raw_data"):
                raise ValueError("raw_data field doesn't exist.")
            del tensor.external_data[:]
            tensor.data_location = TensorProto.DEFAULT


def save_external_data(tensor: TensorProto, base_path: str) -> None:
    """Writes tensor data to an external file according to information in the `external_data` field.
    The function checks the external is a valid name and located in folder `base_path`.

    Arguments:
        tensor (TensorProto): Tensor object to be serialized
        base_path: System path of a folder where tensor data is to be stored

    Raises:
        ValueError: If the external file is invalid.
    """
    if not tensor.HasField("raw_data"):
        raise onnx_checker.ValidationError("raw_data field doesn't exist.")

    _write_external_data(tensor, base_path, tensor.raw_data)


def _write_external_data(tensor: TensorProto, base_path: str, data: bytes) -> None:
    """Write an existing byte buffer using a tensor's external-data metadata."""
    info = ExternalDataInfo(tensor)
    with _open_external_data_file_for_write(
        base_path, info.location, tensor.name
    ) as data_file:
        _write_external_data_to_file(tensor, data_file, data)


def _open_external_data_file_for_write(
    base_path: str,
    location: str,
    tensor_name: str,
    *,
    truncate: bool = False,
) -> IO[bytes]:
    """Open an external-data file for writing and optionally truncate it safely.

    Truncation deliberately happens only after ``_open_external_data_fd`` has
    validated containment, rejected links, and verified the opened file. Using
    ``open(..., "wb")`` or an ``O_TRUNC`` flag would modify the target before
    those post-open checks could reject it.
    """
    fd = _open_external_data_fd(base_path, location, tensor_name, False)
    data_file = os.fdopen(fd, "r+b")
    if truncate:
        try:
            data_file.seek(0)
            data_file.truncate()
        except BaseException:
            data_file.close()
            raise
    return data_file


def _write_external_data_to_file(
    tensor: TensorProto, data_file: IO[bytes], data: bytes
) -> None:
    """Append a byte buffer to an already validated external-data file."""
    info = ExternalDataInfo(tensor)
    data_file.seek(0, 2)
    if info.offset is not None:
        # A tensor is written at the end of the file, optionally bumped forward by
        # an alignment gap. The gap only aligns tensors that share a file, so it is
        # always under one boundary. An offset before the end would overwrite data
        # already in the file; one far past it would pad with an unbounded, untrusted
        # amount of zeros. Reject both instead of writing.
        file_size = data_file.tell()
        padding = info.offset - file_size
        if not 0 <= padding <= _MAX_EXTERNAL_DATA_PADDING:
            raise onnx_checker.ValidationError(
                f"External data offset ({info.offset}) for tensor {tensor.name!r} "
                f"must be between the current file size ({file_size}) and "
                f"{file_size + _MAX_EXTERNAL_DATA_PADDING}."
            )
        if padding > 0:
            data_file.write(b"\0" * padding)

        data_file.seek(info.offset)
    offset = data_file.tell()
    data_file.write(data)
    _set_external_data(tensor, info.location, offset, data_file.tell() - offset)


def _get_all_tensors(
    onnx_model_proto: ModelProto, *, include_sparse_values: bool = False
) -> Iterable[TensorProto]:
    """Scan an ONNX model for all tensors and return as an iterator."""
    return chain(
        _get_initializer_tensors(
            onnx_model_proto, include_sparse_values=include_sparse_values
        ),
        _get_attribute_tensors(onnx_model_proto),
    )


def _recursive_attribute_processor(
    attribute: AttributeProto, func: Callable[[GraphProto], Iterable[TensorProto]]
) -> Iterable[TensorProto]:
    """Create an iterator through processing ONNX model attributes with functor."""
    if attribute.type == AttributeProto.GRAPH:
        yield from func(attribute.g)
    if attribute.type == AttributeProto.GRAPHS:
        for graph in attribute.graphs:
            yield from func(graph)


def _get_initializer_tensors_from_graph(
    graph_or_function: GraphProto | FunctionProto,
    /,
    *,
    include_sparse_values: bool = False,
) -> Iterable[TensorProto]:
    """Create an iterator of initializer tensors from an ONNX model graph/function."""
    # A function has no initializers of its own, but its subgraphs may have some.
    if isinstance(graph_or_function, GraphProto):
        yield from graph_or_function.initializer
        if include_sparse_values:
            for sparse in graph_or_function.sparse_initializer:
                yield sparse.values
    for node in graph_or_function.node:
        for attribute in node.attribute:
            yield from _recursive_attribute_processor(
                attribute,
                lambda graph: _get_initializer_tensors_from_graph(
                    graph, include_sparse_values=include_sparse_values
                ),
            )


def _get_initializer_tensors(
    onnx_model_proto: ModelProto, *, include_sparse_values: bool = False
) -> Iterable[TensorProto]:
    """Create an iterator of initializer tensors from ONNX model."""
    yield from _get_initializer_tensors_from_graph(
        onnx_model_proto.graph, include_sparse_values=include_sparse_values
    )
    for function in onnx_model_proto.functions:
        yield from _get_initializer_tensors_from_graph(
            function, include_sparse_values=include_sparse_values
        )


def _get_attribute_tensors_from_graph(
    graph_or_function: GraphProto | FunctionProto, /
) -> Iterable[TensorProto]:
    """Create an iterator of tensors from node attributes of an ONNX model graph/function."""
    for node in graph_or_function.node:
        for attribute in node.attribute:
            if attribute.HasField("t"):
                yield attribute.t
            yield from attribute.tensors
            yield from _recursive_attribute_processor(
                attribute, _get_attribute_tensors_from_graph
            )


def _get_attribute_tensors(onnx_model_proto: ModelProto) -> Iterable[TensorProto]:
    """Create an iterator of tensors from node attributes of an ONNX model."""
    yield from _get_attribute_tensors_from_graph(onnx_model_proto.graph)
    for function in onnx_model_proto.functions:
        yield from _get_attribute_tensors_from_graph(function)


# Names that Windows opens as a device, depending on its version also with an
# extension.
_WINDOWS_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {
        f"{port}{number}"
        for port in ("COM", "LPT")
        for number in "123456789\u00b9\u00b2\u00b3"
    }
)


def _is_valid_filename(filename: str) -> bool:
    """Utility to check whether the provided filename is valid.

    The result is the same on every platform, so that a saved model can also be
    loaded on Windows.
    """
    if not re.match('^[^<>:;,?"*|/]+$', filename):
        return False
    # Windows removes a dot or space at the end of a name.
    if filename.endswith((".", " ")):
        return False
    stem = filename.split(".", maxsplit=1)[0].rstrip(" ")
    return stem.upper() not in _WINDOWS_DEVICE_NAMES


def uses_external_data(tensor: TensorProto) -> bool:
    """Returns true if the tensor stores data in an external location."""
    return bool(
        tensor.HasField("data_location")
        and tensor.data_location == TensorProto.EXTERNAL
    )


def remove_external_data_field(tensor: TensorProto, field_key: str) -> None:
    """Removes a field from a Tensor's external_data key-value store.

    Every entry with the given key is removed. Modifies tensor object in place.

    Arguments:
        tensor (TensorProto): Tensor object from which value will be removed
        field_key (string): The key of the field to be removed
    """
    # Walk backwards so deleting an entry does not shift the ones still to visit.
    for i in reversed(range(len(tensor.external_data))):
        if tensor.external_data[i].key == field_key:
            del tensor.external_data[i]


def write_external_data_tensors(model: ModelProto, filepath: str) -> ModelProto:
    """Serializes data for all the tensors which have data location set to TensorProto.External.

    Note: This function also strips basepath information from all tensors' external_data fields.

    Arguments:
        model (ModelProto): Model object which is the source of tensors to serialize.
        filepath: System path to the directory which should be treated as base path for external data.

    Returns:
        ModelProto: The modified model object.
    """
    # Writing to external data happens in 2 passes:
    # 1. Tensors with raw data which pass the necessary conditions (size threshold etc) are marked for serialization
    # 2. The raw data in these tensors is serialized to a file
    # Thus serialize only if tensor has raw data and it was marked for serialization
    tensors_to_write = [
        tensor
        for tensor in _get_all_tensors(model)
        if uses_external_data(tensor) and tensor.HasField("raw_data")
    ]
    # save_external_data() appends each tensor to the end of its external data
    # file and validates that any pre-assigned offset lands there. Sort by that
    # offset (per destination file) so tensors are written in the order their
    # offsets imply, regardless of their order in the graph; tensors without a
    # pre-assigned offset keep their relative order and are written last.
    infos = {id(tensor): ExternalDataInfo(tensor) for tensor in tensors_to_write}
    tensors_to_write.sort(
        key=lambda tensor: (
            infos[id(tensor)].location,
            infos[id(tensor)].offset is None,
            infos[id(tensor)].offset or 0,
        )
    )
    for tensor in tensors_to_write:
        save_external_data(tensor, filepath)
        tensor.ClearField("raw_data")

    return model
