# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import re
import unicodedata
import uuid
import warnings
from itertools import chain
from typing import IO, TYPE_CHECKING, Self

import onnx.checker as onnx_checker
import onnx.onnx_cpp2py_export.checker as c_checker
from onnx.onnx_pb import (
    AttributeProto,
    FunctionProto,
    GraphProto,
    ModelProto,
    TensorProto,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


_ExternalDataContext = c_checker._ExternalDataContext


def _open_external_data_fd(
    base_dir: str,
    location: str,
    tensor_name: str,
    read_only: bool,
    *,
    context: _ExternalDataContext | None = None,
) -> int:
    """Open external data via C++ and return a CRT file descriptor."""
    if context is None:
        context = _ExternalDataContext(base_dir)
    return context.open(location, tensor_name, read_only)


def _fdopen(fd: int, mode: str) -> IO[bytes]:
    """Wrap a descriptor in a file object, closing the descriptor if that fails."""
    try:
        return os.fdopen(fd, mode)
    except BaseException:
        os.close(fd)
        raise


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
    tensor: TensorProto,
    base_dir: str,
    *,
    context: _ExternalDataContext | None = None,
) -> bytes:
    """Reads and returns the raw bytes stored in the external file for tensor.

    Unlike load_external_data_for_tensor, this does not mutate tensor: the
    tensor's data_location and external_data fields are left untouched, so
    the tensor still faithfully describes where its data lives on disk.

    Arguments:
        tensor: a TensorProto object.
        base_dir: directory that contains the external data.
        context: optional pinned directory authority shared by a model-level operation.

    Returns:
        The raw bytes read from the external data file.
    """
    info = ExternalDataInfo(tensor)
    if context is None:
        context = _ExternalDataContext(base_dir)
    fd = _open_external_data_fd(
        base_dir, info.location, tensor.name, True, context=context
    )
    with _fdopen(fd, "rb") as data_file:
        if info.checksum is not None:
            _verify_external_data_checksum(
                data_file, info.location, info.checksum, tensor.name, context
            )
        return _validate_external_data_file_bounds(data_file, info, tensor.name)


_CHECKSUM_ERROR_CODES = frozenset(
    {"external-data-entry-invalid", "external-data-checksum-mismatch"}
)


def _verify_external_data_checksum(
    data_file: IO[bytes],
    location: str,
    checksum: str,
    tensor_name: str,
    context: _ExternalDataContext,
) -> None:
    """Warn when the declared checksum is malformed or does not match the file.

    Loaders used to ignore the checksum key, so a bad checksum only warns here
    and the data is still loaded. onnx.checker.check_model rejects it.
    """
    try:
        context.verify_checksum(data_file.fileno(), location, tensor_name, checksum)
    except c_checker.ValidationError as error:
        if error.code not in _CHECKSUM_ERROR_CODES:
            raise
        warnings.warn(
            f"Ignoring external data checksum: {error}",
            stacklevel=2,
        )


def load_external_data_for_tensor(tensor: TensorProto, base_dir: str) -> None:
    """Loads data from an external file for tensor and converts it to an in-memory tensor.
    Ideally TensorProto should not hold any raw data but if it does it will be ignored.

    After this call, tensor.raw_data holds the loaded bytes and tensor no longer
    describes external data: data_location is reset to DEFAULT and external_data is
    cleared.

    Arguments:
        tensor: a TensorProto object.
        base_dir: directory that contains the external data.
    """
    tensor.raw_data = _read_external_data_bytes(tensor, base_dir)
    tensor.data_location = TensorProto.DEFAULT
    del tensor.external_data[:]


def load_external_data_for_model(model: ModelProto, base_dir: str) -> None:
    """Loads external tensors into model

    Arguments:
        model: ModelProto to load external data to
        base_dir: directory that contains external data
    """
    _load_external_data_for_model(model, base_dir)


def _load_external_data_for_model(
    model: ModelProto,
    base_dir: str,
    *,
    _context: _ExternalDataContext | None = None,
) -> None:
    """Loads external tensors into model

    Arguments:
        model: ModelProto to load external data to
        base_dir: directory that contains external data
    """
    context = _context
    for tensor in _get_all_tensors(model):
        if uses_external_data(tensor):
            if context is None:
                context = _ExternalDataContext(base_dir)
            tensor.raw_data = _read_external_data_bytes(
                tensor, base_dir, context=context
            )
            tensor.data_location = TensorProto.DEFAULT
            del tensor.external_data[:]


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
            A file that already exists at this location is replaced when the
            model is saved.
        size_threshold: Threshold for size of data. Only when tensor's data is >= the size_threshold
            it will be converted to external data. To convert every tensor with raw data to external data set size_threshold=0.
        convert_attribute (bool): If true, convert all tensors to external data
                       If false, convert only non-attribute tensors to external data

    Raise:
        ValueError: If location is not a relative path or contains ':'.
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
            if ":" in location:
                # Same rule as the native location check: on Windows, ':' names a
                # drive or an NTFS alternate data stream.
                raise ValueError(f"location must not contain ':', got {location!r}.")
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

    The data is appended to the file (or written at the tensor's ``offset``, which
    must not lie before the end of the file). Unlike :func:`write_external_data_tensors`
    and :func:`onnx.save_model`, which replace the previous contents of the files
    they write, this low-level function never truncates the file.

    Arguments:
        tensor (TensorProto): Tensor object to be serialized
        base_path: System path of a folder where tensor data is to be stored

    Raises:
        ValueError: If the external file is invalid.
    """
    if not tensor.HasField("raw_data"):
        raise onnx_checker.ValidationError("raw_data field doesn't exist.")

    _write_external_data(tensor, base_path, tensor.raw_data)


def _write_external_data(
    tensor: TensorProto,
    base_path: str,
    data: bytes,
    *,
    context: _ExternalDataContext | None = None,
) -> None:
    """Write an existing byte buffer using a tensor's external-data metadata."""
    info = ExternalDataInfo(tensor)
    with _open_external_data_file_for_write(
        base_path, info.location, tensor.name, context=context
    ) as data_file:
        _write_external_data_to_file(tensor, data_file, data)


def _open_external_data_file_for_write(
    base_path: str,
    location: str,
    tensor_name: str,
    *,
    truncate: bool = False,
    context: _ExternalDataContext | None = None,
) -> IO[bytes]:
    """Open an external-data file for writing and optionally truncate it safely.

    Truncation deliberately happens only after ``_open_external_data_fd`` has
    validated containment, rejected links, and verified the opened file. Using
    ``open(..., "wb")`` or an ``O_TRUNC`` flag would modify the target before
    those post-open checks could reject it.
    """
    fd = _open_external_data_fd(
        base_path, location, tensor_name, False, context=context
    )
    data_file = _fdopen(fd, "r+b")
    if truncate:
        try:
            data_file.seek(0)
            data_file.truncate()
        except BaseException:
            data_file.close()
            raise
    return data_file


class _ModelFileWriter:
    """Pin an existing output, deferring creation and truncation until write.

    Both model save APIs use this lifecycle so serialization failures preserve
    the destination. A missing output is created exclusively within the pinned
    directory; a file that appears during serialization must not be overwritten.
    Use as a context manager to close the descriptor on every exit path.
    """

    def __init__(self, context: _ExternalDataContext, location: str) -> None:
        self._context = context
        self._location = location
        self._file: IO[bytes] | None = None
        try:
            fd = context.open_existing_model_file_for_write(location)
        except onnx_checker.ValidationError as error:
            if error.code != "external-data-file-missing":
                raise
        else:
            self._file = self._open_stream(fd)

    @staticmethod
    def _open_stream(fd: int) -> IO[bytes]:
        return _fdopen(fd, "wb")

    @property
    def identity(self) -> tuple[int, int] | None:
        """The identity of the existing output, or None if it does not exist yet."""
        return None if self._file is None else _file_identity(self._file)

    def write(self, serialized: bytes) -> None:
        if self._file is None:
            self._file = self._open_stream(
                self._context.create_model_file(self._location)
            )
        self._file.seek(0)
        self._file.truncate()
        self._file.write(serialized)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _write_external_data_to_file(
    tensor: TensorProto, data_file: IO[bytes], data: bytes
) -> None:
    """Append a byte buffer to an already validated external-data file."""
    info = ExternalDataInfo(tensor)
    offset, length = _append_external_data(tensor.name, info, data_file, data)
    _set_external_data(tensor, info.location, offset, length)


def _append_external_data(
    tensor_name: str, info: ExternalDataInfo, data_file: IO[bytes], data: bytes
) -> tuple[int, int]:
    """Append a byte buffer to an already validated external-data file.

    Returns the offset and length of the written data; the tensor is not changed.
    """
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
                f"External data offset ({info.offset}) for tensor {tensor_name!r} "
                f"must be between the current file size ({file_size}) and "
                f"{file_size + _MAX_EXTERNAL_DATA_PADDING}."
            )
        if padding > 0:
            data_file.write(b"\0" * padding)

        data_file.seek(info.offset)
    offset = data_file.tell()
    data_file.write(data)
    return offset, data_file.tell() - offset


def _snapshot_tensor_data_locations(model: ModelProto) -> Callable[[], None]:
    """Record where the in-memory tensors of a model store their data.

    Returns a function that restores ``data_location`` and ``external_data`` of
    those tensors, to undo :func:`convert_model_to_external_data` after a failed
    save. Tensor data itself is not copied.
    """
    saved = [
        (
            tensor,
            tensor.data_location if tensor.HasField("data_location") else None,
            [(entry.key, entry.value) for entry in tensor.external_data],
        )
        for tensor in _get_all_tensors(model)
        if tensor.HasField("raw_data")
    ]

    def restore() -> None:
        for tensor, data_location, entries in saved:
            if data_location is None:
                tensor.ClearField("data_location")
            else:
                tensor.data_location = data_location
            del tensor.external_data[:]
            for key, value in entries:
                entry = tensor.external_data.add()
                entry.key = key
                entry.value = value

    return restore


def _file_identity(data_file: IO[bytes]) -> tuple[int, int]:
    file_stat = os.fstat(data_file.fileno())
    return file_stat.st_dev, file_stat.st_ino


def _unloaded_sidecar_files(
    model: ModelProto, context: _ExternalDataContext
) -> dict[tuple[int, int], str]:
    """Identify the existing files that tensors without loaded data refer to.

    Maps each file's identity to the name of one such tensor. A location that
    cannot be opened (missing or invalid) maps to no file a save could write.
    """
    referenced: dict[tuple[int, int], str] = {}
    locations: set[str] = set()
    for tensor in _get_all_tensors(model):
        if not uses_external_data(tensor) or tensor.HasField("raw_data"):
            continue
        location = next(
            (entry.value for entry in tensor.external_data if entry.key == "location"),
            "",
        )
        if location in locations:
            continue
        locations.add(location)
        try:
            fd = context.open(location, tensor.name, True)
        except c_checker.ValidationError:
            continue
        with _fdopen(fd, "rb") as data_file:
            referenced.setdefault(_file_identity(data_file), tensor.name)
    return referenced


def _check_sidecar_not_referenced(
    data_file: IO[bytes], location: str, referenced: dict[tuple[int, int], str]
) -> None:
    tensor_name = referenced.get(_file_identity(data_file))
    if tensor_name is not None:
        raise onnx_checker.ValidationError(
            f"Cannot save external data to {location!r}: the data of tensor "
            f"{tensor_name!r} is not loaded and is stored in that file, which the "
            "save would overwrite. Load the external data first, for example with "
            "onnx.load_external_data_for_model(), or save to a different location."
        )


def _names_model_file(location: str, model_filename: str) -> bool:
    """Whether a location names a model file in the same directory by name.

    Used when the model file does not exist yet, so there is no file identity
    to compare. Case and Unicode normalization form are ignored, as Windows and
    common macOS file systems ignore them; on a case-sensitive file system this
    also rejects a location that differs from the model file only in case.
    """

    def key(name: str) -> str:
        return unicodedata.normalize("NFC", name).casefold()

    return key(os.path.normpath(location)) == key(model_filename)


def _check_external_data_not_in_model_file(
    model: ModelProto,
    context: _ExternalDataContext,
    model_filename: str,
    model_identity: tuple[int, int] | None,
) -> None:
    """Fail if a tensor's external data location is the model file itself.

    Writing that tensor and writing the model would overwrite each other, and a
    tensor whose data is not loaded would lose it when the model is written. An
    existing model file is compared by identity with each location that can be
    opened, which covers every spelling of its name. A model file that does not
    exist yet is compared by name. Hard links are rejected when the sidecars
    are opened.
    """
    locations: set[str] = set()
    for tensor in _get_all_tensors(model):
        if not uses_external_data(tensor):
            continue
        location = next(
            (entry.value for entry in tensor.external_data if entry.key == "location"),
            "",
        )
        if location in locations:
            continue
        locations.add(location)
        if model_identity is None:
            same_file = _names_model_file(location, model_filename)
        else:
            try:
                fd = context.open(location, tensor.name, True)
            except c_checker.ValidationError:
                # A missing or invalid location is not the existing model file.
                continue
            with _fdopen(fd, "rb") as data_file:
                same_file = _file_identity(data_file) == model_identity
        if same_file:
            raise onnx_checker.ValidationError(
                f"Cannot save the model to {model_filename!r}: the external data "
                f"of tensor {tensor.name!r} is stored at {location!r}, which is "
                "the model file itself, so writing one would overwrite the other. "
                "Use a different location for the external data."
            )


def _get_all_tensors(onnx_model_proto: ModelProto) -> Iterable[TensorProto]:
    """Scan an ONNX model for all tensors and return as an iterator."""
    return chain(
        _get_initializer_tensors(onnx_model_proto),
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


def _get_initializer_tensors_from_graph(graph: GraphProto, /) -> Iterable[TensorProto]:
    """Create an iterator of initializer tensors from ONNX model graph."""
    yield from graph.initializer
    for node in graph.node:
        for attribute in node.attribute:
            yield from _recursive_attribute_processor(
                attribute, _get_initializer_tensors_from_graph
            )


def _get_initializer_tensors(onnx_model_proto: ModelProto) -> Iterable[TensorProto]:
    """Create an iterator of initializer tensors from ONNX model."""
    yield from _get_initializer_tensors_from_graph(onnx_model_proto.graph)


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


def _is_valid_filename(filename: str) -> bool:
    """Utility to check whether the provided filename is valid."""
    exp = re.compile('^[^<>:;,?"*|/]+$')
    match = exp.match(filename)
    return bool(match)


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
    return _write_external_data_tensors(model, filepath)


def _write_external_data_tensors(
    model: ModelProto,
    filepath: str,
    *,
    _context: _ExternalDataContext | None = None,
) -> ModelProto:
    """Write a model's sidecars through one shared directory context.

    One call is one save: each file it writes is truncated the first time the
    call opens it, and later tensors of the same call append to it. Saving a
    model again over the same files therefore replaces their contents instead of
    appending to them. Files are told apart by identity, so two spellings of one
    location share one truncation.

    A tensor whose data is not loaded (external data without ``raw_data``) keeps
    referring to its file. If that is a file the call would truncate, the call
    fails before any file is changed. Tensors are updated only after all data
    has been written, so a failed call leaves the model unchanged.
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
    if not tensors_to_write:
        return model
    context = _context if _context is not None else _ExternalDataContext(filepath)
    referenced = _unloaded_sidecar_files(model, context)
    # Open every destination before truncating any of them, so that a file that
    # holds data not loaded into the model fails the save before anything changes.
    first_tensor_names: dict[str, str] = {}
    for tensor in tensors_to_write:
        first_tensor_names.setdefault(infos[id(tensor)].location, tensor.name)
    for location, tensor_name in first_tensor_names.items():
        with _open_external_data_file_for_write(
            filepath, location, tensor_name, context=context
        ) as probe:
            _check_sidecar_not_referenced(probe, location, referenced)

    truncated: set[tuple[int, int]] = set()
    written: list[tuple[TensorProto, str, int, int]] = []
    data_file: IO[bytes] | None = None
    current_location: str | None = None
    try:
        for tensor in tensors_to_write:
            info = infos[id(tensor)]
            if data_file is None or info.location != current_location:
                if data_file is not None:
                    data_file.close()
                    data_file = None
                data_file = _open_external_data_file_for_write(
                    filepath, info.location, tensor.name, context=context
                )
                current_location = info.location
                # The file was checked above; check again in case it was replaced.
                _check_sidecar_not_referenced(data_file, info.location, referenced)
                file_id = _file_identity(data_file)
                if file_id not in truncated:
                    # Truncate through the validated descriptor, never by path.
                    data_file.seek(0)
                    data_file.truncate()
                    truncated.add(file_id)
            offset, length = _append_external_data(
                tensor.name, info, data_file, tensor.raw_data
            )
            written.append((tensor, info.location, offset, length))
    finally:
        if data_file is not None:
            data_file.close()

    for tensor, location, offset, length in written:
        _set_external_data(tensor, location, offset, length)
        tensor.ClearField("raw_data")
    return model
