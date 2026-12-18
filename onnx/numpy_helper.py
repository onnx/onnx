# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import ml_dtypes
import numpy as np
import numpy.typing as npt

import onnx.external_data_helper
from onnx import helper

if TYPE_CHECKING:
    from collections.abc import Sequence


def to_float8e8m0(
    x: np.ndarray,
    saturate: bool = True,
    round_mode: str = "up",
) -> np.ndarray:
    """Convert a float32 or float64 NumPy array to float8e8m0 representation.
    Inputs with other dtypes are cast to float32 first.

    Args:
        x: Input array to convert.
        saturate: Whether to saturate at max/min float8e8m0 value.
        round_mode: "nearest", "up", or "down".

    Returns:
        np.ndarray: Array of ml_dtypes.float8_e8m0fnu values.
    """
    array = np.asarray(x)
    if array.dtype.kind != "f" or array.dtype.itemsize not in (4, 8):
        array = array.astype(np.float32)

    magnitude = np.abs(array)
    significand, binary_exponent = np.frexp(magnitude)
    exponent = binary_exponent.astype(np.int16) - 1
    exact_power_significand = 0.5
    nearest_rounding_threshold = 0.75
    min_exponent = -127
    max_exponent = 127

    if round_mode == "nearest":
        exponent += (significand >= nearest_rounding_threshold).astype(np.int16)
    elif round_mode == "up":
        exponent += (significand > exact_power_significand).astype(np.int16)
    elif round_mode != "down":
        raise ValueError(f"Unsupported rounding mode: {round_mode}")

    exponent = np.where(magnitude == 0, min_exponent, exponent)
    exponent = np.maximum(exponent, min_exponent)
    if saturate:
        exponent = np.minimum(exponent, max_exponent)

    normal_mask = np.isfinite(magnitude) & (exponent <= max_exponent)
    output = np.where(normal_mask, exponent - min_exponent, 0xFF).astype(np.uint8)

    return output.view(ml_dtypes.float8_e8m0fnu)


def _unpack_4bit(
    data: npt.NDArray[np.uint8], dims: Sequence[int]
) -> npt.NDArray[np.uint8]:
    """Convert a packed uint4 array to unpacked uint4 array represented as uint8.

    Args:
        data: A numpy array.
        dims: The dimensions are used to reshape the unpacked buffer.

    Returns:
        A numpy array of int8/uint8 reshaped to dims.
    """
    result = np.empty([data.size * 2], dtype=data.dtype)
    array_low = data & np.uint8(0x0F)
    array_high = data & np.uint8(0xF0)
    array_high >>= np.uint8(4)
    result[0::2] = array_low
    result[1::2] = array_high
    expected_elements = math.prod(dims)
    if result.size == expected_elements + 1:
        # handle single-element padding due to odd number of elements
        result = result[:-1]
    if expected_elements > result.size:
        raise ValueError(
            f"Packed 4-bit data ({data.size} bytes, {result.size} elements unpacked) "
            f"is too small for the declared shape {list(dims)} "
            f"({expected_elements} elements required)."
        )
    result.resize(dims, refcheck=False)
    return result


def _pack_4bitx2(array: np.ndarray) -> npt.NDArray[np.uint8]:
    """Convert a numpy array to flatten, packed int4/uint4. Elements must be in the correct range."""
    # Create a 1D copy
    array_flat = array.ravel().view(np.uint8).copy()
    size = array.size
    odd_sized = size % 2 == 1
    if odd_sized:
        array_flat.resize([size + 1], refcheck=False)
    array_flat &= 0x0F
    array_flat[1::2] <<= 4
    return array_flat[0::2] | array_flat[1::2]


def _unpack_2bit(
    data: npt.NDArray[np.uint8], dims: Sequence[int]
) -> npt.NDArray[np.uint8]:
    """Convert a packed uint2 array to unpacked uint2 array represented as uint8.

    Args:
        data: A numpy array.
        dims: The dimensions are used to reshape the unpacked buffer.

    Returns:
        A numpy array of int8/uint8 reshaped to dims.
    """
    result = np.empty([data.size * 4], dtype=data.dtype)
    result[0::4] = data & 0x03
    result[1::4] = (data >> 2) & 0x03
    result[2::4] = (data >> 4) & 0x03
    result[3::4] = (data >> 6) & 0x03
    expected_elements = math.prod(dims)
    if result.size > expected_elements:
        # handle padding due to non multiple of 4 elements
        result = result[:expected_elements]
    if expected_elements > result.size:
        raise ValueError(
            f"Packed 2-bit data ({data.size} bytes, {result.size} elements unpacked) "
            f"is too small for the declared shape {list(dims)} "
            f"({expected_elements} elements required)."
        )
    result.resize(dims, refcheck=False)
    return result


def _pack_2bitx4(array: np.ndarray) -> npt.NDArray[np.uint8]:
    """Convert a numpy array to flatten, packed int2/uint2. Elements must be in the correct range."""
    # Create a 1D copy
    array_flat = array.ravel().view(np.uint8).copy()
    size = array.size
    pad_len = size % 4
    if pad_len:
        array_flat.resize([size + (4 - pad_len)], refcheck=False)
    array_flat &= 0x03
    array_flat[1::4] <<= 2
    array_flat[2::4] <<= 4
    array_flat[3::4] <<= 6
    return array_flat[0::4] | array_flat[1::4] | array_flat[2::4] | array_flat[3::4]


def _pack_6bit(values: np.ndarray) -> npt.NDArray[np.uint8]:
    """Pack a flat uint8 array of 6-bit codes 4-at-a-time into 3 bytes (LSB-first bit order)."""
    flat = values.astype(np.uint8, copy=False).ravel() & 0x3F
    n = flat.size
    packed_size = math.ceil(n * 6 / 8)
    pad = -n % 4
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    v0, v1, v2, v3 = flat[0::4], flat[1::4], flat[2::4], flat[3::4]
    packed = np.empty((v0.size, 3), dtype=np.uint8)
    packed[:, 0] = v0 | ((v1 & 0x03) << 6)
    packed[:, 1] = (v1 >> 2) | ((v2 & 0x0F) << 4)
    packed[:, 2] = (v2 >> 4) | (v3 << 2)
    return packed.reshape(-1)[:packed_size]


def _unpack_6bit(data: np.ndarray, dims: Sequence[int]) -> npt.NDArray[np.uint8]:
    """Unpack a 6-bit packed buffer (see _pack_6bit) back into a uint8 array of given dims."""
    original_size = math.prod(dims)
    num_groups = -(-original_size // 4)  # ceil division
    needed_bytes = num_groups * 3
    # _pack_6bit trims its output to this minimal size: trailing bytes beyond
    # it would only ever encode a partial final group's zero-padding bits.
    min_bytes = -(-original_size * 6 // 8)  # ceil division
    data = data.astype(np.uint8, copy=False)
    if data.size < min_bytes:
        raise ValueError(
            f"Packed 6-bit data ({data.size} bytes) is too small for the declared "
            f"shape {list(dims)} ({min_bytes} bytes required)."
        )
    # Bulk-unpack whole 3-byte groups via strided views (no copy of `data`);
    # only the possibly-incomplete final group (at most 2 missing bytes) needs
    # padding, so pad just that instead of copying the whole buffer.
    bulk_bytes = min(data.size, needed_bytes) // 3 * 3
    bulk_groups = bulk_bytes // 3
    unpacked = np.empty((num_groups, 4), dtype=np.uint8)
    b0, b1, b2 = data[0:bulk_bytes:3], data[1:bulk_bytes:3], data[2:bulk_bytes:3]
    unpacked[:bulk_groups, 0] = b0 & 0x3F
    unpacked[:bulk_groups, 1] = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
    unpacked[:bulk_groups, 2] = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
    unpacked[:bulk_groups, 3] = (b2 >> 2) & 0x3F
    if bulk_groups < num_groups:
        tail = np.zeros(3, dtype=np.uint8)
        rest = data[bulk_bytes:]
        tail[: rest.size] = rest
        t0, t1, t2 = tail
        unpacked[bulk_groups, 0] = t0 & 0x3F
        unpacked[bulk_groups, 1] = ((t0 >> 6) & 0x03) | ((t1 & 0x0F) << 2)
        unpacked[bulk_groups, 2] = ((t1 >> 4) & 0x0F) | ((t2 & 0x03) << 4)
        unpacked[bulk_groups, 3] = (t2 >> 2) & 0x3F
    return unpacked.reshape(-1)[:original_size].reshape(dims)


def _reshape_or_raise(
    array: np.ndarray, dims: Sequence[int], tensor: onnx.TensorProto
) -> np.ndarray:
    """Reshape ``array`` to ``dims``, raising a more actionable error on mismatch.

    A size mismatch here often means the bytes being parsed are not actually a
    TensorProto: protobuf does not encode message-type information, so bytes
    from a different message type (e.g. OptionalProto, SequenceProto) can be
    silently misparsed as a TensorProto instead of failing to parse.
    """
    try:
        return array.reshape(dims)
    except ValueError as e:
        raise ValueError(
            f"{e} Failed to reshape tensor '{tensor.name}'. This can happen "
            "when the parsed bytes are not actually a TensorProto; protobuf "
            "does not encode message-type information, so a different message "
            "type (e.g. OptionalProto, SequenceProto, MapProto) can be "
            "silently misparsed as one."
        ) from e


def to_array(tensor: onnx.TensorProto, base_dir: str | None = None) -> np.ndarray:  # noqa: PLR0911
    """Converts a tensor def object to a numpy array.

    This function uses ml_dtypes if the dtype is not a native numpy dtype.

    Args:
        tensor: a TensorProto object.
        base_dir: directory containing external tensor data. This must be provided
            explicitly for an external tensor. Pass an empty string to use the
            current working directory intentionally.

    Returns:
        arr: the converted array.
    """
    if tensor.HasField("segment"):
        raise ValueError("Currently not supporting loading segments.")
    if tensor.data_type == onnx.TensorProto.UNDEFINED:
        raise TypeError("The element type in the input tensor is UNDEFINED.")

    tensor_dtype = tensor.data_type
    np_dtype = helper.tensor_dtype_to_np_dtype(tensor_dtype)
    storage_np_dtype = helper.tensor_dtype_to_np_dtype(
        helper.tensor_dtype_to_storage_tensor_dtype(tensor_dtype)
    )
    storage_field = helper.tensor_dtype_to_field(tensor_dtype)
    dims = tensor.dims

    if tensor.data_type == onnx.TensorProto.STRING:
        utf8_strings = getattr(tensor, storage_field)
        ss = [s.decode("utf-8") for s in utf8_strings]
        return _reshape_or_raise(np.asarray(ss).astype(np_dtype), dims, tensor)

    # Load raw data from external tensor if it exists, without mutating the
    # input tensor: writing the data back into `tensor.raw_data` would leave
    # the tensor's data_location/external_data fields stale, corrupting a
    # subsequent save of the model.
    external_raw_data = None
    if onnx.external_data_helper.uses_external_data(tensor):
        if base_dir is None:
            raise ValueError(
                "External tensor data requires an explicit base_dir; "
                "pass an empty string to use the current working directory."
            )
        external_raw_data = onnx.external_data_helper._read_external_data_bytes(
            tensor, base_dir
        )

    if external_raw_data is not None or tensor.HasField("raw_data"):
        # Raw_bytes support: using frombuffer.
        raw_data = (
            external_raw_data if external_raw_data is not None else tensor.raw_data
        )
        if sys.byteorder == "big":
            # Convert endian from little to big
            raw_data = np.frombuffer(raw_data, dtype=np_dtype).byteswap().tobytes()

        if tensor_dtype in {
            onnx.TensorProto.INT4,
            onnx.TensorProto.UINT4,
            onnx.TensorProto.FLOAT4E2M1,
        }:
            data = np.frombuffer(raw_data, dtype=np.uint8)
            return _unpack_4bit(data, dims).view(np_dtype)

        if tensor_dtype in {
            onnx.TensorProto.UINT2,
            onnx.TensorProto.INT2,
        }:
            data = np.frombuffer(raw_data, dtype=np.uint8)
            return _unpack_2bit(data, dims).view(np_dtype)

        if tensor_dtype in {onnx.TensorProto.FLOAT6E2M3, onnx.TensorProto.FLOAT6E3M2}:
            # raw_data is always the packed 6-bit stream (matching UINT4/UINT2's
            # single-format convention below). A byte-length-based sniff between
            # "packed" and "one byte per element" would be ambiguous for small
            # tensors -- e.g. 3 elements pack to ceil(3*6/8) = 3 bytes too.
            data = np.frombuffer(raw_data, dtype=np.uint8)
            unpacked = _unpack_6bit(data, dims)
            return unpacked.view(np_dtype)

        return _reshape_or_raise(np.frombuffer(raw_data, dtype=np_dtype), dims, tensor)

    if tensor_dtype in {
        onnx.TensorProto.BFLOAT16,
        onnx.TensorProto.FLOAT16,
        onnx.TensorProto.INT16,
        onnx.TensorProto.UINT16,
    }:
        return _reshape_or_raise(
            np.array(tensor.int32_data, dtype=np.int32)
            .view(np.uint32)
            .astype(np.uint16),
            dims,
            tensor,
        ).view(np_dtype)

    if tensor_dtype in {
        onnx.TensorProto.FLOAT8E4M3FN,
        onnx.TensorProto.FLOAT8E4M3FNUZ,
        onnx.TensorProto.FLOAT8E5M2,
        onnx.TensorProto.FLOAT8E5M2FNUZ,
        onnx.TensorProto.FLOAT8E8M0,
        onnx.TensorProto.BOOL,
    }:
        return _reshape_or_raise(
            np.array(tensor.int32_data, dtype=np.int32)
            .view(np.uint32)
            .astype(np.uint8)
            .view(np_dtype),
            dims,
            tensor,
        )

    if tensor_dtype in {
        onnx.TensorProto.FLOAT6E2M3,
        onnx.TensorProto.FLOAT6E3M2,
    }:
        # Only the low 6 bits of each int32_data entry are meaningful; mask
        # before reinterpreting, matching _pack_6bit's masking of the packed
        # raw_data representation.
        return _reshape_or_raise(
            (
                np.array(tensor.int32_data, dtype=np.int32)
                .view(np.uint32)
                .astype(np.uint8)
                & 0x3F
            ).view(np_dtype),
            dims,
            tensor,
        )

    if tensor_dtype in {
        onnx.TensorProto.UINT4,
        onnx.TensorProto.INT4,
        onnx.TensorProto.FLOAT4E2M1,
    }:
        data = (
            np.array(tensor.int32_data, dtype=np.int32).view(np.uint32).astype(np.uint8)
        )
        return _unpack_4bit(data, dims).view(np_dtype)

    if tensor_dtype in {
        onnx.TensorProto.UINT2,
        onnx.TensorProto.INT2,
    }:
        data = (
            np.array(tensor.int32_data, dtype=np.int32).view(np.uint32).astype(np.uint8)
        )
        return _unpack_2bit(data, dims).view(np_dtype)

    data = getattr(tensor, storage_field)
    if tensor_dtype in (onnx.TensorProto.COMPLEX64, onnx.TensorProto.COMPLEX128):
        return _reshape_or_raise(
            np.array(data, dtype=storage_np_dtype).view(dtype=np_dtype), dims, tensor
        )

    return _reshape_or_raise(
        np.asarray(data, dtype=storage_np_dtype).astype(np_dtype), dims, tensor
    )


def tobytes_little_endian(array: np.ndarray) -> bytes:
    """Converts an array into bytes in little endian byte order.

    Args:
        array: a numpy array.

    Returns:
        bytes: Byte representation of passed array in little endian byte order.

    .. versionadded:: 1.20
    """
    if array.dtype.byteorder == ">" or (
        sys.byteorder == "big" and array.dtype.byteorder == "="
    ):
        # Ensure that the bytes will be in little-endian byte-order.
        array = array.astype(array.dtype.newbyteorder("<"))

    return array.tobytes()


def from_array(array: np.ndarray, /, name: str | None = None) -> onnx.TensorProto:
    """Converts an array into a TensorProto including

    Args:
        array: a numpy array.
        name: (optional) the name of the tensor.

    Returns:
        TensorProto: the converted tensor def.
    """
    tensor = onnx.TensorProto()
    tensor.dims.extend(array.shape)
    if name:
        tensor.name = name
    if array.dtype == object or np.issubdtype(array.dtype, np.str_):
        # Special care for strings.
        tensor.data_type = onnx.TensorProto.STRING
        # TODO: Introduce full string support.
        # We flatten the array in case there are n-D arrays are specified
        # If you want more complex shapes then follow the below instructions.
        # Unlike other types where the shape is automatically inferred from
        # nested arrays of values, the only reliable way now to feed strings
        # is to put them into a flat array then specify type astype(object)
        # (otherwise all strings may have different types depending on their length)
        # and then specify shape .reshape([x, y, z])
        flat_array = array.flatten()
        for e in flat_array:
            if isinstance(e, str):
                tensor.string_data.append(e.encode("utf-8"))
            elif isinstance(e, bytes):
                tensor.string_data.append(e)
            else:
                raise NotImplementedError(
                    f"Unrecognized object in the object array, expect a string, or array of bytes: {type(e)}"
                )
        return tensor

    dtype = helper.np_dtype_to_tensor_dtype(array.dtype)
    if dtype in {
        onnx.TensorProto.INT4,
        onnx.TensorProto.UINT4,
        onnx.TensorProto.FLOAT4E2M1,
    }:
        # Pack the array into int4
        array = _pack_4bitx2(array)

    if dtype in {
        onnx.TensorProto.UINT2,
        onnx.TensorProto.INT2,
    }:
        # Pack the array into int2
        array = _pack_2bitx4(array)

    if dtype in {
        onnx.TensorProto.FLOAT6E2M3,
        onnx.TensorProto.FLOAT6E3M2,
    }:
        # Pack the array into 6-bit codes
        array = _pack_6bit(array.view(np.uint8))

    tensor.raw_data = tobytes_little_endian(array)
    tensor.data_type = dtype  # type: ignore[assignment]
    return tensor


def to_list(sequence: onnx.SequenceProto, base_dir: str | None = None) -> list[Any]:
    """Converts a sequence def to a Python list.

    Args:
        sequence: a SequenceProto object.
        base_dir: directory containing external tensor data.

    Returns:
        list: the converted list.
    """
    elem_type = sequence.elem_type
    if elem_type == onnx.SequenceProto.TENSOR:
        return [to_array(v, base_dir) for v in sequence.tensor_values]
    if elem_type == onnx.SequenceProto.SPARSE_TENSOR:
        return [to_array(v, base_dir) for v in sequence.sparse_tensor_values]  # type: ignore[arg-type]
    if elem_type == onnx.SequenceProto.SEQUENCE:
        return [to_list(v, base_dir) for v in sequence.sequence_values]
    if elem_type == onnx.SequenceProto.MAP:
        return [to_dict(v, base_dir) for v in sequence.map_values]
    raise TypeError("The element type in the input sequence is not supported.")


def from_list(
    lst: list[Any], name: str | None = None, dtype: int | None = None
) -> onnx.SequenceProto:
    """Converts a list into a sequence def.

    Args:
        lst: a Python list
        name: (optional) the name of the sequence.
        dtype: (optional) type of element in the input list, used for specifying
                          sequence values when converting an empty list.

    Returns:
        SequenceProto: the converted sequence def.
    """
    sequence = onnx.SequenceProto()
    if name:
        sequence.name = name

    if dtype is not None:
        elem_type = dtype
    elif len(lst) > 0:
        first_elem = lst[0]
        if isinstance(first_elem, dict):
            elem_type = onnx.SequenceProto.MAP
        elif isinstance(first_elem, list):
            elem_type = onnx.SequenceProto.SEQUENCE
        else:
            elem_type = onnx.SequenceProto.TENSOR
    else:
        # if empty input list and no dtype specified
        # choose sequence of tensors on default
        elem_type = onnx.SequenceProto.TENSOR
    sequence.elem_type = elem_type

    if (len(lst) > 0) and not all(isinstance(elem, type(lst[0])) for elem in lst):
        raise TypeError(
            "The element type in the input list is not the same "
            "for all elements and therefore is not supported as a sequence."
        )

    if elem_type == onnx.SequenceProto.TENSOR:
        for tensor in lst:
            sequence.tensor_values.extend([from_array(np.asarray(tensor))])
    elif elem_type == onnx.SequenceProto.SEQUENCE:
        for seq in lst:
            sequence.sequence_values.extend([from_list(seq)])
    elif elem_type == onnx.SequenceProto.MAP:
        for mapping in lst:
            sequence.map_values.extend([from_dict(mapping)])
    else:
        raise TypeError(
            "The element type in the input list is not a tensor, "
            "sequence, or map and is not supported."
        )
    return sequence


def to_dict(map_proto: onnx.MapProto, base_dir: str | None = None) -> dict[Any, Any]:
    """Converts a map def to a Python dictionary.

    Args:
        map_proto: a MapProto object.
        base_dir: directory containing external tensor data.

    Returns:
        The converted dictionary.
    """
    key_list: list[Any] = []
    if map_proto.key_type == onnx.TensorProto.STRING:
        key_list = list(map_proto.string_keys)
    else:
        key_list = list(map_proto.keys)

    value_list = to_list(map_proto.values, base_dir)
    if len(key_list) != len(value_list):
        raise IndexError(
            f"Length of keys and values for MapProto (map name: {map_proto.name}) are not the same."
        )
    return dict(zip(key_list, value_list, strict=False))


def _map_key_type(key: Any) -> int:
    """Returns the MapProto key type a Python map key is stored as.

    Raises:
        TypeError: if the key cannot be represented as a MapProto key.
    """
    # np.result_type is not a key-type classifier: it reads a str argument as a
    # dtype name, and it maps non-key objects onto dtypes that only fail later.
    if isinstance(key, (str, bytes)):
        return int(onnx.TensorProto.STRING)
    # bool is a subclass of int and np.timedelta64 is a subclass of np.integer,
    # but neither is a valid map key type.
    if isinstance(key, (bool, np.timedelta64)) or not isinstance(
        key, (int, np.integer)
    ):
        raise TypeError(
            f"Unsupported map key type: {type(key).__name__} (key {key!r}). "
            "Map keys must be integers, str or bytes."
        )
    # Python ints have no fixed width; store them as INT64 on every platform.
    if isinstance(key, int):
        return int(onnx.TensorProto.INT64)
    # Every NumPy integer dtype maps onto one of INT8..UINT64, all of which are
    # valid key types, so no further check is needed.
    return int(helper.np_dtype_to_tensor_dtype(np.result_type(key)))


def _merge_types(lhs: Any, rhs: Any) -> Any:
    """Merges two results of _value_type, where None matches any type.

    Raises:
        TypeError: if the types differ.
    """
    if lhs is None:
        return rhs
    if rhs is None:
        return lhs
    if isinstance(lhs, tuple) and isinstance(rhs, tuple):
        return tuple(_merge_types(a, b) for a, b in zip(lhs, rhs, strict=True))
    if lhs != rhs:
        raise TypeError("The nested values do not share one type.")
    return lhs


def _value_type(value: onnx.TensorProto | onnx.SequenceProto | onnx.MapProto) -> Any:
    """Returns the type of a value, ignoring tensor shapes.

    Tensors give their data type, sequences ``("seq", elem_type, type of the
    elements)`` and maps ``("map", key_type, type of the values)``. The type of
    the elements of an empty sequence is None.

    Raises:
        TypeError: if the elements of a sequence do not share one type.
    """
    if isinstance(value, onnx.TensorProto):
        return value.data_type
    if isinstance(value, onnx.MapProto):
        return ("map", value.key_type, _value_type(value.values))
    elements: list[onnx.TensorProto | onnx.SequenceProto | onnx.MapProto] = [
        *value.tensor_values,
        *value.sequence_values,
        *value.map_values,
    ]
    element_type = None
    for element in elements:
        element_type = _merge_types(element_type, _value_type(element))
    return ("seq", value.elem_type, element_type)


def from_dict(dict_: dict[Any, Any], name: str | None = None) -> onnx.MapProto:
    """Converts a Python dictionary into a map def.

    Integer, ``str`` and ``bytes`` keys are supported. ``str`` keys are stored
    UTF-8 encoded, so :func:`to_dict` returns them as ``bytes``; such a
    dictionary can be passed back to this function unchanged.

    Values may be arrays, lists (stored as sequences) or dictionaries (stored
    as maps). They must all share one type, including the types nested in lists
    and dictionaries; only array shapes may differ.

    Args:
        dict_: Python dictionary
        name: (optional) the name of the map.

    Returns:
        MapProto: the converted map def.

    Raises:
        ValueError: if the dictionary is empty, or a ``str`` key is not
            encodable as UTF-8.
        TypeError: if the keys or the values do not all share one valid type.
    """
    map_proto = onnx.MapProto()
    if name:
        map_proto.name = name
    if not dict_:
        raise ValueError("Cannot convert an empty dictionary to MapProto.")
    keys = list(dict_)
    key_type = _map_key_type(keys[0])

    if not all(_map_key_type(key) == key_type for key in keys):
        raise TypeError(
            "The key type in the input dictionary is not the same "
            "for all keys and therefore is not valid as a map."
        )

    values = list(dict_.values())
    if isinstance(values[0], (list, dict)):
        # Sequence (list) and map (dict) values are stored as a sequence of
        # sequences or of maps, so every value must be of that same kind.
        value_kind = type(values[0])
        values_match = all(isinstance(val, value_kind) for val in values)
    else:
        raw_value_type = np.result_type(values[0])
        # Unicode storage widths differ in NumPy, but all use ONNX STRING.
        values_match = all(
            not isinstance(val, (list, dict))
            and (
                np.result_type(val) == raw_value_type
                or (
                    np.issubdtype(raw_value_type, np.str_)
                    and np.issubdtype(np.result_type(val), np.str_)
                )
            )
            for val in values
        )
    if not values_match:
        raise TypeError(
            "The value type in the input dictionary is not the same "
            "for all values and therefore is not valid as a map."
        )

    value_seq = from_list(values)
    if isinstance(values[0], (list, dict)):
        try:
            _value_type(value_seq)
        except TypeError as exc:
            raise TypeError(
                "The nested value types in the input dictionary are not the same "
                "for all values and therefore are not valid as a map."
            ) from exc

    map_proto.key_type = key_type  # type: ignore[assignment]
    if key_type == onnx.TensorProto.STRING:
        encoded_keys = []
        for key in keys:
            if not isinstance(key, str):
                encoded_keys.append(key)
                continue
            try:
                encoded_keys.append(key.encode("utf-8"))
            except UnicodeEncodeError as exc:
                raise ValueError(
                    f"Map key {key!r} cannot be encoded as UTF-8."
                ) from exc
        if len(set(encoded_keys)) != len(encoded_keys):
            raise ValueError(
                "The keys in the input dictionary are not unique after "
                "encoding str keys as UTF-8 bytes and therefore are not "
                "valid as a map."
            )
        map_proto.string_keys.extend(encoded_keys)
    else:
        map_proto.keys.extend(keys)
    map_proto.values.CopyFrom(value_seq)
    return map_proto


def to_optional(
    optional: onnx.OptionalProto, base_dir: str | None = None
) -> Any | None:
    """Converts an optional def to a Python optional.

    Args:
        optional: an OptionalProto object.
        base_dir: directory containing external tensor data.

    Returns:
        opt: the converted optional.
    """
    elem_type = optional.elem_type
    if elem_type == onnx.OptionalProto.UNDEFINED:
        return None
    if elem_type == onnx.OptionalProto.TENSOR:
        return (
            to_array(optional.tensor_value, base_dir)
            if optional.HasField("tensor_value")
            else None
        )
    if elem_type == onnx.OptionalProto.SPARSE_TENSOR:
        return (
            to_array(optional.sparse_tensor_value, base_dir)  # type: ignore[arg-type]
            if optional.HasField("sparse_tensor_value")
            else None
        )
    if elem_type == onnx.OptionalProto.SEQUENCE:
        return (
            to_list(optional.sequence_value, base_dir)
            if optional.HasField("sequence_value")
            else None
        )
    if elem_type == onnx.OptionalProto.MAP:
        return (
            to_dict(optional.map_value, base_dir)
            if optional.HasField("map_value")
            else None
        )
    if elem_type == onnx.OptionalProto.OPTIONAL:
        return (
            to_optional(optional.optional_value, base_dir)
            if optional.HasField("optional_value")
            else None
        )
    raise TypeError("The element type in the input optional is not supported.")


def from_optional(
    opt: Any | None, name: str | None = None, dtype: int | None = None
) -> onnx.OptionalProto:
    """Converts an optional value into a Optional def.

    Args:
        opt: a Python optional
        name: (optional) the name of the optional.
        dtype: (optional) type of element in the input, used for specifying
                          optional values when converting empty none. dtype must
                          be a valid OptionalProto.DataType value

    Returns:
        optional: the converted optional def.
    """
    # TODO: create a map and replace conditional branches
    optional = onnx.OptionalProto()
    if name:
        optional.name = name

    if dtype is not None:
        # dtype must be a valid onnx.OptionalProto.DataType
        if dtype not in onnx.OptionalProto.DataType.values():
            raise TypeError(f"{dtype} must be a valid OptionalProto.DataType.")
        elem_type = dtype
    elif isinstance(opt, dict):
        elem_type = onnx.OptionalProto.MAP
    elif isinstance(opt, list):
        elem_type = onnx.OptionalProto.SEQUENCE
    elif opt is None:
        elem_type = onnx.OptionalProto.UNDEFINED
    else:
        elem_type = onnx.OptionalProto.TENSOR

    optional.elem_type = elem_type

    if opt is not None:
        if elem_type == onnx.OptionalProto.TENSOR:
            optional.tensor_value.CopyFrom(from_array(opt))
        elif elem_type == onnx.OptionalProto.SEQUENCE:
            optional.sequence_value.CopyFrom(from_list(opt))
        elif elem_type == onnx.OptionalProto.MAP:
            optional.map_value.CopyFrom(from_dict(opt))
        else:
            raise TypeError(
                "The element type in the input is not a tensor, "
                "sequence, or map and is not supported."
            )
    return optional


def create_random_int(
    input_shape: tuple[int], dtype: np.dtype, seed: int = 1
) -> np.ndarray:
    """Create random integer array for backend/test/case/node.

    Args:
        input_shape: The shape for the returned integer array.
        dtype: The NumPy data type for the returned integer array.
        seed: The seed for np.random.

    Returns:
        np.ndarray: Random integer array.
    """
    np.random.seed(seed)
    if dtype in (
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
    ):
        # the range of np.random.randint is int32; set a fixed boundary if overflow
        end = min(np.iinfo(dtype).max, np.iinfo(np.int32).max)
        start = max(np.iinfo(dtype).min, np.iinfo(np.int32).min)
        return np.random.randint(start, end, size=input_shape).astype(dtype)
    raise TypeError(f"{dtype} is not supported by create_random_int.")


def saturate_cast(x: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Saturate cast for numeric types.

    This function ensures that values outside the representable range
    of the target dtype are clamped to the maximum or minimum representable
    value of that dtype.
    """
    if np.issubdtype(dtype, np.integer) or dtype in (
        ml_dtypes.int4,
        ml_dtypes.uint4,
        ml_dtypes.int2,
        ml_dtypes.uint2,
    ):
        info = ml_dtypes.iinfo(dtype)
        x = np.round(x)
    else:
        info = ml_dtypes.finfo(dtype)  # type: ignore[assignment]

    return np.clip(x, info.min, info.max).astype(dtype)  # type: ignore[no-any-return]
