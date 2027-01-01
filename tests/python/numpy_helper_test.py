# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

import onnx
import onnx.reference
from onnx import helper, numpy_helper


class TestNumpyHelper:
    @pytest.mark.parametrize(
        "dtype", [np.float32, np.float16, np.complex64, np.complex128]
    )
    def test_float_roundtrip(self, dtype) -> None:
        a = np.random.rand(13, 37).astype(dtype)
        tensor_def = numpy_helper.from_array(a, "test")
        assert tensor_def.name == "test"
        a_recover = numpy_helper.to_array(tensor_def)
        np.testing.assert_equal(a, a_recover)

    @pytest.mark.parametrize(
        "dtype", [np.uint8, np.int8, np.uint16, np.int16, np.int32, np.int64]
    )
    def test_int_roundtrip(self, dtype) -> None:
        a = np.random.randint(
            np.iinfo(dtype).min, np.iinfo(dtype).max, dtype=dtype, size=(13, 37)
        )
        tensor_def = numpy_helper.from_array(a, "test")
        assert tensor_def.name == "test"
        a_recover = numpy_helper.to_array(tensor_def)
        np.testing.assert_equal(a, a_recover)

    def test_string(self) -> None:
        a = np.array(["Amy", "Billy", "Cindy", "David"]).astype(object)
        tensor_def = numpy_helper.from_array(a, "test")
        assert tensor_def.name == "test"
        a_recover = numpy_helper.to_array(tensor_def)
        np.testing.assert_equal(a, a_recover)

    def test_bool(self) -> None:
        a = np.random.randint(2, size=(13, 37)).astype(bool)
        tensor_def = numpy_helper.from_array(a, "test")
        assert tensor_def.name == "test"
        a_recover = numpy_helper.to_array(tensor_def)
        np.testing.assert_equal(a, a_recover)

    @pytest.mark.parametrize(
        "values",
        [(0.1, 0.9), (1, 9), ([1, 2], [9, 10])],
        ids=["float_scalars", "int_scalars", "int_vectors"],
    )
    def test_from_dict_array_values(self, values) -> None:
        arrays = [np.array(value) for value in values]
        map_proto = numpy_helper.from_dict(dict(enumerate(arrays)))
        assert isinstance(map_proto, onnx.MapProto)
        for tensor, expected in zip(
            map_proto.values.tensor_values, arrays, strict=True
        ):
            np.testing.assert_array_equal(
                numpy_helper.to_array(tensor), expected, strict=True
            )

    def test_from_dict_differing_key_types(self):
        with pytest.raises(TypeError):
            # Differing key types should raise a TypeError
            numpy_helper.from_dict({0: np.array(0.1), 1.1: np.array(0.9)})

    def test_from_dict_unicode_array_values_differing_width(self) -> None:
        arrays = [np.array(["cat"]), np.array(["bird"])]
        map_proto = numpy_helper.from_dict(dict(enumerate(arrays)))
        for tensor, expected in zip(
            map_proto.values.tensor_values, arrays, strict=True
        ):
            assert tensor.data_type == onnx.TensorProto.STRING
            np.testing.assert_array_equal(
                numpy_helper.to_array(tensor), expected.astype(object), strict=True
            )

    def test_from_dict_string_keys(self):
        map_proto = numpy_helper.from_dict(
            {"a": np.array([0.1]), "bb": np.array([0.9])}
        )
        assert map_proto.key_type == onnx.TensorProto.STRING
        assert list(map_proto.string_keys) == [b"a", b"bb"]
        assert not map_proto.keys
        result = numpy_helper.to_dict(map_proto)
        np.testing.assert_equal(result, {b"a": np.array([0.1]), b"bb": np.array([0.9])})
        # The bytes keys returned by to_dict can be converted back.
        assert numpy_helper.from_dict(result) == map_proto

    def test_from_dict_duplicate_str_and_bytes_keys(self):
        with pytest.raises(ValueError, match="not unique"):
            # "a" and b"a" are distinct dict keys but both encode to b"a".
            numpy_helper.from_dict({"a": np.array(0.1), b"a": np.array(0.9)})

    def test_from_dict_bytes_keys(self):
        map_proto = numpy_helper.from_dict(
            {b"a": np.array([0.1]), b"bb": np.array([0.9])}
        )
        assert map_proto.key_type == onnx.TensorProto.STRING
        assert list(map_proto.string_keys) == [b"a", b"bb"]

    def test_from_dict_non_ascii_string_keys(self):
        map_proto = numpy_helper.from_dict({"\u00e9": np.array([0.1])})
        assert list(map_proto.string_keys) == ["\u00e9".encode()]

    def test_from_dict_differing_string_and_int_key_types(self):
        with pytest.raises(TypeError):
            numpy_helper.from_dict({"a": np.array(0.1), 1: np.array(0.9)})

    def test_from_dict_unencodable_string_key(self):
        with pytest.raises(ValueError, match="cannot be encoded as UTF-8"):
            numpy_helper.from_dict({"\ud800": np.array([0.1])})

    @pytest.mark.parametrize(
        ("dtype", "expected_key_type"),
        [
            (np.int8, onnx.TensorProto.INT8),
            (np.int32, onnx.TensorProto.INT32),
            (np.int64, onnx.TensorProto.INT64),
            (np.uint16, onnx.TensorProto.UINT16),
        ],
    )
    def test_from_dict_numpy_integer_keys(self, dtype, expected_key_type):
        map_proto = numpy_helper.from_dict({dtype(1): np.array([0.1])})
        assert map_proto.key_type == expected_key_type
        assert list(map_proto.keys) == [1]

    def test_from_dict_python_int_keys(self):
        map_proto = numpy_helper.from_dict({1: np.array([0.1]), 2: np.array([0.9])})
        assert map_proto.key_type == onnx.TensorProto.INT64
        assert list(map_proto.keys) == [1, 2]

    @pytest.mark.parametrize(
        "key",
        [True, 1.5, None, (1, 2), np.float32(1), np.timedelta64(1, "D")],
    )
    def test_from_dict_invalid_key_types(self, key):
        with pytest.raises(TypeError):
            numpy_helper.from_dict({key: np.array([0.1])})

    def test_from_dict_differing_value_types(self):
        with pytest.raises(TypeError):
            # Differing value types should raise a TypeError
            numpy_helper.from_dict({0: np.array(1), 1: np.array(0.9)})

    def test_from_dict_sequence_values(self):
        value = {
            1: [np.array([0.1], dtype=np.float32)],
            2: [np.array([0.2, 0.3], dtype=np.float32), np.array([], np.float32)],
        }
        map_proto = numpy_helper.from_dict(value)
        assert map_proto.values.elem_type == onnx.SequenceProto.SEQUENCE
        np.testing.assert_equal(numpy_helper.to_dict(map_proto), value)

    def test_from_dict_empty_sequence_matches_any_tensor_type(self):
        value = {1: [], 2: [np.array([1], dtype=np.int64)]}
        map_proto = numpy_helper.from_dict(value)
        np.testing.assert_equal(numpy_helper.to_dict(map_proto), value)

    def test_from_dict_map_values(self):
        value = {1: {b"a": np.array([0.1])}, 2: {b"b": np.array([0.2])}}
        map_proto = numpy_helper.from_dict(value)
        assert map_proto.values.elem_type == onnx.SequenceProto.MAP
        np.testing.assert_equal(numpy_helper.to_dict(map_proto), value)

    def test_from_dict_round_trips_map_with_sequence_values(self):
        map_proto = onnx.MapProto(key_type=onnx.TensorProto.INT64, keys=[1, 2])
        map_proto.values.CopyFrom(
            numpy_helper.from_list(
                [[np.array([1.0], np.float32)], [np.array([2.0], np.float32)]]
            )
        )
        assert numpy_helper.from_dict(numpy_helper.to_dict(map_proto)) == map_proto

    @pytest.mark.parametrize(
        "values",
        [
            ([np.array([0.1])], np.array([0.9])),
            (np.array([0.1]), [np.array([0.9])]),
            ({1: np.array([0.1])}, [np.array([0.9])]),
            ([], [[]]),
            ([np.array([1], np.float32)], [np.array([1], np.float64)]),
            ([np.array([1], np.float32), np.array([1], np.int64)], []),
            ({1: np.array([0.1])}, {"a": np.array([0.1])}),
            ({1: np.array([0.1])}, {1: np.array([1])}),
        ],
        ids=[
            "sequence_then_tensor",
            "tensor_then_sequence",
            "map_then_sequence",
            "nesting_depth",
            "sequence_element_types",
            "types_within_one_sequence",
            "nested_key_types",
            "nested_value_types",
        ],
    )
    def test_from_dict_mixed_value_kinds(self, values):
        with pytest.raises(TypeError):
            numpy_helper.from_dict(dict(enumerate(values)))

    def _to_array_from_array(self, value: int, check_dtype: bool = True):
        onnx_model = helper.make_model(
            helper.make_graph(
                [helper.make_node("Cast", ["X"], ["Y"], to=value)],
                "test",
                [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [4])],
                [helper.make_tensor_value_info("Y", value, [4])],
            )
        )
        ref = onnx.reference.ReferenceEvaluator(onnx_model)
        if "UINT" in onnx.TensorProto.DataType.Name(value):
            start = ref.run(None, {"X": np.array([0, 1, 2, 3], dtype=np.float32)})
        else:
            start = ref.run(None, {"X": np.array([0, 1, -2, 3], dtype=np.float32)})
        tp = numpy_helper.from_array(start[0], name="check")
        assert tp.data_type == value
        back = numpy_helper.to_array(tp)
        assert start[0].shape == back.shape
        if check_dtype:
            assert start[0].dtype == back.dtype
        again = numpy_helper.from_array(back, name="check")
        assert tp.SerializeToString() == again.SerializeToString()
        assert tp.data_type == helper.np_dtype_to_tensor_dtype(back.dtype)

    @pytest.mark.parametrize(
        "data_type",
        [
            onnx.TensorProto.FLOAT,
            onnx.TensorProto.UINT8,
            onnx.TensorProto.INT8,
            onnx.TensorProto.UINT16,
            onnx.TensorProto.INT16,
            onnx.TensorProto.INT32,
            onnx.TensorProto.INT64,
            onnx.TensorProto.BOOL,
            onnx.TensorProto.FLOAT16,
            onnx.TensorProto.DOUBLE,
            onnx.TensorProto.UINT32,
            onnx.TensorProto.UINT64,
            onnx.TensorProto.COMPLEX64,
            onnx.TensorProto.COMPLEX128,
            onnx.TensorProto.BFLOAT16,
            onnx.TensorProto.FLOAT8E4M3FN,
            onnx.TensorProto.FLOAT8E4M3FNUZ,
            onnx.TensorProto.FLOAT8E5M2,
            onnx.TensorProto.FLOAT8E5M2FNUZ,
            onnx.TensorProto.FLOAT8E8M0,
            onnx.TensorProto.UINT4,
            onnx.TensorProto.INT4,
            onnx.TensorProto.UINT2,
            onnx.TensorProto.INT2,
            onnx.TensorProto.FLOAT4E2M1,
            onnx.TensorProto.FLOAT6E2M3,
            onnx.TensorProto.FLOAT6E3M2,
        ],
    )
    def test_to_array_from_array(self, data_type: onnx.TensorProto.DataType):
        self._to_array_from_array(data_type)

    def test_to_array_from_array_string(self):
        self._to_array_from_array(onnx.TensorProto.STRING, False)

    def test_to_array_string_keeps_trailing_nulls(self) -> None:
        values = ["a\0", "b", "\0"]
        tensor = helper.make_tensor("s", onnx.TensorProto.STRING, [3], values)
        assert numpy_helper.to_array(tensor).tolist() == values

    def test_to_float8e8m0_round_modes(self) -> None:
        # Inputs in [1.0, 2.0): 1.125 has only mantissa bit 20 set, 1.25 only
        # bit 21, 1.375 bits 20+21, 1.5 bit 22, 1.75 bits 21+22.
        x = np.array([1.0, 1.125, 1.25, 1.375, 1.5, 1.75], dtype=np.float32)

        # "up": any non-zero mantissa rounds up to the next power of 2.
        # Regression: a previous mask of 0x4FFFFF missed bits 20 and 21,
        # so 1.125 / 1.25 / 1.375 were not rounded up.
        np.testing.assert_array_equal(
            numpy_helper.to_float8e8m0(x, round_mode="up").view(np.uint8),
            [127, 128, 128, 128, 128, 128],
        )
        # "down" truncates: every value in [1.0, 2.0) keeps exponent 127.
        np.testing.assert_array_equal(
            numpy_helper.to_float8e8m0(x, round_mode="down").view(np.uint8),
            [127, 127, 127, 127, 127, 127],
        )
        # "nearest" rounds at bit 22 (i.e., at 1.5), independent of bits 0-21.
        np.testing.assert_array_equal(
            numpy_helper.to_float8e8m0(x, round_mode="nearest").view(np.uint8),
            [127, 127, 127, 127, 128, 128],
        )
        # Unknown round_mode is a programming error.
        with pytest.raises(ValueError):
            numpy_helper.to_float8e8m0(
                np.array([1.0], dtype=np.float32), round_mode="bogus"
            )

    def test_to_float8e8m0_extreme_values(self) -> None:
        # NaN/Inf inputs (exponent byte 0xFF) survive every mode/saturate combo.
        special = np.array([np.nan, np.inf, -np.inf], dtype=np.float32)
        for mode in ("up", "down", "nearest"):
            for saturate in (True, False):
                out = numpy_helper.to_float8e8m0(
                    special, saturate=saturate, round_mode=mode
                )
                np.testing.assert_array_equal(
                    out.view(np.uint8),
                    [0xFF, 0xFF, 0xFF],
                    err_msg=f"mode={mode}, saturate={saturate}",
                )

        # 1.5 * 2**127 has exponent 0xFE with a non-zero mantissa. Under
        # round_mode="up", saturate=True caps at 0xFE; saturate=False lets
        # the exponent roll into 0xFF (the NaN slot).
        near_max = np.array([1.5 * 2.0**127], dtype=np.float32)
        assert (
            numpy_helper.to_float8e8m0(near_max, saturate=True, round_mode="up").view(
                np.uint8
            )[0]
            == 0xFE
        )
        assert (
            numpy_helper.to_float8e8m0(near_max, saturate=False, round_mode="up").view(
                np.uint8
            )[0]
            == 0xFF
        )

    def test_to_float8e8m0_float32_subnormals(self) -> None:
        values = np.array([0x00400000, 0x00080000, 0x00400001], dtype=np.uint32)
        inputs = values.view(np.float32)

        np.testing.assert_array_equal(
            numpy_helper.to_float8e8m0(inputs[:2], round_mode="up").view(np.uint8),
            [0, 0],
        )
        np.testing.assert_array_equal(
            numpy_helper.to_float8e8m0(inputs[2:], round_mode="nearest").view(np.uint8),
            [0],
        )

    def test_to_float8e8m0_float64_without_double_rounding(self) -> None:
        just_below_two_to_negative_126 = np.array(
            [0x380FFFFFFFFFFFFF], dtype=np.uint64
        ).view(np.float64)
        for inputs in (
            just_below_two_to_negative_126,
            just_below_two_to_negative_126.astype(">f8"),
        ):
            np.testing.assert_array_equal(
                numpy_helper.to_float8e8m0(inputs, round_mode="down").view(np.uint8),
                [0],
            )

        np.testing.assert_array_equal(
            numpy_helper.to_float8e8m0(
                np.array([1e39], dtype=np.float64),
                saturate=True,
                round_mode="down",
            ).view(np.uint8),
            [0xFE],
        )

    def test_from_array_bytes_dtype(self) -> None:
        tensor = numpy_helper.from_array(np.array([b"ab", b"c"]))
        assert tensor.data_type == onnx.TensorProto.STRING
        assert list(tensor.string_data) == [b"ab", b"c"]

    def test_from_array_object_invalid_type(self) -> None:
        a = np.array([42], dtype=object)
        with pytest.raises(NotImplementedError, match="int"):
            numpy_helper.from_array(a)

    def test_from_list_explicit_dtype(self) -> None:
        # Verify explicit dtype is honored, not auto-detected
        seq = numpy_helper.from_list([], dtype=onnx.SequenceProto.MAP)
        assert seq.elem_type == onnx.SequenceProto.MAP
        # Without dtype, empty list defaults to TENSOR
        seq2 = numpy_helper.from_list([])
        assert seq2.elem_type == onnx.SequenceProto.TENSOR

    @pytest.mark.parametrize("dtype", onnx.OptionalProto.DataType.values())
    def test_optional_none_roundtrip(self, dtype: int) -> None:
        optional = numpy_helper.from_optional(None, dtype=dtype)
        assert optional.elem_type == dtype
        assert numpy_helper.to_optional(optional) is None

    @pytest.mark.parametrize(
        "value",
        [
            np.array([], dtype=np.float32),
            np.array(0, dtype=np.int64),
            [],
            [np.array([1], dtype=np.float32)],
            {0: np.array([1], dtype=np.float32)},
        ],
    )
    def test_optional_value_roundtrip(self, value) -> None:
        optional = numpy_helper.from_optional(value)
        result = numpy_helper.to_optional(optional)
        assert result is not None
        np.testing.assert_equal(result, value)

    def test_to_optional_present_empty_map(self) -> None:
        value = helper.make_map(
            "empty_map",
            onnx.TensorProto.INT64,
            [],
            numpy_helper.from_list([]),
        )
        optional = helper.make_optional("optional", onnx.OptionalProto.MAP, value)
        assert numpy_helper.to_optional(optional) == {}

    def test_to_optional_nested_value(self) -> None:
        value = np.array([1], dtype=np.float32)
        inner = numpy_helper.from_optional(value)
        optional = helper.make_optional("outer", onnx.OptionalProto.OPTIONAL, inner)
        np.testing.assert_equal(numpy_helper.to_optional(optional), value)

    def test_to_optional_unsupported_type(self) -> None:
        optional = onnx.OptionalProto(elem_type=999)
        with pytest.raises(TypeError, match="not supported"):
            numpy_helper.to_optional(optional)

    def test_to_dict_mismatched_lengths(self) -> None:
        # Build a valid map then add an extra key to create a mismatch
        m = numpy_helper.from_dict({1: np.array(1.0), 2: np.array(2.0)})
        m.keys.append(3)
        with pytest.raises(IndexError, match="not the same"):
            numpy_helper.to_dict(m)

    def test_external_data_requires_explicit_base_dir(
        self, tmp_path, monkeypatch
    ) -> None:
        expected = np.array([1.0, 2.0], dtype=np.float32)
        tensor = numpy_helper.from_array(expected, "external")
        (tmp_path / "data.bin").write_bytes(tensor.raw_data)
        onnx.external_data_helper.set_external_data(tensor, "data.bin")
        tensor.ClearField("raw_data")

        with pytest.raises(ValueError, match="explicit base_dir"):
            numpy_helper.to_array(tensor)
        np.testing.assert_array_equal(
            numpy_helper.to_array(tensor, str(tmp_path)), expected
        )

        monkeypatch.chdir(tmp_path)
        np.testing.assert_array_equal(numpy_helper.to_array(tensor, ""), expected)

    def test_external_data_base_dir_propagates_through_containers(
        self, tmp_path
    ) -> None:
        expected = np.array([3.0, 4.0], dtype=np.float32)
        tensor = numpy_helper.from_array(expected, "external")
        (tmp_path / "data.bin").write_bytes(tensor.raw_data)
        onnx.external_data_helper.set_external_data(tensor, "data.bin")
        tensor.ClearField("raw_data")
        sequence = helper.make_sequence("sequence", onnx.SequenceProto.TENSOR, [tensor])
        mapping = helper.make_map("map", onnx.TensorProto.INT64, [7], sequence)
        optional = helper.make_optional("optional", onnx.OptionalProto.MAP, mapping)

        with pytest.raises(ValueError, match="explicit base_dir"):
            numpy_helper.to_optional(optional)
        result = numpy_helper.to_optional(optional, str(tmp_path))
        np.testing.assert_array_equal(result[7], expected)

    def test_from_dict_empty(self) -> None:
        with pytest.raises(ValueError):
            numpy_helper.from_dict({})

    def test_from_dict_unsupported_key_type(self) -> None:
        with pytest.raises(TypeError, match="Unsupported map key type"):
            numpy_helper.from_dict({1.5: np.array(1), 2.5: np.array(2)})

    @pytest.mark.parametrize(
        "data_type",
        [
            onnx.TensorProto.UINT4,
            onnx.TensorProto.INT4,
            onnx.TensorProto.FLOAT4E2M1,
        ],
    )
    def test_to_array_4bit_payload_too_small_raw_data(self, data_type: int) -> None:
        tensor = onnx.TensorProto()
        tensor.data_type = data_type
        tensor.dims.extend([1000])
        tensor.raw_data = b"\x00"  # encodes 2 elements, not 1000
        with pytest.raises(ValueError):
            numpy_helper.to_array(tensor)

    @pytest.mark.parametrize(
        "data_type",
        [
            onnx.TensorProto.UINT4,
            onnx.TensorProto.INT4,
            onnx.TensorProto.FLOAT4E2M1,
        ],
    )
    def test_to_array_4bit_payload_too_small_int32_data(self, data_type: int) -> None:
        tensor = onnx.TensorProto()
        tensor.data_type = data_type
        tensor.dims.extend([1000])
        tensor.int32_data.append(0)  # encodes 8 elements, not 1000
        with pytest.raises(ValueError):
            numpy_helper.to_array(tensor)

    @pytest.mark.parametrize(
        "data_type",
        [
            onnx.TensorProto.UINT2,
            onnx.TensorProto.INT2,
        ],
    )
    def test_to_array_2bit_payload_too_small_raw_data(self, data_type: int) -> None:
        tensor = onnx.TensorProto()
        tensor.data_type = data_type
        tensor.dims.extend([1000])
        tensor.raw_data = b"\x00"  # encodes 4 elements, not 1000
        with pytest.raises(ValueError):
            numpy_helper.to_array(tensor)

    @pytest.mark.parametrize(
        "data_type",
        [
            onnx.TensorProto.UINT2,
            onnx.TensorProto.INT2,
        ],
    )
    def test_to_array_2bit_payload_too_small_int32_data(self, data_type: int) -> None:
        tensor = onnx.TensorProto()
        tensor.data_type = data_type
        tensor.dims.extend([1000])
        tensor.int32_data.append(0)  # encodes 16 elements, not 1000
        with pytest.raises(ValueError):
            numpy_helper.to_array(tensor)

    def test_to_array_reshape_mismatch_hints_wrong_message_type(self) -> None:
        # A TensorProto whose dims/data disagree can arise from parsing bytes
        # that are not actually a TensorProto (e.g. an OptionalProto whose
        # "name" field is misread as TensorProto's "dims" field, since
        # protobuf does not encode message-type information). The error
        # should hint at this rather than surface a bare numpy reshape error.
        tensor = onnx.TensorProto()
        tensor.data_type = onnx.TensorProto.FLOAT
        tensor.dims.extend([111, 112, 116, 95, 105, 110])  # ASCII for "opt_in"
        with pytest.raises(ValueError, match="not actually a TensorProto"):
            numpy_helper.to_array(tensor)
