# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

import onnx
from onnx import helper, numpy_helper, parser, printer
from onnx.fuzz._text import supports_text_round_trip


def print_initializer(initializer: onnx.TensorProto) -> str:
    """Print a graph holding `initializer` and nothing else."""
    return printer.to_text(helper.make_graph([], "graph", [], [], [initializer]))


class TestBasicFunctions:
    def test_undefined_attribute_is_not_text_round_trip_safe(self) -> None:
        attribute = onnx.AttributeProto(name="to")
        assert not supports_text_round_trip(attribute)
        node = onnx.NodeProto()
        node.attribute.append(attribute)
        assert not supports_text_round_trip(node)

    @pytest.mark.parametrize(
        "attribute_type",
        [onnx.AttributeProto.SPARSE_TENSOR, onnx.AttributeProto.SPARSE_TENSORS],
    )
    def test_sparse_tensor_attribute_is_not_text_round_trip_safe(
        self, attribute_type: onnx.AttributeProto.AttributeType
    ) -> None:
        # The text format has no syntax for sparse tensor attributes: the
        # printer writes `<to: sparse_tensors = >`, which does not parse.
        attribute = onnx.AttributeProto(name="to", type=attribute_type)
        node = helper.make_node("ATen", [], ["Y"])
        node.attribute.append(attribute)
        assert not supports_text_round_trip(attribute)
        assert not supports_text_round_trip(node)
        with pytest.raises(parser.ParseError):
            parser.parse_node(printer.to_text(node))

    @pytest.mark.parametrize(
        "data_type", [onnx.TensorProto.INT4, onnx.TensorProto.STRING]
    )
    def test_unsupported_tensor_attribute_is_not_text_round_trip_safe(
        self, data_type: int
    ) -> None:
        tensor = onnx.TensorProto(data_type=data_type, dims=[1], raw_data=b"\x00")
        node = helper.make_node("Constant", [], ["Y"], value=tensor)
        assert not supports_text_round_trip(node.attribute[0])
        assert not supports_text_round_trip(node)

    def test_parser_fuzz_int4_attribute_is_not_text_round_trip_safe(self) -> None:
        node = parser.parse_node("Y = Constant<value = int4[9854775807] {0}>()")
        assert not supports_text_round_trip(node)

    def test_supported_tensor_attribute_is_text_round_trip_safe(self) -> None:
        tensor = helper.make_tensor("value", onnx.TensorProto.FLOAT, [1], [1.0])
        node = helper.make_node("Constant", [], ["Y"], value=tensor)
        assert supports_text_round_trip(node.attribute[0])
        assert supports_text_round_trip(node)

    def check_graph(self, graph: onnx.GraphProto) -> None:
        assert len(graph.node) == 3
        assert graph.node[0].op_type == "MatMul"
        assert graph.node[1].op_type == "Add"
        assert graph.node[2].op_type == "Softmax"

    def test_parse_graph(self) -> None:
        text0 = """
           agraph (float[N, 128] X, float[128,10] W, float[10] B) => (float[N] C)
           {
              T = MatMul(X, W)
              S = Add(T, B)
              C = Softmax(S)
           }
           """
        graph1 = parser.parse_graph(text0)
        text1 = printer.to_text(graph1)
        graph2 = parser.parse_graph(text1)
        text2 = printer.to_text(graph2)
        # Note that text0 and text1 should be semantically-equivalent, but may differ
        # in white-space and other syntactic sugar. However, we expect text1 and text2
        # to be identical.
        assert text1 == text2
        self.check_graph(graph2)

    @pytest.mark.parametrize(
        ("quoted", "dimension"),
        [
            ('"M + N"', "M + N"),
            (r'"M\"\\N\\"', 'M"\\N\\'),
            ('"a\x00b"', "a\x00b"),
        ],
    )
    def test_quoted_string_symbolic_dim_roundtrip(
        self, quoted: str, dimension: str
    ) -> None:
        # Test that non-identifier dim_params are printed as quoted strings and
        # can be parsed back (round-trip).
        text0 = (
            f"agraph (float[{quoted}] x) => (float[{quoted}] y) {{ y = Identity(x) }}"
        )
        graph1 = parser.parse_graph(text0)
        text1 = printer.to_text(graph1)
        graph2 = parser.parse_graph(text1)
        text2 = printer.to_text(graph2)
        assert text1 == text2
        assert graph2.input[0].type.tensor_type.shape.dim[0].dim_param == dimension
        assert graph2.output[0].type.tensor_type.shape.dim[0].dim_param == dimension
        assert quoted in text1

    @pytest.mark.parametrize(
        "type_text",
        [
            "opaque(test.domain,MyType)",
            "opaque(MyType)",
            "opaque()",
            'opaque("my-domain","bad name")',
        ],
    )
    def test_opaque_type_roundtrip(self, type_text: str) -> None:
        # Test that Opaque types (added, along with this test, to illustrate
        # producing/consuming custom types not defined by the ONNX spec) can
        # be parsed and printed, and survive a parse/print round-trip.
        text0 = f"agraph ({type_text} x) => ({type_text} y) {{ y = Identity(x) }}"
        graph1 = parser.parse_graph(text0)
        assert graph1.input[0].type.WhichOneof("value") == "opaque_type"
        text1 = printer.to_text(graph1)
        graph2 = parser.parse_graph(text1)
        text2 = printer.to_text(graph2)
        assert text1 == text2
        assert graph2.input[0].type == graph1.input[0].type

    def test_parse_node_roundtrip(self) -> None:
        # Regression test for #7944: parse_node accepts NodeProto text but
        # printer.to_text(NodeProto) raised TypeError because NodeProto was
        # not handled in the dispatch.
        text0 = "C = Softmax(S)"
        node1 = parser.parse_node(text0)
        text1 = printer.to_text(node1)
        node2 = parser.parse_node(text1)
        text2 = printer.to_text(node2)
        assert text1 == text2
        assert node2.op_type == "Softmax"
        assert list(node2.output) == ["C"]
        assert list(node2.input) == ["S"]

    @pytest.mark.parametrize(
        ("dtype", "values", "expected"),
        [
            (np.float16, [1.0, -2.0, 0.5], "{15360,49152,14336}"),
            (np.int8, [1, -2, 127, -128], "{1,-2,127,-128}"),
            (np.uint8, [0, 1, 255], "{0,1,255}"),
            (np.bool_, [True, False, True], "{1,0,1}"),
            (np.int16, [1, -2, 32767, -32768], "{1,-2,32767,-32768}"),
            (np.uint16, [1, 2, 65535], "{1,2,65535}"),
            (np.int32, [1, -2, 2147483647], "{1,-2,2147483647}"),
            (np.uint32, [1, 2, 4294967295], "{1,2,4294967295}"),
            (np.int64, [1, -2, 9223372036854775807], "{1,-2,9223372036854775807}"),
            (np.uint64, [1, 2, 18446744073709551615], "{1,2,18446744073709551615}"),
            (np.float32, [1.5, -2.5, 0.0], "{1.5,-2.5,0}"),
            (np.float64, [1.5, -2.5, 0.0], "{1.5,-2.5,0}"),
        ],
    )
    def test_raw_initializer_roundtrip(self, dtype, values, expected) -> None:
        array = np.array(values, dtype=dtype)

        text = print_initializer(numpy_helper.from_array(array, name="weights"))

        assert expected in text
        parsed = parser.parse_graph(text)
        np.testing.assert_array_equal(
            numpy_helper.to_array(parsed.initializer[0]), array
        )

    # Bit patterns printed into int32_data; the float16 row is the non-raw one.
    @pytest.mark.parametrize(
        ("data_type", "data", "raw", "expected"),
        [
            (
                onnx.TensorProto.BFLOAT16,
                b"\x80\x3f\x00\xc0\x00\x3f",
                True,
                [16256, 49152, 16128],
            ),
            (onnx.TensorProto.FLOAT16, [1.0, -2.0, 0.5], False, [15360, 49152, 14336]),
            *[
                (dtype, b"\x38\xc0\x30", True, [56, 192, 48])
                for dtype in (
                    onnx.TensorProto.FLOAT8E4M3FN,
                    onnx.TensorProto.FLOAT8E4M3FNUZ,
                    onnx.TensorProto.FLOAT8E5M2,
                    onnx.TensorProto.FLOAT8E5M2FNUZ,
                    onnx.TensorProto.FLOAT8E8M0,
                )
            ],
        ],
    )
    def test_initializer_prints_int32_data(
        self, data_type, data, raw, expected
    ) -> None:
        initializer = helper.make_tensor("weights", data_type, [3], data, raw=raw)

        text = print_initializer(initializer)

        assert "{" + ",".join(map(str, expected)) + "}" in text
        assert list(parser.parse_graph(text).initializer[0].int32_data) == expected

    @pytest.mark.parametrize(
        ("data_type", "dims", "raw_data"),
        [
            (onnx.TensorProto.FLOAT16, [4], b"\x00\x3c"),  # too few bytes
            (onnx.TensorProto.FLOAT16, [2], b"\x00\x3c\x00\xc0\x00\x38"),  # too many
            (onnx.TensorProto.FLOAT16, [1], b"\x00\x3c\x00"),  # ragged
            (onnx.TensorProto.FLOAT, [2], b"\x00\x00\x80\x3f"),  # too few bytes
            (
                onnx.TensorProto.FLOAT,
                [1],
                b"\x00\x00\x80\x3f\x00\x00\x80\x3f",
            ),  # too many
            (onnx.TensorProto.FLOAT, [1], b"\x00\x00\x80\x3f\x00"),  # ragged
        ],
    )
    def test_raw_data_size_mismatch_raises(self, data_type, dims, raw_data) -> None:
        # Printing a wrongly sized tensor would emit text that re-parses as valid.
        initializer = onnx.TensorProto(name="weights", data_type=data_type)
        initializer.dims.extend(dims)
        initializer.raw_data = raw_data

        with pytest.raises(
            onnx.shape_inference.InferenceError, match="Data size mismatch"
        ):
            print_initializer(initializer)

    @pytest.mark.parametrize(
        ("dtype", "values"),
        [
            (np.complex64, [1 + 2j, -3.5 + 0j, 0 - 1j]),
            (np.complex128, [1 + 2j, -3.5 + 0j, 0 - 1j]),
            # Odd and non-multiple-of-four counts exercise packing padding.
            (ml_dtypes.int4, [1, -2, 7, -8, 0]),
            (ml_dtypes.uint4, [1, 2, 15, 0, 9]),
            (ml_dtypes.float4_e2m1fn, [0.5, -1.0, 6.0, 0.0, 3.0]),
            (ml_dtypes.int2, [1, -2, 0, -1, 1]),
            (ml_dtypes.uint2, [1, 2, 3, 0, 3]),
            (ml_dtypes.float6_e2m3fn, [0.5, -1.0, 7.5, 0.0, 3.0]),
            (ml_dtypes.float6_e3m2fn, [0.5, -1.0, 28.0, 0.0, 3.0]),
        ],
    )
    @pytest.mark.parametrize("raw", [True, False])
    def test_complex_and_sub_byte_initializer_roundtrip(
        self, dtype, values, raw: bool
    ) -> None:
        array = np.array(values, dtype=dtype)
        initializer = numpy_helper.from_array(array, name="weights")
        if not raw:
            # Re-encode into the typed field (int32_data, float_data or
            # double_data) instead of raw_data.
            initializer = helper.make_tensor(
                "weights", initializer.data_type, array.shape, array.tolist()
            )

        text = print_initializer(initializer)

        assert "..." not in text
        parsed = parser.parse_graph(text).initializer[0]
        np.testing.assert_array_equal(
            numpy_helper.to_array(parsed).view(np.uint8),
            array.view(np.uint8),
        )

    @pytest.mark.parametrize(
        ("dtype", "values", "expected"),
        [
            (ml_dtypes.int4, [1, -2, 7, -8, 0], "{1,-2,7,-8,0}"),
            (ml_dtypes.uint4, [1, 2, 15, 0, 9], "{1,2,15,0,9}"),
            # FLOAT4E2M1 literals are bit codes: 0.5, -1.0, 6.0.
            (ml_dtypes.float4_e2m1fn, [0.5, -1.0, 6.0], "{1,10,7}"),
            (ml_dtypes.int2, [1, -2, 0, -1, 1], "{1,-2,0,-1,1}"),
            (ml_dtypes.uint2, [1, 2, 3, 0, 3], "{1,2,3,0,3}"),
        ],
    )
    @pytest.mark.parametrize("raw", [True, False])
    def test_sub_byte_initializer_prints_one_value_per_element(
        self, dtype, values, expected: str, raw: bool
    ) -> None:
        array = np.array(values, dtype=dtype)
        initializer = numpy_helper.from_array(array, name="weights")
        if not raw:
            initializer = helper.make_tensor(
                "weights", initializer.data_type, array.shape, array.tolist()
            )

        assert expected in print_initializer(initializer)

    def test_packed_int32_data_size_mismatch_raises(self) -> None:
        # Three INT4 elements need two packed int32_data entries.
        initializer = helper.make_tensor(
            "weights", onnx.TensorProto.INT4, [3], [1, 2, 3]
        )
        del initializer.int32_data[-1]

        with pytest.raises(
            onnx.shape_inference.InferenceError, match="Data size mismatch"
        ):
            print_initializer(initializer)

    @pytest.mark.parametrize(
        ("data_type", "dims", "raw_data"),
        [
            (onnx.TensorProto.INT4, [3], b"\x21"),  # too few bytes
            (onnx.TensorProto.INT4, [2], b"\x21\x43"),  # too many
            (onnx.TensorProto.UINT2, [5], b"\x1b"),  # too few bytes
            (onnx.TensorProto.FLOAT6E2M3, [2], b"\x01"),  # too few bytes
            (onnx.TensorProto.COMPLEX64, [1], b"\x00\x00\x80\x3f"),  # half
        ],
    )
    def test_packed_raw_data_size_mismatch_raises(
        self, data_type, dims, raw_data
    ) -> None:
        initializer = onnx.TensorProto(name="weights", data_type=data_type)
        initializer.dims.extend(dims)
        initializer.raw_data = raw_data

        with pytest.raises(
            onnx.shape_inference.InferenceError, match="Data size mismatch"
        ):
            print_initializer(initializer)

    def test_to_text_unsupported_type_raises(self) -> None:
        # to_text dispatches on proto type and raises TypeError for unsupported
        # arguments. Use a proto type outside the supported set.
        with pytest.raises(TypeError):
            printer.to_text(onnx.AttributeProto())

    def test_undefined_type_roundtrip(self) -> None:
        vi = onnx.ValueInfoProto(name="Y")
        vi.type.tensor_type.SetInParent()
        graph = helper.make_graph(
            [helper.make_node("Relu", ["X"], ["Y"])],
            "undef_graph",
            [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1])],
            [],
            value_info=[vi],
        )
        text = printer.to_text(graph)
        assert "undefined[] Y" in text
        reparsed = parser.parse_graph(text)
        assert printer.to_text(reparsed) == text
        assert (
            reparsed.value_info[0].type.tensor_type.elem_type
            == onnx.TensorProto.UNDEFINED
        )

    def test_attribute_quoted_name_roundtrip(self) -> None:
        node = helper.make_node("Crop", ["X"], ["Y"])
        node.attribute.append(helper.make_attribute("bad-attr", 7))
        text = printer.to_text(node)
        assert '"bad-attr": int = 7' in text
        reparsed = parser.parse_node(text)
        assert printer.to_text(reparsed) == text
        assert reparsed.attribute[0].name == "bad-attr"

    def test_function_attribute_default_roundtrip(self) -> None:
        function = helper.make_function(
            "local",
            "Scale",
            ["X"],
            ["Y"],
            [parser.parse_node("Y = Mul (X, X)")],
            [helper.make_opsetid("", 18)],
            attributes=["mode"],
            attribute_protos=[helper.make_attribute("alpha", 2.0)],
        )
        text = printer.to_text(function)
        assert "Scale <mode,alpha: float = 2>(X) => (Y)" in text
        reparsed = parser.parse_function(text)
        assert list(reparsed.attribute) == ["mode"]
        assert list(reparsed.attribute_proto) == list(function.attribute_proto)
        assert printer.to_text(reparsed) == text

    def test_untyped_attr_ref_roundtrip(self) -> None:
        node = parser.parse_node("Y = Constant<value_int = @ref_val>()")
        text = printer.to_text(node)
        assert "value_int = @ref_val" in text
        reparsed = parser.parse_node(text)
        assert printer.to_text(reparsed) == text
        assert reparsed.attribute[0].ref_attr_name == "ref_val"
        assert reparsed.attribute[0].type == onnx.AttributeProto.UNDEFINED

    def test_ir1_attribute_without_type_roundtrip(self) -> None:
        node = helper.make_node("ATen", ["X"], ["Y"])
        attr = node.attribute.add()
        attr.name = ".o"
        attr.i = 7
        text = printer.to_text(node)
        assert '".o": int = 7' in text
        reparsed = parser.parse_node(text)
        assert printer.to_text(reparsed) == text
        assert reparsed.attribute[0].name == ".o"
        assert reparsed.attribute[0].i == 7

    def test_node_quoted_domain_op_and_overload_roundtrip(self) -> None:
        node = helper.make_node(
            "bad op", ["X"], ["Y"], domain="my-domain", overload="v 1"
        )
        text = printer.to_text(node)
        assert '"my-domain"."bad op":"v 1"' in text
        reparsed = parser.parse_node(text)
        assert printer.to_text(reparsed) == text
        assert (reparsed.domain, reparsed.op_type, reparsed.overload) == (
            "my-domain",
            "bad op",
            "v 1",
        )

    def test_function_quoted_attribute_roundtrip(self) -> None:
        fn = helper.make_function(
            "my-domain",
            "MyFn",
            ["X"],
            ["Y"],
            [helper.make_node("Identity", ["X"], ["Y"])],
            [helper.make_opsetid("", 19)],
            attributes=["bad-attr"],
        )
        text = printer.to_text(fn)
        assert '<"bad-attr">' in text
        reparsed = parser.parse_function(text)
        assert printer.to_text(reparsed) == text
        assert list(reparsed.attribute) == ["bad-attr"]

    @pytest.mark.parametrize("io_name", ["seq", "float", "map", "optional"])
    def test_function_type_keyword_io_name_roundtrip(self, io_name: str) -> None:
        fn = helper.make_function(
            "my.domain",
            "MyFn",
            [io_name],
            [io_name],
            [helper.make_node("Identity", [io_name], [io_name])],
            [helper.make_opsetid("", 19)],
        )
        text = printer.to_text(fn)
        reparsed = parser.parse_function(text)
        assert printer.to_text(reparsed) == text
        assert list(reparsed.input) == [io_name]
        assert list(reparsed.output) == [io_name]

    def test_empty_string_tensor_and_strings_attribute_roundtrip(self) -> None:
        node = helper.make_node(
            "Constant",
            [],
            ["Y"],
            value=helper.make_tensor("u", onnx.TensorProto.STRING, [0], []),
        )
        empty_strings_attr = node.attribute.add()
        empty_strings_attr.name = "tags"
        empty_strings_attr.type = onnx.AttributeProto.STRINGS
        text = printer.to_text(node)
        assert "string[0] u {}" in text
        assert "tags: strings = []" in text
        reparsed = parser.parse_node(text)
        assert printer.to_text(reparsed) == text
        assert list(reparsed.attribute[0].t.string_data) == []
        assert list(reparsed.attribute[1].strings) == []
