# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import locale
import platform

import numpy as np
import pytest

import onnx
import onnx.numpy_helper
from onnx import GraphProto, OperatorSetIdProto, TensorProto, checker


def _parse_initializer(text: str) -> TensorProto:
    """Parse a tensor literal such as ``int4[2] t = {1, 2}`` as a graph initializer."""
    tensor_type = text.split(maxsplit=1)[0]
    graph = onnx.parser.parse_graph(
        f"g () => ({tensor_type} y) <{text}> {{ y = Identity(t) }}"
    )
    return graph.initializer[0]


class TestBasicFunctions:
    def check_graph(self, graph: GraphProto) -> None:
        assert len(graph.node) == 3
        assert graph.node[0].op_type == "MatMul"
        assert graph.node[1].op_type == "Add"
        assert graph.node[2].op_type == "Softmax"

    def test_parse_graph(self) -> None:
        input = """
           agraph (float[N, 128] X, float[128,10] W, float[10] B) => (float[N] C)
           {
              T = MatMul(X, W)
              S = Add(T, B)
              C = Softmax(S)
           }
           """
        input = " \t\n\v\f\r# leading comment\n" + input + "# trailing comment"
        graph = onnx.parser.parse_graph(input)
        self.check_graph(graph)

    def test_parse_model(self) -> None:
        input = """
           <
             ir_version: 7,
             opset_import: [ "" : 10, "com.microsoft": 1]
           >
           agraph (float[N, 128] X, float[128,10] W, float[10] B) => (float[N] C)
           {
              T = MatMul(X, W)
              S = Add(T, B)
              C = Softmax(S)
           }
           """
        model = onnx.parser.parse_model(input)
        assert model.ir_version == 7
        assert len(model.opset_import) == 2
        self.check_graph(model.graph)

    @pytest.mark.parametrize(
        "literal",
        [
            'float[1] w = ["location": "weights.bin"] {1.0}',
            'float[1] w = {1.0} ["location": "weights.bin"]',
        ],
    )
    def test_external_initializer_cannot_also_have_values(self, literal: str) -> None:
        model_text = (
            '<ir_version: 8, opset_import: ["": 18]> '
            "g (float[1] x) => (float[1] y) "
            f"<{literal}> {{ y = Add(x, w) }}"
        )
        with pytest.raises(onnx.parser.ParseError):
            onnx.parser.parse_model(model_text)

    @pytest.mark.parametrize(
        "literal",
        [
            'float[1] w = ["location": "weights.bin"]',
            'float[1] w = ["location": "weights.bin", "raw_data": "AAAA"]',
        ],
    )
    def test_parsed_external_initializer_has_no_inline_raw_data(
        self, literal: str
    ) -> None:
        model_text = (
            '<ir_version: 8, opset_import: ["": 18]> '
            "g (float[1] x) => (float[1] y) "
            f"<{literal}> {{ y = Add(x, w) }}"
        )
        tensor = onnx.parser.parse_model(model_text).graph.initializer[0]
        assert tensor.data_location == TensorProto.EXTERNAL
        assert not tensor.HasField("raw_data")

    def test_parse_graph_error(self) -> None:
        input = """
           agraph (float[N, 128] X, float[128,10] W, float[10] B) => (float[N] C)
           {
              T = MatMul[X, W]
              S = Add(T, B)
              C = Softmax(S)
           }
           """
        with pytest.raises(
            onnx.parser.ParseError, match=r"Error context: +T = MatMul\[X, W\]"
        ):
            onnx.parser.parse_graph(input)

    def test_parse_model_error(self) -> None:
        input = """
           <
             ir_version: 7,
             opset_import: [ "" : 10   "com.microsoft": 1]
           >
           agraph (float[N, 128] X, float[128,10] W, float[10] B) => (float[N] C)
           {
              T = MatMul(X, W)
              S = Add(T, B)
              C = Softmax(S)
           }
           """
        with pytest.raises(onnx.parser.ParseError):
            onnx.parser.parse_model(input)

    def test_parse_function_with_attributes(self) -> None:
        input = """
            <
            ir_version: 9,
            opset_import: [ "" : 15, "custom_domain" : 1],
            producer_name: "FunctionProtoTest",
            producer_version: "1.0",
            model_version: 1,
            doc_string: "A test model for model local functions."
          >
         agraph (float[N] x) => (float[N] out)
         {
            out = custom_domain.Selu<alpha=2.0, gamma=3.0>(x)
         }
         <
         domain: "custom_domain",
         opset_import: [ "" : 15],
         doc_string: "Test function proto"
         >
           Selu
           <alpha: float=1.67326319217681884765625, gamma: float=1.05070102214813232421875>
           (X) => (C)
           {
               constant_alpha = Constant<value_float: float=@alpha>()
               constant_gamma = Constant<value_float: float=@gamma>()
               alpha_x = CastLike(constant_alpha, X)
               gamma_x = CastLike(constant_gamma, X)
               exp_x = Exp(X)
               alpha_x_exp_x = Mul(alpha_x, exp_x)
               alpha_x_exp_x_ = Sub(alpha_x_exp_x, alpha_x)
               neg = Mul(gamma_x, alpha_x_exp_x_)
               pos = Mul(gamma_x, X)
               _zero = Constant<value_float=0.0>()
               zero = CastLike(_zero, X)
               less_eq = LessOrEqual(X, zero)
               C = Where(less_eq, neg, pos)
           }
        """

        model = onnx.parser.parse_model(input)
        checker.check_model(model)

    def test_parse_function_rejects_invalid_attribute_default(self) -> None:
        function_text = "f <a: int = 1.0> () => () {}"

        with pytest.raises(
            onnx.parser.ParseError, match="Mismatch between expected type"
        ):
            onnx.parser.parse_function(function_text)

    @pytest.mark.parametrize(
        "graph_text, expected_attribute",
        [
            (
                "agraph (float[N] x) => (float[N] out) { out = custom_domain.Selu(x) }",
                {},
            ),
            (
                "agraph (float[N] x) => (float[N] out) { out = custom_domain.Selu<alpha=2.0>(x) }",
                {"alpha": 2.0},
            ),
            (
                "agraph (float[N] x) => (float[N] out) { out = custom_domain.Selu<gamma=3.0>(x) }",
                {"gamma": 3.0},
            ),
            (
                "agraph (float[N] x) => (float[N] out) { out = custom_domain.Selu<alpha=2.0, gamma=3.0>(x) }",
                {"alpha": 2.0, "gamma": 3.0},
            ),
        ],
    )
    def test_composite_parse_function_with_attributes(
        self, graph_text: str, expected_attribute: dict
    ) -> None:
        default_alpha = 1.67326319217681884765625
        default_gamma = 1.05070102214813232421875

        def expect_custom_node_attribute(node, attributes):
            for key in attributes:
                match_attr = [attr for attr in node.attribute if attr.name == key]
                assert len(match_attr) == 1
                assert match_attr[0].f == attributes[key]

        def expect_model_function_attribute(model):
            assert len(model.functions[0].attribute_proto) == 2
            attr_proto_alpha = [
                attr_proto
                for attr_proto in model.functions[0].attribute_proto
                if attr_proto.name == "alpha"
            ]
            assert len(attr_proto_alpha) == 1 and attr_proto_alpha[0].f == default_alpha
            attr_proto_gamma = [
                attr_proto
                for attr_proto in model.functions[0].attribute_proto
                if attr_proto.name == "gamma"
            ]
            assert len(attr_proto_gamma) == 1 and attr_proto_gamma[0].f == default_gamma

        function_text = f"""
         <
         domain: "custom_domain",
         opset_import: [ "" : 15],
         doc_string: "Test function proto"
         >
           Selu
           <alpha: float={default_alpha}, gamma: float={default_gamma}>
           (X) => (C)
           {{
               constant_alpha = Constant<value_float: float=@alpha>()
               constant_gamma = Constant<value_float: float=@gamma>()
               alpha_x = CastLike(constant_alpha, X)
               gamma_x = CastLike(constant_gamma, X)
               exp_x = Exp(X)
               alpha_x_exp_x = Mul(alpha_x, exp_x)
               alpha_x_exp_x_ = Sub(alpha_x_exp_x, alpha_x)
               neg = Mul(gamma_x, alpha_x_exp_x_)
               pos = Mul(gamma_x, X)
               _zero = Constant<value_float=0.0>()
               zero = CastLike(_zero, X)
               less_eq = LessOrEqual(X, zero)
               C = Where(less_eq, neg, pos)
           }}
        """

        functions = [onnx.parser.parse_function(function_text)]
        graph = onnx.parser.parse_graph(graph_text)
        opset_imports = [
            OperatorSetIdProto(domain="", version=15),
            OperatorSetIdProto(domain="custom_domain", version=1),
        ]

        model = onnx.helper.make_model(
            graph, functions=functions, opset_imports=opset_imports
        )
        checker.check_model(model)

        expect_model_function_attribute(model)
        expect_custom_node_attribute(model.graph.node[0], expected_attribute)

    def test_parse_node(self):
        node = onnx.parser.parse_node(
            "out1, out2 = SomeDomain.SomeOp <attr1 = 1> (in1, in2)"
        )
        assert list(node.input) == ["in1", "in2"]
        assert list(node.output) == ["out1", "out2"]
        assert len(node.attribute) == 1
        attr_val = onnx.helper.get_node_attr_value(node, "attr1")
        assert attr_val == 1
        assert node.domain == "SomeDomain"
        assert node.op_type == "SomeOp"

    def test_parse_list_of_tensors_graphs_and_types(self):
        node = onnx.parser.parse_node(
            """
            y = custom_domain.Foo <
                tensors = [float[1] {1.0}, int64[2] {2, 3}],
                graphs: graphs = [g (float[1] a) => (float[1] b) { b = Identity (a) }],
                types = [float[2], int64]
            > ()
            """
        )
        tensors, graphs, types = node.attribute
        assert tensors.type == onnx.AttributeProto.TENSORS
        assert [onnx.numpy_helper.to_array(t).tolist() for t in tensors.tensors] == [
            [1.0],
            [2, 3],
        ]
        assert graphs.type == onnx.AttributeProto.GRAPHS
        assert [g.name for g in graphs.graphs] == ["g"]
        assert types.type == onnx.AttributeProto.TYPE_PROTOS
        assert [t.tensor_type.elem_type for t in types.type_protos] == [
            TensorProto.FLOAT,
            TensorProto.INT64,
        ]

    def test_print_and_parse_list_of_tensors(self):
        node = onnx.helper.make_node(
            "Foo",
            [],
            ["y"],
            domain="custom_domain",
            ts=[onnx.numpy_helper.from_array(np.array([1, 2], dtype=np.float32))],
        )
        parsed = onnx.parser.parse_node(onnx.printer.to_text(node))
        (attr,) = parsed.attribute
        assert attr.type == onnx.AttributeProto.TENSORS
        (tensor,) = attr.tensors
        np.testing.assert_array_equal(
            onnx.numpy_helper.to_array(tensor), np.array([1, 2], dtype=np.float32)
        )

    def test_parse_float_attribute_from_int_literal(self):
        model = onnx.parser.parse_model(
            """
            <
              ir_version: 9,
              opset_import: [ "" : 18, "custom_domain" : 1]
            >
            agraph (float[N] x) => (float[N] out)
            {
              out = custom_domain.Foo<ord: float = 2>(x)
            }
            """
        )
        attr = model.graph.node[0].attribute[0]
        assert attr.type == onnx.AttributeProto.FLOAT
        assert attr.HasField("f")
        assert not attr.HasField("i")
        assert attr.f == 2.0

    def test_missing_identifier(self):
        node = onnx.parser.parse_node("= SomeOp ()")
        assert list(node.input) == []
        assert list(node.output) == []
        node = onnx.parser.parse_node(", = SomeOp (,)")
        assert list(node.input) == [""]
        assert list(node.output) == [""]
        node = onnx.parser.parse_node("x, = SomeOp (y,)")
        assert list(node.input) == ["y"]
        assert list(node.output) == ["x"]
        node = onnx.parser.parse_node(",x = SomeOp (,y)")
        assert list(node.input) == ["", "y"]
        assert list(node.output) == ["", "x"]

    def test_quoted_empty_identifier(self):
        node = onnx.parser.parse_node('"" = SomeOp ("")')
        assert list(node.input) == [""]
        assert list(node.output) == [""]
        node = onnx.parser.parse_node('"",x = SomeOp ("",y)')
        assert list(node.input) == ["", "y"]
        assert list(node.output) == ["", "x"]

    def test_quoted_string_symbolic_dim(self):
        # Test parsing a quoted string as a symbolic dimension (non-identifier dim_param)
        graph = onnx.parser.parse_graph(
            'agraph (float["M + N"] x) => (float["M + N"] y) { y = Identity(x) }'
        )
        assert graph.input[0].type.tensor_type.shape.dim[0].dim_param == "M + N"
        assert graph.output[0].type.tensor_type.shape.dim[0].dim_param == "M + N"

    @pytest.mark.parametrize(
        "test_literal, expect_exception",
        [
            ("not_a_good_float", True),
            ("inf1", True),
            ("-inf1", True),
            ("nan0", True),
            ("-nan0", True),
            ("naninf", True),
            ("inf", False),
            ("-inf", False),
            ("infinity", False),
            ("-infinity", False),
            ("nan", False),
            ("-NaN", False),
        ],
    )
    def test_parse_various_float_values(self, test_literal, expect_exception):
        model_text = f"""
        <
        ir_version: 8,
        opset_import: ["" : 18, "this" : 1],
        producer_name: "FunctionProtoTest",
        producer_version: "1.0"
        >
        _func () => ()
        {{
        tmp = Constant <value_float = {test_literal}>()
        }}
        """
        if expect_exception:
            with pytest.raises(onnx.parser.ParseError):
                onnx.parser.parse_model(model_text)
        else:
            model = onnx.parser.parse_model(model_text)
            assert model.ir_version == 8
            assert model.producer_name == "FunctionProtoTest"
            assert model.producer_version == "1.0"
            assert len(model.graph.node) == 1
            assert len(model.graph.node[0].attribute) == 1
            assert model.graph.node[0].attribute[0].name == "value_float"
            assert model.graph.node[0].attribute[0].type == onnx.AttributeProto.FLOAT
            assert str(model.graph.node[0].attribute[0].f) == str(float(test_literal))

    @pytest.mark.parametrize(
        "name, itype",
        [
            ("bfloat16", TensorProto.BFLOAT16),
            ("bool", TensorProto.BOOL),
            ("complex64", TensorProto.COMPLEX64),
            ("complex128", TensorProto.COMPLEX128),
            ("double", TensorProto.DOUBLE),
            ("float16", TensorProto.FLOAT16),
            ("float", TensorProto.FLOAT),
            ("float8e4m3fn", TensorProto.FLOAT8E4M3FN),
            ("float8e4m3fnuz", TensorProto.FLOAT8E4M3FNUZ),
            ("float8e5m2", TensorProto.FLOAT8E5M2),
            ("float8e5m2fnuz", TensorProto.FLOAT8E5M2FNUZ),
            ("int2", TensorProto.INT2),
            ("int4", TensorProto.INT4),
            ("int8", TensorProto.INT8),
            ("int16", TensorProto.INT16),
            ("int32", TensorProto.INT32),
            ("int64", TensorProto.INT64),
            ("string", TensorProto.STRING),
            ("uint2", TensorProto.UINT2),
            ("uint4", TensorProto.UINT4),
            ("uint8", TensorProto.UINT8),
            ("uint16", TensorProto.UINT16),
            ("uint32", TensorProto.UINT32),
            ("uint64", TensorProto.UINT64),
            ("float4e2m1", TensorProto.FLOAT4E2M1),
            ("float6e2m3", TensorProto.FLOAT6E2M3),
            ("float6e3m2", TensorProto.FLOAT6E3M2),
        ],
    )
    def test_parse_graph_types(self, name, itype) -> None:
        w = '{"0"}' if itype == TensorProto.STRING else "{0}"
        text_graph = f"""
           <
             ir_version: 10,
             opset_import: [ "" : 19]
           >
           agraph (float[N] X) => ({name}[N] C)
           <
             {name}[1] weight = {w}
           >
           {{
              C = Cast<to={itype}>(X)
           }}
           """
        graph = onnx.parser.parse_model(text_graph)
        assert len(graph.graph.node) == 1

    @pytest.mark.parametrize(
        ("name", "itype", "values"),
        [
            ("int4", TensorProto.INT4, [1, 2, 3, -4, 5, -8, 7]),
            ("uint4", TensorProto.UINT4, [1, 2, 3, 15, 5, 0, 7]),
            ("int2", TensorProto.INT2, [1, -2, 0, -1, 1]),
            ("uint2", TensorProto.UINT2, [1, 2, 3, 0, 1]),
        ],
    )
    def test_parse_packed_integer_tensor_literal(self, name, itype, values) -> None:
        literal = ", ".join(map(str, values))
        tensor = _parse_initializer(f"{name}[{len(values)}] t = {{{literal}}}")
        expected = onnx.helper.make_tensor("t", itype, [len(values)], values)
        assert list(tensor.int32_data) == list(expected.int32_data)
        np.testing.assert_array_equal(
            onnx.numpy_helper.to_array(tensor).astype(np.int64), values
        )
        onnx.checker.check_tensor(tensor)

    def test_parse_float4e2m1_tensor_literal_is_packed(self) -> None:
        # Like other low-precision float literals, float4e2m1 values are bit codes.
        tensor = _parse_initializer("float4e2m1[5] t = {1, 2, 3, 4, 15}")
        assert list(tensor.int32_data) == [0x21, 0x43, 0x0F]
        np.testing.assert_array_equal(
            onnx.numpy_helper.to_array(tensor).astype(np.float32),
            [0.5, 1.0, 1.5, 2.0, -6.0],
        )

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("int4", "8"),
            ("int4", "-9"),
            ("uint4", "16"),
            ("uint4", "-1"),
            ("float4e2m1", "16"),
            ("int2", "2"),
            ("int2", "-3"),
            ("uint2", "4"),
        ],
    )
    def test_parse_packed_tensor_literal_out_of_range(self, name, value) -> None:
        with pytest.raises(onnx.parser.ParseError):
            _parse_initializer(f"{name}[1] t = {{{value}}}")

    def test_locale_independent_float_parsing(self) -> None:
        """Regression test: float parsing must work under non-US locales.

        See https://github.com/onnx/onnx/issues/8111
        """
        original_locale = locale.setlocale(locale.LC_NUMERIC, None)

        def restore_locale() -> None:
            locale.setlocale(locale.LC_NUMERIC, original_locale)

        # Try to set a locale with comma as decimal separator.
        # Use platform-appropriate locale names.
        is_windows = platform.system() == "Windows"
        candidates = (
            ("German_Germany.1252", "French_France.1252")
            if is_windows
            else ("de_DE.UTF-8", "fr_FR.UTF-8")
        )
        locale_set = False
        for candidate in candidates:
            try:
                locale.setlocale(locale.LC_NUMERIC, candidate)
                locale_set = True
                break
            except locale.Error:
                continue

        if not locale_set:
            restore_locale()
            pytest.skip("No locale with comma decimal separator available")

        try:
            model_text = """
            <ir_version: 7, opset_import: ["" : 13]>
            agraph (float[1, 5] X) => (float[1, 5] Y) {
                Y = LeakyRelu <alpha = 0.123> (X)
            }
            """
            model = onnx.parser.parse_model(model_text)
            node = model.graph.node[0]
            assert node.attribute[0].name == "alpha"
            alpha = node.attribute[0].f
            assert alpha == pytest.approx(0.123, abs=1e-5), (
                "Float attribute misparsed under non-US locale"
            )
        finally:
            restore_locale()
