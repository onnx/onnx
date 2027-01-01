// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <clocale>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

#include "gtest/gtest.h"
#include "onnx/checker.h"
#include "onnx/defs/parser.h"
#include "onnx/defs/printer.h"

namespace ONNX_NAMESPACE::Test {

template <typename T>
static void Parse(T& parsedData, std::string_view input) {
  OnnxParser parser(input);
  auto status = parser.Parse(parsedData);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";
  // Extra checks for printer:
  // Check we can convert data back to text form.
  std::string text1 = ProtoToString(parsedData);
  // Check that we can round-trip between the two representations.
  // We cannot expect equality between text1 and input due to white-space and syntactic sugar,
  // so, we convert it once more, and check for equality.
  T temp;
  // Pass a string_view to exercise the std::string_view overload explicitly.
  status = OnnxParser::Parse(temp, std::string_view(text1));
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  std::string text2 = ProtoToString(temp);
  EXPECT_EQ(text1, text2);
}

template <typename T>
static void ExpectParseFailure(T& parsedData, std::string_view input) {
  auto status = OnnxParser::Parse(parsedData, input);
  EXPECT_FALSE(status.IsOK());
}

static void CheckModel(std::string_view code) {
  ModelProto model;
  Parse(model, code);

  checker::check_model(model);
}

TEST(ParserTest, EscapeStringLiteral) {
  OnnxParser parser(R"(
    "123\"56\\89"
  )");

  std::string s;
  auto status = parser.ParserBase::Parse(s);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";
  EXPECT_EQ(s, std::string("123\"56\\89"));
}

TEST(ParserTest, NonNulTerminatedStringView) {
  // The view is just "inf"; the backing buffer continues with a digit. A buffer
  // over-read past the view would see '9' and reject the valid float literal.
  std::string backing = "inf9";
  std::string_view view(backing.data(), 3);
  OnnxParser parser(view);
  float val = 0.0f;
  auto status = parser.ParserBase::Parse(val);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(std::isinf(val));
  EXPECT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";
}

TEST(ParserTest, IntegerLiteralBoundaries) {
  for (const auto expected : {std::numeric_limits<int64_t>::min(), int64_t{0}, std::numeric_limits<int64_t>::max()}) {
    const auto text = std::to_string(expected);
    ParserBase parser(text);
    int64_t value = 0;
    const auto status = parser.Parse(value);
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    EXPECT_EQ(value, expected);
    EXPECT_TRUE(parser.EndOfInput());
  }
  for (const auto expected : {uint64_t{0}, std::numeric_limits<uint64_t>::max()}) {
    const auto text = std::to_string(expected);
    ParserBase parser(text);
    uint64_t value = 0;
    const auto status = parser.Parse(value);
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    EXPECT_EQ(value, expected);
    EXPECT_TRUE(parser.EndOfInput());
  }
}

TEST(ParserTest, IntegerLiteralRangeErrors) {
  for (const auto* text : {"9223372036854775808", "-9223372036854775809"}) {
    SCOPED_TRACE(text);
    ParserBase parser(text);
    int64_t value = 17;
    const auto status = parser.Parse(value);
    EXPECT_FALSE(status.IsOK());
    EXPECT_EQ(value, 17);
  }
  for (const auto* text : {"18446744073709551616", "-1", "-0", "-000"}) {
    SCOPED_TRACE(text);
    ParserBase parser(text);
    uint64_t value = 17;
    const auto status = parser.Parse(value);
    EXPECT_FALSE(status.IsOK());
    EXPECT_EQ(value, 17);
  }
}

TEST(ParserTest, IntegerRangeErrorsInProtos) {
  TypeProto type;
  ExpectParseFailure(type, "float[9223372036854775808]");
  AttributeProto attr;
  ExpectParseFailure(attr, "axis = 9223372036854775808");
  ExpectParseFailure(attr, "axes = [0, -9223372036854775809]");
  TensorProto tensor;
  for (const auto* text :
       {"int64[1] = {9223372036854775808}",
        "uint64[1] = {18446744073709551616}",
        "uint64[1] = {-1}",
        "int32[1] = {2147483648}"}) {
    SCOPED_TRACE(text);
    ExpectParseFailure(tensor, text);
  }
}

TEST(ParserTest, IntegerBoundaryValuesInProtos) {
  TypeProto type;
  Parse(type, "float[9223372036854775807]");
  EXPECT_EQ(type.tensor_type().shape().dim(0).dim_value(), std::numeric_limits<int64_t>::max());
  AttributeProto attr;
  Parse(attr, "axes = [-9223372036854775808, 9223372036854775807]");
  ASSERT_EQ(attr.ints_size(), 2);
  EXPECT_EQ(attr.ints(0), std::numeric_limits<int64_t>::min());
  EXPECT_EQ(attr.ints(1), std::numeric_limits<int64_t>::max());
  TensorProto tensor;
  Parse(tensor, "int64[2] = {-9223372036854775808, 9223372036854775807}");
  ASSERT_EQ(tensor.int64_data_size(), 2);
  EXPECT_EQ(tensor.int64_data(0), std::numeric_limits<int64_t>::min());
  EXPECT_EQ(tensor.int64_data(1), std::numeric_limits<int64_t>::max());
  Parse(tensor, "uint64[1] = {18446744073709551615}");
  ASSERT_EQ(tensor.uint64_data_size(), 1);
  EXPECT_EQ(tensor.uint64_data(0), std::numeric_limits<uint64_t>::max());
}

TEST(ParserTest, TypeTest) {
  TypeProto type;

  // 1-dimensional tensor type with symbolic dimension:
  Parse(type, "float[N]");
  EXPECT_TRUE(type.has_tensor_type());
  int float_type = static_cast<int>(TensorProto_DataType::TensorProto_DataType_FLOAT);
  int int32_type = static_cast<int>(TensorProto_DataType::TensorProto_DataType_INT32);
  EXPECT_EQ(type.tensor_type().elem_type(), float_type);
  EXPECT_TRUE(type.tensor_type().has_shape());
  EXPECT_EQ(type.tensor_type().shape().dim_size(), 1);
  EXPECT_EQ(type.tensor_type().shape().dim(0).dim_param(), "N");

  // scalar type:
  Parse(type, "float");
  EXPECT_TRUE(type.has_tensor_type());
  EXPECT_EQ(type.tensor_type().elem_type(), float_type);
  EXPECT_TRUE(type.tensor_type().has_shape());
  EXPECT_EQ(type.tensor_type().shape().dim_size(), 0);

  // tensor type with unknown rank:
  Parse(type, "float[]");
  EXPECT_TRUE(type.has_tensor_type());
  EXPECT_EQ(type.tensor_type().elem_type(), float_type);
  EXPECT_FALSE(type.tensor_type().has_shape());

  // 3-dimensional tensor
  Parse(type, "float[N,M,K]");
  EXPECT_EQ(type.tensor_type().shape().dim_size(), 3);

  // Unspecified dimension (neither symbolic nor constant)
  Parse(type, "float[N,?,K]");
  EXPECT_FALSE(type.tensor_type().shape().dim(1).has_dim_param());
  EXPECT_FALSE(type.tensor_type().shape().dim(1).has_dim_value());

  // sequence type:
  Parse(type, "seq(float[])");
  EXPECT_TRUE(type.has_sequence_type());
  const auto& elttype = type.sequence_type().elem_type();
  EXPECT_TRUE(elttype.has_tensor_type());
  EXPECT_EQ(elttype.tensor_type().elem_type(), float_type);
  EXPECT_FALSE(elttype.tensor_type().has_shape());

  // optional type:
  Parse(type, "optional(float)");
  EXPECT_TRUE(type.has_optional_type());
  const auto& optelttype = type.optional_type().elem_type();
  EXPECT_TRUE(optelttype.has_tensor_type());
  EXPECT_EQ(optelttype.tensor_type().elem_type(), float_type);
  EXPECT_TRUE(optelttype.tensor_type().has_shape());

  // optional type:
  Parse(type, "sparse_tensor(float[1000])");
  EXPECT_TRUE(type.has_sparse_tensor_type());
  EXPECT_EQ(type.sparse_tensor_type().elem_type(), float_type);
  EXPECT_EQ(type.sparse_tensor_type().shape().dim_size(), 1);

  // map type:
  Parse(type, "map(int32, float[N])");
  EXPECT_TRUE(type.has_map_type());
  EXPECT_EQ(type.map_type().key_type(), int32_type);
  const auto& valtype = type.map_type().value_type();
  EXPECT_TRUE(valtype.has_tensor_type());
  EXPECT_EQ(valtype.tensor_type().elem_type(), float_type);
  EXPECT_EQ(valtype.tensor_type().shape().dim_size(), 1);

  // opaque type, with domain and name:
  Parse(type, "opaque(test.domain,MyType)");
  EXPECT_TRUE(type.has_opaque_type());
  EXPECT_EQ(type.opaque_type().domain(), "test.domain");
  EXPECT_EQ(type.opaque_type().name(), "MyType");

  // opaque type, with name only (no domain):
  Parse(type, "opaque(MyType)");
  EXPECT_TRUE(type.has_opaque_type());
  EXPECT_FALSE(type.opaque_type().has_domain());
  EXPECT_EQ(type.opaque_type().name(), "MyType");

  // opaque type, with neither domain nor name:
  Parse(type, "opaque()");
  EXPECT_TRUE(type.has_opaque_type());
  EXPECT_FALSE(type.opaque_type().has_domain());
  EXPECT_FALSE(type.opaque_type().has_name());

  // Quoted string as symbolic dimension (non-identifier dim_param):
  Parse(type, R"(float["M + N"])");
  EXPECT_TRUE(type.has_tensor_type());
  EXPECT_EQ(type.tensor_type().shape().dim_size(), 1);
  EXPECT_EQ(type.tensor_type().shape().dim(0).dim_param(), "M + N");
}

TEST(ParserTest, TensorProtoTest) {
  TensorProto tensorProto;

  // Concrete tensor-type with numeric dimensions expected:
  ExpectParseFailure(tensorProto, "int32[] {1, 2, 3, 4, 5}");

  // Symbolic dimensions are not allowed.
  ExpectParseFailure(tensorProto, "int32[N] {1, 2, 3, 4, 5}");

  Parse(tensorProto, "int32[5] {1, 2, 3, 4, 5}");

  Parse(tensorProto, "int32[5] T {1, 2, 3, 4, 5}");
  EXPECT_EQ(tensorProto.name(), "T");

  Parse(tensorProto, "float[5] {1, 2.0, 3.1, 4, 5.5}");

  Parse(tensorProto, "float[5] {1e1, 2.0e-1, 3.1E-1, 4E+1, 5.5e-10}");

  Parse(tensorProto, R"(string[2] { "Hello", "World" })");

  // String literals with escape character
  Parse(tensorProto, R"(
    string[2] { "Use a \"quoted\" word", "Use a backslash \\ like this." }
  )");
}

TEST(ParserTest, AttributeTest) {
  AttributeProto attr;

  Parse(attr, "x = 2");
  EXPECT_EQ(attr.name(), "x");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_INT);
  EXPECT_EQ(attr.i(), 2);

  Parse(attr, "x = 0.625");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_FLOAT);
  EXPECT_FLOAT_EQ(attr.f(), 0.625);

  Parse(attr, "x : float = 2");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_FLOAT);
  EXPECT_TRUE(attr.has_f());
  EXPECT_FALSE(attr.has_i());
  EXPECT_FLOAT_EQ(attr.f(), 2.0);

  Parse(attr, "x = [2, 4, 6]");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_INTS);
  EXPECT_EQ(attr.ints_size(), 3);

  Parse(attr, "x = [0.125, 0.625]");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_FLOATS);
  EXPECT_EQ(attr.floats_size(), 2);

  Parse(attr, "x = float[3] {2.1, 4.1, 6.1}");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_TENSOR);

  Parse(attr, "x = \"astring\"");
  EXPECT_EQ(attr.name(), "x");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_STRING);
  EXPECT_EQ(attr.s(), "astring");

  Parse(attr, R"(x = ["abc", "def"])");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_STRINGS);

  Parse(attr, "x : ints = @xyz");
  EXPECT_EQ(attr.ref_attr_name(), "xyz");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_INTS);

  Parse(attr, "x : ints = []");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_INTS);
  EXPECT_EQ(attr.ints_size(), 0);

  Parse(attr, R"ONNX(
    body = somegraph (float[N] y, float[N] z) => (float[N] w)
      {
        x = foo(y, z)
        w = bar(x, y)
      }
)ONNX");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_GRAPH);
  EXPECT_EQ(attr.g().node_size(), 2);

  Parse(attr, "type = float[3]");
  EXPECT_EQ(attr.type(), AttributeProto_AttributeType::AttributeProto_AttributeType_TYPE_PROTO);
  EXPECT_TRUE(attr.tp().has_tensor_type());
  int float_type = static_cast<int>(TensorProto_DataType::TensorProto_DataType_FLOAT);
  EXPECT_EQ(attr.tp().tensor_type().elem_type(), float_type);
}

TEST(ParserTest, RejectsExcessivelyNestedTypes) {
  std::string type = "float";
  for (int i = 0; i < 99; ++i) {
    type = "seq(" + type + ")";
  }

  TypeProto parsed_type;
  auto status = OnnxParser::Parse(parsed_type, type);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();

  type = "seq(" + type + ")";
  TypeProto excessive_type;
  status = OnnxParser::Parse(excessive_type, type);
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(status.ErrorMessage().find("Maximum parser recursion depth"), std::string::npos);
}

TEST(ParserTest, RejectsExcessivelyNestedGraphs) {
  std::string graph = "g () => () {}";
  for (int i = 0; i < 99; ++i) {
    graph = "g () => () { = Op <body = " + graph + "> () }";
  }

  GraphProto parsed_graph;
  auto status = OnnxParser::Parse(parsed_graph, graph);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();

  graph = "g () => () { = Op <body = " + graph + "> () }";
  GraphProto excessive_graph;
  status = OnnxParser::Parse(excessive_graph, graph);
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(status.ErrorMessage().find("Maximum parser recursion depth"), std::string::npos);
}

TEST(ParserTest, AttrListTest) {
  const char* code = R"ONNX(
<
    x = 2,
    w = 3
>
)ONNX";

  AttrList attributes;
  Parse(attributes, code);
  EXPECT_EQ(attributes.size(), 2);
  EXPECT_EQ(attributes.Get(0).name(), "x");
  EXPECT_EQ(attributes.Get(1).name(), "w");
}

TEST(ParserTest, DomainOpCallTest) {
  const char* code = "x = somedomain.foo(y, z)";
  NodeProto n;
  Parse(n, code);
}

TEST(ParserTest, OptionalInputTest) {
  const char* code = "x = SomeOp(y, , z)";
  NodeProto n;
  Parse(n, code);
  EXPECT_EQ(n.input_size(), 3);
  EXPECT_EQ(n.input(0), "y");
  EXPECT_EQ(n.input(1), "");
  EXPECT_EQ(n.input(2), "z");
}

TEST(ParserTest, LeadingOptionalInputTest) {
  const char* code = "x = SomeOp( , z)";
  NodeProto n;
  Parse(n, code);
  EXPECT_EQ(n.input_size(), 2);
  EXPECT_EQ(n.input(0), "");
  EXPECT_EQ(n.input(1), "z");
}

TEST(ParserTest, LeadingOptionalInputTest2) {
  const char* code = "x = SomeOp(\"\" , z)";
  NodeProto n;
  Parse(n, code);
  EXPECT_EQ(n.input_size(), 2);
  EXPECT_EQ(n.input(0), "");
  EXPECT_EQ(n.input(1), "z");
}

TEST(ParserTest, OptionalInputTest2) {
  const char* code = "x = SomeOp(y, \"\", z)";
  NodeProto n;
  Parse(n, code);
  EXPECT_EQ(n.input_size(), 3);
  EXPECT_EQ(n.input(0), "y");
  EXPECT_EQ(n.input(1), "");
  EXPECT_EQ(n.input(2), "z");
}

TEST(ParserTest, NodeTest) {
  const char* code = "x = foo(y, z)";
  NodeProto n;
  Parse(n, code);

  EXPECT_EQ(n.input_size(), 2);
  EXPECT_EQ(n.input(0), "y");
  EXPECT_EQ(n.input(1), "z");
  EXPECT_EQ(n.output_size(), 1);
  EXPECT_EQ(n.output(0), "x");
  EXPECT_EQ(n.op_type(), "foo");

  NodeList nl;
  Parse(nl, R"ONNX(
      {
       sub_result = Sub(limit, start)
       sub_result_casted = Cast<to = 1>(sub_result)
       delta_casted = Cast<to = 1>(delta)
       div_result = Div(sub_result_casted, delta_casted)
       ceil_result = Ceil(div_result)
       ceil_result_relu = Relu(ceil_result)
       ceil_result_relu_int = Cast<to = 7>(ceil_result_relu)
       ceil_result_relu_bool = Cast<to = 9>(ceil_result_relu)
       variadic_output, output = Loop (ceil_result_relu_int, ceil_result_relu_bool, start)
       }
       )ONNX");
}

TEST(ParserTest, NodeLabelTest) {
  const char* code = "[node1] x = foo(y, z)";
  NodeProto n;
  Parse(n, code);
  EXPECT_EQ(n.name(), "node1");

  NodeList nl;
  Parse(nl, R"ONNX( {
     [node1] x = foo(y, z)
     [node2] w = bar(x, y)
     s = foobar(x, w)
  } )ONNX");
  EXPECT_EQ(nl.Get(0).name(), "node1");
  EXPECT_EQ(nl.Get(1).name(), "node2");
  EXPECT_FALSE(nl.Get(2).has_name());
}

TEST(ParserTest, QualifiedOpNameTest) {
  const char* code = "x = com.example.foo(y, z)";
  NodeProto n;
  Parse(n, code);

  EXPECT_EQ(n.domain(), "com.example");
  EXPECT_EQ(n.op_type(), "foo");
}

TEST(ParserTest, NodeListTest) {
  const char* code = R"ONNX(
{
    x = foo(y, z)
    w = bar(x, y)
}
)ONNX";

  GraphProto graph;
  Parse(*graph.mutable_node(), code);

  EXPECT_EQ(graph.node_size(), 2);
  EXPECT_EQ(graph.node(0).op_type(), "foo");
  EXPECT_EQ(graph.node(1).op_type(), "bar");
}

TEST(ParserTest, NodeAttrTest1) {
  const char* code = "x = foo <a = 100, b = 200.5, c = \"astring\"> (y, z)";
  NodeProto n;
  Parse(n, code);

  EXPECT_EQ(n.attribute_size(), 3);
  EXPECT_EQ(n.attribute(0).name(), "a");
  EXPECT_EQ(n.attribute(1).name(), "b");
  EXPECT_EQ(n.attribute(2).name(), "c");
}

TEST(ParserTest, NodeAttrTest2) {
  const char* code = R"(x = foo <d = [5, 10], e = [0.55, 0.66], f = ["str1", "str2"]> (y, z))";
  NodeProto n;
  Parse(n, code);
  EXPECT_EQ(n.attribute_size(), 3);
}

TEST(ParserTest, GraphTest) {
  const char* code = R"ONNX(
agraph (float[N] y, float[N] z) => (float[N] w)
<float[2] w1 = {1.0, 2.0}, float[3] w2 = {4.0, 5.0, 6.0}, float[N] x>
{
    # This is a comment.
    x = foo(y, z, w1) # More comments.
    w = bar(x, y, w2)
}
)ONNX";

  GraphProto graph;
  Parse(graph, code);

  EXPECT_EQ(graph.name(), "agraph");
  EXPECT_EQ(graph.input_size(), 2);
  EXPECT_EQ(graph.output_size(), 1);
  EXPECT_EQ(graph.node_size(), 2);
  EXPECT_EQ(graph.initializer_size(), 2);
  EXPECT_EQ(graph.value_info_size(), 1);
}

TEST(ParserTest, GraphPartialTypeTest) {
  const char* code = R"ONNX(
agraph (float[N] y, z) => (float[N] w)
{
    x = foo(y, z)
    w = bar(x, y)
}
)ONNX";

  GraphProto graph;
  Parse(graph, code);

  EXPECT_EQ(graph.name(), "agraph");
  EXPECT_EQ(graph.input_size(), 2);
  EXPECT_EQ(graph.output_size(), 1);
}

TEST(ParserTest, FunctionTest) {
  const char* code = R"ONNX(
<
  opset_import: [ "" : 10 ],
  domain: "ai.onnx.ml",
  doc_string: "A function test case."
>
f (y, z) => (w)
{
    x = Add(y, z)
    w = Mul(x, y)
}
)ONNX";

  FunctionProto fp;
  Parse(fp, code);

  EXPECT_EQ(fp.name(), "f");
  EXPECT_EQ(fp.input_size(), 2);
  EXPECT_EQ(fp.output_size(), 1);
  EXPECT_EQ(fp.node_size(), 2);
  EXPECT_EQ(fp.attribute_size(), 0);
  EXPECT_EQ(fp.opset_import_size(), 1);
}

TEST(ParserTest, FunctionValueInfoTest) {
  const char* code = R"ONNX(
<
  opset_import: [ "" : 10 ],
  domain: "ai.onnx.ml",
  doc_string: "A function test case."
>
f (float[N] y, float[N] z) => (float[N] w)
{
    x = Add(y, z)
    w = Mul(x, y)
}
)ONNX";

  FunctionProto fp;
  Parse(fp, code);

  EXPECT_EQ(fp.input_size(), 2);
  EXPECT_EQ(fp.output_size(), 1);
  ASSERT_EQ(fp.value_info_size(), 3);
  EXPECT_EQ(fp.value_info(0).name(), "y");
  EXPECT_EQ(fp.value_info(1).name(), "z");
  EXPECT_EQ(fp.value_info(2).name(), "w");
}

TEST(ParserTest, FunctionValueInfoTest2) {
  const char* code = R"ONNX(
<
  opset_import: [ "" : 10 ],
  domain: "ai.onnx.ml",
  doc_string: "A function test case."
>
f (float[N] y, float[N] z) => (float[N] w)
<float[N] x>
{
    x = Add(y, z)
    w = Mul(x, y)
}
)ONNX";

  FunctionProto fp;
  Parse(fp, code);

  EXPECT_EQ(fp.input_size(), 2);
  EXPECT_EQ(fp.value_info_size(), 4);
  ASSERT_EQ(fp.output_size(), 1);
  EXPECT_EQ(fp.value_info(0).name(), "y");
  EXPECT_EQ(fp.value_info(1).name(), "z");
  EXPECT_EQ(fp.value_info(2).name(), "w");
  EXPECT_EQ(fp.value_info(3).name(), "x");
}

TEST(ParserTest, FunctionValueInfoTest3) {
  const char* code = R"ONNX(
<
  opset_import: [ "" : 10 ],
  domain: "ai.onnx.ml",
  doc_string: "A function test case."
>
f (float[N] y, z) => (float[N] w)
<float[N] x, float[N] t>
{
    x = Add(y, z)
    t = Add(x, x)
    w = Mul(t, y)
}
)ONNX";

  FunctionProto fp;
  Parse(fp, code);

  EXPECT_EQ(fp.input_size(), 2);
  ASSERT_EQ(fp.value_info_size(), 4);
  EXPECT_EQ(fp.output_size(), 1);
  EXPECT_EQ(fp.value_info(0).name(), "y");
  EXPECT_EQ(fp.value_info(1).name(), "w");
  EXPECT_EQ(fp.value_info(2).name(), "x");
  EXPECT_EQ(fp.value_info(3).name(), "t");
}

TEST(ParserTest, InitializerTest) {
  const char* code = R"ONNX(
agraph (float y = {1.0}, float[N] z) => (float[N] w)
<float[2] w1 = {1.0, 2.0}, float[3] w2 = {4.0, 5.0, 6.0}, float[N] x>
{
    x = foo(y, z, w1)
    w = bar(x, y, w2)
}
)ONNX";

  GraphProto graph;
  Parse(graph, code);

  EXPECT_EQ(graph.input_size(), 2);
  EXPECT_EQ(graph.output_size(), 1);
  EXPECT_EQ(graph.initializer_size(), 3); // y, w1, w2
  EXPECT_EQ(graph.value_info_size(), 1); // x
}

TEST(ParserTest, IfNodeTest) {
  const char* code = R"ONNX(
z = If (b) <
    then_branch = g1 () => (float[N] z_then)
      {
        z_then = foo(y)
      },
    else_branch = g2 () => (float[N] z_else)
      {
        z_else = bar(x)
      }
    >
)ONNX";

  NodeProto node;
  Parse(node, code);
  EXPECT_EQ(node.input_size(), 1);
  EXPECT_EQ(node.output_size(), 1);
  EXPECT_EQ(node.attribute_size(), 2);
}

TEST(ParserTest, ModelTest) {
  const char* code = R"ONNX(
<
  ir_version: 7,
  opset_import: [ "ai.onnx.ml" : 10 ],
  producer_name: "ParserTest",
  producer_version: "1.0",
  domain: "ai.onnx.ml",
  model_version: 1,
  doc_string: "A parser test case model.",
  metadata_props: [ "somekey" : "somevalue", "key2" : "value2" ]
>
agraph (float[N] y, float[N] z) => (float[N] w)
{
    x = foo(y, z)
    w = bar(x, y)
}
)ONNX";

  ModelProto model;
  Parse(model, code);

  EXPECT_EQ(model.graph().input_size(), 2);
  EXPECT_EQ(model.graph().output_size(), 1);
  EXPECT_EQ(model.graph().node_size(), 2);
}

TEST(ParserTest, ModelCheckTest) {
  const char* code = R"ONNX(
<
  ir_version: 7,
  opset_import: [ "" : 10 ]
>
agraph (float[N, 128] X, float[128,10] W, float[10] B) => (float[N] C)
{
    T = MatMul(X, W)
    S = Add(T, B)
    C = Softmax(S)
}
)ONNX";

  CheckModel(code);
}

TEST(ParserTest, IfModelTest) {
  const char* code = R"ONNX(
<
  ir_version: 7,
  opset_import: [ "" : 13 ]
>
iftest (bool b, float[128] X, float[128] Y) => (float[128] Z)
{
  Z = If (b) <
      then_branch = g1 () => (float[128] z_then) { z_then = Identity(X) },
      else_branch = g2 () => (float[128] z_else) { z_else = Identity(Y) }
      >
}
)ONNX";

  CheckModel(code);
}

TEST(ParserTest, FunModelTest) {
  const char* code = R"ONNX(
<
  ir_version: 8,
  opset_import: [ "" : 10, "local" : 1 ]
>
agraph (float[N, 128] X, float[128,10] W, float[10] B) => (float[N] C)
{
  T = local.foo (X, W, B)
  C = local.square(T)
}

<
  opset_import: [ "" : 10 ],
  domain: "local",
  doc_string: "Function foo."
>
foo (x, w, b) => (c) {
  T = MatMul(x, w)
  S = Add(T, b)
  c = Softmax(S)
}

<
  opset_import: [ "" : 10 ],
  domain: "local",
  doc_string: "Function square."
>
square (x) => (y) {
  y = Mul (x, x)
}
)ONNX";

  CheckModel(code);

  const char* code_function_with_attributes = R"ONNX(
<
  ir_version: 9,
  opset_import: [ "" : 15, "custom_domain" : 1]
>
agraph (float[N] x) => (float[N] out)
{
  out = custom_domain.foo<alpha=2.0, gamma=3.0>(x)
}

<
domain: "custom_domain",
opset_import: [ "" : 15],
doc_string: "function foo"
>
  foo
  <alpha: float=4.0, gamma>
  (X) => (C)
  {
      constant_alpha = Constant<value_float: float=@alpha>()
      constant_gamma = Constant<value_float: float=@gamma>()
      constant_alpha_x = Mul(constant_alpha, X)
      C = Add(constant_alpha_x, constant_gamma)
  }
)ONNX";

  CheckModel(code_function_with_attributes);
}

TEST(ParserTest, TypesModelTest1) {
  const char* code = R"ONNX(
    <
    ir_version: 8,
    opset_import: [ "" : 18 ]
    >
    agraph (seq(float[N]) seqX) => (float[M, N] X)
    {
        X = ConcatFromSequence < axis = 0, new_axis = 1 >(seqX)
    }
)ONNX";
  CheckModel(code);
}

TEST(ParserTest, TypesModelTest2) {
  const char* code = R"ONNX(
    <
    ir_version: 8,
    opset_import: [ "" : 18 ]
    >
    agraph (float[N] tensorX, seq(float[N]) seqX, map(int32, float[N]) mapX, optional(float[N]) optionalX, sparse_tensor(float[N]) sparseX, opaque(test.domain,MyType) opaqueX) => (float[N] X)
    {
        X = Identity (tensorX)
    }
)ONNX";
  CheckModel(code);
}

TEST(ParserTest, ExternalDataTest) {
  const char* code = R"ONNX(
agraph (float y = {1.0}, float[N] z) => (w) <
    float[3, 2] m1 = ["location": "weight_1.bin", "offset": "17"],
    float[2, 1] m2 = {1.0, 2.0}
>
{
    x = Add(y, z)
    m = Mul(m1, m1)
}
)ONNX";

  GraphProto graph;
  Parse(graph, code);

  EXPECT_EQ(graph.input_size(), 2);
  EXPECT_EQ(graph.output_size(), 1);
  EXPECT_EQ(graph.initializer_size(), 3); // m1, m2
  EXPECT_EQ(graph.value_info_size(), 0); // x
  EXPECT_EQ(graph.initializer().Get(1).data_location(), TensorProto_DataLocation::TensorProto_DataLocation_EXTERNAL);
  EXPECT_EQ(graph.initializer().Get(1).external_data().Get(0).key(), "location");
  EXPECT_EQ(graph.initializer().Get(1).external_data().Get(0).value(), "weight_1.bin");
  EXPECT_EQ(graph.initializer().Get(1).external_data().Get(1).key(), "offset");
  EXPECT_EQ(graph.initializer().Get(1).external_data().Get(1).value(), "17");
}

TEST(ParserTest, QuotedIdentifiersTest) {
  const char* code = R"ONNX(
"a graph name" (float[N, 128] "input/X", float[128,10] "input W", float[10] B) => (float[N] C)
{
    "some/temp" = MatMul("input/X", "input W")
    S = Add("some/temp", B)
    C = Softmax(S)
}
)ONNX";

  GraphProto graph;
  Parse(graph, code);

  EXPECT_EQ(graph.name(), "a graph name");
  EXPECT_EQ(graph.input_size(), 3);
  EXPECT_EQ(graph.output_size(), 1);
  EXPECT_EQ(graph.node_size(), 3);
  EXPECT_EQ(graph.node(0).input(0), "input/X");
  EXPECT_EQ(graph.node(0).input(1), "input W");
  EXPECT_EQ(graph.node(0).output(0), "some/temp");
}

TEST(ParserTest, QuotedIdentifierTest2) {
  const char* code = R"ONNX(
<
  opset_import: [ "" : 10 ],
  domain: "ai.onnx.ml",
  doc_string: "A function test case."
>
"a function name" (float[N] "#y", "$z") => (float[N] "!w")
<float[N] "/layer/x", float[N] t>
{
    "/layer/x" = Add("#y", "$z")
    t = Add("/layer/x", "/layer/x")
    "!w" = Mul(t, "#y")
}
)ONNX";

  FunctionProto fp;
  Parse(fp, code);
}

// Test that float parsing works correctly under a locale that uses comma as decimal separator.
// This is a regression test for https://github.com/onnx/onnx/issues/8111
namespace {
// RAII helper to restore locale on scope exit, ensuring no locale leaks to other tests.
// setlocale is not thread safe, but gtest runs these tests on a single thread.
class LocaleGuard {
 public:
  LocaleGuard() {
    const char* loc = std::setlocale(LC_NUMERIC, nullptr); // NOLINT(concurrency-mt-unsafe)
    saved_ = loc ? loc : "C";
  }
  ~LocaleGuard() {
    std::setlocale(LC_NUMERIC, saved_.c_str()); // NOLINT(concurrency-mt-unsafe,cert-err33-c)
  }
  LocaleGuard(const LocaleGuard&) = delete;
  LocaleGuard& operator=(const LocaleGuard&) = delete;

 private:
  std::string saved_;
};
} // namespace

TEST(ParserTest, LocaleIndependentFloatParsing) {
  LocaleGuard locale_guard; // Restores locale on any exit path

  // Try to set a locale with comma decimal separator.
  // Different platforms have different locale names.
  const char* locale_candidates[] = {
      "de_DE.UTF-8", // Linux/macOS
      "German_Germany.1252", // Windows
      "fr_FR.UTF-8", // Linux/macOS alternative
      "French_France.1252", // Windows alternative
  };

  bool locale_set = false;
  for (const auto* candidate : locale_candidates) {
    if (std::setlocale(LC_NUMERIC, candidate) != nullptr) { // NOLINT(concurrency-mt-unsafe)
      locale_set = true;
      break;
    }
  }

  if (!locale_set) {
    GTEST_SKIP() << "No locale with comma decimal separator available on this system";
  }

  // Parse a model with float literals under the comma-decimal locale.
  const char* code = R"ONNX(
    <ir_version: 7, opset_import: ["" : 13]>
    agraph (float[1, 5] X) => (float[1, 5] Y) {
        Y = LeakyRelu <alpha = 0.123> (X)
    }
  )ONNX";

  ModelProto model;
  OnnxParser parser(code);
  auto status = parser.Parse(model);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();

  // Verify the float attribute was parsed correctly (not truncated at the decimal point).
  ASSERT_EQ(model.graph().node_size(), 1);
  const auto& node = model.graph().node(0);
  ASSERT_EQ(node.attribute_size(), 1);
  EXPECT_EQ(node.attribute(0).name(), "alpha");
  float alpha = node.attribute(0).f();
  EXPECT_NEAR(alpha, 0.123f, 1e-6f) << "Float attribute misparsed under non-US locale";
}

TEST(ParserTest, GraphAttributeWithQuotedOrEmptyNameRoundTrip) {
  ModelProto model;
  model.set_ir_version(10);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(19);
  auto* graph = model.mutable_graph();
  graph->set_name("main_graph");
  auto* node = graph->add_node();
  node->set_op_type("CustomOp");
  node->add_input("X");
  node->add_output("Y");

  auto* empty_graph_attr = node->add_attribute();
  empty_graph_attr->set_name("empty_body");
  empty_graph_attr->set_type(AttributeProto::GRAPH);
  empty_graph_attr->mutable_g()->set_name("");

  auto* quoted_graph_attr = node->add_attribute();
  quoted_graph_attr->set_name("quoted_body");
  quoted_graph_attr->set_type(AttributeProto::GRAPH);
  quoted_graph_attr->mutable_g()->set_name("sub-graph/0");

  auto* quoted_tensor_attr = node->add_attribute();
  quoted_tensor_attr->set_name("quoted_tensor");
  quoted_tensor_attr->set_type(AttributeProto::TENSOR);
  auto* tensor = quoted_tensor_attr->mutable_t();
  tensor->set_name("my-tensor");
  tensor->set_data_type(TensorProto::FLOAT);
  tensor->add_dims(1);
  tensor->add_float_data(1.5f);

  const std::string text = ProtoToString(model);
  ModelProto reparsed;
  auto status = OnnxParser::Parse(reparsed, text.c_str());
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage() << "\nPrinted text:\n" << text;
  EXPECT_EQ(ProtoToString(reparsed), text);
}

} // namespace ONNX_NAMESPACE::Test
