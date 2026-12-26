// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "onnx/checker.h"
#include "onnx/defs/function.h"
#include "onnx/defs/parser.h"
#include "onnx/defs/schema.h"
#include "onnx/inliner/inliner.h"
#include "onnx/shape_inference/implementation.h"

namespace ONNX_NAMESPACE::Test {

static GraphProto ParseGraph(const char* input) {
  GraphProto graph;
  OnnxParser parser(input);
  auto status = parser.Parse(graph);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";
  return graph;
}

static void InlineFunctions(
    ModelProto& model,
    const char* input,
    const inliner::FunctionIdSet* to_inline = nullptr,
    const ISchemaRegistry* schema_registry = nullptr) {
  OnnxParser parser(input);
  auto status = parser.Parse(model);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";

  checker::check_model(model, false, true);
  shape_inference::InferShapes(model);

  if (schema_registry != nullptr)
    inliner::InlineSelectedFunctions(model, *to_inline, schema_registry);
  else if (to_inline != nullptr)
    inliner::InlineSelectedFunctions(model, *to_inline);
  else
    inliner::InlineLocalFunctions(model, true);

  // The following will ensure basic safety checks hold after inlining, including
  // absence of duplicate names (multiple assignments to same name).
  checker::check_model(model, true, true);
}

TEST(FunctionInliner, BasicTest) {
  const char* code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 10, "local" : 1 ]>
  agraph (float[N, 128] X, float[128,10] W, float[10] B) => (float[N, 10] C)
  {
    T = local.foo (X, W, B)
    C = local.square(T)
  }

  <opset_import: [ "" : 10 ], domain: "local", doc_string: "Function foo.">
  foo (x, w, b) => (c) {
    T = MatMul(x, w)
    S = Add(T, b)
    c = Softmax(S)
  }

  <opset_import: [ "" : 10 ], domain: "local", doc_string: "Function square.">
  square (x) => (y) {
    y = Mul (x, x)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);
  auto num_nodes = model.graph().node_size();
  ASSERT_EQ(num_nodes, 4);
  auto num_functions = model.functions_size();
  ASSERT_EQ(num_functions, 0);
}

// Test that inlining processes subgraphs.
TEST(FunctionInliner, SubgraphTest) {
  const char* code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 10, "local" : 1 ]>
  agraph (bool cond, float[N] X) => (float[N] Y)
  {
    Y = If (cond) <
      then_branch = then_graph () => (y) {
          y = local.square (X)
      },
      else_branch = else_graph () => (y) {
          y = local.square (X)
      }
    >
  }

  <opset_import: [ "" : 10 ], domain: "local", doc_string: "Function square.">
  square (x) => (y) {
    y = Mul (x, x)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);
  const auto& if_node = model.graph().node(0);
  const auto& graph1 = if_node.attribute(0).g();
  ASSERT_EQ(graph1.node(0).op_type(), "Mul");
  const auto& graph2 = if_node.attribute(1).g();
  ASSERT_EQ(graph2.node(0).op_type(), "Mul");
  auto num_functions = model.functions_size();
  ASSERT_EQ(num_functions, 0);
}

TEST(FunctionInliner, Nested) {
  const char* code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    Y = local.foo (X)
  }

  <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
  foo (x) => (y) {
    temp = Add(x, x)
    y = local.bar(temp)
  }

  <opset_import: [ "" : 17 ], domain: "local">
  bar (x) => (y) {
    y = Mul (x, x)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);
  auto num_nodes = model.graph().node_size();
  ASSERT_EQ(num_nodes, 2);
  auto num_functions = model.functions_size();
  ASSERT_EQ(num_functions, 0);
}

TEST(FunctionInliner, Renaming) {
  const char* code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    temp = local.foo (X)
    temp__1 = Mul (temp, temp)
    Y = Abs (temp__1)
  }

  <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
  foo (x) => (y) {
    temp = Add(x, x)
    y = Neg (temp)
  }
  )ONNX";

  ModelProto model;
  // Check that renaming handles accidental collision of names: when "temp" in "foo" is
  // inlined, it will be renamed into something distinct from "temp" and "temp__1" as
  // both these names occur in the main graph.
  InlineFunctions(model, code);
}

TEST(FunctionInliner, ValueInfoPropagation) {
  const char* code = R"ONNX(
  <ir_version: 10, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    result = local.foo (X)
    Y = Abs (result)
  }

  <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
  foo (x) => (y)
  <float[N] temp> {
    temp = Add(x, x)
    y = Neg (temp)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);
  // Check that valueinfo is propagated from function to main graph.
  const auto& graph = model.graph();
  const auto& temp_new_name = graph.node(0).output(0);
  const auto& valueinfos = graph.value_info();
  for (const auto& valueinfo : valueinfos) {
    if (valueinfo.name() == temp_new_name) {
      ASSERT_TRUE(valueinfo.has_type());
      ASSERT_TRUE(valueinfo.type().has_tensor_type());
      ASSERT_TRUE(valueinfo.type().tensor_type().has_shape());
      ASSERT_EQ(valueinfo.type().tensor_type().shape().dim_size(), 1);
      return;
    }
  }
  ASSERT_TRUE(false) << "ValueInfo not found";
}

TEST(FunctionInliner, TwoCallsToSameFunction) {
  const char* code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    temp = local.foo (X)
    Y = local.foo (temp)
  }

  <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
  foo (x) => (y) {
    temp = Add(x, x)
    y = Neg (temp)
  }
  )ONNX";

  ModelProto model;
  // The call below will check that multiple assignments to same name does not happen
  // after inlining two calls to same function.
  InlineFunctions(model, code);
}

TEST(FunctionInliner, OpsetMismatch) {
  const char* code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    temp = local.foo (X)
    Y = local.bar (temp)
  }

  <opset_import: [ "" : 18], domain: "local">
  foo (x) => (y) {
    y = Add(x, x)
  }

  <opset_import: [ "" : 17], domain: "local">
  bar (x) => (y) {
    y = Add(x, x)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);

  // The first node's call, to foo, must be inlined.
  const auto& first_node = model.graph().node(0);
  // Check that it is a call to Add
  ASSERT_EQ(first_node.op_type(), "Add");

  // The second node's call, to bar, must be inlined.
  const auto& second_node = model.graph().node(1);
  // Check that it is a call to Add
  ASSERT_EQ(second_node.op_type(), "Add");

  ASSERT_EQ(model.functions_size(), 0);
}

TEST(FunctionInliner, SelectiveInlining) {
  const char* code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    temp = local.foo (X)
    Y = local.bar (temp)
  }

  <opset_import: [ "" : 17], domain: "local">
  foo (x) => (y) {
    y = Add(x, x)
  }

  <opset_import: [ "" : 17, "local" : 1], domain: "local">
  bar (x) => (y) {
    y = local.foo(x)
  }
  )ONNX";

  ModelProto model;
  inliner::FunctionIdVector to_inline = {{"local", "foo"}};
  auto to_inline_set = inliner::FunctionIdSet::Create(std::move(to_inline));
  InlineFunctions(model, code, to_inline_set.get());

  // The first node's call, to foo, must be inlined.
  const auto& first_node = model.graph().node(0);
  // Check that it is a call to Add
  ASSERT_EQ(first_node.op_type(), "Add");

  // The second node's call, to bar, must not be inlined.
  const auto& second_node = model.graph().node(1);
  // Check that it is a call to bar
  ASSERT_EQ(second_node.op_type(), "bar");

  // foo will be removed, bar will remain, in model.functions()
  ASSERT_EQ(model.functions_size(), 1);

  const auto& bar_node = model.functions(0).node(0);
  // Check that it is a call to Add, due to inlining
  // the call to foo in bar.
  ASSERT_EQ(bar_node.op_type(), "Add");
}

TEST(FunctionInliner, VersionConversion) {
  const char* code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 18, "local" : 1 ]>
  agraph (float[N,M] X) => (float[N,M] Y)
  {
    Y = local.foo (X)
  }

  <opset_import: [ "" : 17], domain: "local">
  foo (x) => (y) {
    y = ReduceLogSum <axes = [0]> (x)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);
  // Inlining ReduceLogSum (version 17) should convert it to ReduceLogSum (version 18)
  // by promoting axes from attribute to input.
  const auto& node = model.graph().node(1);
  ASSERT_EQ(node.op_type(), "ReduceLogSum");
  ASSERT_EQ(node.input_size(), 2);
  ASSERT_EQ(node.attribute_size(), 0);
}

TEST(FunctionInliner, NestedVersionConversion) {
  const char* code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 18, "local" : 1 ]>
  agraph (float[N,M] X) => (float[N,M] Y)
  {
    Y = local.foo (X)
  }

  <opset_import: [ "" : 17, "local" : 1], domain: "local">
  foo (x) => (y) {
    t = ReduceLogSum <axes = [0]> (x)
    y = local.bar (t)
  }

  <opset_import: [ "" : 17], domain: "local">
  bar (x) => (y) {
    y = ReduceLogSum <axes = [1]> (x)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);
  // Inlining ReduceLogSum (version 17) should convert it to ReduceLogSum (version 18)
  // by promoting axes from attribute to input, with a preceding Constant node for
  // the axes value.
  // Check that both ReduceLogSum nodes have been converted.
  ASSERT_EQ(model.graph().node_size(), 4);
  ASSERT_EQ(model.graph().node(0).op_type(), "Constant");
  const auto& node = model.graph().node(1);
  ASSERT_EQ(node.op_type(), "ReduceLogSum");
  ASSERT_EQ(node.input_size(), 2);
  ASSERT_EQ(node.attribute_size(), 0);
  ASSERT_EQ(model.graph().node(2).op_type(), "Constant");
  auto node2 = model.graph().node(3);
  ASSERT_EQ(node2.op_type(), "ReduceLogSum");
  ASSERT_EQ(node2.input_size(), 2);
  ASSERT_EQ(node2.attribute_size(), 0);
}

TEST(SchemaFunctionInliner, BasicTest) {
  const char* code = R"ONNX(
  <ir_version: 8, opset_import: ["" : 18]>
  agraph (float[N, 128] X) => (float[N, 128] Y)
  {
    Y = Softmax (X)
  }
  )ONNX";

  ModelProto model;
  inliner::FunctionIdVector to_inline = {{"", "Softmax"}};
  auto to_inline_set = inliner::FunctionIdSet::Create(std::move(to_inline));
  InlineFunctions(model, code, to_inline_set.get(), OpSchemaRegistry::Instance());
  auto num_nodes = model.graph().node_size();
  ASSERT_GT(num_nodes, 1);
}

static bool ContainsOp(const ModelProto& model, const char* op_type) {
  for (const auto& node : model.graph().node()) {
    if (node.op_type() == op_type) {
      return true;
    }
  }
  return false;
}

TEST(SchemaFunctionInliner, NestedTest) {
  const char* code = R"ONNX(
  <ir_version: 8, opset_import: ["" : 18]>
  agraph (float[N, C] X, int32[N] expected) => (float Y)
  {
    Y, log_prob = SoftmaxCrossEntropyLoss (X, expected)
  }
  )ONNX";

  ModelProto model;
  inliner::FunctionIdVector to_inline = {{"", "SoftmaxCrossEntropyLoss"}};
  auto to_inline_set = inliner::FunctionIdSet::Create(std::move(to_inline));
  InlineFunctions(model, code, to_inline_set.get(), OpSchemaRegistry::Instance());
  auto num_nodes = model.graph().node_size();
  ASSERT_GT(num_nodes, 1);
  // Nested call to LogSoftmax should not be inlined.
  ASSERT_TRUE(ContainsOp(model, "LogSoftmax"));

  inliner::FunctionIdVector to_inline2 = {{"", "SoftmaxCrossEntropyLoss"}, {"", "LogSoftmax"}};
  to_inline_set = inliner::FunctionIdSet::Create(std::move(to_inline2));
  InlineFunctions(model, code, to_inline_set.get(), OpSchemaRegistry::Instance());
  num_nodes = model.graph().node_size();
  ASSERT_GT(num_nodes, 1);
  // Nested call to LogSoftmax should be inlined.
  ASSERT_FALSE(ContainsOp(model, "LogSoftmax"));
}

TEST(FunctionBuilder, AddInlinedCallBasic) {
  auto graph = ParseGraph(R"ONNX(
  test_graph (float x) => (float y) <float const_val = {2.0}> {
    y = Add(x, const_val)
  }
  )ONNX");

  FunctionProto function;
  FunctionBuilder builder(function);

  builder.AddInlinedCall({"result"}, graph, {"input_x"}, "test");

  ASSERT_EQ(function.node_size(), 2); // One Constant node + one Add node

  ASSERT_EQ(function.node(0).op_type(), "Constant");
  ASSERT_EQ(function.node(0).output_size(), 1);
  ASSERT_TRUE(function.node(0).output(0).find("test") != std::string::npos);

  ASSERT_EQ(function.node(1).op_type(), "Add");
  ASSERT_EQ(function.node(1).input_size(), 2);
  ASSERT_EQ(function.node(1).output_size(), 1);
  ASSERT_EQ(function.node(1).input(0), "input_x");
  ASSERT_EQ(function.node(1).output(0), "result");
}

TEST(Renamer, BasicFunctionality) {
  auto graph = ParseGraph(R"ONNX(
  test_graph (float input, float formal_input) => (float temp_output) {
    temp_output = Identity(formal_input)
  }
  )ONNX");

  inliner::Renamer renamer("test", graph);

  renamer.BindName("formal_input", "actual_input");

  std::string unique_name = renamer.BindToUniqueName("temp");
  ASSERT_TRUE(unique_name.find("test") != std::string::npos);

  NodeProto node = graph.node(0);
  renamer.RenameNode(node);

  ASSERT_EQ(node.input(0), "actual_input");
  ASSERT_TRUE(node.output(0).find("test") != std::string::npos);
}

TEST(FunctionInliner, SelectiveInliningPreservesUninlinedFunctionOrder) {
  auto include_set = inliner::FunctionIdSet::Create({{"local", "f0"}, {"local", "f2"}, {"local", "f0"}}, false);
  ASSERT_TRUE(include_set->Contains("local", "f0"));
  ASSERT_TRUE(include_set->Contains("local", "f2"));
  ASSERT_FALSE(include_set->Contains("local", "f1"));
  ASSERT_FALSE(include_set->Contains("other", "f0"));

  auto exclude_set = inliner::FunctionIdSet::Create({{"local", "f1"}}, true);
  ASSERT_FALSE(exclude_set->Contains("local", "f1"));
  ASSERT_TRUE(exclude_set->Contains("local", "f0"));
  ASSERT_TRUE(exclude_set->Contains("", "Gelu"));

  const char* code = R"ONNX(
  <ir_version: 9, opset_import: [ "" : 20, "local" : 1 ]>
  agraph (float[4] X) => (float[4] Y) {
    t0 = local.f0 (X)
    t1 = local.f1 (t0)
    t2 = local.f2 (t1)
    t3 = local.f3 (t2)
    Y = local.f4 (t3)
  }

  <opset_import: [ "" : 20 ], domain: "local"> f0 (x) => (y) { y = Identity(x) }
  <opset_import: [ "" : 20 ], domain: "local"> f1 (x) => (y) { y = Neg(x) }
  <opset_import: [ "" : 20 ], domain: "local"> f2 (x) => (y) { y = Abs(x) }
  <opset_import: [ "" : 20 ], domain: "local"> f3 (x) => (y) { y = Relu(x) }
  <opset_import: [ "" : 20 ], domain: "local"> f4 (x) => (y) { y = Add(x, x) }
  )ONNX";

  ModelProto model;
  inliner::FunctionIdVector to_inline = {{"local", "f0"}, {"local", "f2"}, {"local", "f4"}};
  auto to_inline_set = inliner::FunctionIdSet::Create(std::move(to_inline), false);
  InlineFunctions(model, code, to_inline_set.get());

  ASSERT_EQ(model.functions_size(), 2);
  ASSERT_EQ(model.functions(0).name(), "f1");
  ASSERT_EQ(model.functions(1).name(), "f3");
  ASSERT_FALSE(ContainsOp(model, "f0"));
  ASSERT_FALSE(ContainsOp(model, "f2"));
  ASSERT_FALSE(ContainsOp(model, "f4"));
  ASSERT_TRUE(ContainsOp(model, "f1"));
  ASSERT_TRUE(ContainsOp(model, "f3"));
}

TEST(SchemaFunctionInliner, IncrementalShapeInferenceChain) {
  const char* code = R"ONNX(
  <ir_version: 9, opset_import: ["" : 20]>
  agraph (float[B, T, 8] X, float[8] S, float[8] Bias) => (float[B, T, 8] Y) {
    t0 = LayerNormalization (X, S, Bias)
    t1 = Gelu (t0)
    t2 = LayerNormalization (t1, S, Bias)
    Y = LayerNormalization (t2, S, Bias)
  }
  )ONNX";

  ModelProto model;
  OnnxParser parser(code);
  auto status = parser.Parse(model);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_TRUE(parser.EndOfInput());

  auto to_inline_set = inliner::FunctionIdSet::Create({}, true);
  inliner::InlineSelectedFunctions(model, *to_inline_set, OpSchemaRegistry::Instance());
  checker::check_model(model, true, true);

  ASSERT_FALSE(ContainsOp(model, "LayerNormalization"));
  ASSERT_FALSE(ContainsOp(model, "Gelu"));

  // Incremental shape inference processes each appended node once, so generated
  // anonymous symbolic dimensions (unk__<N>) are allocated contiguously without gaps.
  std::vector<int> unk_indices;
  const std::string prefix = "unk__";
  for (const auto& vi : model.graph().value_info()) {
    if (!vi.has_type() || !vi.type().has_tensor_type() || !vi.type().tensor_type().has_shape()) {
      continue;
    }
    for (const auto& dim : vi.type().tensor_type().shape().dim()) {
      if (dim.has_dim_param() && dim.dim_param().rfind(prefix, 0) == 0) {
        unk_indices.push_back(std::stoi(dim.dim_param().substr(prefix.size())));
      }
    }
  }
  std::sort(unk_indices.begin(), unk_indices.end());
  unk_indices.erase(std::unique(unk_indices.begin(), unk_indices.end()), unk_indices.end());
  ASSERT_FALSE(unk_indices.empty());
  for (size_t i = 0; i < unk_indices.size(); ++i) {
    EXPECT_EQ(unk_indices[i], static_cast<int>(i));
  }
}

TEST(SchemaFunctionInliner, NonInlinedLocalFunctionBeforeContextDependentOp) {
  const char* code = R"ONNX(
  <ir_version: 10, opset_import: ["" : 20, "local" : 1]>
  agraph (float[N, 4] X, float[4] S, float[4] Bias) => (float[N, 4] Y) {
    t0 = local.keep (X)
    t1 = local.wrap (t0)
    t2 = Gelu (t1)
    Y = LayerNormalization (t2, S, Bias)
  }

  <opset_import: ["" : 20], domain: "local">
  keep (x) => (y) {
    y = Add(x, x)
  }

  <opset_import: ["" : 20], domain: "local">
  wrap (x) => (y) <float[unk__0, 4] mid> {
    mid = Mul(x, x)
    y = Identity(mid)
  }
  )ONNX";

  ModelProto model;
  auto to_inline_set = inliner::FunctionIdSet::Create({{"local", "keep"}}, true);
  InlineFunctions(model, code, to_inline_set.get(), OpSchemaRegistry::Instance());

  ASSERT_EQ(model.functions_size(), 1);
  ASSERT_EQ(model.functions(0).name(), "keep");
  ASSERT_TRUE(ContainsOp(model, "keep"));
  ASSERT_FALSE(ContainsOp(model, "wrap"));
  ASSERT_FALSE(ContainsOp(model, "Gelu"));
  ASSERT_FALSE(ContainsOp(model, "LayerNormalization"));
}

} // namespace ONNX_NAMESPACE::Test
