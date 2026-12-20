// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"
#include "onnx/defs/parser.h"
#include "onnx/defs/schema.h"
#include "onnx/defs/shape_inference.h"
#include "onnx/shape_inference/implementation.h"

namespace ONNX_NAMESPACE {
// onnx/defs/controlflow/old.cc
// NOLINTNEXTLINE(misc-use-internal-linkage)
void ScanInferenceFunction_opset8(InferenceContext& ctx);
// onnx/defs/controlflow/defs.cc
// NOLINTNEXTLINE(misc-use-internal-linkage)
void ScanInferenceFunction(InferenceContext& ctx);

namespace Test {

template <class Type>
static void CreateDims(Type& proto, int num_dims) {
  auto mutable_shape = proto.mutable_shape();
  mutable_shape->clear_dim();

  for (int i = 0; i < num_dims; ++i)
    mutable_shape->add_dim();
}

template <class Type>
static void SetDimValues(Type& proto, const std::vector<int>& values) {
  auto mutable_shape = proto.mutable_shape();
  EXPECT_EQ(static_cast<size_t>(mutable_shape->dim_size()), values.size());

  int idx = 0;
  for (auto value : values) {
    auto mutable_dim = mutable_shape->mutable_dim(idx++);
    if (value != -1)
      mutable_dim->set_dim_value(value);
  }
}

template <class Type>
static void SetDimParams(Type& proto, const std::vector<const std::string*>& values) {
  auto mutable_shape = proto.mutable_shape();
  EXPECT_EQ(static_cast<size_t>(mutable_shape->dim_size()), values.size());

  int idx = 0;
  for (const auto* const value : values) {
    auto mutable_dim = mutable_shape->mutable_dim(idx++);
    if (value)
      mutable_dim->set_dim_param(*value);
  }
}

template <class Type>
static void Dump(const Type& t) {
  auto& s_shape = t.shape();
  auto num_dims = s_shape.dim_size();
  std::cout << num_dims << " dims. ";
  for (int i = 0; i < num_dims; ++i) {
    const auto& x = s_shape.dim(0);
    auto y = x.has_dim_value();
    auto z = x.has_dim_param();

    std::cout << "Dim " << i << " Value:" << (y ? ONNX_NAMESPACE::to_string(x.dim_value()) : "<unset>")
              << ", Param:" << (z ? x.dim_param() : "<unset>") << "\n";
  }
}

TEST(ShapeInferenceTest, UnionMapOfOptionalTensors) {
  TypeProto source;
  auto* map = source.mutable_map_type();
  map->set_key_type(TensorProto::INT64);
  auto* tensor = map->mutable_value_type()->mutable_optional_type()->mutable_elem_type()->mutable_tensor_type();
  tensor->set_elem_type(TensorProto::FLOAT);
  tensor->mutable_shape()->add_dim()->set_dim_value(2);
  tensor->mutable_shape()->add_dim()->set_dim_value(3);

  TypeProto target = source;
  tensor->mutable_shape()->mutable_dim(1)->set_dim_value(4);
  UnionTypeInfo(source, target);
  const auto& result = target.map_type().value_type().optional_type().elem_type().tensor_type();
  EXPECT_EQ(target.map_type().key_type(), TensorProto::INT64);
  EXPECT_EQ(result.elem_type(), TensorProto::FLOAT);
  ASSERT_EQ(result.shape().dim_size(), 2);
  EXPECT_EQ(result.shape().dim(0).dim_value(), 2);
  EXPECT_EQ(result.shape().dim(1).value_case(), TensorShapeProto_Dimension::VALUE_NOT_SET);

#ifndef ONNX_NO_EXCEPTIONS
  TypeProto different_key = source;
  different_key.mutable_map_type()->set_key_type(TensorProto::STRING);
  EXPECT_THROW(UnionTypeInfo(different_key, target), InferenceError);

  TypeProto missing_value = source;
  missing_value.mutable_map_type()->clear_value_type();
  EXPECT_THROW(UnionTypeInfo(missing_value, target), InferenceError);
  EXPECT_THROW(UnionTypeInfo(source, missing_value), InferenceError);

  TypeProto missing_element = source;
  missing_element.mutable_map_type()->mutable_value_type()->mutable_optional_type()->clear_elem_type();
  EXPECT_THROW(UnionTypeInfo(missing_element, target), InferenceError);
  EXPECT_THROW(UnionTypeInfo(source, missing_element), InferenceError);
#endif
}

TEST(ShapeInferenceTest, MergeShapeInfoHasShape) {
  // source has shape, target doesn't
  {
    TypeProto_Tensor source;
    TypeProto_Tensor target;

    CreateDims(source, 1);
    SetDimValues(source, {1});
    mergeInShapeInfo(source, target);

    Dump(target);
    const auto& shape = target.shape();
    EXPECT_TRUE(shape.dim_size() == 1 && shape.dim(0).dim_value() == 1);
  }

  // source has no shape, target does
  {
    TypeProto_Tensor source;
    TypeProto_Tensor target;

    CreateDims(target, 1);
    SetDimValues(target, {1});
    mergeInShapeInfo(source, target);

    Dump(target);
    const auto& shape = target.shape();
    EXPECT_EQ(shape.dim_size() == 1 && shape.dim(0).dim_value(), 1);
  }
  // source has shape, target doesn't
  {
    TypeProto_SparseTensor source;
    TypeProto_SparseTensor target;

    CreateDims(source, 1);
    SetDimValues(source, {1});
    mergeInShapeInfo(source, target);

    Dump(target);
    const auto& shape = target.shape();
    EXPECT_EQ(shape.dim_size() == 1 && shape.dim(0).dim_value(), 1);
  }

  // source has no shape, target does
  {
    TypeProto_SparseTensor source;
    TypeProto_SparseTensor target;

    CreateDims(target, 1);
    SetDimValues(target, {1});
    mergeInShapeInfo(source, target);

    Dump(target);
    const auto& shape = target.shape();
    EXPECT_TRUE(shape.dim_size() == 1 && shape.dim(0).dim_value() == 1);
  }
}
TEST(ShapeInferenceTest, MergeShapeInfoPreferValueOverParam) {
  std::string param = "A";

  // source has value, target has param. prefer value
  {
    TypeProto_Tensor source;
    TypeProto_Tensor target;

    CreateDims(source, 1);
    SetDimValues(source, {1});

    CreateDims(target, 1);
    SetDimParams(target, {&param});

    mergeInShapeInfo(source, target);

    Dump(target);
    const auto& shape = target.shape();
    EXPECT_TRUE(shape.dim_size() == 1 && shape.dim(0).dim_value() == 1);
  }

  // source has param, target has value.
  {
    TypeProto_Tensor source;
    TypeProto_Tensor target;

    CreateDims(source, 1);
    SetDimParams(source, {&param});

    CreateDims(target, 1);
    SetDimValues(target, {1});

    mergeInShapeInfo(source, target);

    Dump(target);
    const auto& shape = target.shape();
    EXPECT_EQ(shape.dim_size() == 1 && shape.dim(0).dim_value(), 1);
  }
}

TEST(ShapeInferenceTest, MergeShapeInfoCombineShapes) {
  // merge from both sides, preferring real value over -1
  {
    TypeProto_Tensor source;
    TypeProto_Tensor target;

    CreateDims(source, 2);
    SetDimValues(source, {-1, 2});

    CreateDims(target, 2);
    SetDimValues(target, {1, -1});

    mergeInShapeInfo(source, target);

    Dump(target);
    const auto& shape = target.shape();
    EXPECT_TRUE(shape.dim(0).dim_value() == 1 && shape.dim(1).dim_value() == 2);
  }

  {
    TypeProto_SparseTensor source;
    TypeProto_SparseTensor target;

    CreateDims(source, 2);
    SetDimValues(source, {-1, 2});

    CreateDims(target, 2);
    SetDimValues(target, {1, -1});

    mergeInShapeInfo(source, target);

    Dump(target);
    const auto& shape = target.shape();
    EXPECT_TRUE(shape.dim(0).dim_value() == 1 && shape.dim(1).dim_value() == 2);
  }

  // prefer value over param,
  {
    TypeProto_Tensor source;
    TypeProto_Tensor target;

    CreateDims(source, 2);
    SetDimValues(source, {-1, 2});

    CreateDims(target, 2);
    SetDimValues(target, {1, 0});
    // replace second dim with a param. the value from the source should be
    // preferred
    const std::string param = "A";
    target.mutable_shape()->mutable_dim(1)->set_dim_param(param);

    mergeInShapeInfo(source, target);

    Dump(target);
    const auto& shape = target.shape();
    EXPECT_TRUE(shape.dim(0).dim_value() == 1 && shape.dim(1).dim_value() == 2);
  }
  {
    TypeProto_SparseTensor source;
    TypeProto_SparseTensor target;

    CreateDims(source, 2);
    SetDimValues(source, {-1, 2});

    CreateDims(target, 2);
    SetDimValues(target, {1, 0});
    // replace second dim with a param. the value from the source should be
    // preferred
    const std::string param = "A";
    target.mutable_shape()->mutable_dim(1)->set_dim_param(param);

    mergeInShapeInfo(source, target);

    Dump(target);
    const auto& shape = target.shape();
    EXPECT_TRUE(shape.dim(0).dim_value() == 1 && shape.dim(1).dim_value() == 2);
  }
}

TEST(ShapeInferenceTest, MergeShapeInfoMismatches) {
#ifndef ONNX_NO_EXCEPTIONS
  // mismatched num dims
  {
    TypeProto_Tensor source;
    TypeProto_Tensor target;

    CreateDims(source, 2);
    SetDimValues(source, {-1, 2});

    CreateDims(target, 3);
    SetDimValues(target, {1, -1, 1});

    EXPECT_THROW(mergeInShapeInfo(source, target), ONNX_NAMESPACE::InferenceError);
  }

  {
    TypeProto_SparseTensor source;
    TypeProto_SparseTensor target;

    CreateDims(source, 2);
    SetDimValues(source, {-1, 2});

    CreateDims(target, 3);
    SetDimValues(target, {1, -1, 1});

    EXPECT_THROW(mergeInShapeInfo(source, target), ONNX_NAMESPACE::InferenceError);
  }

  // mismatched dim values
  {
    TypeProto_Tensor source;
    TypeProto_Tensor target;

    CreateDims(source, 2);
    SetDimValues(source, {2, 2});

    CreateDims(target, 2);
    SetDimValues(target, {2, 1});

    EXPECT_THROW(mergeInShapeInfo(source, target), ONNX_NAMESPACE::InferenceError);
  }

  {
    TypeProto_SparseTensor source;
    TypeProto_SparseTensor target;

    CreateDims(source, 2);
    SetDimValues(source, {2, 2});

    CreateDims(target, 2);
    SetDimValues(target, {2, 1});

    EXPECT_THROW(mergeInShapeInfo(source, target), ONNX_NAMESPACE::InferenceError);
  }
#endif
  // mismatched param value. prefer target
  {
    TypeProto_Tensor source;
    TypeProto_Tensor target;
    const std::string param_a = "A";
    const std::string param_b = "B";

    CreateDims(source, 1);
    SetDimParams(source, {&param_a});

    CreateDims(target, 1);
    SetDimParams(target, {&param_b});

    mergeInShapeInfo(source, target);

    const auto& shape = target.shape();
    EXPECT_EQ(shape.dim(0).dim_param(), "B");
  }
  {
    TypeProto_SparseTensor source;
    TypeProto_SparseTensor target;
    const std::string param_a = "A";
    const std::string param_b = "B";

    CreateDims(source, 1);
    SetDimParams(source, {&param_a});

    CreateDims(target, 1);
    SetDimParams(target, {&param_b});

    mergeInShapeInfo(source, target);

    const auto& shape = target.shape();
    EXPECT_EQ(shape.dim(0).dim_param(), "B");
  }
}

// Check subgraph inferencing via GraphInferencer using a Scan
static void doInferencingTest(bool use_scan_opset8) {
  GraphProto subgraph;
  OnnxParser parser(R"ONNX(
  scan_body (float[2] loop_state_in, float[2] scan_in) => (float[] loop_state_out, float[] scan_out) {
    [loop_state_identity] loop_state_out = Identity(loop_state_in)
    [scan_in_out_identity] scan_out = Identity(scan_in)
  }
  )ONNX");
  auto status = parser.Parse(subgraph);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";

  TypeProto simple_tensor = subgraph.input(0).type();
  TypeProto simple_tensor_no_shape = subgraph.output(0).type();

  std::unordered_map<std::string, int> opset_imports;
  opset_imports[ONNX_DOMAIN] = 8; // Scan is v8

  const std::unordered_map<std::string, TypeProto*> outer_scope_value_types;
  shape_inference::SymbolTableImpl symbolTable;
  symbolTable.addFromGraph(subgraph);
  shape_inference::GraphInferenceContext graphInfCtx(outer_scope_value_types, opset_imports, &symbolTable);
  shape_inference::GraphInferencerImpl graphInferencer(subgraph, graphInfCtx);

  // loop_state_in and scan_in are the two inputs.
  // order in subgraphInputTypes matches their order as graph inputs.
  std::vector<const TypeProto*> subgraphInputTypes = {&simple_tensor, &simple_tensor};

  std::vector<const TensorProto*> subgraphInputData = {};
  ShapeInferenceOptions options{false, 0, false};
  auto output = graphInferencer.doInferencing(subgraphInputTypes, subgraphInputData);

  // check the subgraph outputs had their shape inferred when we called
  // doInferencing directly
  EXPECT_EQ(output.size(), 2);

  auto checkType = [](const TypeProto& type, const TypeProto_Tensor& expect) {
    auto checkDims = [](const TensorShapeProto& l, const TensorShapeProto& r) {
      EXPECT_EQ(l.dim_size(), r.dim_size());

      for (int i = 0, end = l.dim_size(); i < end; ++i) {
        // if (l.dim().Get(i).dim_value() != r.dim().Get(i).dim_value())
        //  break;
        EXPECT_EQ(l.dim().Get(i).dim_value(), r.dim().Get(i).dim_value());
      }
    };

    EXPECT_TRUE(type.has_tensor_type());
    EXPECT_EQ(type.tensor_type().elem_type(), expect.elem_type());
    checkDims(type.tensor_type().shape(), expect.shape());
  };

  checkType(*output[0], simple_tensor.tensor_type());
  checkType(*output[1], simple_tensor.tensor_type());

  // setup Scan node to test subgraph inferencing works as expected when called
  // from the operators type/shape inferencing function
  NodeProto scan;
  {
    AttributeProto num_scan_inputs;
    num_scan_inputs.set_name("num_scan_inputs");
    num_scan_inputs.set_i(1);

    AttributeProto body;
    body.set_name("body");
    *body.mutable_g() = subgraph;

    *scan.add_attribute() = num_scan_inputs;
    *scan.add_attribute() = body;

    scan.set_name("Scan");
    scan.set_domain(ONNX_DOMAIN);
    scan.set_doc_string("Scan node");
    scan.set_op_type("Scan");
    if (use_scan_opset8)
      scan.add_input(""); // optional sequence lens
    scan.add_input("loop_state_start");
    scan.add_input("scan_op_in");
    scan.add_output("loop_state_final");
    scan.add_output("scan_op_out");
  }

  TypeProto loop_state_in_tensor = simple_tensor_no_shape;
  auto* shape = loop_state_in_tensor.mutable_tensor_type()->mutable_shape();
  if (use_scan_opset8)
    shape->add_dim()->set_dim_value(1); // batch size
  shape->add_dim()->set_dim_value(2); // input size. must match subgraph

  TypeProto loop_state_out_tensor = loop_state_in_tensor; // should be unchanged

  TypeProto scan_in_tensor = simple_tensor_no_shape;
  shape = scan_in_tensor.mutable_tensor_type()->mutable_shape();
  if (use_scan_opset8)
    shape->add_dim()->set_dim_value(1); // batch size
  shape->add_dim()->set_dim_value(1); // sequence length
  shape->add_dim()->set_dim_value(2); // input size. must match subgraph

  TypeProto scan_out_tensor = scan_in_tensor; // should be unchanged

  std::unordered_map<std::string, TypeProto*> valueTypesByName;
  valueTypesByName["loop_state_start"] = &loop_state_in_tensor;
  valueTypesByName["scan_op_in"] = &scan_in_tensor;

  shape_inference::InferenceContextImpl ctx(scan, valueTypesByName, {}, {}, options, {}, &graphInfCtx);
  if (use_scan_opset8)
    ScanInferenceFunction_opset8(ctx);
  else
    ScanInferenceFunction(ctx);

  EXPECT_EQ(ctx.getNumOutputs(), 2);
  checkType(*ctx.getOutputType(0), loop_state_out_tensor.tensor_type());
  checkType(*ctx.getOutputType(1), scan_out_tensor.tensor_type());
}

// Check subgraph inferencing via GraphInferencer using a Scan (from opset 8)
TEST(GraphInferencerImplTest, Scan8BasicTest) {
  doInferencingTest(true);
}

// Check subgraph inferencing via GraphInferencer using a Scan (from opset 9)
TEST(GraphInferencerImplTest, Scan9BasicTest) {
  doInferencingTest(false);
}

TEST(InferenceContextImplTest, OptionalInputsAndOutputsUseNodeProtoPresence) {
  NodeProto node;
  node.add_input("X");
  node.add_input("");
  node.add_input("Z");
  node.add_output("Y");
  node.add_output("");
  node.add_output("W");

  TypeProto input_type;
  input_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType::TensorProto_DataType_FLOAT);

  std::unordered_map<std::string, TypeProto*> value_types_by_name;
  value_types_by_name["X"] = &input_type;
  value_types_by_name["Z"] = &input_type;

  ShapeInferenceOptions options;
  shape_inference::InferenceContextImpl ctx(node, value_types_by_name, {}, {}, options);

  EXPECT_TRUE(ctx.hasInput(0));
  EXPECT_FALSE(ctx.hasInput(1));
  EXPECT_TRUE(ctx.hasInput(2));
  EXPECT_FALSE(ctx.hasInput(3));

  EXPECT_TRUE(ctx.hasOutput(0));
  EXPECT_FALSE(ctx.hasOutput(1));
  EXPECT_TRUE(ctx.hasOutput(2));
  EXPECT_FALSE(ctx.hasOutput(3));
}

TEST(InferenceContextImplTest, GetInputTypeOrFail) {
  GraphProto graph;
  auto* known_input = graph.add_input();
  known_input->set_name("known");
  known_input->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto_DataType::TensorProto_DataType_FLOAT);

  NodeProto node;
  node.add_input("known");
  node.add_input("unknown");

  std::unordered_map<std::string, TypeProto*> value_types_by_name;
  value_types_by_name["known"] = known_input->mutable_type();

  ShapeInferenceOptions options;
  shape_inference::InferenceContextImpl infer_ctx(node, value_types_by_name, {}, {}, options);
  EXPECT_EQ(&infer_ctx.getInputTypeOrFail(0), known_input->mutable_type());
#ifndef ONNX_NO_EXCEPTIONS
  EXPECT_THROW(infer_ctx.getInputTypeOrFail(1), ONNX_NAMESPACE::InferenceError);
#endif

  shape_inference::DataValueMap generated_shape_data;
  shape_inference::DataPropagationContextImpl data_ctx(node, value_types_by_name, {}, generated_shape_data);
  EXPECT_EQ(&data_ctx.getInputTypeOrFail(0), known_input->mutable_type());
#ifndef ONNX_NO_EXCEPTIONS
  EXPECT_THROW(data_ctx.getInputTypeOrFail(1), ONNX_NAMESPACE::InferenceError);
#endif
}

TEST(GraphInferencerImplTest, OuterScopeMapLifetimeTest) {
  TypeProto outer_type;
  outer_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
  outer_type.mutable_tensor_type()->mutable_shape();

  auto make_subgraph = []() {
    GraphProto graph;
    auto* node = graph.add_node();
    node->set_op_type("Identity");
    node->add_input("outer");
    node->add_output("result");
    graph.add_output()->set_name("result");
    return graph;
  };
  auto infer_and_check = [](GraphProto& graph, shape_inference::GraphInferenceContext& graph_context) {
    shape_inference::GraphInferencerImpl graph_inferencer(graph, graph_context);
    const auto output_types = graph_inferencer.doInferencing({}, {});
    ASSERT_EQ(output_types.size(), 1);
    ASSERT_NE(output_types[0], nullptr);
    EXPECT_EQ(output_types[0]->tensor_type().elem_type(), TensorProto_DataType_FLOAT);
  };

  std::unordered_map<std::string, int> opset_imports{{ONNX_DOMAIN, 25}};
  shape_inference::GraphInferenceContext::OuterScopeValueTypesMap live_outer_scope;
  shape_inference::GraphInferenceContext borrowed_context(live_outer_scope, opset_imports);
  live_outer_scope.emplace("outer", &outer_type);
  auto borrowed_graph = make_subgraph();
  infer_and_check(borrowed_graph, borrowed_context);

  auto owned_graph = make_subgraph();
  shape_inference::GraphInferenceContext owned_context(
      shape_inference::GraphInferenceContext::OuterScopeValueTypesMap{{"outer", &outer_type}}, opset_imports);
  infer_and_check(owned_graph, owned_context);
}

static void ParseAndInfer(ModelProto& model, const char* modelStr) {
  OnnxParser parser(modelStr);
  auto status = parser.Parse(model);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";

  ShapeInferenceOptions options{true, 1, true};
  ONNX_NAMESPACE::shape_inference::InferShapes(model, ONNX_NAMESPACE::OpSchemaRegistry::Instance(), options);
}

static void RunReshapeShapeInfTest(const char* modelStr, TensorShapeProto& expectedShape) {
  ModelProto model;
  ParseAndInfer(model, modelStr);

  const auto inferredShape = model.graph().output(0).type().tensor_type().shape();
  EXPECT_EQ(inferredShape.dim_size(), expectedShape.dim_size());

  for (int i = 0; i < inferredShape.dim_size(); i++) {
    EXPECT_TRUE(
        (inferredShape.dim(i).has_dim_value() && expectedShape.dim(i).has_dim_value()) ||
        (inferredShape.dim(i).has_dim_param() && expectedShape.dim(i).has_dim_param()));

    EXPECT_TRUE(
        inferredShape.dim(i).has_dim_value() ? inferredShape.dim(i).dim_value() == expectedShape.dim(i).dim_value()
                                             : inferredShape.dim(i).dim_param() == expectedShape.dim(i).dim_param());
  }
}
TEST(ShapeInferenceTest, ReshapeTestWithShapeAsSymInput) {
  const char* modelStr = R"ONNX(
<
  ir_version: 8,
  opset_import: [ "" : 15],
  producer_name: "DataPropagationTest",
  producer_version: "1.0",
  model_version: 1,
  doc_string: "A test model for data propagation."
>
agraph (float[batch_size, 256, 768, 3] x, float[batch_size, 196608] m) => (float[?, ?, ?] z)
{
    y = Shape<start = 0, end = 3>(x)
    z = Reshape(m, y)
}
)ONNX";

  TensorShapeProto expectedShape;
  expectedShape.mutable_dim()->Add()->set_dim_param("batch_size");
  expectedShape.mutable_dim()->Add()->set_dim_value(256);
  expectedShape.mutable_dim()->Add()->set_dim_value(768);

  RunReshapeShapeInfTest(modelStr, expectedShape);
}

TEST(ShapeInferenceTest, ReshapeTestWithShapeAsInitializer) {
  const char* modelStr = R"ONNX(
<
  ir_version: 8,
  opset_import: [ "" : 15],
  producer_name: "DataPropagationTest",
  producer_version: "1.0",
  model_version: 1,
  doc_string: "A test model for data propagation."
>
agraph (float[1, 196608] m) => (float[?, ?, ?] z)
<int64[3] shape = {1, 768, 256}>
{
    z = Reshape(m, shape)
}
)ONNX";

  TensorShapeProto expectedShape;
  expectedShape.mutable_dim()->Add()->set_dim_value(1);
  expectedShape.mutable_dim()->Add()->set_dim_value(768);
  expectedShape.mutable_dim()->Add()->set_dim_value(256);

  RunReshapeShapeInfTest(modelStr, expectedShape);
}

TEST(ShapeInferenceTest, ReshapeTestWithShapeAsInitializer1) {
  const char* modelStr = R"ONNX(
<
  ir_version: 8,
  opset_import: [ "" : 15],
  producer_name: "DataPropagationTest",
  producer_version: "1.0",
  model_version: 1,
  doc_string: "A test model for data propagation."
>
agraph (float[1, 196608] m) => (float[?, ?, ?] z)
<int64[3] shape = {1, -1, 256}>
{
    z = Reshape(m, shape)
}
)ONNX";

  TensorShapeProto expectedShape;
  expectedShape.mutable_dim()->Add()->set_dim_value(1);
  expectedShape.mutable_dim()->Add()->set_dim_value(768);
  expectedShape.mutable_dim()->Add()->set_dim_value(256);

  RunReshapeShapeInfTest(modelStr, expectedShape);
}

TEST(ShapeInferenceTest, CheckShapesAndTypesTest) {
#ifndef ONNX_NO_EXCEPTIONS
  // Tensor element types mismatch should cause an exception.
  TypeProto tensor_infer;
  auto* tensor_infer_type = tensor_infer.mutable_tensor_type();
  tensor_infer_type->set_elem_type(TensorProto_DataType_FLOAT);

  TypeProto tensor_exist;
  auto* tensor_exist_type = tensor_exist.mutable_tensor_type();
  tensor_exist_type->set_elem_type(TensorProto_DataType_UINT8);

  EXPECT_THROW(shape_inference::checkShapesAndTypes(tensor_infer, tensor_exist), ONNX_NAMESPACE::InferenceError);
#endif
}

TEST(ShapeInferenceTest, CustomOpTest) {
  const char* modelStr = R"ONNX(
<ir_version: 8,  opset_import: ["" : 15, "custom.domain" : 1]>
agraph (float[256, 768, 3] x) => (z1, z2)
{
    z1 = custom.domain.CustomOp (x)
    # Inference cannot determine the type/shape of z1
    z2 = Abs(x)
    # Inference SHOULD determine the type/shape of z2 (same as that of x)
}
)ONNX";

  ModelProto model;
  ParseAndInfer(model, modelStr);

  const auto& z1_value_info = model.graph().output(0);
  // Check no inferred type for z1 (It's a quirk of the implementation that it
  // has a dummy TypeProto, but it should have no values filled in.)
  ASSERT_TRUE(z1_value_info.has_type());
  ASSERT_FALSE(z1_value_info.type().has_tensor_type());

  // Check inferred type for z2:
  const auto& z2_value_info = model.graph().output(1);
  ASSERT_TRUE(z2_value_info.has_type());
  ASSERT_TRUE(z2_value_info.type().has_tensor_type());
  EXPECT_EQ(z2_value_info.type().tensor_type().elem_type(), TensorProto_DataType_FLOAT);
  EXPECT_EQ(z2_value_info.type().tensor_type().shape().dim_size(), 3);
  EXPECT_EQ(z2_value_info.type().tensor_type().shape().dim(0).dim_value(), 256);
  EXPECT_EQ(z2_value_info.type().tensor_type().shape().dim(1).dim_value(), 768);
  EXPECT_EQ(z2_value_info.type().tensor_type().shape().dim(2).dim_value(), 3);

  // Shape inference should be idempotent even when an output has a dummy empty TypeProto.
  shape_inference::InferShapes(model);
}

TEST(ShapeInferenceTest, UntypedInputIdempotence) {
  // A graph with an untyped input should not crash on repeated InferShapes calls.
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);

  auto* graph = model.mutable_graph();
  graph->set_name("untyped_input_graph");

  // Untyped input: has name but no type set
  auto* input = graph->add_input();
  input->set_name("X");

  // EyeLike specifies output dtype but propagates shape from input
  auto* node = graph->add_node();
  node->set_op_type("EyeLike");
  node->add_input("X");
  node->add_output("Y");
  auto* attr = node->add_attribute();
  attr->set_name("dtype");
  attr->set_type(AttributeProto::INT);
  attr->set_i(TensorProto_DataType_FLOAT);

  // First pass: input has no type
  shape_inference::InferShapes(model);

  // Second pass: input has empty TypeProto (VALUE_NOT_SET), must still be treated as untyped
  ShapeInferenceOptions options(/*check_type=*/false, /*strict_mode=*/1);
  shape_inference::InferShapes(model, OpSchemaRegistry::Instance(), options);
  EXPECT_FALSE(model.graph().input(0).type().has_tensor_type());
}

// A schema without an inference function, whose static function bodies reference an attribute
// with a default. Shape inference infers the node's output through the function body. The bodies
// for opset 13 and 18 differ so that the test can tell which one was used. The schema is kept in
// its own registry so that it does not show up in tests that check all registered schemas.
class FunctionWithDefaultAttributeRegistry final : public ISchemaRegistry {
 public:
  FunctionWithDefaultAttributeRegistry() {
    schema_.SetName("FunctionWithDefaultAttribute")
        .SetDomain(ONNX_DOMAIN)
        .SinceVersion(13)
        .Input(0, "X", "Input tensor", "T1")
        .Output(0, "Y", "Output tensor", "T2")
        .Attr("to", "Output element type", AttributeProto::INT, static_cast<int64_t>(TensorProto_DataType_DOUBLE))
        .TypeConstraint("T1", {"tensor(float)"}, "Input type")
        .TypeConstraint("T2", {"tensor(float)", "tensor(double)", "tensor(int64)"}, "Output type")
        .FunctionBody(
            R"ONNX(
        {
          Y = Cast <to: int = @to> (X)
        }
        )ONNX",
            13)
        .FunctionBody(
            R"ONNX(
        {
          Y = Cast <to = 7> (X)
        }
        )ONNX",
            18)
        .FunctionBody(R"ONNX({ Y = FunctionWithDefaultAttribute (X) })ONNX", 19);
    schema_.Finalize();
  }

  // NOLINTNEXTLINE(google-default-arguments)
  const OpSchema* GetSchema(const std::string& key, int maxInclusiveVersion, const std::string& domain = ONNX_DOMAIN)
      const override {
    if (key == schema_.Name() && domain == ONNX_DOMAIN) {
      return maxInclusiveVersion >= schema_.SinceVersion() ? &schema_ : nullptr;
    }
    return OpSchemaRegistry::Instance()->GetSchema(key, maxInclusiveVersion, domain);
  }

 private:
  OpSchema schema_;
};

static int32_t InferFunctionWithDefaultAttributeOutputType(int opset, const char* attributes) {
  const std::string model_text = std::string("<ir_version: 8, opset_import: [\"\" : ") + std::to_string(opset) +
      "]>\nagraph (float[2, 3] x) => (y) {\n  y = FunctionWithDefaultAttribute " + attributes + " (x)\n}\n";
  ModelProto model;
  OnnxParser parser(model_text.c_str());
  auto status = parser.Parse(model);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();

  const FunctionWithDefaultAttributeRegistry registry;
  ShapeInferenceOptions options{true, 1, true};
  shape_inference::InferShapes(model, &registry, options);
  const auto& y_type = model.graph().output(0).type();
  EXPECT_TRUE(y_type.has_tensor_type());
  EXPECT_EQ(y_type.tensor_type().shape().dim_size(), 2);
  return y_type.tensor_type().elem_type();
}

TEST(ShapeInferenceTest, SchemaFunctionBodyForModelOpset) {
  // An opset-13 model uses the opset-13 body, not the latest (opset-18) one.
  EXPECT_EQ(InferFunctionWithDefaultAttributeOutputType(13, "<to = 1>"), TensorProto_DataType_FLOAT);
  EXPECT_EQ(InferFunctionWithDefaultAttributeOutputType(17, "<to = 1>"), TensorProto_DataType_FLOAT);
  EXPECT_EQ(InferFunctionWithDefaultAttributeOutputType(18, "<to = 1>"), TensorProto_DataType_INT64);
}

#ifndef ONNX_NO_EXCEPTIONS
TEST(ShapeInferenceTest, RecursiveSchemaFunctionWithAttributeDefault) {
  try {
    InferFunctionWithDefaultAttributeOutputType(19, "");
    FAIL() << "Expected recursive schema function inference to fail";
  } catch (const ONNX_NAMESPACE::InferenceError& error) {
    EXPECT_NE(std::string(error.what()).find("Cycle detected in schema function references"), std::string::npos);
  }
}
#endif

TEST(ShapeInferenceTest, SchemaFunctionBodyUsesAttributeDefault) {
  // The node omits `to`, so `@to` in the function body is bound to the schema default.
  EXPECT_EQ(InferFunctionWithDefaultAttributeOutputType(13, ""), TensorProto_DataType_DOUBLE);
}

} // namespace Test
} // namespace ONNX_NAMESPACE
