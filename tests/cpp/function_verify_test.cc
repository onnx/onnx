// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <iostream>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gtest/gtest.h"
#include "onnx/checker.h"
#include "onnx/common/constants.h"
#include "onnx/defs/function.h"
#include "onnx/defs/parser.h"
#include "onnx/defs/printer.h"
#include "onnx/defs/schema.h"
#include "onnx/shape_inference/implementation.h"

namespace ONNX_NAMESPACE::Test {
using TENSOR_TYPES_MAP = std::unordered_map<std::string, std::vector<std::string>>;

static void GetFunctionProtoOpsetImport(
    const OpSchema& op,
    const FunctionProto* function_proto,
    std::unordered_map<std::string, int>& op_set) {
  if (function_proto->opset_import_size() > 0) {
    for (const auto& opset_import : function_proto->opset_import()) {
      op_set.insert({opset_import.domain(), opset_import.version()});
    }
  } else {
    op_set.insert({op.domain(), op.since_version()});
  }
}

static void VerifyTypeConstraint(const OpSchema& function_op, const FunctionProto* function_proto, int& counter) {
  // This is a simple partial type-checker for a function-body.
  // TODO(ONNX): Revisit to make the type-checker more complete.
  TENSOR_TYPES_MAP tc_map;
  std::set<std::string> primitive_types(OpSchema::all_tensor_types().begin(), OpSchema::all_tensor_types().end());
  for (const auto& input : function_op.inputs()) {
    const std::string& name = input.GetName();
    auto& tvec = tc_map[name];
    for (const auto& t : input.GetTypes()) {
      tvec.emplace_back(*t);
    }
  }

  for (const auto& output : function_op.outputs()) {
    const std::string& name = output.GetName();
    auto& tvec = tc_map[name];
    for (const auto& t : output.GetTypes()) {
      tvec.emplace_back(*t);
    }
  }

  std::unordered_map<std::string, int> op_set;
  GetFunctionProtoOpsetImport(function_op, function_proto, op_set);

  for (const auto& node : function_proto->node()) {
    const std::string& op_type = node.op_type();
    std::unordered_map<std::string, int>::const_iterator it = op_set.find(node.domain());
    if (it == op_set.end()) {
      fail_check(
          "Op " + op_type + " of domain " + node.domain() + " used in " + function_op.Name() +
          " function body does not has a opset import.");
    }

    int opset_version = it->second;
    const OpSchema* schema = OpSchemaRegistry::Schema(op_type, opset_version, node.domain());

    // Check that the types of actual inputs, if known, are legal as per schema
    // of called op:
    auto num_formal_inputs = static_cast<size_t>(schema->inputs().size());
    auto num_actual_inputs = static_cast<size_t>(node.input_size());

    for (size_t i = 0; i < num_actual_inputs; ++i) {
      const auto& actual_param_name = node.input(static_cast<int>(i));
      auto iter = tc_map.find(actual_param_name);
      if (iter != tc_map.end()) {
        // if i >= num_formal_inputs, it is a variadic parameter corresponding
        // to the last formal parameter.
        auto formal_i = std::min(i, num_formal_inputs - 1);
        const auto& types = schema->inputs().at(formal_i).GetTypes();
        std::unordered_set<std::string> allowed_types;
        for (const auto& s : types) {
          allowed_types.insert(*s);
        }
        for (auto& actual_type : iter->second) {
          if (allowed_types.find(actual_type) == allowed_types.end()) {
            fail_check(
                "Input type ",
                actual_type,
                " of parameter ",
                actual_param_name + " of function ",
                function_op.Name(),
                " is not allowed by operator ",
                op_type);
          }
        }
      }
    }

    // No simple check exists for outputs: we need to integrate type inference
    // to identify the possible output types and verify that they are included
    // in the function-schema.
  }

  ++counter;
}

// Testing the function-definitions provided for function-ops in ONNX schema registry.
// We type-check the function-definition for all possible input-typings, as permitted
// by the op-schema. Since the type-checking is dependent on attribute-values, we specify
// the attribute-values for which we want to do the testing down below.

// The set of attribute-values (for testing a function) is represented using a vector.
using AttributeValues = std::vector<AttributeProto>;

namespace {

// FunctionOpAttributeMap: Used to implement a map from OpSchema to a set of AttributeValues
// (implemented as a vector). The testing will be done for each attribute-values specified.

struct FunctionOpAttributeMap {
  std::unordered_map<std::string, std::vector<AttributeValues>> map;

  std::string key(const std::string& domain, const std::string& opname, int opset_version) const {
    return domain + ":" + opname + ":" + std::to_string(opset_version);
  }

  void addTestCase(const std::string& opname, int opset_version, std::initializer_list<const char*> attributes) {
    auto& schema_test_cases = map[key("", opname, opset_version)];
    schema_test_cases.emplace_back();
    auto& test_case = schema_test_cases.back();
    for (const auto* const attr_text : attributes) {
      test_case.emplace_back();
      OnnxParser::Parse(test_case.back(), attr_text);
    }
  }

  FunctionOpAttributeMap() {
    for (const char* bits :
         {"bits = 1", "bits = 2", "bits = 3", "bits = 4", "bits = 5", "bits = 6", "bits = 7", "bits = 8"}) {
      addTestCase("Pack", 29, {bits});
      addTestCase("Unpack", 29, {bits});
    }
    for (const char* group : {"group_size = 1", "group_size = 5", "group_size = 39"}) {
      addTestCase("Pack", 29, {"radix = 3", group});
      addTestCase("Unpack", 29, {"radix = 3", group});
    }
    addTestCase("Elu", 6, {"alpha = 1.0"});
    addTestCase("LeakyRelu", 16, {"alpha = 0.1"});
    addTestCase("HardSigmoid", 6, {"alpha = 0.2", "beta=0.5"});
    addTestCase("Selu", 6, {"alpha = 1.6", "gamma=1.05"});
    addTestCase("ReduceL1", 18, {}); // Use default-value for attributes
    addTestCase("ReduceL1", 18, {"keepdims = 0"});
    addTestCase("ReduceL1", 18, {"noop_with_empty_axes = 1"});
    addTestCase("ReduceL2", 18, {});
    addTestCase("ReduceL2", 18, {"noop_with_empty_axes = 1", "keepdims = 0"});
    addTestCase("ReduceSumSquare", 18, {});
    addTestCase("ReduceLogSumExp", 18, {});
    addTestCase("ThresholdedRelu", 10, {"alpha = 0.9"});
    addTestCase("HannWindow", 17, {"output_datatype = 1", "periodic = 1"});
    addTestCase("HammingWindow", 17, {"output_datatype = 1", "periodic = 1"});
    addTestCase("BlackmanWindow", 17, {"output_datatype = 1", "periodic = 1"});
    addTestCase("MeanValueNormalization", 13, {});
    addTestCase("AffineGrid", 20, {"align_corners = 0"});
    addTestCase("AffineGrid", 20, {"align_corners = 1"});

    // The following test-cases fails, correctly so: Some clarification/changes required
    // to handle unsigned integers or similar issues:
    // addTestCase("Shrink", 9, {"bias = 0.0", "lambd = 0.5"});
    // addTestCase("ReduceLogSum", 18, {});
    // addTestCase("Range", 11, {});

    // The following test-case fails because the checker doesn't support handling of
    // default-values of attributes of function-ops
    // addTestCase("ThresholdedRelu", 10, {});
  }

  const std::vector<AttributeValues>& getTestCases(const OpSchema& schema) {
    auto key_value = key(schema.domain(), schema.Name(), schema.SinceVersion());
    auto it = map.find(key_value);
    if (it != map.end())
      return it->second;
    if (schema.attributes().empty()) {
      // Test with no-attributes
      map[key_value].emplace_back();
    }
    return map[key_value];
  }

  static FunctionOpAttributeMap& instance() {
    static FunctionOpAttributeMap _instance;
    return _instance;
  }
};

struct FunctionTypeChecker {
  const OpSchema& schema;
  const FunctionProto& function_proto;
  const std::vector<AttributeValues>* attribute_cases;

  FunctionTypeChecker(const OpSchema& op_schema, const FunctionProto& proto)
      : schema(op_schema),
        function_proto(proto),
        attribute_cases(&FunctionOpAttributeMap::instance().getTestCases(op_schema)) {}

  // Binds each type-variable in schema to a type-value
  std::unordered_map<std::string, DataType> typeVarBindings;

  std::vector<std::string> errors;

  void recordError(const std::string& error, const AttributeValues& attrs) {
    std::ostringstream ostr;
    ostr << "Type checking failed for instantiation " << schema.Name() << ":" << schema.SinceVersion() << " {";
    for (auto& pair : typeVarBindings) {
      ostr << pair.first << " = " << *pair.second << ", ";
    }
    for (const auto& attr : attrs) {
      ostr << attr << ", ";
    }
    ostr << "}\n" << error << "\n";
    errors.push_back(ostr.str());
  }

  void recordSuccess(const AttributeValues& attrs) {
    std::cout << "Type checking succeeded for instantiation " << schema.Name() << ":" << schema.SinceVersion() << " {";
    for (auto& pair : typeVarBindings) {
      std::cout << pair.first << " = " << *pair.second << ", ";
    }
    for (const auto& attr : attrs) {
      std::cout << attr << ", ";
    }
    std::cout << "}\n";
  }

  // forTypeVar: This is used to iterate through all possible bindings of type-values
  // to all type-variables used in the op schema, and invoke the type-checker for
  // each possible instantiation.
  void forTypeVar(size_t i) {
    const auto& typeConstraintVector = schema.typeConstraintParams();
    if (i < typeConstraintVector.size()) {
      std::string typeVar = typeConstraintVector[i].type_param_str;
      const auto& values = schema.typeConstraintMap().at(typeVar).first;
      for (const auto* const typeValue : values) {
        typeVarBindings[typeVar] = typeValue;
        // Now, process remaining type-variables
        forTypeVar(i + 1);
      }
    } else {
      // Generated a complete instantiation of type-values to all type-variables.
      // Now, check for this instantiation.
      typeCheckBinding();
    }
  }

  // typeCheckBinding: Type-check the function-body for the current type-instantiation
  void typeCheckBinding() {
    std::vector<TypeProto> input_types;
    for (const auto& input : schema.inputs()) {
      DataType datatype = (1 == input.GetTypes().size())
          ?
          // Select the single possible type
          (*(input.GetTypes().begin()))
          :
          // Select the type bound to the type-var in current instantiation
          typeVarBindings[input.GetTypeStr()];
      input_types.push_back(Utils::DataTypeUtils::ToTypeProto(datatype));
    }

    for (const auto& attribute_vals : *attribute_cases) {
      ONNX_TRY {
        shape_inference::InferFunctionOutputTypes(function_proto, input_types, attribute_vals);
      }
      ONNX_CATCH(ONNX_NAMESPACE::InferenceError & e) {
        ONNX_HANDLE_EXCEPTION(([&]() { recordError(e.what(), attribute_vals); }));
      }
    }
  }

  std::string checkAll() {
    if (!attribute_cases->empty())
      forTypeVar(0);
    std::string all_errors;
    for (const std::string& error : errors)
      all_errors += error;
    return all_errors;
  }
};

} // namespace

static void VerifyFunction(const OpSchema& op, const FunctionProto* function_proto, int& counter) {
  // Verify function proto is valid
  if (!function_proto) {
    fail_check("Cannot get function body for op '", op.Name(), "'");
  }
  checker::CheckerContext ctx;
  std::unordered_map<std::string, int> op_set;
  GetFunctionProtoOpsetImport(op, function_proto, op_set);
  auto version_range = OpSchemaRegistry::DomainToVersionRange::Instance().Map().at(op.domain());
  if (op.since_version() > version_range.second || op.since_version() < version_range.first) {
    fail_check("Invalid function version in function op '", op.Name(), "'");
  }

  ctx.set_opset_imports(op_set);
  ctx.set_is_main_graph(false);
  checker::LexicalScopeContext lex_ctx;
  ONNX_TRY {
    checker::check_function(*function_proto, ctx, lex_ctx);
  }
  ONNX_CATCH(checker::ValidationError & ex) {
    ONNX_HANDLE_EXCEPTION([&]() { fail_check(ex.what()); });
  }

  // Verify function op has compatible Type constraints defined in
  // op and function body.
  VerifyTypeConstraint(op, function_proto, counter);

  FunctionTypeChecker type_checker(op, *function_proto);
  auto type_errors = type_checker.checkAll();
  auto success = (type_errors.empty());
  ASSERT_TRUE(success) << type_errors;
}

// Verify registered ops with function body has compatible
// definition on TypeConstraints between ops and function body
TEST(FunctionVerification, VerifyFunctionOps) {
  const std::vector<OpSchema> schemas = OpSchemaRegistry::get_all_schemas();
  int function_counter = 0, verified_counter = 0;
  for (const auto& s : schemas) {
    if (!s.HasFunction())
      continue;
    // Skip test for functions with known errors that need to be fixed:
    // Range currently permits int16 parameters, but the operator Sub, called
    // from the body of Range does not yet support int16 parameter.
    if (s.Name() == "Range")
      continue;
    ONNX_TRY {
      ++function_counter;
      std::vector<int> function_versions = s.function_opset_versions();
      for (int function_version : function_versions) {
        const auto* const function_body = s.GetFunction(function_version);
        VerifyFunction(s, function_body, verified_counter);
      }
    }
    ONNX_CATCH(const ONNX_NAMESPACE::checker::ValidationError& e) {
      ONNX_HANDLE_EXCEPTION([&]() { FAIL() << e.what(); });
    }
  }
  std::cerr << "[          ] Verified " << verified_counter << "/" << function_counter << " Functions." << '\n';
}

TEST(FunctionVerification, VerifyPackingFunctionsAndExpansion) {
  int verified_counter = 0;
  for (const auto* op : {"Pack", "Unpack"}) {
    const auto* schema = OpSchemaRegistry::Schema(op, 29, "");
    ASSERT_NE(schema, nullptr);
    for (const auto& attrs : FunctionOpAttributeMap::instance().getTestCases(*schema)) {
      for (const auto storage_type : {TensorProto::UINT8, TensorProto::UINT32}) {
        for (const int64_t axis : {-1, 0}) {
          ModelProto model;
          ASSERT_TRUE(OnnxParser::Parse(model, R"ONNX(
            <ir_version: 14, opset_import: ["" : 29]>
            expanded (uint8[2,17] weights, int64 logical_count) => (uint8[M,N] result) {}
          )ONNX").IsOK());
          auto& graph = *model.mutable_graph();
          auto& input_type = *graph.mutable_input(0)->mutable_type();
          const bool unpack = std::string(op) == "Unpack";
          if (unpack) {
            input_type.mutable_tensor_type()->set_elem_type(storage_type);
          }
          NodeProto node;
          node.set_op_type(op);
          node.add_input("weights");
          if (unpack) {
            node.add_input("logical_count");
          }
          node.add_output("result");
          for (const auto& attr : attrs) {
            *node.add_attribute() = attr;
          }
          if (!unpack) {
            *node.add_attribute() = MakeAttribute("output_type", static_cast<int64_t>(storage_type));
          }
          *node.add_attribute() = MakeAttribute("axis", axis);
          FunctionBodyBuildContextImpl context(node, {input_type, graph.input(1).type()});
          FunctionProto function;
          ASSERT_TRUE(schema->BuildContextDependentFunction(context, function));
          VerifyFunction(*schema, &function, verified_counter);
          if (!unpack) {
            graph.mutable_output(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
                getAttribute(context, "output_type", TensorProto::UINT8));
          }
          FunctionExpandHelper(node, function, graph);
          // Call directly because EXPECT_NO_THROW requires exception support.
          checker::check_model(model);
        }
      }
    }
  }
  EXPECT_GT(verified_counter, 0);
}

TEST(FunctionVerification, VerifyFunctionExpansionWithNestedCaptures) {
  ModelProto model;
  ASSERT_TRUE(OnnxParser::Parse(model, R"ONNX(
    <ir_version: 14, opset_import: ["" : 29]>
    expanded (float[2] caller_input) => (float[2] caller_output) {}
  )ONNX").IsOK());
  const auto* schema = OpSchemaRegistry::Schema("Identity", 29, "");
  ASSERT_NE(schema, nullptr);
  FunctionProto function;
  FunctionBuilder(function).Add(R"ONNX(
    condition = Constant <value = bool {1}>()
    captured = Neg(input)
    output = If(condition) <
      then_branch = outer_then () => (outer_result) {
        outer_result = If(condition) <
          then_branch = inner_then () => (inner_result) {
            inner_result = Identity(captured)
          },
          else_branch = inner_else () => (inner_result) {
            inner_result = Identity(input)
          }
        >
      },
      else_branch = outer_else () => (captured) {
        captured = Identity(input)
      }
    >
  )ONNX");
  schema->BuildFunction(function);
  NodeProto node;
  node.set_op_type("Identity");
  node.add_input("caller_input");
  node.add_output("caller_output");
  auto& graph = *model.mutable_graph();
  FunctionExpandHelper(node, function, graph);
  // Call directly because EXPECT_NO_THROW requires exception support.
  checker::check_model(model);
  const auto& outer_if = graph.node(2);
  const auto& outer_then = outer_if.attribute(0).g();
  const auto& outer_else = outer_if.attribute(1).g();
  const auto& inner_then = outer_then.node(0).attribute(0).g();
  const auto& inner_else = outer_then.node(0).attribute(1).g();
  EXPECT_EQ(inner_then.node(0).input(0), graph.node(1).output(0));
  EXPECT_EQ(inner_else.node(0).input(0), "caller_input");
  EXPECT_NE(outer_else.node(0).output(0), graph.node(1).output(0));
}

// Verify that FunctionExpandHelper obtains missing default attributes
// from schema and adds them to ops in expanded subgraph.
TEST(FunctionVerification, VerifyFunctionExpandHelper) {
  GraphProto graph;
  NodeProto* new_node = graph.add_node();
  new_node->set_op_type("LeakyRelu");

  const auto* const schema = OpSchemaRegistry::Schema("LeakyRelu", 16, "");
  ASSERT_NE(schema, nullptr);
  const FunctionProto* func = schema->GetFunction();
  ASSERT_NE(func, nullptr);
  const auto default_alpha_attribute = schema->attributes().at("alpha").default_value;

  FunctionExpandHelper(*new_node, *func, graph);

  for (const auto& node : graph.node()) {
    if (node.op_type() == "Constant" && node.output(0).find("Alpha") != std::string::npos) {
      ASSERT_EQ(node.attribute_size(), 1);
      const auto& attr = node.attribute(0);
      EXPECT_EQ(attr.name(), "value_float");
      EXPECT_FALSE(attr.has_ref_attr_name());
      EXPECT_EQ(attr.f(), default_alpha_attribute.f());
      return;
    }
  }
  FAIL() << "During expanding LeakyRelu function, "
         << "the default attribute `alpha` has not been assigned to the Alpha Constant.";
}

TEST(FunctionVerification, VerifyContextDependentFunctionExpansionWithOptionalInput) {
  const auto* const schema = OpSchemaRegistry::Schema("GroupedMatMul", 29, "");
  ASSERT_NE(schema, nullptr);

  for (int64_t transB : {int64_t{-1}, int64_t{0}, int64_t{1}, int64_t{2}}) {
    for (bool use_explicit_empty_input : {false, true}) {
      GraphProto graph;
      NodeProto* node = graph.add_node();
      node->set_op_type("GroupedMatMul");
      node->add_input("input");
      node->add_input("weights");
      node->add_input("group_indices");
      if (use_explicit_empty_input) {
        node->add_input("");
      }
      node->add_output("output");
      if (transB >= 0) {
        auto* attr = node->add_attribute();
        attr->set_name("transB");
        attr->set_type(AttributeProto::INT);
        attr->set_i(transB);
      }

      FunctionBodyBuildContextImpl context(*node);
      FunctionProto function;
      ASSERT_TRUE(schema->BuildContextDependentFunction(context, function));
      EXPECT_EQ(function.input_size(), 4);
      int transpose_count = 0;
      int selected_weights_count = 0;
      for (const auto& body_node : function.node()) {
        if (body_node.output_size() == 1 && body_node.output(0) == "selected_weights") {
          ++selected_weights_count;
          EXPECT_EQ(body_node.op_type(), transB > 0 ? "Transpose" : "Gather");
        }
        if (body_node.op_type() == "Transpose") {
          ++transpose_count;
          ASSERT_EQ(body_node.attribute_size(), 1);
          const auto& perm = body_node.attribute(0);
          EXPECT_EQ(perm.name(), "perm");
          ASSERT_EQ(perm.ints_size(), 3);
          EXPECT_EQ(perm.ints(0), 0);
          EXPECT_EQ(perm.ints(1), 2);
          EXPECT_EQ(perm.ints(2), 1);
        }
      }
      EXPECT_EQ(transpose_count, transB > 0 ? 1 : 0);
      EXPECT_EQ(selected_weights_count, 1);
      FunctionExpandHelper(*node, function, graph);
    }
  }
}

static void RegisterFunctionSchema() {
  FunctionProto function_body;
  FunctionBuilder(function_body).Add(R"ONNX(
    Q_Min = Constant <value = float {0.0}> ()
    Q_Max = Constant <value = float {255.0}> ()
    X_Min = ReduceMin <keepdims = 0> (x)
    X_Min_Adjusted = Min (X_Min, Q_Min)
    X_Max = ReduceMax <keepdims = 0> (x)
    X_Max_Adjusted = Max (X_Max, Q_Min)
    X_Range = Sub (X_Max_Adjusted, X_Min_Adjusted)
    Scale = Div (X_Range, Q_Max)
    Min_Scaled = Div (X_Min_Adjusted, Scale)
    Initial_ZeroPoint_FP = Sub (Q_Min, Min_Scaled)
    Clipped_ZeroPoint_FP = Clip (Initial_ZeroPoint_FP, Q_Min, Q_Max)
    Rounded_ZeroPoint_FP = Round (Clipped_ZeroPoint_FP)
    Zeropoint = Cast <to = 2> (Rounded_ZeroPoint_FP)
    y_scale = Identity (Scale)
    y_zero_point = Identity (Zeropoint)
    y = QuantizeLinear (x, Scale, Zeropoint)
  )ONNX");
  std::vector<NodeProto> function_body_nodes(function_body.node().begin(), function_body.node().end());

  ONNX_NAMESPACE::OpSchema function_schema;
  function_schema.SetName("DynamicQuantizeLinear_Fake")
      .SetDomain(AI_ONNX_ML_DOMAIN)
      .SinceVersion(2)
      .SetDoc("Test Op")
      .Input(0, "x", "Input tensor", "T1")
      .Output(0, "y", "Quantized output tensor", "T2")
      .Output(
          1, "y_scale", "Output scale. It's a scalar, which means a per-tensor/layer quantization.", "tensor(float)")
      .Output(2, "y_zero_point", "Output zero point. It's a scalar, which means a per-tensor/layer quantization.", "T2")
      .TypeConstraint("T1", {"tensor(float)"}, "Constrain 'x' to float tensor.")
      .TypeConstraint("T2", {"tensor(uint8)"}, "Constrain 'y_zero_point' and 'y' to 8-bit unsigned integer tensor.")
      .FunctionBody(
          function_body_nodes,
          []() {
            std::vector<OperatorSetIdProto> operator_sets(2);
            auto& onnx_opset = operator_sets[0];
            onnx_opset.set_domain("");
            onnx_opset.set_version(13);

            auto& test_opset = operator_sets[1];
            test_opset.set_domain(AI_ONNX_ML_DOMAIN);
            test_opset.set_version(2);

            return operator_sets;
          }());
  ONNX_NAMESPACE::OpSchemaRegistry::OpSchemaRegisterOnce unused(function_schema);
  (void)unused;
}

TEST(FunctionVerification, VerifyFunctionBodyWithMultipleDomains) {
  RegisterFunctionSchema();

  const auto* const schema = OpSchemaRegistry::Schema("DynamicQuantizeLinear_Fake", 2, AI_ONNX_ML_DOMAIN);
  EXPECT_TRUE(schema);
  EXPECT_TRUE(schema->HasFunction());
  EXPECT_FALSE(schema->HasContextDependentFunction());

  const FunctionProto* fnProto = schema->GetFunction();
  EXPECT_EQ(fnProto->node_size(), 16);

  checker::LexicalScopeContext lexicalScope;
  checker::CheckerContext checkerCtx;
  std::unordered_map<std::string, int> opset_imports({{AI_ONNX_ML_DOMAIN, 2}, {"", 13}});
  checkerCtx.set_opset_imports(opset_imports);
  checkerCtx.set_ir_version(7);
  checker::check_function(*fnProto, checkerCtx, lexicalScope);
}

TEST(FunctionVerification, VerifyModelLocalFunctions) {
  const char* code = R"ONNX(
<
  ir_version: 8,
  opset_import: [ "" : 13, "custom_domain_1" : 1, "custom_domain_2" : 1],
  producer_name: "FunctionProtoTest",
  producer_version: "1.0",
  model_version: 1,
  doc_string: "A test model for model local functions."
>
agraph (float[N] x) => (uint8[N] out)
{
    o1, o2 = custom_domain_1.bar(x)
    o3 = Add(o1, o2)
    o4 = custom_domain_2.foo(o3)
    out = Identity(o4)
}

<
  domain: "custom_domain_1",
  opset_import: [ "" : 13],
  doc_string: "Test function proto"
>
bar (x) => (o1, o2) {
      o1 = Identity (x)
      o2 = Identity (o1)
}

<
  domain: "custom_domain_2",
  opset_import: [ "" : 13],
  doc_string: "Test function proto"
>
foo (x) => (y) {
      Q_Min = Constant <value = float[1] {0.0}> ()
      Q_Max = Constant <value = float[1] {255.0}> ()
      X_Min = ReduceMin <keepdims = 0> (x)
      X_Max = ReduceMax <keepdims = 0> (x)
      X_Range = Sub (X_Max, X_Min)
      Scale = Div (X_Range, Q_Max)
      ZeroPoint_FP = Sub (Q_Min, Scale)
      Zeropoint = Cast <to = 2> (ZeroPoint_FP)
      y = QuantizeLinear (x, Scale, Zeropoint)
}
)ONNX";

  ModelProto model;
  auto status = OnnxParser::Parse(model, code);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  checker::check_model(model);

  ShapeInferenceOptions options{true, 1, true};
  ONNX_NAMESPACE::shape_inference::InferShapes(model, OpSchemaRegistry::Instance(), options);
}

TEST(FunctionVerification, VerifyNestedModelLocalFunctions) {
  const char* code = R"ONNX(
<
  ir_version: 8,
  opset_import: [ "" : 13, "custom_domain_1" : 1, "custom_domain_2" : 1],
  producer_name: "FunctionProtoTest",
  producer_version: "1.0",
  model_version: 1,
  doc_string: "A test model for model local functions."
>
agraph (float[N] x) => (uint8[N] out)
{
    o1, o2 = custom_domain_1.bar(x)
    o3 = Add(o1, o2)
    o4 = custom_domain_2.foo(o3)
    out = Identity(o4)
}

<
  domain: "custom_domain_1",
  opset_import: [ "" : 13],
  doc_string: "Test function proto"
>
bar (x) => (o1, o2) {
      o1 = Identity (x)
      o2 = Identity (o1)
}

<
  domain: "custom_domain_2",
  opset_import: [ "" : 13, "custom_domain_3" : 1],
  doc_string: "Test function proto"
>
foo (x) => (o4) {
      o1 = custom_domain_3.foo (x)
      o4 = Identity (o1)
}

<
  domain: "custom_domain_3",
  opset_import: [ "" : 13],
  doc_string: "Test function proto"
>
foo (x) => (y) {
      Q_Min = Constant <value = float[1] {0.0}> ()
      Q_Max = Constant <value = float[1] {255.0}> ()
      X_Min = ReduceMin <keepdims = 0> (x)
      X_Max = ReduceMax <keepdims = 0> (x)
      X_Range = Sub (X_Max, X_Min)
      Scale = Div (X_Range, Q_Max)
      ZeroPoint_FP = Sub (Q_Min, Scale)
      Zeropoint = Cast <to = 2> (ZeroPoint_FP)
      y = QuantizeLinear (x, Scale, Zeropoint)
}
)ONNX";

  ModelProto model;
  auto status = OnnxParser::Parse(model, code);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();

  checker::check_model(model);

  ShapeInferenceOptions options{true, 1, true};
  ONNX_NAMESPACE::shape_inference::InferShapes(model, OpSchemaRegistry::Instance(), options);
}

} // namespace ONNX_NAMESPACE::Test
