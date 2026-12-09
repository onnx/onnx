// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <limits>
#include <string>

#include "gtest/gtest.h"
#include "onnx/checker.h"
#include "onnx/defs/parser.h"
#include "onnx/inliner/inliner.h"

namespace ONNX_NAMESPACE::Test {

#ifndef ONNX_NO_EXCEPTIONS

namespace {

// Out-of-range int64 versions: negative values (including -1, which collides
// with inliner/checker sentinels, and INT_MIN) and values above INT_MAX
// (including 2^32 + 18, which wraps to valid opset 18 on narrowing).
constexpr int64_t kOutOfRangeVersions[] = {
    std::numeric_limits<int64_t>::min(),
    int64_t{std::numeric_limits<int>::min()} - 1,
    std::numeric_limits<int>::min(),
    -1,
    int64_t{std::numeric_limits<int>::max()} + 1,
    (int64_t{1} << 32) + 18,
    std::numeric_limits<int64_t>::max()};

ModelProto ParseModel(const char* code) {
  ModelProto model;
  const auto status = OnnxParser::Parse(model, code);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  return model;
}

ModelProto LocalFunctionModel() {
  return ParseModel(R"(
    <ir_version: 8, opset_import: ["" : 18, "local" : 1]>
    local_graph (float[2] X) => (float[2] Y) { Y = local.copy(X) }
    <opset_import: ["" : 18], domain: "local">
    copy (X) => (Y) { Y = Identity(X) }
  )");
}

} // namespace

TEST(OpsetVersionRange, SharedHelperBoundsAndDomain) {
  for (int version : {0, 1, 18, std::numeric_limits<int>::max()}) {
    EXPECT_EQ(checker::check_opset_version(version, "com.vendor"), version);
  }
  for (int64_t version : kOutOfRangeVersions) {
    try {
      checker::check_opset_version(version, "com.vendor");
      FAIL() << "Expected an out-of-range version to be rejected: " << version;
    } catch (const checker::ValidationError& error) {
      EXPECT_NE(std::string(error.what()).find("com.vendor"), std::string::npos) << error.what();
      EXPECT_NE(std::string(error.what()).find(std::to_string(version)), std::string::npos) << error.what();
    }
  }
  // The default (empty) domain keeps the message free of an empty domain name.
  for (int64_t version : {int64_t{-1}, std::numeric_limits<int64_t>::max()}) {
    try {
      checker::check_opset_version(version);
      FAIL() << "Expected an out-of-range version to be rejected: " << version;
    } catch (const checker::ValidationError& error) {
      EXPECT_EQ(std::string(error.what()).find("for domain"), std::string::npos) << error.what();
      EXPECT_NE(std::string(error.what()).find(std::to_string(version)), std::string::npos) << error.what();
    }
  }
}

// A model import is narrowed to int to look up a registered schema function.
// Negative and out-of-range values must be rejected before mutation, for both
// static schema functions (GreaterOrEqual) and context-dependent ones (Softmax).
TEST(OpsetVersionRange, SchemaFunctionInliner) {
  struct SchemaCase {
    const char* op_name;
    const char* code;
  };
  const SchemaCase cases[] = {
      {"GreaterOrEqual", R"(
        <ir_version: 8, opset_import: ["" : 18]>
        ge_graph (float[2] A, float[2] B) => (bool[2] C) { C = GreaterOrEqual(A, B) }
      )"},
      {"Softmax", R"(
        <ir_version: 8, opset_import: ["" : 18]>
        softmax_graph (float[2] X) => (float[2] Y) { Y = Softmax(X) }
      )"},
  };
  for (const auto& test_case : cases) {
    ModelProto model = ParseModel(test_case.code);
    auto selected = inliner::FunctionIdSet::Create({{"", test_case.op_name}});
    {
      // Control: a representable version still inlines the registered function body.
      ModelProto control = model;
      EXPECT_NO_THROW(inliner::InlineSelectedFunctions(control, *selected, OpSchemaRegistry::Instance()))
          << test_case.op_name;
      EXPECT_GT(control.graph().node_size(), 1) << test_case.op_name;
    }
    for (int64_t version : kOutOfRangeVersions) {
      ModelProto invalid = model;
      invalid.mutable_opset_import(0)->set_version(version);
      const auto before = invalid.SerializeAsString();
      EXPECT_THROW(
          inliner::InlineSelectedFunctions(invalid, *selected, OpSchemaRegistry::Instance()), checker::ValidationError)
          << test_case.op_name << " version=" << version;
      EXPECT_EQ(invalid.SerializeAsString(), before) << test_case.op_name << " version=" << version;
    }
  }
}

// A negative model opset version (especially -1, which matches kNoConversion)
// must be rejected rather than silently skipping version conversion and inlining
// a local function of a different opset into the model.
TEST(OpsetVersionRange, NegativeModelOpsetRejectedBeforeConversion) {
  auto selected = inliner::FunctionIdSet::Create({{"local", "copy"}});
  for (int64_t version : {int64_t{-1}, int64_t{std::numeric_limits<int>::min()}}) {
    ModelProto invalid = LocalFunctionModel();
    invalid.mutable_opset_import(0)->set_version(version);
    const auto before = invalid.SerializeAsString();
    for (bool convert_version : {false, true}) {
      ModelProto copy = invalid;
      EXPECT_THROW(inliner::InlineLocalFunctions(copy, convert_version), checker::ValidationError)
          << "version=" << version << " convert_version=" << convert_version;
      EXPECT_EQ(copy.SerializeAsString(), before) << "version=" << version << " convert_version=" << convert_version;
    }
    ModelProto copy = invalid;
    EXPECT_THROW(inliner::InlineSelectedFunctions(copy, *selected), checker::ValidationError) << "version=" << version;
    EXPECT_EQ(copy.SerializeAsString(), before) << "version=" << version;
  }
}

// Imports of model-local functions, used or not and selected or not, are validated before the
// model or any function is mutated.
TEST(OpsetVersionRange, LocalFunctionImportsBeforeMutation) {
  const ModelProto model = LocalFunctionModel();
  auto selected = inliner::FunctionIdSet::Create({{"local", "copy"}});
  auto unselected = inliner::FunctionIdSet::Create({});
  for (bool unused_domain : {false, true}) {
    for (int64_t version : kOutOfRangeVersions) {
      ModelProto invalid = model;
      auto* function = invalid.mutable_functions(0);
      auto* import = unused_domain ? function->add_opset_import() : function->mutable_opset_import(0);
      import->set_domain(unused_domain ? "com.vendor" : "");
      import->set_version(version);
      const auto before = invalid.SerializeAsString();
      for (bool convert_version : {false, true}) {
        ModelProto copy = invalid;
        EXPECT_THROW(inliner::InlineLocalFunctions(copy, convert_version), checker::ValidationError) << version;
        EXPECT_EQ(copy.SerializeAsString(), before) << version;
      }
      for (const auto* selection : {selected.get(), unselected.get()}) {
        ModelProto copy = invalid;
        EXPECT_THROW(inliner::InlineSelectedFunctions(copy, *selection), checker::ValidationError) << version;
        EXPECT_EQ(copy.SerializeAsString(), before) << version;
      }
    }
  }
}

TEST(OpsetVersionRange, UnusedModelDomain) {
  const ModelProto base = ParseModel(R"(
    <ir_version: 8, opset_import: ["" : 18]>
    identity_graph (float[2] X) => (float[2] Y) { Y = Identity(X) }
  )");
  auto unselected = inliner::FunctionIdSet::Create({});
  for (int64_t version : kOutOfRangeVersions) {
    ModelProto model = base;
    auto* import = model.add_opset_import();
    import->set_domain("com.vendor");
    import->set_version(version);
    const auto before = model.SerializeAsString();
    EXPECT_THROW(inliner::InlineLocalFunctions(model, false), checker::ValidationError) << version;
    EXPECT_THROW(inliner::InlineLocalFunctions(model, true), checker::ValidationError) << version;
    EXPECT_THROW(inliner::InlineSelectedFunctions(model, *unselected), checker::ValidationError) << version;
    EXPECT_EQ(model.SerializeAsString(), before) << version;
  }
}

// check_model rejects negative and out-of-range imports and names the offending
// domain, for an unused model domain and for a local function (including -1,
// which would otherwise collide with get_version_for_domain's missing sentinel).
TEST(OpsetVersionRange, CheckerNamesDomain) {
  const ModelProto base = LocalFunctionModel();
  for (int64_t version : {int64_t{-1}, std::numeric_limits<int64_t>::max()}) {
    for (bool in_function : {false, true}) {
      ModelProto model = base;
      auto* imports = in_function ? model.mutable_functions(0)->mutable_opset_import() : model.mutable_opset_import();
      auto* import = imports->Add();
      import->set_domain("com.vendor");
      import->set_version(version);
      try {
        checker::check_model(model);
        FAIL() << "Expected an out-of-range version to be rejected: " << version;
      } catch (const checker::ValidationError& error) {
        EXPECT_NE(std::string(error.what()).find("com.vendor"), std::string::npos) << error.what();
        EXPECT_NE(std::string(error.what()).find(std::to_string(version)), std::string::npos) << error.what();
      }
    }
    // The model already imports the domain at a valid version, so only the per-function
    // check in check_function sees the invalid version.
    ModelProto model = base;
    auto* model_import = model.add_opset_import();
    model_import->set_domain("com.vendor");
    model_import->set_version(1);
    auto* function_import = model.mutable_functions(0)->add_opset_import();
    function_import->set_domain("com.vendor");
    function_import->set_version(version);
    try {
      checker::check_model(model);
      FAIL() << "Expected an out-of-range version to be rejected: " << version;
    } catch (const checker::ValidationError& error) {
      EXPECT_NE(std::string(error.what()).find("com.vendor"), std::string::npos) << error.what();
      EXPECT_NE(std::string(error.what()).find(std::to_string(version)), std::string::npos) << error.what();
    }
  }
  // Model imports "com.vendor" at -1 while the local function imports it at 1.
  ModelProto collision = base;
  auto* model_import = collision.add_opset_import();
  model_import->set_domain("com.vendor");
  model_import->set_version(-1);
  auto* function_import = collision.mutable_functions(0)->add_opset_import();
  function_import->set_domain("com.vendor");
  function_import->set_version(1);
  try {
    checker::check_model(collision);
    FAIL() << "Expected negative model opset version to be rejected";
  } catch (const checker::ValidationError& error) {
    EXPECT_NE(std::string(error.what()).find("com.vendor"), std::string::npos) << error.what();
    EXPECT_NE(std::string(error.what()).find("-1"), std::string::npos) << error.what();
  }
}

// Controls: genuine models are not rejected, including representable unused
// domains (0 and INT_MAX) and a local function whose ONNX opset differs from
// the model's (inlined after version conversion).
TEST(OpsetVersionRange, RepresentableVersionsStillInline) {
  for (int version : {0, std::numeric_limits<int>::max()}) {
    ModelProto model = LocalFunctionModel();
    auto* import = model.add_opset_import();
    import->set_domain("com.vendor");
    import->set_version(version);
    EXPECT_NO_THROW(inliner::InlineLocalFunctions(model, false)) << version;
    ASSERT_EQ(model.graph().node_size(), 1) << version;
    EXPECT_EQ(model.graph().node(0).op_type(), "Identity") << version;
    EXPECT_EQ(model.functions_size(), 0) << version;
  }
  ModelProto converted = LocalFunctionModel();
  converted.mutable_functions(0)->mutable_opset_import(0)->set_version(17);
  EXPECT_NO_THROW(inliner::InlineLocalFunctions(converted, true));
  ASSERT_EQ(converted.graph().node_size(), 1);
  EXPECT_EQ(converted.graph().node(0).op_type(), "Identity");
  EXPECT_EQ(converted.functions_size(), 0);
}

#endif // ONNX_NO_EXCEPTIONS

} // namespace ONNX_NAMESPACE::Test
