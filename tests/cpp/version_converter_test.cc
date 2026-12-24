// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"
#include "onnx/checker.h"
#include "onnx/common/ir_pb_converter.h"
#include "onnx/defs/parser.h"
#include "onnx/version_converter/convert.h"

namespace ONNX_NAMESPACE::Test {

static ModelProto ParseVersionConverterModel(std::string_view model_text) {
  ModelProto model;
  auto status = OnnxParser::Parse(model, model_text);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  return model;
}

#ifndef ONNX_NO_EXCEPTIONS
TEST(VersionConverterTest, RejectsSignedBitShiftIntermediateWithoutValueInfo) {
  auto model = ParseVersionConverterModel(R"ONNX(
    <
      ir_version: 13,
      opset_import: ["" : 28]
    >
    bitshift (float[2] X, float[2] Y) => (float[2] Z) {
      X_int = Cast <to = 6> (X)
      Y_int = Cast <to = 6> (Y)
      shifted = BitShift <direction = "RIGHT"> (X_int, Y_int)
      Z = Cast <to = 1> (shifted)
    }
  )ONNX");

  EXPECT_THROW(version_conversion::ConvertVersion(model, 27), assert_error);
}
#endif

TEST(VersionConverterTest, AllowsUnsignedBitShiftIntermediateWithoutValueInfo) {
  auto model = ParseVersionConverterModel(R"ONNX(
    <
      ir_version: 13,
      opset_import: ["" : 28]
    >
    bitshift (float[2] X, float[2] Y) => (float[2] Z) {
      X_int = Cast <to = 12> (X)
      Y_int = Cast <to = 12> (Y)
      shifted = BitShift <direction = "RIGHT"> (X_int, Y_int)
      Z = Cast <to = 1> (shifted)
    }
  )ONNX");

  auto converted = version_conversion::ConvertVersion(model, 27);
  EXPECT_EQ(converted.opset_import(0).version(), 27);
  checker::check_model(converted, true, true);
}

// Slice_11_10 runs on a Slice in a subgraph of an If, which has no opset 10
// adapter yet, so the test drives the adapter directly, as the converter would.
static std::vector<int64_t> AdaptSliceInThenBranches(std::string_view model_text) {
  const std::shared_ptr<Graph> graph = ImportModelProto(ParseVersionConverterModel(model_text));
  std::vector<std::unique_ptr<version_conversion::EnclosingGraphScope>> scopes;
  std::shared_ptr<Graph> current = graph;
  Node* slice = nullptr;
  while (slice == nullptr) {
    Node* branch_owner = nullptr;
    for (Node* node : current->nodes()) {
      if (node->kind() == kSlice) {
        slice = node;
      } else if (node->kind() == kIf) {
        branch_owner = node;
      }
    }
    if (slice == nullptr) {
      EXPECT_NE(branch_owner, nullptr);
      if (branch_owner == nullptr) {
        return {};
      }
      scopes.push_back(std::make_unique<version_conversion::EnclosingGraphScope>(current.get()));
      current = branch_owner->g(kthen_branch);
    }
  }
  // The converter propagates the types of captured values before adapting.
  slice->inputs()[0]->setSizes({Dimension(2), Dimension(3)});
  version_conversion::Slice_11_10().adapt(current, slice);
  const Tensor* axes = version_conversion::FindConstantTensor(*current, slice->inputs()[3]);
  if (axes == nullptr) {
    return {};
  }
  return ParseData<int64_t>(axes);
}

TEST(VersionConverterTest, SliceDowngradeNormalizesCapturedConstantAxes) {
  const auto axes = AdaptSliceInThenBranches(R"ONNX(
    <ir_version: 6, opset_import: ["" : 11]>
    slice (bool cond, float[2, 3] x) => (float[2, 2] y) {
      starts = Constant <value = int64[1] {1}> ()
      ends = Constant <value = int64[1] {3}> ()
      axes = Constant <value = int64[1] {-1}> ()
      y = If (cond) <
        then_branch = then () => (float[2, 2] a) { a = Slice (x, starts, ends, axes) },
        else_branch = else () => (float[2, 2] b) { b = Identity (x) }
      >
    }
  )ONNX");
  EXPECT_EQ(axes, std::vector<int64_t>{1});
}

TEST(VersionConverterTest, SliceDowngradeNormalizesAxesCapturedThroughNestedGraphs) {
  const auto axes = AdaptSliceInThenBranches(R"ONNX(
    <ir_version: 6, opset_import: ["" : 11]>
    slice (bool cond, float[2, 3] x) => (float[2, 2] y)
      <int64[1] axes = {-1}> {
      starts = Constant <value = int64[1] {1}> ()
      ends = Constant <value = int64[1] {3}> ()
      y = If (cond) <
        then_branch = then () => (float[2, 2] a) {
          a = If (cond) <
            then_branch = inner_then () => (float[2, 2] c) { c = Slice (x, starts, ends, axes) },
            else_branch = inner_else () => (float[2, 2] d) { d = Identity (x) }
          >
        },
        else_branch = else () => (float[2, 2] b) { b = Identity (x) }
      >
    }
  )ONNX");
  EXPECT_EQ(axes, std::vector<int64_t>{1});
}

#ifndef ONNX_NO_EXCEPTIONS
TEST(VersionConverterTest, SliceDowngradeRejectsCapturedRuntimeAxes) {
  constexpr std::string_view model = R"ONNX(
    <ir_version: 6, opset_import: ["" : 11]>
    slice (bool cond, float[2, 3] x, int64[1] axes) => (float[2, 2] y) {
      starts = Constant <value = int64[1] {1}> ()
      ends = Constant <value = int64[1] {3}> ()
      y = If (cond) <
        then_branch = then () => (float[2, 2] a) { a = Slice (x, starts, ends, axes) },
        else_branch = else () => (float[2, 2] b) { b = Identity (x) }
      >
    }
  )ONNX";
  EXPECT_THROW(AdaptSliceInThenBranches(model), assert_error);
}
#endif

} // namespace ONNX_NAMESPACE::Test
