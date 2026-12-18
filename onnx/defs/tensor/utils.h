// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "onnx/defs/schema.h"

namespace ONNX_NAMESPACE {
OpSchema GatherNDSchema(bool allow_int32_indices);
OpSchema ScatterNDSchema(bool allow_int32_indices, bool allow_mean = false);
void ScatterReductionShapeInference(InferenceContext& ctx);

// The below is called by ops after opset 11, inclusively.
void resizeShapeInference(InferenceContext& ctx);

void gridSampleShapeInference(InferenceContext& ctx);

// Shared type/shape inference for the OneHot operator. 'version' is the opset
// version of the calling schema; before opset 11 'indices' were required to be
// non-negative, which is enforced when 'indices' is a constant.
void oneHotShapeInference(InferenceContext& ctx, int version);

void resizeShapeInferenceHelper(
    const TensorShapeProto& input_shape,
    const std::vector<float>& scales_data,
    TensorShapeProto* output_shape);

void resizeShapeInferenceHelper(
    const TensorShapeProto& input_shape,
    const std::vector<int64_t>& sizes_data,
    TensorShapeProto* output_shape);

// Functions called by ops between opset versions in the name inclusively:
void resizeShapeInference_opset7_to_10(InferenceContext& ctx);
void resizeShapeInference_opset11_to_12(InferenceContext& ctx);
void resizeShapeInference_opset13_to_18(InferenceContext& ctx);
void resizeShapeInference_opset18_to_19(InferenceContext& ctx);

void resizeShapeInferenceHelper_opset7_to_10(
    const TensorShapeProto& input_shape,
    const std::vector<float>& scales_data,
    TensorShapeProto* output_shape);

enum class KeepAspectRatioPolicy : std::uint8_t {
  STRETCH,
  NOT_LARGER,
  NOT_SMALLER,
};

void KeepAspectRatioHelper(
    KeepAspectRatioPolicy policy,
    const TensorShapeProto& input_shape,
    const std::vector<int64_t>& axes,
    std::vector<int64_t>& sizes_data);

// Builds the function body of the DepthToSpace operator. The _opset10 variant
// avoids the 'allowzero' attribute of Reshape (added in opset 14) so the body
// can be expanded at opset 10-13; there Reshape treats zero values in the
// target shape as dimension copies, so the variant returns false unless the
// input type proves C, H, and W are non-zero. The _opset14 variant uses
// 'allowzero = 1' and reproduces the operator semantics exactly.
bool BuildDepthToSpaceFunctionBody_opset10(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto);

bool BuildDepthToSpaceFunctionBody_opset14(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto);

std::function<void(OpSchema&)> PadDocGenerator(
    const char* description,
    const char* mode_description,
    std::vector<std::string> op_schema = OpSchema::all_tensor_types_ir4(),
    std::string op_schema_description = "Constrain input and output types to all tensor types.");
} // namespace ONNX_NAMESPACE
