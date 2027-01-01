// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <vector>

#include "onnx/common/assertions.h"
#include "onnx/defs/function.h"
#include "onnx/defs/schema.h"

namespace ONNX_NAMESPACE::defs::nn::utils {

OpSchema LinearAttentionSchema(bool expanded_value_heads = false);
OpSchema CausalConvWithStateSchema(bool dilated);

extern const std::vector<int64_t> kMeanVarianceNormalizationDefaultAxes;

bool BuildMeanVarianceNormalizationFunctionBody_opset13(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto);

bool BuildMeanVarianceNormalizationFunctionBody_opset18(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto);

// Function bodies of MeanVarianceNormalization-9 and -13 (older opset versions).
bool BuildOldMeanVarianceNormalizationFunctionBody_opset9(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto);

bool BuildOldMeanVarianceNormalizationFunctionBody_opset13(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto);

bool BuildOldMeanVarianceNormalizationFunctionBody_opset18(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto);

/**
 * Reads and validates the 'strides' attribute for Conv/Pool shape inference.
 * Returns the attribute value or a default value if the attribute is not present.
 */
std::vector<int64_t> getConvPoolStrides(InferenceContext& ctx, size_t n_input_dims);

/** Implements shape and type propagation for Attention (23-). */
void AttentionPropagateElemTypeFromInputToOutput(InferenceContext& ctx);

/** Implements CausalMask for Attention. */
bool AttentionAppendFunctionCausalMask(
    const FunctionBodyBuildContext& ctx,
    FunctionBuilder& builder,
    bool padding,
    bool cast_mask_to_bias = false);

} // namespace ONNX_NAMESPACE::defs::nn::utils
