// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "onnx/defs/schema.h"
#include "onnx/defs/shape_inference.h"
#include "onnx/defs/tensor_proto_util.h"
#include "onnx/onnx_pb.h"

namespace ONNX_NAMESPACE::defs::math::utils {

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kTau = 2.0 * kPi;

// Returns ONNX text for a scalar float Constant node. The value is written with enough digits to
// round-trip a double, so the parser rounds it to float exactly once.
std::string FloatConstantNode(std::string_view name, double value);

std::function<void(OpSchema&)> CosineSumWindowOpDocGenerator(const char* name);

std::function<void(OpSchema&)> TopKOpGenerator(std::vector<std::string> allowed_types);

std::function<void(OpSchema&)> EinsumOpGenerator(std::vector<std::string> allowed_types);

// Unary elementwise ops on float types: T input -> T output, no attrs, no function body.
std::function<void(OpSchema&)> UnaryFloatMathOpGenerator(
    const char* doc,
    const char* output_description,
    std::vector<std::string> allowed_types = OpSchema::all_float_types_ir4());

template <typename T>
T GetScalarValueFromTensor(const ONNX_NAMESPACE::TensorProto* t) {
  if (t == nullptr) {
    return T{};
  }

  auto data_type = t->data_type();
  switch (data_type) {
    case ONNX_NAMESPACE::TensorProto::FLOAT:
      return static_cast<T>(ONNX_NAMESPACE::ParseData<float>(t).at(0));
    case ONNX_NAMESPACE::TensorProto::DOUBLE:
      return static_cast<T>(ONNX_NAMESPACE::ParseData<double>(t).at(0));
    case ONNX_NAMESPACE::TensorProto::INT32:
      return static_cast<T>(ONNX_NAMESPACE::ParseData<int32_t>(t).at(0));
    case ONNX_NAMESPACE::TensorProto::INT64:
      return static_cast<T>(ONNX_NAMESPACE::ParseData<int64_t>(t).at(0));
    default:
      fail_shape_inference("Unsupported input data type of ", data_type);
  }
}

void MatMulShapeInference(ONNX_NAMESPACE::InferenceContext& ctx, int input1Idx, int input2Idx);

// Shape inference shared by CumSum and CumProd in every opset: the output has the type and shape
// of the first input, and a constant `axis` holding a single value must lie in [-rank, rank-1].
void CumulativeOpShapeInference(ONNX_NAMESPACE::InferenceContext& ctx);

void QLinearMatMulShapeInference(ONNX_NAMESPACE::InferenceContext& ctx);

int64_t MathOpTwoIntegers(std::string_view op_type, int64_t a, int64_t b);

} // namespace ONNX_NAMESPACE::defs::math::utils
