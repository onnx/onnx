// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Helper for adapters that turn a float attribute into a constant input

#pragma once

#include <cmath>
#include <cstdint>
#include <memory>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Returns the bits of the float16 value nearest to value (ties to even).
// Values beyond the float16 range become infinities.
inline uint16_t floatToHalfBits(float value) {
  const uint32_t sign = std::signbit(value) ? 0x8000U : 0U;
  const double magnitude = std::fabs(static_cast<double>(value));
  uint32_t bits = 0;
  if (std::isnan(value)) {
    bits = 0x7E00U;
  } else if (magnitude >= 65520.0) {
    bits = 0x7C00U;
  } else if (magnitude < std::ldexp(1.0, -14)) {
    // Subnormal values are multiples of 2^-24.
    bits = static_cast<uint32_t>(std::nearbyint(std::ldexp(magnitude, 24)));
  } else {
    const int exponent = std::ilogb(magnitude);
    // The significand is in [1024, 2048]; adding it carries into the exponent when it rounds up to 2048.
    const auto significand = static_cast<uint32_t>(std::nearbyint(std::ldexp(magnitude, 10 - exponent)));
    bits = (static_cast<uint32_t>(exponent + 14) << 10U) + significand;
  }
  return static_cast<uint16_t>(sign | bits);
}

// Appends a scalar constant that holds value in the data type of the first
// input of node. An unknown data type is treated as float.
inline void addFloatAttributeAsInput(const std::shared_ptr<Graph>& graph, Node* node, float value) {
  auto elem_type = node->inputs()[0]->elemType();
  if (elem_type == TensorProto_DataType_UNDEFINED) {
    elem_type = node->output()->elemType();
  }
  Tensor t;
  switch (elem_type) {
    case TensorProto_DataType_FLOAT16:
      // int32_data holds the bits of float16 values.
      t.int32s().emplace_back(floatToHalfBits(value));
      break;
    case TensorProto_DataType_DOUBLE:
      t.doubles().emplace_back(value);
      break;
    default:
      elem_type = TensorProto_DataType_FLOAT;
      t.floats().emplace_back(value);
  }
  t.elem_type() = elem_type;
  Node* constant = graph->create(kConstant);
  constant->insertBefore(node);
  constant->t_(kvalue, t);
  node->addInput(constant->output());
}

} // namespace ONNX_NAMESPACE::version_conversion
