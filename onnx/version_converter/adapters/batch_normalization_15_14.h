// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for BatchNormalization in default domain from version 15 to 14

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Opset 15 lets scale and B have a different type than X; opset 14 requires one
// type for all three. Opset 15 also says that ReduceMean and ReduceVar use float
// to avoid overflow for float16 inputs. Opset 14 has no way to express this, so
// the node is kept as it is. Types that are unknown cannot be compared and are
// accepted.
class BatchNormalization_15_14 final : public Adapter {
 public:
  explicit BatchNormalization_15_14() : Adapter("BatchNormalization", OpSetID(15), OpSetID(14)) {}

  Node* adapt(std::shared_ptr<Graph> /*unused*/, Node* node) const override {
    const auto& inputs = node->inputs();
    ONNX_ASSERTM(inputs.size() == 5, "BatchNormalization must have 5 inputs, but found ", inputs.size())
    int32_t known_type = TensorProto_DataType_UNDEFINED;
    for (size_t i = 0; i < 3; ++i) {
      const int32_t type = inputs[i]->elemType();
      if (type == TensorProto_DataType_UNDEFINED) {
        continue;
      }
      ONNX_ASSERTM(
          known_type == TensorProto_DataType_UNDEFINED || type == known_type,
          "BatchNormalization in opset 14 requires X, scale and B to have the same type, but found data types ",
          known_type,
          " and ",
          type)
      known_type = type;
    }
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
