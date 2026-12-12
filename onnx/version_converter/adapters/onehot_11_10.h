// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for OneHot in default domain from version 11 to 10

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "onnx/defs/tensor_util.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// OneHot-11 maps a negative index i to class depth + i. OneHot-9 requires
// non-negative indices and fills the whole row with off_value for anything
// outside [0, depth), so a negative index would silently change meaning.
// Constant indices are checked and rejected if any is negative; indices
// computed at run time cannot be checked and are passed through.
class OneHot_11_10 final : public Adapter {
 public:
  explicit OneHot_11_10() : Adapter("OneHot", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    ONNX_ASSERTM(node->inputs().size() == 3, "OneHot requires the indices, depth and values inputs")
    const Value* indices = node->inputs()[0];
    const Node* producer = indices->node();
    const Tensor* tensor = nullptr;
    if (producer->kind() == kConstant && (producer->domain().empty() || producer->domain() == "ai.onnx") &&
        producer->hasAttribute(kvalue)) {
      tensor = &producer->t(kvalue);
    } else if (graph->is_constant_initializer(indices)) {
      const auto it = graph->getInitializer(indices->uniqueName());
      if (it != graph->initializers().end()) {
        tensor = &*it;
      }
    }
    if (tensor == nullptr) {
      return node;
    }
    ONNX_ASSERTM(
        tensor->external_data().empty(),
        "OneHot indices are stored as external data and cannot be checked for negative values; load the data before "
        "converting the model")
    switch (tensor->elem_type()) {
      case TensorProto_DataType_INT8:
        checkNonNegative(readSmallSigned(*tensor, 1));
        break;
      case TensorProto_DataType_INT16:
        checkNonNegative(readSmallSigned(*tensor, 2));
        break;
      case TensorProto_DataType_INT32:
        checkNonNegative(ParseData<int32_t>(tensor));
        break;
      case TensorProto_DataType_INT64:
        checkNonNegative(ParseData<int64_t>(tensor));
        break;
      case TensorProto_DataType_FLOAT16:
        checkNonNegativeHalf(*tensor);
        break;
      case TensorProto_DataType_FLOAT:
        checkNonNegative(ParseData<float>(tensor));
        break;
      case TensorProto_DataType_DOUBLE:
        checkNonNegative(ParseData<double>(tensor));
        break;
      default:
        // The remaining index types are unsigned and cannot be negative.
        break;
    }
    return node;
  }

 private:
  template <typename Values>
  static void checkNonNegative(const Values& values) {
    for (const auto index : values) {
      ONNX_ASSERTM(index >= 0, "OneHot in opset 10 does not accept negative indices, got ", index)
    }
  }

  // int8 and int16 values are stored in int32_data, or as 1 or 2
  // little-endian bytes per value in raw_data.
  static std::vector<int64_t> readSmallSigned(const Tensor& tensor, size_t width) {
    std::vector<int64_t> values;
    if (!tensor.is_raw_data()) {
      for (int32_t value : tensor.int32s()) {
        values.push_back(value);
      }
      return values;
    }
    const std::string& raw = tensor.raw();
    ONNX_ASSERTM(raw.size() % width == 0, "raw_data size ", raw.size(), " is not a multiple of ", width)
    for (size_t i = 0; i < raw.size(); i += width) {
      if (width == 1) {
        values.push_back(static_cast<int8_t>(raw[i]));
      } else {
        const auto bits = static_cast<uint16_t>(
            static_cast<uint32_t>(static_cast<unsigned char>(raw[i])) |
            (static_cast<uint32_t>(static_cast<unsigned char>(raw[i + 1])) << 8U));
        values.push_back(static_cast<int16_t>(bits));
      }
    }
    return values;
  }

  // float16 values are 16-bit patterns in int32_data or raw_data; a value is
  // negative when its sign bit is set and it is not zero.
  static void checkNonNegativeHalf(const Tensor& tensor) {
    std::vector<uint16_t> patterns;
    if (tensor.is_raw_data()) {
      const std::string& raw = tensor.raw();
      ONNX_ASSERTM(raw.size() % 2 == 0, "float16 raw_data size ", raw.size(), " is not a multiple of 2")
      for (size_t i = 0; i < raw.size(); i += 2) {
        patterns.push_back(
            static_cast<uint16_t>(
                static_cast<uint32_t>(static_cast<unsigned char>(raw[i])) |
                (static_cast<uint32_t>(static_cast<unsigned char>(raw[i + 1])) << 8U)));
      }
    } else {
      for (int32_t value : tensor.int32s()) {
        patterns.push_back(static_cast<uint16_t>(static_cast<uint32_t>(value) & 0xffffU));
      }
    }
    for (const uint32_t bits : patterns) {
      ONNX_ASSERTM(
          (bits & 0x8000U) == 0U || (bits & 0x7fffU) == 0U, "OneHot in opset 10 does not accept negative indices")
    }
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
