// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for OneHot in default domain from version 11 to 10

#pragma once

#include <memory>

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
    const Tensor* tensor = nullptr;
    if (indices->node()->kind() == kConstant && indices->node()->hasAttribute(kvalue)) {
      tensor = &indices->node()->t(kvalue);
    } else if (graph->is_constant_initializer(indices)) {
      const auto it = graph->getInitializer(indices->uniqueName());
      if (it != graph->initializers().end()) {
        tensor = &*it;
      }
    }
    if (tensor == nullptr) {
      return node;
    }
    switch (tensor->elem_type()) {
      case TensorProto_DataType_INT32:
        checkNonNegative(ParseData<int32_t>(tensor));
        break;
      case TensorProto_DataType_INT64:
        checkNonNegative(ParseData<int64_t>(tensor));
        break;
      case TensorProto_DataType_FLOAT:
        checkNonNegative(ParseData<float>(tensor));
        break;
      case TensorProto_DataType_DOUBLE:
        checkNonNegative(ParseData<double>(tensor));
        break;
      default:
        // Unsigned indices cannot be negative; other types are not decoded here.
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
};

} // namespace ONNX_NAMESPACE::version_conversion
