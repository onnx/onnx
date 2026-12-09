// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Gather in default domain from version 11 to 10

#pragma once

#include <memory>
#include <vector>

#include "onnx/defs/tensor_util.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Gather-11 accepts negative indices, which count from the back of the axis.
// Gather-1 expects indices within [0, s-1]. Constant indices are checked and
// rejected if any is negative; indices computed at run time cannot be checked
// and are passed through.
class Gather_11_10 final : public Adapter {
 public:
  explicit Gather_11_10() : Adapter("Gather", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    ONNX_ASSERTM(node->inputs().size() == 2, "Gather requires the data and indices inputs")
    const Value* indices = node->inputs()[1];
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
    std::vector<int64_t> values;
    if (tensor->elem_type() == TensorProto_DataType_INT32) {
      const auto int32_values = ParseData<int32_t>(tensor);
      values.assign(int32_values.begin(), int32_values.end());
    } else {
      values = ReadInt64Tensor(*tensor);
    }
    for (int64_t index : values) {
      ONNX_ASSERTM(index >= 0, "Gather in opset 10 does not accept negative indices, got ", index)
    }
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
