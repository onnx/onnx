// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for TopK in default domain from version 10 to 9

#pragma once

#include <memory>
#include <vector>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// TopK-10 reads k from the input K; TopK-1 reads it from the attribute k.
// A constant K moves back to the attribute; a dynamic K is rejected.
class TopK_10_9 final : public Adapter {
 public:
  explicit TopK_10_9() : Adapter("TopK", OpSetID(10), OpSetID(9)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    ONNX_ASSERTM(node->inputs().size() == 2, "TopK in opset 10 requires the K input")
    Value* k = node->inputs()[1];
    const Tensor* tensor = nullptr;
    if (isDefaultConstant(k->node()) && k->node()->hasAttribute(kvalue)) {
      tensor = &k->node()->t(kvalue);
    } else if (graph->is_constant_initializer(k)) {
      const auto it = graph->getInitializer(k->uniqueName());
      if (it != graph->initializers().end()) {
        tensor = &*it;
      }
    }
    ONNX_ASSERTM(tensor != nullptr, "TopK input 'K' must be a constant to convert it to an attribute of opset 9")
    ONNX_ASSERTM(
        tensor->external_data().empty(),
        "TopK input 'K' is stored as external data; load the data before converting the model")
    const std::vector<int64_t> values = ReadInt64Tensor(*tensor);
    ONNX_ASSERTM(values.size() == 1, "TopK input 'K' must hold exactly one value")
    node->i_(kk, values[0]);

    node->removeInput(1);
    if (k->uses().empty()) {
      if (isDefaultConstant(k->node())) {
        k->node()->destroy();
      } else if (graph->is_constant_initializer(k)) {
        graph->eraseInitializerAndInput(k);
      }
    }
    return node;
  }

 private:
  static bool isDefaultConstant(const Node* node) {
    return node->kind() == kConstant && (node->domain().empty() || node->domain() == "ai.onnx");
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
