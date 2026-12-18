// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Reshape in default domain from version 5 to 4

#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

class Reshape_5_4 final : public Adapter {
 public:
  explicit Reshape_5_4() : Adapter("Reshape", OpSetID(5), OpSetID(4)) {}

  void adapt_reshape_5_4(const std::shared_ptr<Graph>& graph, Node* node) const {
    // Identify if shape is statically determined; if so, feed as attribute
    const ArrayRef<Value*>& inputs = node->inputs();
    // Check if shape input is provided (it's optional in some contexts)
    if (inputs.size() <= 1) {
      // No shape input provided, nothing to convert
      return;
    }
    // Get shape from a Constant node or an initializer, not actual shape
    Value* const_val = inputs[1];
    const Tensor* shape = FindConstantTensor(*graph, const_val);
    if (shape == nullptr) {
      // Models with IR version < 4 also list every initializer as a graph input.
      const auto it = graph->getInitializer(const_val->uniqueName());
      if (it != graph->initializers().end()) {
        shape = &*it;
      }
    }
    ONNX_ASSERTM(shape != nullptr, "No initializer or constant input to Reshape node found")
    node->is_(kshape, ReadInt64Tensor(*shape));
    node->removeInput(1);
    if (const_val->uses().empty()) {
      if (IsDefaultDomainConstant(const_val->node())) {
        const_val->node()->destroy();
      } else if (graph->getInitializer(const_val->uniqueName()) != graph->initializers().end()) {
        graph->eraseInitializerAndInput(const_val);
      }
    }
  }

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    adapt_reshape_5_4(graph, node);
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
