// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Softmax, LogSoftmax and Hardmax in default domain from version
// 13 to 12

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

class Softmax_13_12 final : public Adapter {
 public:
  explicit Softmax_13_12(const std::string& op_name) : Adapter(op_name, OpSetID(13), OpSetID(12)) {}

  void adapt_softmax_13_12(const std::shared_ptr<Graph>& graph, Node* node) const {
    (void)graph; // Suppress unused parameter warning
    ONNX_ASSERTM(node->inputs().size() >= 1, "Softmax node must have at least 1 input")

    // A Flatten before the node and a Reshape after it is the shape the 12 ->
    // 13 adapter produces for an axis other than the last one, and is
    // equivalent to the opset-12 op with axis = the Flatten's axis. Only
    // remove the pair together: a lone Flatten (or a lone Reshape) is a
    // genuine part of the model and must stay.
    Node* flatten = nullptr;
    if (node->inputs()[0]->node()->kind() == kFlatten) {
      flatten = node->inputs()[0]->node();
      ONNX_ASSERTM(flatten->inputs().size() >= 1, "Flatten node must have at least 1 input")
    }
    Node* reshape = nullptr;
    for (Use u : node->output()->uses()) {
      if (u.user->kind() == kReshape) {
        reshape = u.user;
        break;
      }
    }
    if (reshape != nullptr) {
      ONNX_ASSERTM(!reshape->outputs().empty(), "Reshape node must have at least 1 output")
    }

    if (flatten != nullptr && reshape != nullptr && getValidatedAxis(node, node->inputs()[0], -1) == -1) {
      // The Flatten's axis is the opset-12 axis; normalize a negative axis
      // against the rank of the Flatten's input.
      int64_t axis = getValidatedAxis(flatten, flatten->inputs()[0], 1);
      if (axis < 0) {
        const Value* original_input = flatten->inputs()[0];
        ONNX_ASSERTM(original_input->has_sizes(), "Cannot resolve a negative Flatten axis without rank information.");
        axis += static_cast<int64_t>(original_input->sizes().size());
      }
      node->i_(kaxis, axis);
      auto* const flatten_input = flatten->inputs()[0];
      node->replaceInput(0, flatten_input);
      if (flatten->output()->uses().empty()) {
        flatten->destroy();
      }
      // Rewire the Reshape's users to this node's output, then drop the Reshape.
      auto* const reshape_output = reshape->outputs()[0];
      reshape_output->replaceAllUsesWith(node->output());
      const Symbol kShape("Shape");
      Node* shape = nullptr;
      if (reshape->inputs().size() >= 2 && reshape->inputs()[1]->node()->kind() == kShape) {
        shape = reshape->inputs()[1]->node();
      }
      reshape->destroy();
      // The Shape node feeding the Reshape is only used there; drop it too.
      if (shape != nullptr && shape->output()->uses().empty()) {
        shape->destroy();
      }
      return;
    }

    // No Flatten/Reshape pair: resolve the axis against the input rank.
    int64_t new_axis = getValidatedAxis(node, node->inputs()[0], -1);

    // Handle Softmax on the last axis (default behavior in opset 13)
    if (new_axis == -1) {
      new_axis = static_cast<int64_t>(node->inputs()[0]->sizes().size()) - 1;
      node->i_(kaxis, new_axis);
    } else if (new_axis < 0) {
      // Handle negative axis by converting it to positive
      const auto input_rank = static_cast<int64_t>(node->inputs()[0]->sizes().size());
      new_axis = input_rank + new_axis;
      node->i_(kaxis, new_axis);
    }
  }

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    adapt_softmax_13_12(graph, node);
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
