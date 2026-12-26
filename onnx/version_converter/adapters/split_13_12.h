// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for all ops that remove consumed_inputs

#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

class Split_13_12 : public Adapter {
 public:
  explicit Split_13_12() : Adapter("Split", OpSetID(13), OpSetID(12)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    // Identify if 'split' is statically determined; if so, feed as attribute
    const ArrayRef<Value*>& inputs = node->inputs();
    // Check if split input is provided (it's optional)
    if (inputs.size() <= 1) {
      // No split input provided, nothing to convert
      return node;
    }
    if (inputs[1]->node()->kind() == kUndefined) {
      node->removeInput(1);
      return node;
    }
    // Get 'split' from a Constant node or a constant initializer
    Value* const_val = inputs[1];
    const Tensor* split = FindConstantTensor(*graph, const_val);
    ONNX_ASSERTM(
        split != nullptr,
        "Split input must be constant; dynamic inputs and overridable initializers cannot be converted to attributes.")
    node->is_(ksplit, ReadInt64Tensor(*split));
    node->removeInput(1);
    RemoveUnusedConstant(*graph, const_val);
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
