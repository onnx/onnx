// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "onnx/common/assertions.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

class QDQ_13_12 final : public Adapter {
 public:
  explicit QDQ_13_12(const char* op) : Adapter(op, OpSetID(13), OpSetID(12)) {}

  Node* adapt(std::shared_ptr<Graph> /*unused*/, Node* node) const override {
    const auto& inputs = node->inputs();
    ONNX_ASSERTM(
        inputs.size() >= 2 && inputs[1]->has_sizes() && inputs[1]->sizes().empty(),
        name(),
        " downgrade to opset 12: scale must be a known scalar.");
    if (inputs.size() > 2 && inputs[2]->node()->kind() != kUndefined) {
      ONNX_ASSERTM(
          inputs[2]->has_sizes() && inputs[2]->sizes().empty(),
          name(),
          " downgrade to opset 12: zero point must be a known scalar.");
    }

    // Opset 12 does not accept axis, which has no effect for scalar scales.
    if (node->hasAttribute(kaxis)) {
      node->removeAttribute(kaxis);
    }
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
