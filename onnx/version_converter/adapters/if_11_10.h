// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for If in default domain from version 11 to 10

#pragma once

#include <algorithm>
#include <memory>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// If-11 lets then_branch and else_branch return tensors of different shapes;
// If-1 requires the same shape. A node whose branches declare corresponding
// outputs with different ranks or different static dimensions is rejected.
// Shapes that are unknown or symbolic cannot be compared and are accepted.
class If_11_10 final : public Adapter {
 public:
  explicit If_11_10() : Adapter("If", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> /*graph*/, Node* node) const override {
    if (!node->hasAttribute(kthen_branch) || !node->hasAttribute(kelse_branch)) {
      return node;
    }
    const auto then_outputs = node->g(kthen_branch)->outputs();
    const auto else_outputs = node->g(kelse_branch)->outputs();
    const size_t count = std::min(then_outputs.size(), else_outputs.size());
    for (size_t i = 0; i < count; ++i) {
      const Value* then_output = then_outputs[i];
      const Value* else_output = else_outputs[i];
      if (!then_output->has_sizes() || !else_output->has_sizes()) {
        continue;
      }
      const auto& then_sizes = then_output->sizes();
      const auto& else_sizes = else_output->sizes();
      ONNX_ASSERTM(
          then_sizes.size() == else_sizes.size(),
          "If in opset 10 requires both branches to return the same shape; output ",
          i,
          " has rank ",
          then_sizes.size(),
          " in then_branch and rank ",
          else_sizes.size(),
          " in else_branch")
      for (size_t d = 0; d < then_sizes.size(); ++d) {
        ONNX_ASSERTM(
            !then_sizes[d].is_int || !else_sizes[d].is_int || then_sizes[d].dim == else_sizes[d].dim,
            "If in opset 10 requires both branches to return the same shape; output ",
            i,
            " has dimension ",
            d,
            " of size ",
            then_sizes[d].dim,
            " in then_branch and ",
            else_sizes[d].dim,
            " in else_branch")
      }
    }
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
