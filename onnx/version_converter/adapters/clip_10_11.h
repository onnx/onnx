// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Clip in default domain from version 10 to 11

#pragma once
#include <limits>
#include <memory>

#include "onnx/version_converter/adapters/adapter.h"
#include "onnx/version_converter/adapters/float_attribute_to_input.h"

namespace ONNX_NAMESPACE::version_conversion {

class Clip_10_11 final : public Adapter {
 public:
  explicit Clip_10_11() : Adapter("Clip", OpSetID(10), OpSetID(11)) {}

  void adapt_clip_10_11(const std::shared_ptr<Graph>& graph, Node* node) const {
    bool has_min = node->hasAttribute(kmin);
    bool has_max = node->hasAttribute(kmax);

    // Turn min/max attributes into tensor (if present) and add value as input
    if (has_min) {
      addFloatAttributeAsInput(graph, node, static_cast<float>(node->f(kmin)));
      node->removeAttribute(kmin);
    }
    if (has_max) {
      if (!has_min) {
        addFloatAttributeAsInput(graph, node, std::numeric_limits<float>::lowest());
      }
      addFloatAttributeAsInput(graph, node, static_cast<float>(node->f(kmax)));
      node->removeAttribute(kmax);
    }
  }

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    adapt_clip_10_11(graph, node);
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
