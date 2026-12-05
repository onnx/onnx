// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapters for QuantizeLinear and DequantizeLinear in default domain from
// version 13 to 12.
//
// Opset 13 added the `axis` attribute and per-axis quantization (a 1-D scale
// / zero-point). Opset 12 only supports per-tensor quantization with scalar
// scale / zero-point and has no `axis` attribute, so a per-tensor node
// downgrades by dropping the attribute, while a per-axis node cannot be
// represented and fails the conversion. The type constraints are identical in
// both versions, so no type restriction is needed.

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "onnx/common/assertions.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Rank of the tensor behind `value`, or -1 if it cannot be determined.
// Prefers the (shape-inferred) sizes on the value itself, then a Constant
// node or a graph initializer producing it.
inline int64_t constantTensorRank(const std::shared_ptr<Graph>& graph, const Value* value) {
  if (value->has_sizes()) {
    return static_cast<int64_t>(value->sizes().size());
  }
  const Node* producer = value->node();
  if (producer->kind() == kConstant) {
    return static_cast<int64_t>(producer->t(kvalue).sizes().size());
  }
  if (graph->is_constant_initializer(value)) {
    for (const auto& initializer : graph->initializers()) {
      if (initializer.name() == value->uniqueName()) {
        return static_cast<int64_t>(initializer.sizes().size());
      }
    }
  }
  return -1;
}

class QuantDequantLinear_13_12 : public Adapter {
 protected:
  explicit QuantDequantLinear_13_12(const std::string& op_name) : Adapter(op_name, OpSetID(13), OpSetID(12)) {}

  void adapt_q_dq_13_12(const std::shared_ptr<Graph>& graph, Node* node) const {
    // The scale (input 1) and the zero-point (input 2, if present) must be
    // scalars: opset 12 has no per-axis quantization.
    const ArrayRef<Value*>& inputs = node->inputs();
    ONNX_ASSERTM(inputs.size() >= 2, name(), " must have at least 2 inputs");
    for (size_t i = 1; i < inputs.size() && i <= 2; ++i) {
      if (inputs[i]->node()->kind() == kUndefined) {
        continue;
      }
      const int64_t rank = constantTensorRank(graph, inputs[i]);
      ONNX_ASSERTM(
          rank >= 0,
          "Cannot determine whether the scale of '",
          name(),
          "' is per-tensor or per-axis; a constant scale is required to convert to Opset Version ",
          static_cast<int64_t>(target_version().version()),
          ".");
      ONNX_ASSERTM(
          rank == 0,
          "Per-axis quantization is not supported for Opset Version ",
          static_cast<int64_t>(target_version().version()),
          ".");
    }
    // `axis` is ignored for per-tensor quantization; drop it.
    if (node->hasAttribute(kaxis)) {
      node->removeAttribute(kaxis);
    }
  }
};

class QuantizeLinear_13_12 final : public QuantDequantLinear_13_12 {
 public:
  QuantizeLinear_13_12() : QuantDequantLinear_13_12("QuantizeLinear") {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    adapt_q_dq_13_12(graph, node);
    return node;
  }
};

class DequantizeLinear_13_12 final : public QuantDequantLinear_13_12 {
 public:
  DequantizeLinear_13_12() : QuantDequantLinear_13_12("DequantizeLinear") {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    adapt_q_dq_13_12(graph, node);
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
