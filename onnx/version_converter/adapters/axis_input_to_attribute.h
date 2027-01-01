// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {
class AxisInputToAttribute : public Adapter {
 public:
  explicit AxisInputToAttribute(
      const std::string& op_name,
      const OpSetID& initial,
      const OpSetID& target,
      size_t axis_index,
      int64_t default_axis)
      : Adapter(op_name, initial, target), axis_index(axis_index), default_axis(default_axis) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    if (!HasAxisInput(node)) {
      node->i_(kaxis, this->default_axis);
      return EnsureAndReturnNode(node);
    }

    Value* axis_val = node->inputs()[this->axis_index];
    const Tensor* axis = FindConstantTensor(*graph, axis_val);
    ONNX_ASSERTM(axis != nullptr, "Axis input must be a constant or initializer for promotion to attribute.")
    const std::vector<int64_t> values = ReadInt64Tensor(*axis);
    ONNX_ASSERTM(!values.empty(), "Axis tensor must contain at least one element.")
    node->i_(kaxis, values[0]);
    node->removeInput(this->axis_index);
    RemoveUnusedConstant(*graph, axis_val);
    return EnsureAndReturnNode(node);
  }

 private:
  size_t axis_index;
  int64_t default_axis;

  bool HasAxisInput(const Node* node) const {
    const ArrayRef<const Value*>& inputs = node->inputs();
    return inputs.size() > this->axis_index && inputs[this->axis_index]->node()->kind() != kUndefined;
  }

  Node* EnsureAndReturnNode(Node* node) const {
    ONNX_ASSERTM(node->hasAttribute(kaxis), "Axis attribute not created. This may be a bug.")
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
