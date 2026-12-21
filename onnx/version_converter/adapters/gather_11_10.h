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
// rejected if any is negative. Normalize dynamic indices at runtime.
class Gather_11_10 final : public Adapter {
 public:
  explicit Gather_11_10() : Adapter("Gather", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    ONNX_ASSERTM(node->inputs().size() == 2, "Gather requires the data and indices inputs")
    Value* indices = node->inputs()[1];
    const Node* producer = indices->node();
    const Tensor* tensor = nullptr;
    if (producer->kind() == kConstant && (producer->domain().empty() || producer->domain() == "ai.onnx") &&
        producer->hasAttribute(kvalue)) {
      tensor = &producer->t(kvalue);
    } else if (graph->is_constant_initializer(indices)) {
      const auto it = graph->getInitializer(indices->uniqueName());
      if (it != graph->initializers().end()) {
        tensor = &*it;
      }
    }
    if (tensor == nullptr) {
      normalizeDynamicIndices(*graph, node, indices);
      return node;
    }
    ONNX_ASSERTM(
        tensor->external_data().empty(),
        "Gather indices are stored as external data and cannot be checked for negative values; load the data before "
        "converting the model")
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

 private:
  static void normalizeDynamicIndices(Graph& graph, Node* node, Value* indices) {
    auto scalar = [&](int64_t value) {
      Tensor tensor;
      tensor.elem_type() = TensorProto_DataType_INT64;
      tensor.int64s() = {value};
      Node* constant = graph.create(kConstant);
      constant->t_(kvalue, tensor);
      constant->insertBefore(node);
      return constant->output();
    };
    auto insert = [&](Symbol kind, const std::vector<Value*>& inputs) {
      Node* op = graph.create(kind, inputs);
      op->insertBefore(node);
      return op->output();
    };

    // Use the runtime axis length, including for symbolic dimensions and
    // overridable initializers. The Gather on the shape needs a nonnegative index too.
    Value* shape = insert(Symbol("Shape"), {node->inputs()[0]});
    const int64_t axis = node->hasAttribute(kaxis) ? node->i(kaxis) : 0;
    Value* zero = scalar(0);
    Value* axis_index = axis == 0 ? zero : scalar(axis);
    if (axis < 0) {
      axis_index = insert(kAdd, {insert(Symbol("Size"), {shape}), axis_index});
    }
    Value* length = insert(Symbol("Gather"), {shape, axis_index});
    if (indices->elemType() != TensorProto_DataType_INT64) {
      indices = insert(kCast, {indices});
      indices->node()->i_(kto, TensorProto_DataType_INT64);
    }
    // Add the length only to negative indices to avoid overflowing positive ones.
    Value* negative = insert(kLess, {indices, zero});
    Value* offset = insert(Symbol("Where"), {negative, length, zero});
    node->replaceInput(1, insert(kAdd, {indices, offset}));
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
