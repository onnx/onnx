// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Slice in default domain from version 11 to 10

#pragma once

#include <memory>
#include <vector>

#include "onnx/defs/tensor_util.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Slice-11 accepts negative values in the axes input; Slice-10 does not.
// Negative constant axes are rewritten to non-negative ones when the rank of
// the data is known and rejected otherwise. Axes computed at run time cannot be
// checked and are passed through.
class Slice_11_10 final : public Adapter {
 public:
  explicit Slice_11_10() : Adapter("Slice", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    if (node->inputs().size() < 4) {
      return node;
    }
    Value* axes = node->inputs()[3];
    const Tensor* tensor = nullptr;
    if (isDefaultConstant(axes->node()) && axes->node()->hasAttribute(kvalue)) {
      tensor = &axes->node()->t(kvalue);
    } else if (graph->is_constant_initializer(axes)) {
      const auto it = graph->getInitializer(axes->uniqueName());
      if (it != graph->initializers().end()) {
        tensor = &*it;
      }
    }
    if (tensor == nullptr) {
      return node;
    }
    ONNX_ASSERTM(
        tensor->external_data().empty(),
        "Slice axes are stored as external data and cannot be checked for negative values; load the data before "
        "converting the model")

    const auto elem_type = tensor->elem_type();
    std::vector<int64_t> values;
    if (elem_type == TensorProto_DataType_INT32) {
      const auto int32_values = ParseData<int32_t>(tensor);
      values.assign(int32_values.begin(), int32_values.end());
    } else {
      values = ReadInt64Tensor(*tensor);
    }
    bool has_negative = false;
    for (int64_t axis : values) {
      has_negative = has_negative || axis < 0;
    }
    if (!has_negative) {
      return node;
    }

    const Value* data = node->inputs()[0];
    ONNX_ASSERTM(
        data->has_sizes(), "Slice with negative axes can be converted to opset 10 only when the data rank is known")
    const auto rank = static_cast<int64_t>(data->sizes().size());
    Tensor normalized;
    normalized.elem_type() = elem_type;
    normalized.sizes() = {static_cast<int64_t>(values.size())};
    for (int64_t axis : values) {
      ONNX_ASSERTM(axis >= -rank && axis < rank, "Slice axis ", axis, " is out of range for data of rank ", rank)
      const int64_t positive = axis < 0 ? axis + rank : axis;
      if (elem_type == TensorProto_DataType_INT32) {
        normalized.int32s().emplace_back(static_cast<int32_t>(positive));
      } else {
        normalized.int64s().emplace_back(positive);
      }
    }
    Node* constant = graph->create(kConstant);
    constant->insertBefore(node);
    constant->t_(kvalue, normalized);
    constant->output()->setElemType(elem_type);
    constant->output()->setSizes({Dimension(static_cast<int64_t>(values.size()))});
    node->replaceInput(3, constant->output());
    if (axes->uses().empty()) {
      if (isDefaultConstant(axes->node())) {
        axes->node()->destroy();
      } else if (graph->is_constant_initializer(axes)) {
        graph->eraseInitializerAndInput(axes);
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
