// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Slice in default domain from version 10 to 9

#pragma once

#include <memory>
#include <vector>

#include "onnx/defs/tensor_util.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Slice-10 reads starts, ends, axes and steps from inputs. Slice-1 reads
// starts, ends and axes from attributes and has no steps. Constant inputs move
// back to attributes; dynamic inputs and steps other than 1 are rejected.
class Slice_10_9 final : public Adapter {
 public:
  explicit Slice_10_9() : Adapter("Slice", OpSetID(10), OpSetID(9)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    ONNX_ASSERTM(node->inputs().size() >= 3, "Slice in opset 10 requires the starts and ends inputs")
    // Remove inputs from the back so that the indices of earlier inputs stay valid.
    if (node->inputs().size() > 4) {
      if (isPresent(node->inputs()[4])) {
        for (int64_t step : readIndices(*graph, node->inputs()[4], "steps")) {
          ONNX_ASSERTM(step == 1, "Slice in opset 9 has no steps; every step must be 1, got ", step)
        }
      }
      removeInput(graph, node, 4);
    }
    if (node->inputs().size() > 3) {
      if (isPresent(node->inputs()[3])) {
        node->is_(kaxes, normalizeAxes(node, readIndices(*graph, node->inputs()[3], "axes")));
      }
      removeInput(graph, node, 3);
    }
    node->is_(kends, readIndices(*graph, node->inputs()[2], "ends"));
    removeInput(graph, node, 2);
    node->is_(kstarts, readIndices(*graph, node->inputs()[1], "starts"));
    removeInput(graph, node, 1);
    return node;
  }

 private:
  static bool isPresent(const Value* value) {
    return value->node()->kind() != kUndefined;
  }

  static bool isDefaultConstant(const Node* node) {
    return node->kind() == kConstant && (node->domain().empty() || node->domain() == "ai.onnx");
  }

  // Slice-1 does not define negative axes.
  static std::vector<int64_t> normalizeAxes(const Node* node, std::vector<int64_t> axes) {
    const Value* data = node->inputs()[0];
    for (int64_t& axis : axes) {
      if (axis < 0) {
        ONNX_ASSERTM(
            data->has_sizes(), "Slice with negative axes can be converted to opset 9 only when the data rank is known")
        const auto rank = static_cast<int64_t>(data->sizes().size());
        ONNX_ASSERTM(axis >= -rank, "Slice axis ", axis, " is out of range for data of rank ", rank)
        axis += rank;
      }
    }
    return axes;
  }

  static std::vector<int64_t> readIndices(const Graph& graph, const Value* value, const char* input_name) {
    const Tensor* tensor = nullptr;
    if (isDefaultConstant(value->node()) && value->node()->hasAttribute(kvalue)) {
      tensor = &value->node()->t(kvalue);
    } else if (graph.is_constant_initializer(value)) {
      const auto it = graph.getInitializer(value->uniqueName());
      if (it != graph.initializers().end()) {
        tensor = &*it;
      }
    }
    ONNX_ASSERTM(
        tensor != nullptr, "Slice input '", input_name, "' must be a constant to convert it to an attribute of opset 9")
    ONNX_ASSERTM(
        tensor->external_data().empty(),
        "Slice input '",
        input_name,
        "' is stored as external data; load the data before converting the model")
    if (tensor->elem_type() == TensorProto_DataType_INT32) {
      const auto values = ParseData<int32_t>(tensor);
      return {values.begin(), values.end()};
    }
    return ReadInt64Tensor(*tensor);
  }

  static void removeInput(const std::shared_ptr<Graph>& graph, Node* node, size_t index) {
    Value* value = node->inputs()[index];
    node->removeInput(index);
    if (value->uses().empty()) {
      if (isDefaultConstant(value->node())) {
        value->node()->destroy();
      } else if (graph->is_constant_initializer(value)) {
        graph->eraseInitializerAndInput(value);
      }
    }
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
