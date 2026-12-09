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
        node->is_(kaxes, readIndices(*graph, node->inputs()[3], "axes"));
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

  static std::vector<int64_t> readIndices(const Graph& graph, const Value* value, const char* input_name) {
    const Tensor* tensor = nullptr;
    if (value->node()->kind() == kConstant && value->node()->hasAttribute(kvalue)) {
      tensor = &value->node()->t(kvalue);
    } else if (graph.is_constant_initializer(value)) {
      const auto it = graph.getInitializer(value->uniqueName());
      if (it != graph.initializers().end()) {
        tensor = &*it;
      }
    }
    ONNX_ASSERTM(
        tensor != nullptr, "Slice input '", input_name, "' must be a constant to convert it to an attribute of opset 9")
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
      if (value->node()->kind() == kConstant) {
        value->node()->destroy();
      } else if (graph->is_constant_initializer(value)) {
        graph->eraseInitializerAndInput(value);
      }
    }
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
