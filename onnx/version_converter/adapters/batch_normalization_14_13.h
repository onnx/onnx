// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for BatchNormalization in default domain from version 14 to 13

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Opset 13 uses BatchNormalization-9, which has one type for all tensors, no
// bfloat16 and no training_mode attribute. A node is in training mode when it has
// all five outputs, so a training node gets the two outputs that opset 14 dropped.
// Types that are unknown cannot be compared and are accepted.
class BatchNormalization_14_13 final : public Adapter {
 public:
  explicit BatchNormalization_14_13() : Adapter("BatchNormalization", OpSetID(14), OpSetID(13)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    const auto& inputs = node->inputs();
    ONNX_ASSERTM(inputs.size() == 5, "BatchNormalization must have 5 inputs, but found ", inputs.size())
    checkTypes(node);

    const Symbol training_mode("training_mode");
    const bool training = node->hasAttribute(training_mode) && node->i(training_mode) != 0;
    const size_t num_outputs = node->outputs().size();
    const size_t expected_outputs = training ? 3 : 1;
    ONNX_ASSERTM(
        num_outputs == expected_outputs,
        "BatchNormalization in opset 14 must have ",
        training ? "3 outputs in training mode" : "1 output in inference mode",
        ", but found ",
        num_outputs)

    if (node->hasAttribute(training_mode)) {
      node->removeAttribute(training_mode);
    }
    if (training) {
      addSavedOutput(*graph, node, inputs[3]); // saved_mean
      addSavedOutput(*graph, node, inputs[4]); // saved_var
    }
    return node;
  }

 private:
  static void checkTypes(const Node* node) {
    int32_t known_type = TensorProto_DataType_UNDEFINED;
    for (const Value* input : node->inputs()) {
      const int32_t type = input->elemType();
      if (type == TensorProto_DataType_UNDEFINED) {
        continue;
      }
      ONNX_ASSERTM(
          type != TensorProto_DataType_BFLOAT16, "BatchNormalization in opset 13 does not support bfloat16 tensors")
      ONNX_ASSERTM(
          known_type == TensorProto_DataType_UNDEFINED || type == known_type,
          "BatchNormalization in opset 13 requires all inputs to have the same type, but found data types ",
          known_type,
          " and ",
          type)
      known_type = type;
    }
  }

  // Add an unused output with the type and shape of the given running statistic.
  static void addSavedOutput(Graph& graph, Node* node, const Value* statistic) {
    Value* saved = node->addOutput();
    // The generated name is unique in this graph and its subgraphs only, but a
    // subgraph must not reuse a name of the graphs around it either.
    while (isUsedInEnclosingGraph(saved->uniqueName())) {
      saved->setUniqueName(graph.getNextUniqueName(), /*update_related_names=*/false);
    }
    saved->setElemType(statistic->elemType());
    if (statistic->has_sizes()) {
      saved->setSizes(statistic->sizes());
    }
  }

  static bool isUsedInEnclosingGraph(const std::string& name) {
    const auto has_name = [&name](const Value* value) { return value->uniqueName() == name; };
    for (const Graph* graph : EnclosingGraphScope::graphs()) {
      const auto& initializers = graph->initializer_names();
      if (std::find(initializers.begin(), initializers.end(), name) != initializers.end()) {
        return true;
      }
      const auto& graph_inputs = graph->inputs();
      if (std::any_of(graph_inputs.begin(), graph_inputs.end(), has_name)) {
        return true;
      }
      for (const Node* node : graph->nodes()) {
        const auto& outputs = node->outputs();
        if (std::any_of(outputs.begin(), outputs.end(), has_name)) {
          return true;
        }
      }
    }
    return false;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
