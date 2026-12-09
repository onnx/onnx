// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Clip in default domain from version 11 to 10

#pragma once

#include <memory>

#include "onnx/defs/tensor_util.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Clip-11 reads min and max from optional inputs; Clip-6 reads them from float
// attributes. Constant bounds move back to attributes; dynamic bounds are rejected.
class Clip_11_10 final : public Adapter {
 public:
  explicit Clip_11_10() : Adapter("Clip", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    // Remove max before min so that the input index of min stays valid.
    if (node->inputs().size() > 2) {
      inputToAttribute(graph, node, 2, kmax);
    }
    if (node->inputs().size() > 1) {
      inputToAttribute(graph, node, 1, kmin);
    }
    return node;
  }

 private:
  static void inputToAttribute(const std::shared_ptr<Graph>& graph, Node* node, size_t index, Symbol attr) {
    Value* bound = node->inputs()[index];
    if (bound->node()->kind() != kUndefined) {
      node->f_(attr, readScalar(*graph, bound, attr));
    }
    node->removeInput(index);
    if (bound->uses().empty()) {
      if (bound->node()->kind() == kConstant) {
        bound->node()->destroy();
      } else if (graph->is_constant_initializer(bound)) {
        graph->eraseInitializerAndInput(bound);
      }
    }
  }

  static double readScalar(const Graph& graph, const Value* bound, Symbol attr) {
    const Tensor* tensor = nullptr;
    if (bound->node()->kind() == kConstant && bound->node()->hasAttribute(kvalue)) {
      tensor = &bound->node()->t(kvalue);
    } else if (graph.is_constant_initializer(bound)) {
      const auto it = graph.getInitializer(bound->uniqueName());
      if (it != graph.initializers().end()) {
        tensor = &*it;
      }
    }
    ONNX_ASSERTM(
        tensor != nullptr,
        "Clip input '",
        attr.toString(),
        "' must be a constant to convert it to an attribute of opset 10")
    ONNX_ASSERTM(tensor->elem_num() == 1, "Clip input '", attr.toString(), "' must hold exactly one value")
    switch (tensor->elem_type()) {
      case TensorProto_DataType_FLOAT:
        return ParseData<float>(tensor).at(0);
      case TensorProto_DataType_DOUBLE:
        return ParseData<double>(tensor).at(0);
      default:
        ONNX_ASSERTM(
            false,
            "Clip input '",
            attr.toString(),
            "' of data type ",
            tensor->elem_type(),
            " cannot be converted to a float attribute of opset 10")
    }
    return 0;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
