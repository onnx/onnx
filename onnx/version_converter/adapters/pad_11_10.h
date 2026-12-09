// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Pad in default domain from version 11 to 10

#pragma once

#include <memory>

#include "onnx/defs/tensor_util.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Pad-11 reads pads and constant_value from inputs and accepts integer data.
// Pad-2 reads them from the pads and value attributes and accepts only
// float16, float and double data. Constant inputs move back to attributes;
// dynamic inputs and integer data are rejected.
class Pad_11_10 final : public Adapter {
 public:
  explicit Pad_11_10() : Adapter("Pad", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    const auto elem_type = node->inputs()[0]->elemType();
    ONNX_ASSERTM(
        elem_type == TensorProto_DataType_UNDEFINED || elem_type == TensorProto_DataType_FLOAT16 ||
            elem_type == TensorProto_DataType_FLOAT || elem_type == TensorProto_DataType_DOUBLE,
        "Pad in opset 10 supports only float16, float and double data; got data type ",
        elem_type)
    ONNX_ASSERTM(node->inputs().size() >= 2, "Pad in opset 11 requires the pads input")

    // Remove constant_value before pads so that the input index of pads stays valid.
    if (node->inputs().size() > 2) {
      Value* value = node->inputs()[2];
      if (value->node()->kind() != kUndefined) {
        const Tensor& tensor = constantTensor(*graph, value, "constant_value");
        ONNX_ASSERTM(tensor.elem_num() == 1, "Pad input 'constant_value' must hold exactly one value")
        double constant_value = 0;
        switch (tensor.elem_type()) {
          case TensorProto_DataType_FLOAT:
            constant_value = ParseData<float>(&tensor).at(0);
            break;
          case TensorProto_DataType_DOUBLE:
            constant_value = ParseData<double>(&tensor).at(0);
            break;
          default:
            ONNX_ASSERTM(
                false,
                "Pad input 'constant_value' of data type ",
                tensor.elem_type(),
                " cannot be converted to the float attribute 'value' of opset 10")
        }
        node->f_(kvalue, constant_value);
      }
      removeInput(graph, node, 2);
    }

    node->is_(kpads, ReadInt64Tensor(constantTensor(*graph, node->inputs()[1], "pads")));
    removeInput(graph, node, 1);
    return node;
  }

 private:
  static const Tensor& constantTensor(const Graph& graph, const Value* value, const char* input_name) {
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
        tensor != nullptr, "Pad input '", input_name, "' must be a constant to convert it to an attribute of opset 10")
    return *tensor;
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
