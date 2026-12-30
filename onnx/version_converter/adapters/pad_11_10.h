// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Pad in default domain from version 11 to 10

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

#include "onnx/defs/tensor_util.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Pad-11 reads pads and constant_value from inputs and accepts integer data.
// Pad-2 reads them from the pads and value attributes and accepts only
// float16, float and double data. Constant inputs move back to attributes;
// dynamic inputs, values that a float attribute cannot hold exactly, and
// integer data are rejected.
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
          case TensorProto_DataType_FLOAT16:
            constant_value = halfToFloat(readHalfBits(tensor));
            break;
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
        // Float attributes are serialized as float32.
        ONNX_ASSERTM(
            std::isnan(constant_value) || static_cast<double>(static_cast<float>(constant_value)) == constant_value,
            "Pad input 'constant_value' value ",
            constant_value,
            " cannot be represented exactly by the float attribute 'value' of opset 10")
        node->f_(kvalue, constant_value);
      }
      removeInput(graph, node, 2);
    }

    node->is_(kpads, ReadInt64Tensor(constantTensor(*graph, node->inputs()[1], "pads")));
    removeInput(graph, node, 1);
    return node;
  }

 private:
  static bool isDefaultConstant(const Node* node) {
    return node->kind() == kConstant && (node->domain().empty() || node->domain() == "ai.onnx");
  }

  static const Tensor& constantTensor(const Graph& graph, const Value* value, const char* input_name) {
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
        tensor != nullptr, "Pad input '", input_name, "' must be a constant to convert it to an attribute of opset 10")
    ONNX_ASSERTM(
        tensor->external_data().empty(),
        "Pad input '",
        input_name,
        "' is stored as external data; load the data before converting the model")
    return *tensor;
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

  // float16 values are stored as 16-bit patterns, either in int32_data or as
  // two little-endian bytes of raw_data.
  static uint16_t readHalfBits(const Tensor& tensor) {
    if (tensor.is_raw_data()) {
      const std::string& raw = tensor.raw();
      ONNX_ASSERTM(raw.size() == 2, "float16 tensor must hold 2 raw bytes per value")
      return static_cast<uint16_t>(
          static_cast<uint32_t>(static_cast<unsigned char>(raw[0])) |
          (static_cast<uint32_t>(static_cast<unsigned char>(raw[1])) << 8U));
    }
    return static_cast<uint16_t>(static_cast<uint32_t>(tensor.int32s().at(0)) & 0xffffU);
  }

  static double halfToFloat(uint16_t half) {
    const uint32_t bits = half;
    const uint32_t exponent = (bits >> 10U) & 0x1fU;
    const uint32_t mantissa = bits & 0x3ffU;
    double magnitude = 0;
    if (exponent == 0U) {
      magnitude = std::ldexp(static_cast<double>(mantissa), -24);
    } else if (exponent == 0x1fU) {
      magnitude = mantissa == 0U ? std::numeric_limits<double>::infinity() : std::numeric_limits<double>::quiet_NaN();
    } else {
      magnitude = std::ldexp(static_cast<double>(mantissa | 0x400U), static_cast<int>(exponent) - 25);
    }
    return (bits & 0x8000U) != 0U ? -magnitude : magnitude;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
