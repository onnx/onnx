// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Clip in default domain from version 11 to 10

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

#include "onnx/defs/tensor_util.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Clip-11 reads min and max from optional inputs; Clip-6 reads them from float
// attributes. Constant bounds move back to attributes; dynamic bounds and
// bounds that a float attribute cannot hold exactly are rejected.
class Clip_11_10 final : public Adapter {
 public:
  explicit Clip_11_10() : Adapter("Clip", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    // An omitted bound of a double Clip-11 is the double limit, while the
    // Clip-6 attribute default is the float limit, which clips finite values.
    auto elem_type = node->inputs()[0]->elemType();
    if (elem_type == TensorProto_DataType_UNDEFINED) {
      elem_type = node->output()->elemType();
    }
    for (size_t index : {size_t{1}, size_t{2}}) {
      if (node->inputs().size() > index && node->inputs()[index]->node()->kind() != kUndefined) {
        continue;
      }
      ONNX_ASSERTM(
          elem_type != TensorProto_DataType_UNDEFINED,
          "Clip with an omitted bound requires a known data type to convert to opset 10")
      ONNX_ASSERTM(
          elem_type != TensorProto_DataType_DOUBLE,
          "Clip on double data can be converted to opset 10 only when both min and max are given, because the "
          "opset 10 defaults are float limits")
      if (elem_type == TensorProto_DataType_FLOAT16) {
        node->f_(index == 1 ? kmin : kmax, index == 1 ? -65504.0f : 65504.0f);
      }
    }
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
  static bool isDefaultConstant(const Node* node) {
    return node->kind() == kConstant && (node->domain().empty() || node->domain() == "ai.onnx");
  }

  static void inputToAttribute(const std::shared_ptr<Graph>& graph, Node* node, size_t index, Symbol attr) {
    Value* bound = node->inputs()[index];
    if (bound->node()->kind() != kUndefined) {
      node->f_(attr, readScalar(*graph, bound, attr));
    }
    node->removeInput(index);
    if (bound->uses().empty()) {
      if (isDefaultConstant(bound->node())) {
        bound->node()->destroy();
      } else if (graph->is_constant_initializer(bound)) {
        graph->eraseInitializerAndInput(bound);
      }
    }
  }

  static double readScalar(const Graph& graph, const Value* bound, Symbol attr) {
    const Tensor* tensor = nullptr;
    if (isDefaultConstant(bound->node()) && bound->node()->hasAttribute(kvalue)) {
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
    ONNX_ASSERTM(
        tensor->external_data().empty(),
        "Clip input '",
        attr.toString(),
        "' is stored as external data; load the data before converting the model")
    ONNX_ASSERTM(tensor->elem_num() == 1, "Clip input '", attr.toString(), "' must hold exactly one value")
    double value = 0;
    switch (tensor->elem_type()) {
      case TensorProto_DataType_FLOAT16:
        value = halfToFloat(readHalfBits(*tensor));
        break;
      case TensorProto_DataType_FLOAT:
        value = ParseData<float>(tensor).at(0);
        break;
      case TensorProto_DataType_DOUBLE:
        value = ParseData<double>(tensor).at(0);
        break;
      default:
        ONNX_ASSERTM(
            false,
            "Clip input '",
            attr.toString(),
            "' of data type ",
            tensor->elem_type(),
            " cannot be converted to a float attribute of opset 10")
    }
    // Float attributes are serialized as float32.
    ONNX_ASSERTM(
        std::isnan(value) || static_cast<double>(static_cast<float>(value)) == value,
        "Clip input '",
        attr.toString(),
        "' value ",
        value,
        " cannot be represented exactly by the float attribute of opset 10")
    return value;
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
