// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for OneHot in default domain from version 11 to 10

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "onnx/defs/tensor_util.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// OneHot-11 maps a negative index i in [-depth, -1] to class depth + i.
// OneHot-9 requires non-negative indices and fills the whole row with
// off_value for anything outside [0, depth). Unless the indices are unsigned
// or constant and non-negative, insert the wrap-around before the op:
//   i' = i < 0 ? i + depth : i;  i'' = i' < 0 ? depth : i'
// Both opsets cast non-integer indices and depth to int64 before use, so the
// computation is done in int64. An index below -depth stays out of range and
// still gives an all-off row.
//
// OneHot-9 documents only axis=-1 among negative axes, so other negative axes
// are made non-negative.
class OneHot_11_10 final : public Adapter {
 public:
  explicit OneHot_11_10() : Adapter("OneHot", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    ONNX_ASSERTM(node->inputs().size() == 3, "OneHot requires the indices, depth and values inputs")
    normalizeAxis(node);
    const Value* indices = node->inputs()[0];
    if (isUnsigned(indices->elemType())) {
      return node;
    }
    const Tensor* tensor = constantIndices(*graph, indices);
    if (tensor != nullptr && isNonNegative(*tensor)) {
      return node;
    }
    wrapNegativeIndices(node);
    return node;
  }

 private:
  static void normalizeAxis(Node* node) {
    if (!node->hasAttribute(kaxis)) {
      return;
    }
    const int64_t axis = node->i(kaxis);
    if (axis >= -1) {
      return;
    }
    const Value* indices = node->inputs()[0];
    ONNX_ASSERTM(
        indices->has_sizes(),
        "OneHot with an axis below -1 can be converted to opset 10 only when the rank of the indices is known")
    const auto output_rank = static_cast<int64_t>(indices->sizes().size()) + 1;
    ONNX_ASSERTM(axis >= -output_rank, "OneHot axis ", axis, " is out of range for indices of rank ", output_rank - 1)
    node->i_(kaxis, axis + output_rank);
  }

  static bool isUnsigned(int32_t elem_type) {
    return elem_type == TensorProto_DataType_UINT8 || elem_type == TensorProto_DataType_UINT16 ||
        elem_type == TensorProto_DataType_UINT32 || elem_type == TensorProto_DataType_UINT64;
  }

  // The indices tensor when it is a Constant or an initializer that is not
  // also a graph input; nullptr otherwise.
  static const Tensor* constantIndices(const Graph& graph, const Value* indices) {
    const Node* producer = indices->node();
    if (producer->kind() == kConstant && (producer->domain().empty() || producer->domain() == "ai.onnx") &&
        producer->hasAttribute(kvalue)) {
      return &producer->t(kvalue);
    }
    if (graph.is_constant_initializer(indices)) {
      const auto it = graph.getInitializer(indices->uniqueName());
      if (it != graph.initializers().end()) {
        return &*it;
      }
    }
    return nullptr;
  }

  // True only when every index is known to be non-negative. NaN does not
  // count as non-negative, and external data cannot be inspected.
  static bool isNonNegative(const Tensor& tensor) {
    if (!tensor.external_data().empty()) {
      return false;
    }
    switch (tensor.elem_type()) {
      case TensorProto_DataType_INT8:
        return allNonNegative(readSmallSigned(tensor, 1));
      case TensorProto_DataType_INT16:
        return allNonNegative(readSmallSigned(tensor, 2));
      case TensorProto_DataType_INT32:
        return allNonNegative(ParseData<int32_t>(&tensor));
      case TensorProto_DataType_INT64:
        return allNonNegative(ParseData<int64_t>(&tensor));
      case TensorProto_DataType_FLOAT16:
        return allNonNegativeHalf(tensor);
      case TensorProto_DataType_FLOAT:
        return allNonNegative(ParseData<float>(&tensor));
      case TensorProto_DataType_DOUBLE:
        return allNonNegative(ParseData<double>(&tensor));
      default:
        return false;
    }
  }

  template <typename Values>
  static bool allNonNegative(const Values& values) {
    for (const auto index : values) {
      // Written so that NaN is not accepted.
      if (!(index >= 0)) {
        return false;
      }
    }
    return true;
  }

  // int8 and int16 values are stored in int32_data, or as 1 or 2
  // little-endian bytes per value in raw_data.
  static std::vector<int64_t> readSmallSigned(const Tensor& tensor, size_t width) {
    std::vector<int64_t> values;
    if (!tensor.is_raw_data()) {
      for (int32_t value : tensor.int32s()) {
        values.push_back(value);
      }
      return values;
    }
    const std::string& raw = tensor.raw();
    ONNX_ASSERTM(raw.size() % width == 0, "raw_data size ", raw.size(), " is not a multiple of ", width)
    for (size_t i = 0; i < raw.size(); i += width) {
      if (width == 1) {
        values.push_back(static_cast<int8_t>(raw[i]));
      } else {
        const auto bits = static_cast<uint16_t>(
            static_cast<uint32_t>(static_cast<unsigned char>(raw[i])) |
            (static_cast<uint32_t>(static_cast<unsigned char>(raw[i + 1])) << 8U));
        values.push_back(static_cast<int16_t>(bits));
      }
    }
    return values;
  }

  // float16 values are 16-bit patterns in int32_data or raw_data. A value is
  // non-negative when it is zero, or when its sign bit is clear and it is not
  // NaN.
  static bool allNonNegativeHalf(const Tensor& tensor) {
    std::vector<uint32_t> patterns;
    if (tensor.is_raw_data()) {
      const std::string& raw = tensor.raw();
      ONNX_ASSERTM(raw.size() % 2 == 0, "float16 raw_data size ", raw.size(), " is not a multiple of 2")
      for (size_t i = 0; i < raw.size(); i += 2) {
        patterns.push_back(
            static_cast<uint32_t>(static_cast<unsigned char>(raw[i])) |
            (static_cast<uint32_t>(static_cast<unsigned char>(raw[i + 1])) << 8U));
      }
    } else {
      for (int32_t value : tensor.int32s()) {
        patterns.push_back(static_cast<uint32_t>(value) & 0xffffU);
      }
    }
    for (const uint32_t bits : patterns) {
      const uint32_t magnitude = bits & 0x7fffU;
      const bool is_nan = magnitude > 0x7c00U;
      if (magnitude != 0U && ((bits & 0x8000U) != 0U || is_nan)) {
        return false;
      }
    }
    return true;
  }

  static Value* addNode(Graph& graph, Node* before, Symbol kind, const std::vector<Value*>& inputs, int32_t elem_type) {
    Node* created = graph.create(kind);
    for (Value* input : inputs) {
      created->addInput(input);
    }
    created->insertBefore(before);
    created->output()->setElemType(elem_type);
    return created->output();
  }

  static Value*
  int64Constant(Graph& graph, Node* before, const std::vector<int64_t>& sizes, std::vector<int64_t> data) {
    Tensor tensor;
    tensor.elem_type() = TensorProto_DataType_INT64;
    tensor.sizes() = sizes;
    tensor.int64s() = std::move(data);
    Node* constant = graph.create(kConstant);
    constant->t_(kvalue, tensor);
    constant->insertBefore(before);
    constant->output()->setElemType(TensorProto_DataType_INT64);
    return constant->output();
  }

  static Value* castToInt64(Graph& graph, Node* before, Value* input) {
    if (input->elemType() == TensorProto_DataType_INT64) {
      return input;
    }
    Node* cast = graph.create(kCast);
    cast->i_(kto, static_cast<int64_t>(TensorProto_DataType_INT64));
    cast->addInput(input);
    cast->insertBefore(before);
    cast->output()->setElemType(TensorProto_DataType_INT64);
    return cast->output();
  }

  static void wrapNegativeIndices(Node* node) {
    // Create the nodes in the graph that owns the OneHot, which is a subgraph
    // when the OneHot is in an If, Loop or Scan body.
    Graph& graph = *node->owningGraph();
    const Symbol where("Where");
    constexpr int32_t kInt64 = TensorProto_DataType_INT64;
    constexpr int32_t kBool = TensorProto_DataType_BOOL;

    Value* indices = castToInt64(graph, node, node->inputs()[0]);
    // depth is a scalar or a one-element vector; make it a scalar so that the
    // broadcasts below keep the shape of the indices.
    Value* depth = addNode(
        graph,
        node,
        kReshape,
        {castToInt64(graph, node, node->inputs()[1]), int64Constant(graph, node, {0}, {})},
        kInt64);
    Value* zero = int64Constant(graph, node, {}, {0});

    Value* is_negative = addNode(graph, node, kLess, {indices, zero}, kBool);
    Value* shifted = addNode(graph, node, kAdd, {indices, depth}, kInt64);
    Value* wrapped = addNode(graph, node, where, {is_negative, shifted, indices}, kInt64);
    // Indices below -depth are still negative; opset 10 requires non-negative
    // indices, so send them to depth, which is also out of range.
    Value* still_negative = addNode(graph, node, kLess, {wrapped, zero}, kBool);
    Value* in_domain = addNode(graph, node, where, {still_negative, depth, wrapped}, kInt64);
    node->replaceInput(0, in_domain);
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
