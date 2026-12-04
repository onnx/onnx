// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Resize in default domain from version 13 to 12.
//
// Opset 13 made the `scales` input optional (it can be omitted when `sizes`
// is given), while opset 12 requires it and selects `sizes` with an empty
// scales tensor. Opset 13 also added bfloat16 to the input/output types,
// which opset 12 does not allow.

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "onnx/common/assertions.h"
#include "onnx/version_converter/adapters/adapter.h"
#include "onnx/version_converter/adapters/type_restriction.h"

namespace ONNX_NAMESPACE::version_conversion {

class Resize_13_12 final : public TypeRestriction {
 public:
  Resize_13_12() : TypeRestriction("Resize", OpSetID(13), OpSetID(12), {TensorProto_DataType_BFLOAT16}) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    adapt_type_restriction(graph, node);
    adapt_resize_13_12(graph, node);
    return node;
  }

 private:
  // Whether the tensor behind `value` is empty (has zero elements).
  // Returns false when it cannot be determined.
  static bool isEmptyTensor(const std::shared_ptr<Graph>& graph, const Value* value) {
    const Node* producer = value->node();
    if (producer->kind() == kConstant) {
      return producer->t(kvalue).elem_num() == 0;
    }
    if (graph->is_constant_initializer(value)) {
      for (const auto& initializer : graph->initializers()) {
        if (initializer.name() == value->uniqueName()) {
          return initializer.elem_num() == 0;
        }
      }
    }
    if (value->has_sizes()) {
      int64_t num_elements = 1;
      for (const Dimension& dim : value->sizes()) {
        if (!dim.is_int) {
          return false;
        }
        num_elements *= dim.dim;
      }
      return num_elements == 0;
    }
    return false;
  }

  void adapt_resize_13_12(const std::shared_ptr<Graph>& graph, Node* node) const {
    const ArrayRef<Value*>& inputs = node->inputs();
    const bool has_scales = inputs.size() > 2 && inputs[2]->node()->kind() != kUndefined;
    const bool has_sizes = inputs.size() > 3 && inputs[3]->node()->kind() != kUndefined;
    if (!has_sizes) {
      return;
    }
    if (has_scales && !isEmptyTensor(graph, inputs[2])) {
      ONNX_ASSERTM(false, "Resize must specify exactly one of 'scales' and 'sizes', but both are specified.");
    }
    if (!has_scales) {
      // Opset 12 requires the scales input; an empty tensor selects `sizes`.
      Tensor empty;
      empty.elem_type() = TensorProto_DataType_FLOAT;
      empty.sizes() = std::vector<int64_t>{0};
      Node* constant = graph->create(kConstant);
      constant->insertBefore(node);
      constant->t_(kvalue, empty);
      node->replaceInput(2, constant->output());
    }
    // Otherwise the scales input is already an empty tensor, which is
    // exactly what opset 12 requires when `sizes` is given.
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
