// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Resize in default domain from version 13 to 12

#pragma once

#include <memory>

#include "onnx/common/assertions.h"
#include "onnx/version_converter/adapters/type_restriction.h"

namespace ONNX_NAMESPACE::version_conversion {

class Resize_13_12 final : public TypeRestriction {
 public:
  Resize_13_12() : TypeRestriction("Resize", OpSetID(13), OpSetID(12), {TensorProto_DataType_BFLOAT16}) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    adapt_type_restriction(graph, node);
    const auto& inputs = node->inputs();
    const bool has_scales = inputs.size() > 2 && isProvided(inputs[2]);
    const bool has_sizes = inputs.size() > 3 && isProvided(inputs[3]);
    ONNX_ASSERTM(has_scales != has_sizes, "Resize must specify exactly one of 'scales' and 'sizes'.")

    // Resize-11 (used by opset 12) requires both roi and scales. An empty
    // float tensor stands in for an omitted roi or selects the sizes input.
    const bool missing_roi = inputs[1]->node()->kind() == kUndefined;
    const bool missing_scales = inputs[2]->node()->kind() == kUndefined;
    if (missing_roi || missing_scales) {
      Tensor empty;
      empty.elem_type() = TensorProto_DataType_FLOAT;
      empty.sizes() = {0};
      Node* constant = graph->create(kConstant);
      constant->insertBefore(node);
      constant->t_(kvalue, empty);
      if (missing_roi) {
        node->replaceInput(1, constant->output());
      }
      if (missing_scales) {
        node->replaceInput(2, constant->output());
      }
    }
    if (!has_sizes && inputs.size() > 3) {
      node->removeInput(3);
    }
    return node;
  }

 private:
  // Shape inference treats a zero-length scales or sizes vector as absent.
  // Use its inferred shape so this also covers Constant(value_floats=[]).
  static bool isProvided(const Value* value) {
    const auto& shape = value->sizes();
    const bool empty = shape.size() == 1 && shape[0].is_int && shape[0].dim == 0;
    return value->node()->kind() != kUndefined && !empty;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
