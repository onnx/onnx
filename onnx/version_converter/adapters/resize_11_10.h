// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Resize in default domain from version 11 to 10

#pragma once

#include <memory>
#include <string>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Resize-10 has only the nearest and linear modes, both with asymmetric
// coordinates, and nearest rounds down. It reads only X and scales. This is the
// inverse of Resize_10_11: Resize-11 nodes that use any other mode, coordinate
// transformation, rounding or the sizes input cannot be expressed and are
// rejected.
class Resize_11_10 final : public Adapter {
 public:
  explicit Resize_11_10() : Adapter("Resize", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    const std::string mode = node->hasAttribute(kmode) ? node->s(kmode) : "nearest";
    ONNX_ASSERTM(
        mode == "nearest" || mode == "linear", "Resize in opset 10 supports only nearest and linear modes, got ", mode)

    const std::string coordinate_transformation_mode =
        node->hasAttribute(kcoordinate_transformation_mode) ? node->s(kcoordinate_transformation_mode) : "half_pixel";
    ONNX_ASSERTM(
        coordinate_transformation_mode == "asymmetric",
        "Resize in opset 10 uses asymmetric coordinates; coordinate_transformation_mode must be asymmetric, got ",
        coordinate_transformation_mode)
    node->removeAttribute(kcoordinate_transformation_mode);

    const Symbol nearest_mode("nearest_mode");
    if (mode == "nearest") {
      const std::string rounding = node->hasAttribute(nearest_mode) ? node->s(nearest_mode) : "round_prefer_floor";
      ONNX_ASSERTM(
          rounding == "floor", "Resize in opset 10 rounds nearest down; nearest_mode must be floor, got ", rounding)
    }
    if (node->hasAttribute(nearest_mode)) {
      node->removeAttribute(nearest_mode);
    }

    const Symbol exclude_outside("exclude_outside");
    if (node->hasAttribute(exclude_outside)) {
      ONNX_ASSERTM(node->i(exclude_outside) == 0, "Resize in opset 10 has no exclude_outside; it must be 0")
      node->removeAttribute(exclude_outside);
    }
    // cubic_coeff_a applies only to cubic mode and extrapolation_value only to
    // tf_crop_and_resize, both rejected above.
    for (const char* unused : {"cubic_coeff_a", "extrapolation_value"}) {
      if (node->hasAttribute(Symbol(unused))) {
        node->removeAttribute(Symbol(unused));
      }
    }

    const auto& inputs = node->inputs();
    ONNX_ASSERTM(inputs.size() >= 3, "Resize in opset 11 requires the roi and scales inputs")
    ONNX_ASSERTM(
        inputs.size() == 3 || inputs[3]->node()->kind() == kUndefined,
        "Resize in opset 10 has no sizes input; only scales can be converted")
    ONNX_ASSERTM(inputs[2]->node()->kind() != kUndefined, "Resize in opset 10 requires the scales input")
    if (inputs.size() == 4) {
      node->removeInput(3);
    }
    // roi is used only by tf_crop_and_resize, which is rejected above.
    Value* roi = node->inputs()[1];
    node->removeInput(1);
    if (roi->uses().empty()) {
      const Node* producer = roi->node();
      if (producer->kind() == kConstant && (producer->domain().empty() || producer->domain() == "ai.onnx")) {
        roi->node()->destroy();
      } else if (graph->is_constant_initializer(roi)) {
        graph->eraseInitializerAndInput(roi);
      }
    }
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
