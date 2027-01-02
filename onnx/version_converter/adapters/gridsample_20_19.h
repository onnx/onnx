// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for GridSample in default domain from version 20 to 19

#pragma once

#include <memory>

#include "onnx/common/assertions.h"
#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Opset 20 renamed the bilinear and bicubic modes to linear and cubic and
// allowed any number of spatial dimensions. GridSample-16 samples only 4-D
// inputs, so other or unknown ranks are rejected.
class GridSample_20_19 final : public Adapter {
 public:
  explicit GridSample_20_19() : Adapter("GridSample", OpSetID(20), OpSetID(19)) {}

  Node* adapt(std::shared_ptr<Graph> /*unused*/, Node* node) const override {
    ONNX_ASSERTM(node->inputs().size() == 2, "GridSample must have exactly two inputs.")
    const Value* input = node->inputs()[0];
    ONNX_ASSERTM(
        input->has_sizes() && input->sizes().size() == 4,
        "GridSample downgrade to opset 19 requires input X to have known rank 4.")

    if (node->hasAttribute(kmode)) {
      if (node->s(kmode) == "linear") {
        node->s_(kmode, "bilinear");
      } else if (node->s(kmode) == "cubic") {
        node->s_(kmode, "bicubic");
      }
    }
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
