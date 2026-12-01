// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <iostream>
#include <memory>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

class HammingWindowAdapter final : public Adapter {
 public:
  HammingWindowAdapter(const OpSetID& initial, const OpSetID& target) : Adapter("HammingWindow", initial, target) {}

  Node* adapt(std::shared_ptr<Graph> /*graph*/, Node* node) const override {
    const bool upgrading = target_version().version() >= 29;
    std::cerr << "Warning: converting HammingWindow from opset " << initial_version().version() << " to opset "
              << target_version().version() << " changes its coefficients from "
              << (upgrading ? "25/46, 21/46 to 0.54, 0.46" : "0.54, 0.46 to 25/46, 21/46")
              << ". The node is retained and uses the target opset's behavior. "
                 "Expand the source HammingWindow function before conversion to preserve its original behavior."
              << '\n';
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
