// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapters for HammingWindow in default domain between versions 28 and 29

#pragma once

#include <memory>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// HammingWindow-17 coefficients, which HammingWindow-29 exposes as attributes.
inline constexpr double kHammingWindowLegacyAlpha = 25.0 / 46.0;
inline constexpr double kHammingWindowLegacyBeta = 21.0 / 46.0;

class HammingWindow_28_29 final : public Adapter {
 public:
  explicit HammingWindow_28_29() : Adapter("HammingWindow", OpSetID(28), OpSetID(29)) {}

  Node* adapt(std::shared_ptr<Graph> /*graph*/, Node* node) const override {
    // HammingWindow-29 defaults to 0.54/0.46; keep the opset-28 behavior explicit.
    node->f_(kalpha, kHammingWindowLegacyAlpha);
    node->f_(kbeta, kHammingWindowLegacyBeta);
    return node;
  }
};

class HammingWindow_29_28 final : public Adapter {
 public:
  explicit HammingWindow_29_28() : Adapter("HammingWindow", OpSetID(29), OpSetID(28)) {}

  Node* adapt(std::shared_ptr<Graph> /*graph*/, Node* node) const override {
    // Attributes are serialized as FLOAT, so compare at that precision.
    const float alpha = static_cast<float>(node->hasAttribute(kalpha) ? node->f(kalpha) : 0.54);
    const float beta = static_cast<float>(node->hasAttribute(kbeta) ? node->f(kbeta) : 0.46);
    ONNX_ASSERTM(
        alpha == static_cast<float>(kHammingWindowLegacyAlpha) && beta == static_cast<float>(kHammingWindowLegacyBeta),
        "HammingWindow 29->28 downgrade: node '",
        node->has_name() ? node->name() : "",
        "' has alpha=",
        alpha,
        " and beta=",
        beta,
        " (omitted attributes default to alpha=0.54 and beta=0.46), but opset 28 only supports "
        "alpha=25/46 and beta=21/46. Keep the model at opset 29 or later, or replace this node with an "
        "equivalent subgraph of primitive operators before converting.");
    for (Symbol attr : {kalpha, kbeta}) {
      if (node->hasAttribute(attr)) {
        node->removeAttribute(attr);
      }
    }
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
