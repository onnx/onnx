// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Scan in default domain from version 11 to 10

#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Scan-11 accepts negative values in scan_input_axes and scan_output_axes;
// Scan-9 does not. Negative axes are rewritten to non-negative ones when the
// rank of the corresponding scan input or scan output is known, and rejected
// otherwise.
class Scan_11_10 final : public Adapter {
 public:
  explicit Scan_11_10() : Adapter("Scan", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> /*graph*/, Node* node) const override {
    const Symbol num_scan_inputs("num_scan_inputs");
    ONNX_ASSERTM(node->hasAttribute(num_scan_inputs), "Scan requires the num_scan_inputs attribute")
    const auto num_inputs = static_cast<int64_t>(node->inputs().size());
    const int64_t num_state = num_inputs - node->i(num_scan_inputs);
    ONNX_ASSERTM(num_state >= 0, "Scan num_scan_inputs exceeds its number of inputs")

    normalize(node, Symbol("scan_input_axes"), node->inputs(), num_state);
    normalize(node, Symbol("scan_output_axes"), node->outputs(), num_state);
    return node;
  }

 private:
  template <typename Values>
  static void normalize(Node* node, Symbol attr, const Values& values, int64_t offset) {
    if (!node->hasAttribute(attr)) {
      return;
    }
    std::vector<int64_t> axes = node->is(attr);
    bool changed = false;
    for (size_t i = 0; i < axes.size(); ++i) {
      if (axes[i] >= 0) {
        continue;
      }
      const size_t index = static_cast<size_t>(offset) + i;
      ONNX_ASSERTM(index < values.size(), "Scan ", attr.toString(), " has more entries than scan values")
      const Value* value = values[index];
      ONNX_ASSERTM(
          value->has_sizes(),
          "Scan with negative ",
          attr.toString(),
          " can be converted to opset 10 only when the rank of each affected scan value is known")
      const auto rank = static_cast<int64_t>(value->sizes().size());
      ONNX_ASSERTM(axes[i] >= -rank, "Scan ", attr.toString(), " value ", axes[i], " is out of range for rank ", rank)
      axes[i] += rank;
      changed = true;
    }
    if (changed) {
      node->is_(attr, std::move(axes));
    }
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
