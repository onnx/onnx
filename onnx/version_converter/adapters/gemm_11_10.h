// SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Gemm in default domain from version 11 to 10

#pragma once

#include <memory>

#include "onnx/version_converter/adapters/adapter.h"

namespace ONNX_NAMESPACE::version_conversion {

// Gemm-11 made input C optional and computes as if C is a scalar 0 when it is
// missing. Gemm-9 requires C, so a missing C is replaced by a scalar zero.
class Gemm_11_10 final : public Adapter {
 public:
  explicit Gemm_11_10() : Adapter("Gemm", OpSetID(11), OpSetID(10)) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    const bool has_c = node->inputs().size() > 2 && node->inputs()[2]->node()->kind() != kUndefined;
    if (has_c) {
      return node;
    }
    const auto elem_type = static_cast<TensorProto_DataType>(node->inputs()[0]->elemType());
    Tensor zero;
    zero.elem_type() = elem_type;
    switch (elem_type) {
      case TensorProto_DataType_FLOAT:
        zero.floats().emplace_back(0.0f);
        break;
      case TensorProto_DataType_DOUBLE:
        zero.doubles().emplace_back(0.0);
        break;
      case TensorProto_DataType_FLOAT16:
      case TensorProto_DataType_INT32:
        // int32_data holds the bits of float16 values; 0 is +0.0.
        zero.int32s().emplace_back(0);
        break;
      case TensorProto_DataType_INT64:
        zero.int64s().emplace_back(0);
        break;
      case TensorProto_DataType_UINT32:
      case TensorProto_DataType_UINT64:
        zero.uint64s().emplace_back(0);
        break;
      default:
        ONNX_ASSERTM(
            false,
            "Gemm without input C can be converted to opset 10 only when the data type of A is known and supported; got ",
            elem_type)
    }
    Node* constant = graph->create(kConstant);
    constant->insertBefore(node);
    constant->t_(kvalue, zero);
    Value* c = constant->output();
    // Later downgrade steps read the type of this value, e.g. the Constant 9 -> 8 adapter.
    c->setElemType(elem_type);
    c->setSizes({});
    if (node->inputs().size() > 2) {
      node->replaceInput(2, c);
    } else {
      node->addInput(c);
    }
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
