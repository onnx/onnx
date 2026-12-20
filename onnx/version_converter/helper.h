// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Helper Methods for Adapters

#pragma once

#include <cstdint>
#include <vector>

#include "onnx/common/assertions.h"
#include "onnx/common/ir.h"
#include "onnx/defs/tensor_util.h"

namespace ONNX_NAMESPACE::version_conversion {
int check_numpy_unibroadcastable_and_require_broadcast(
    const std::vector<Dimension>& input1_sizes,
    const std::vector<Dimension>& input2_sizes);

void assert_numpy_multibroadcastable(
    const std::vector<Dimension>& input1_sizes,
    const std::vector<Dimension>& input2_sizes);

void assertNotParams(const std::vector<Dimension>& sizes);

void assertInputsAvailable(const ArrayRef<Value*>& inputs, const char* name, uint64_t num_inputs);

// Read the int64 `axis` attribute of `node` (or `default_axis` if it is not set)
// without narrowing it. If the rank of `input` is known, the axis must be in
// [-rank, rank); otherwise it must at least fit in an int. An out-of-range axis
// fails the conversion instead of wrapping around to a different, valid axis.
int64_t getValidatedAxis(const Node* node, const Value* input, int64_t default_axis);

// Records the graphs that enclose the subgraph being converted, so adapters can
// look through the placeholders of values a subgraph captures from an enclosing
// scope. The converter pushes a graph for the duration of the conversion of
// each of its subgraphs.
class EnclosingGraphScope {
 public:
  explicit EnclosingGraphScope(const Graph* graph);
  ~EnclosingGraphScope();
  EnclosingGraphScope(const EnclosingGraphScope&) = delete;
  EnclosingGraphScope& operator=(const EnclosingGraphScope&) = delete;
  EnclosingGraphScope(EnclosingGraphScope&&) = delete;
  EnclosingGraphScope& operator=(EnclosingGraphScope&&) = delete;

  // The enclosing graphs of the current subgraph, outermost first.
  static const std::vector<const Graph*>& graphs();

 private:
  static std::vector<const Graph*>& stack();
};

// Whether `node` is a Constant of the default ONNX domain. An operator of
// another domain may also be named Constant without producing its `value`
// attribute, so only default-domain Constant nodes may be folded.
inline bool IsDefaultDomainConstant(const Node* node) {
  return node->kind() == kConstant && (node->domain().empty() || node->domain() == "ai.onnx");
}

// Fails the conversion if the data of `tensor` is stored externally and has not
// been loaded: the IR keeps only the external-data reference, so its values
// would otherwise read as empty.
void AssertTensorDataLoaded(const Tensor& tensor);

// Return the tensor of a value that is constant during conversion: the value of
// a default-domain Constant, a constant initializer of `graph`, or either of
// them captured from an enclosing graph. Return nullptr for any other value.
const Tensor* FindConstantTensor(const Graph& graph, const Value* value);

// Removes the default-domain Constant node or constant initializer that
// produces `value` once nothing uses `value` any more.
void RemoveUnusedConstant(Graph& graph, Value* value);

// Decode an INT64 tensor; rejects mismatched element type or dims/raw byte length.
inline std::vector<int64_t> ReadInt64Tensor(const Tensor& tensor) {
  AssertTensorDataLoaded(tensor);
  ONNX_ASSERTM(
      tensor.elem_type() == ONNX_NAMESPACE::TensorProto_DataType_INT64,
      "expected INT64 tensor, got elem_type=",
      tensor.elem_type())
  if (tensor.is_raw_data()) {
    const size_t raw_bytes = tensor.raw().size();
    // elem_num() returns 1 for scalars, so covers dims=[].
    ONNX_ASSERTM(
        raw_bytes == static_cast<size_t>(tensor.elem_num()) * sizeof(int64_t),
        "INT64 tensor: ",
        raw_bytes,
        " raw bytes does not match dims (",
        tensor.elem_num(),
        " elements)")
  }
  return ParseData<int64_t>(&tensor);
}
} // namespace ONNX_NAMESPACE::version_conversion
