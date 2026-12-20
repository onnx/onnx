// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Helper Methods for Adapters

#include "onnx/version_converter/helper.h"

#include <cstdint>
#include <limits>
#include <ranges>
#include <string>
#include <vector>

namespace ONNX_NAMESPACE::version_conversion {
int check_numpy_unibroadcastable_and_require_broadcast(
    const std::vector<Dimension>& input1_sizes,
    const std::vector<Dimension>& input2_sizes) {
  // Check that input1 is larger
  if (input1_sizes.size() < input2_sizes.size())
    return -1;
  // Check that axis is input1_sizes.size()-input2_sizes.size()
  bool broadcast = false;
  auto axis = input1_sizes.size() - input2_sizes.size();
  for (size_t i = 0; i < input2_sizes.size(); i++) {
    if (input2_sizes[i].dim != input1_sizes[axis + i].dim && input2_sizes[i].dim != 1)
      return -1;
    if (input2_sizes[i].dim != input1_sizes[axis + i].dim)
      broadcast = true;
  }
  // Return true if broadcasting is required
  if (input1_sizes.size() > input2_sizes.size() || broadcast)
    return 1;
  else
    return 0;
}

void assert_numpy_multibroadcastable(
    const std::vector<Dimension>& input1_sizes,
    const std::vector<Dimension>& input2_sizes) {
  // Generalize above for multibroadcastable case
  const std::vector<Dimension>* A_ptr = &input1_sizes;
  const std::vector<Dimension>* B_ptr = &input2_sizes;
  int A = 1;
  int B = 2;
  if (input1_sizes.size() < input2_sizes.size()) {
    A_ptr = &input2_sizes;
    B_ptr = &input1_sizes;
    A = 2;
    B = 1;
  }
  const std::vector<Dimension>& A_sizes = *A_ptr;
  const std::vector<Dimension>& B_sizes = *B_ptr;
  auto axis = A_sizes.size() - B_sizes.size();
  for (size_t i = 0; i < B_sizes.size(); i++) {
    ONNX_ASSERTM(
        B_sizes[i].dim == A_sizes[axis + i].dim || B_sizes[i].dim == 1 || A_sizes[axis + i].dim == 1,
        "Dimension ",
        i,
        " of input ",
        B,
        " does not match dimension ",
        axis + i,
        " of input ",
        A,
        ", and neither's value is 1")
  }
}

void assertNotParams(const std::vector<Dimension>& sizes) {
  for (const Dimension& dim : sizes) {
    ONNX_ASSERTM(dim.is_int, dim.param, " Dimension is a param instead of an int.")
  }
}

void assertInputsAvailable(const ArrayRef<Value*>& inputs, const char* name, uint64_t num_inputs) {
  ONNX_ASSERTM(
      inputs.size() == num_inputs, name, " in opset version 6 can only broadcast between ", num_inputs, " inputs")
  for (size_t i = 0; i < num_inputs; i++) {
    ONNX_ASSERTM(inputs[i]->has_sizes(), "Shape of input ", i, " is not available.")
    assertNotParams(inputs[i]->sizes());
  }
}

int64_t getValidatedAxis(const Node* node, const Value* input, int64_t default_axis) {
  const int64_t axis = node->hasAttribute(kaxis) ? node->i(kaxis) : default_axis;
  if (input->has_sizes()) {
    const auto rank = static_cast<int64_t>(input->sizes().size());
    ONNX_ASSERTM(
        axis >= -rank && axis < rank,
        "'axis' must be in [-rank, rank) for an input of rank ",
        rank,
        ". Its actual value is: ",
        axis)
  } else {
    ONNX_ASSERTM(
        axis >= std::numeric_limits<int>::min() && axis <= std::numeric_limits<int>::max(),
        "'axis' is out of range. Its actual value is: ",
        axis)
  }
  return axis;
}

EnclosingGraphScope::EnclosingGraphScope(const Graph* graph) {
  stack().push_back(graph);
}

EnclosingGraphScope::~EnclosingGraphScope() {
  stack().pop_back();
}

const std::vector<const Graph*>& EnclosingGraphScope::graphs() {
  return stack();
}

std::vector<const Graph*>& EnclosingGraphScope::stack() {
  thread_local std::vector<const Graph*> graphs;
  return graphs;
}

void AssertTensorDataLoaded(const Tensor& tensor) {
  // data_location decides where the data is, as in the checker: with DEFAULT,
  // any external_data entries are ignored and the data is inline.
  ONNX_ASSERTM(
      tensor.data_location() != TensorProto_DataLocation_EXTERNAL,
      "Tensor '",
      tensor.name(),
      "' is stored as external data that has not been loaded; load the external data before converting the model")
}

const Tensor* FindConstantTensor(const Graph& graph, const Value* value) {
  const Node* producer = value->node();
  if (IsDefaultDomainConstant(producer)) {
    return producer->hasAttribute(kvalue) ? &producer->t(kvalue) : nullptr;
  }
  if (graph.is_constant_initializer(value)) {
    const auto it = graph.getInitializer(value->uniqueName());
    return it != graph.initializers().end() ? &*it : nullptr;
  }
  if (producer->kind() != kCaptured) {
    return nullptr;
  }
  // Look the captured name up in the enclosing graphs, innermost first. A
  // graph that captures the name itself defers to the graphs around it.
  const std::string& name = value->uniqueName();
  for (const Graph* scope : std::views::reverse(EnclosingGraphScope::graphs())) {
    const Graph& outer = *scope;
    for (const Value* input : outer.inputs()) {
      if (input->uniqueName() == name) {
        // A graph input, including an initializer that an input may override.
        return nullptr;
      }
    }
    const auto initializer = outer.getInitializer(name);
    if (initializer != outer.initializers().end()) {
      return &*initializer;
    }
    for (const Node* node : outer.nodes()) {
      for (const Value* output : node->outputs()) {
        if (output->uniqueName() == name && node->kind() != kCaptured) {
          return FindConstantTensor(outer, output);
        }
      }
    }
  }
  return nullptr;
}

void RemoveUnusedConstant(Graph& graph, Value* value) {
  if (!value->uses().empty()) {
    return;
  }
  if (IsDefaultDomainConstant(value->node())) {
    value->node()->destroy();
  } else if (graph.is_constant_initializer(value)) {
    graph.eraseInitializerAndInput(value);
  }
}
} // namespace ONNX_NAMESPACE::version_conversion
