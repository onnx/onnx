// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <onnx/defs/parser.h>
#include <onnx/defs/schema.h>
#include <onnx/onnx_pb.h>
#include <onnx/shape_inference/implementation.h>

#include <cstdio>
#include <string>

int main() {
  puts("Link ONNX successfully!");

  auto all_tensor_types = ONNX_NAMESPACE::OpSchema::all_tensor_types_ir9();

  // Test ONNX_OPERATOR_SCHEMA macro, which is borrowed from onnxruntime
  ONNX_OPERATOR_SCHEMA(MemcpyToHost)
      .Input(0, "X", "input", "T")
      .Output(0, "Y", "output", "T")
      .TypeConstraint(
          "T",
          all_tensor_types,
          "Constrain to all fixed size tensor and sequence types. If the dtype attribute is not provided this must be a valid output type.")
      .TypeAndShapeInferenceFunction(ONNX_NAMESPACE::propagateShapeAndTypeFromFirstInput)
      .SetDoc(R"DOC(
Internal copy node
)DOC");

  // Exercise the installed parser, protobufs and shape inference on the target.
  ONNX_NAMESPACE::ModelProto model;
  const auto status = ONNX_NAMESPACE::OnnxParser::Parse(model, R"ONNX(
    <ir_version: 9, opset_import: ["" : 18]>
    graph (bfloat16[2, 3] X, bfloat16[2, 4] W) => (Y) {
      A = Reshape (X, dims)
      Y = MatMul (A, W)
    }
  )ONNX");
  if (!status.IsOK()) {
    std::fprintf(stderr, "Failed to parse model: %s\n", status.ErrorMessage().c_str());
    return 1;
  }

  // Two little-endian INT64 values, independent of the host byte order.
  const char raw_shape[16] = {3, 0, 0, 0, 0, 0, 0, 0, 2};
  auto* dims = model.mutable_graph()->add_initializer();
  dims->set_name("dims");
  dims->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
  dims->add_dims(2);
  dims->set_raw_data(raw_shape, sizeof(raw_shape));

  ONNX_NAMESPACE::ModelProto restored;
  if (!restored.ParseFromString(model.SerializeAsString())) {
    std::fputs("Failed to deserialize model\n", stderr);
    return 1;
  }
  ONNX_NAMESPACE::shape_inference::InferShapes(restored);
  const auto& y = restored.graph().output(0).type().tensor_type();
  if (y.elem_type() != ONNX_NAMESPACE::TensorProto::BFLOAT16 || y.shape().dim_size() != 2 ||
      y.shape().dim(0).dim_value() != 3 || y.shape().dim(1).dim_value() != 4) {
    std::fputs("Expected a bfloat16[3, 4] MatMul output\n", stderr);
    return 1;
  }

  return 0;
}
