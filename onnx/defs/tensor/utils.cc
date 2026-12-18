// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx/defs/tensor/utils.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "onnx/common/assertions.h"
#include "onnx/common/safe_math.h"
#include "onnx/defs/doc_strings.h"
#include "onnx/defs/function.h"
#include "onnx/defs/tensor_proto_util.h"
#include "onnx/defs/type_builders.h"

namespace ONNX_NAMESPACE {
static void GatherNDShapeInference(InferenceContext& ctx) {
  propagateElemTypeFromInputToOutput(ctx, 0, 0);
  if (!hasNInputShapes(ctx, 2)) {
    return;
  }
  const auto& data_shape = ctx.getInputTypeOrFail(0).tensor_type().shape();
  const auto data_rank = data_shape.dim_size();
  const auto& indices_shape = ctx.getInputTypeOrFail(1).tensor_type().shape();
  const auto indices_rank = indices_shape.dim_size();
  const int64_t batch_dims_data = getAttribute(ctx, "batch_dims", 0);
  if (data_rank < 1 || indices_rank < 1) {
    fail_shape_inference(
        "Both `data` and `indices` input tensors in GatherND op "
        "need to have rank larger than 0.");
  }
  if (batch_dims_data < 0) {
    fail_shape_inference("attribute 'batch_dims' of 'GatherND' must not be negative");
  }
  if (!indices_shape.dim(indices_rank - 1).has_dim_value()) {
    return;
  }
  const auto indices_last_dim = indices_shape.dim(indices_rank - 1).dim_value();
  if (indices_last_dim < 0) {
    fail_shape_inference("Last dimension of `indices` input tensor in GatherND op must not be negative");
  }
  if (indices_last_dim == 0) {
    fail_shape_inference(
        "Last dimension of `indices` input tensor in GatherND op must be greater than 0 "
        "to form non-empty index tuples; got 0");
  }
  const auto last_index_dimension = checkedAdd(indices_last_dim, batch_dims_data);
  if (last_index_dimension > data_rank) {
    fail_shape_inference(
        "Last dimension of `indices` input tensor in GatherND op "
        "must not be larger than the rank of `data` tensor");
  }
  auto* output_shape = getOutputShape(ctx, 0);
  for (int i = 0; i < indices_rank - 1; ++i) {
    *output_shape->add_dim() = indices_shape.dim(i);
  }
  for (int i = static_cast<int>(last_index_dimension); i < data_rank; ++i) {
    *output_shape->add_dim() = data_shape.dim(i);
  }
}

OpSchema GatherNDSchema(bool allow_int32_indices) {
  auto schema =
      OpSchema()
          .SetDoc(kDoc_GatherND_ver13)
          .Attr(
              "batch_dims",
              "The number of leading batch dimensions shared by data and indices. "
              "Index tuples address data axes starting at axis batch_dims.",
              AttributeProto::INT,
              static_cast<int64_t>(0))
          .Input(0, "data", "Tensor of rank r >= 1.", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
          .Input(
              1,
              "indices",
              "Tensor of rank q >= 1. Each index must be in [-s, s-1], where s is the size of "
              "the corresponding data axis after the batch dimensions. An out-of-bounds index is an error.",
              allow_int32_indices ? "Tind" : "tensor(int64)",
              OpSchema::Single,
              true,
              1,
              OpSchema::NonDifferentiable)
          .Output(
              0,
              "output",
              "Tensor of rank q + r - indices_shape[-1] - 1 - batch_dims.",
              "T",
              OpSchema::Single,
              true,
              1,
              OpSchema::Differentiable)
          .TypeConstraint("T", OpSchema::all_tensor_types_ir4(), "Constrain input and output types to any tensor type.")
          .TypeAndShapeInferenceFunction(GatherNDShapeInference);
  if (allow_int32_indices) {
    schema.SetDoc(
        std::string(kDoc_GatherND_ver13) +
        "\nOpset 29 adds support for int32 indices; int64 indices remain supported.\n");
    schema.TypeConstraint("Tind", {types::Int32, types::Int64}, "Constrain indices to int32 or int64 tensors.");
  }
  return schema;
}

OpSchema ScatterNDSchema(bool allow_int32_indices, bool allow_mean) {
  auto schema =
      OpSchema()
          .SetDoc(allow_mean ? kDoc_ScatterND_ver29 : kDoc_ScatterND_ver18)
          .Attr(
              "reduction",
              allow_mean ? "Type of reduction to apply: none (default), add, mul, max, min, mean. "
                           "'none': no reduction applied. "
                           "'add': reduction using the addition operation. "
                           "'mul': reduction using the multiplication operation. "
                           "'max': reduction using the maximum operation. "
                           "'min': reduction using the minimum operation. "
                           "'mean': arithmetic mean of all contributions to each output element."
                         : "Type of reduction to apply: none (default), add, mul, max, min. "
                           "'none': no reduction applied. "
                           "'add':  reduction using the addition operation. "
                           "'mul':  reduction using the multiplication operation. "
                           "'max': reduction using the maximum operation. "
                           "'min': reduction using the minimum operation.",
              AttributeProto::STRING,
              std::string("none"))
          .Input(0, "data", "Tensor of rank r >= 1.", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
          .Input(
              1,
              "indices",
              "Tensor of rank q >= 1.",
              allow_int32_indices ? "Tind" : "tensor(int64)",
              OpSchema::Single,
              true,
              1,
              OpSchema::NonDifferentiable)
          .Input(
              2,
              "updates",
              "Tensor of rank q + r - indices_shape[-1] - 1.",
              "T",
              OpSchema::Single,
              true,
              1,
              OpSchema::Differentiable)
          .Output(0, "output", "Tensor of rank r >= 1.", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
          .TypeConstraint("T", OpSchema::all_tensor_types_ir4(), "Constrain input and output types to any tensor type.")
          .TypeAndShapeInferenceFunction(
              allow_mean ? ScatterReductionShapeInference : propagateShapeAndTypeFromFirstInput);
  if (allow_int32_indices) {
    schema.SetDoc(
        std::string(allow_mean ? kDoc_ScatterND_ver29 : kDoc_ScatterND_ver18) +
        "\nOpset 29 adds support for int32 indices; int64 indices remain supported.\n");
    schema.TypeConstraint("Tind", {types::Int32, types::Int64}, "Constrain indices to int32 or int64 tensors.");
  }
  return schema;
}

void resizeShapeInferenceHelper(
    const TensorShapeProto& input_shape,
    const std::vector<int64_t>& sizes_data,
    TensorShapeProto* output_shape) {
  if (!sizes_data.empty()) {
    for (int i = 0; i < input_shape.dim_size(); ++i) {
      auto* dim = output_shape->mutable_dim(i);
      if (sizes_data[i] > 0) {
        dim->set_dim_value(sizes_data[i]);
      }
    }
    return;
  }
}

void KeepAspectRatioHelper(
    KeepAspectRatioPolicy policy,
    const TensorShapeProto& input_shape,
    const std::vector<int64_t>& axes,
    std::vector<int64_t>& sizes_data) {
  if (policy != KeepAspectRatioPolicy::NOT_LARGER && policy != KeepAspectRatioPolicy::NOT_SMALLER) {
    return;
  }
  double scale = policy == KeepAspectRatioPolicy::NOT_LARGER ? std::numeric_limits<double>::max()
                                                             : std::numeric_limits<double>::lowest();
  std::function<double(double, double)> reduce_f;
  if (policy == KeepAspectRatioPolicy::NOT_LARGER) {
    reduce_f = [](double a, double b) { return std::min(a, b); };
  } else {
    reduce_f = [](double a, double b) { return std::max(a, b); };
  }

  bool has_unknown_dim = false;
  for (size_t i = 0; i < sizes_data.size(); i++) {
    int d = axes.empty() ? static_cast<int>(i) : static_cast<int>(axes[i]);
    if (!input_shape.dim(d).has_dim_value()) {
      has_unknown_dim = true;
      break;
    }
    double s = static_cast<double>(sizes_data[i]) / static_cast<double>(input_shape.dim(d).dim_value());
    scale = reduce_f(scale, s);
  }
  // If there's at least one unknown dim we can't infer the output shape, since it
  // will depend on the original aspect ratio of the input.
  for (size_t i = 0; i < sizes_data.size(); i++) {
    int d = axes.empty() ? static_cast<int>(i) : static_cast<int>(axes[i]);
    sizes_data[i] = has_unknown_dim
        ? -1
        : static_cast<int64_t>(std::round(scale * static_cast<double>(input_shape.dim(d).dim_value())));
  }
}

void gridSampleShapeInference(InferenceContext& ctx) {
  propagateElemTypeFromInputToOutput(ctx, 0, 0);

  // If there is any input shape unknown, skip the shape inference.
  if (!hasNInputShapes(ctx, 2)) {
    return;
  }

  // Grid sample input tensor indices.
  size_t const input_param = 0, grid_param = 1;

  auto const& input_shape = getInputShape(ctx, input_param);
  auto const& grid_shape = getInputShape(ctx, grid_param);

  if (input_shape.dim_size() != grid_shape.dim_size()) {
    fail_shape_inference(
        "The input tensor and grid tensor must have the same rank for GridSample. ",
        "Got input tensor rank: ",
        input_shape.dim_size(),
        ". ",
        "Got grid tensor rank: ",
        grid_shape.dim_size(),
        ". ");
  }

  int const num_dims = input_shape.dim_size();

  if (num_dims < 3) {
    fail_shape_inference(
        "The input tensor and grid tensor ranks must be >= 3. ",
        "Got input tensor and grid tensor ranks: ",
        num_dims,
        ". ");
  }
  auto const& last_dim = grid_shape.dim(num_dims - 1);
  if (last_dim.has_dim_value() && (last_dim.dim_value() != num_dims - 2)) {
    fail_shape_inference(
        "The last dimension of the grid tensor must be the rank of the grid tensor - 2. ",
        "Got grid tensor rank: ",
        num_dims,
        "Got the last dimension of the grid tensor: ",
        last_dim.dim_value(),
        ". ");
  }

  auto* output_shape = getOutputShape(ctx, 0);
  // N
  Dim& N = *output_shape->add_dim();
  // The first call sets the dimension using the dimensions from input_shape.
  unifyDim(input_shape.dim(0), N);
  // The second call checks the dimension using the dimensions from grid_shape.
  unifyDim(grid_shape.dim(0), N);
  // C
  Dim& C = *output_shape->add_dim();
  unifyDim(input_shape.dim(1), C);
  // Other Dimensions.
  for (int i = 0; i < num_dims - 2; ++i) {
    Dim& D = *output_shape->add_dim();
    unifyDim(grid_shape.dim(1 + i), D);
  }
}

void resizeShapeInferenceHelper(
    const TensorShapeProto& input_shape,
    const std::vector<float>& scales_data,
    TensorShapeProto* output_shape) {
  // Newer opsets reuse the frozen opset 7-10 helper; give this its own body when they diverge.
  resizeShapeInferenceHelper_opset7_to_10(input_shape, scales_data, output_shape);
}

static void resizeShapeInferenceVersioned(InferenceContext& ctx, int opset_version) {
  propagateElemTypeFromInputToOutput(ctx, 0, 0);
  if (!hasNInputShapes(ctx, 1)) {
    return;
  }
  const auto& input_shape = getInputShape(ctx, 0);
  auto* output_shape = getOutputShape(ctx, 0);

  bool hasScalesInput = ctx.hasInput(2);
  bool hasSizesInput = ctx.hasInput(3);

  const TensorProto* scales = 2 < ctx.getNumInputs() ? ctx.getInputData(2) : nullptr;
  std::vector<int64_t> sizes_data;
  if (3 < ctx.getNumInputs()) {
    bool found_sizes = false;
    const auto sizes_shape = getShapeInput(ctx, 3, found_sizes);
    // If sizes is an empty shape, assume it's not provided
    if (found_sizes) {
      if (sizes_shape.dim_size() == 0) {
        hasSizesInput = false;
      } else {
        for (int i = 0; i < sizes_shape.dim_size(); ++i) {
          sizes_data.push_back(sizes_shape.dim(i).dim_value());
        }
      }
    }
  }

  // If scales is an empty constant, assume it's not provided
  if (scales && ParseData<float>(scales).empty()) {
    hasScalesInput = false;
    scales = nullptr;
  }

  if ((opset_version >= 13) && (hasScalesInput + hasSizesInput != 1)) {
    fail_shape_inference("Either `sizes` or `scales` must be provided, but not both of them");
  }

  const auto* const keep_aspect_ratio_policy_attr = ctx.getAttribute("keep_aspect_ratio_policy");
  KeepAspectRatioPolicy keep_aspect_ratio_policy = KeepAspectRatioPolicy::STRETCH;
  if (keep_aspect_ratio_policy_attr && keep_aspect_ratio_policy_attr->has_s()) {
    auto str = keep_aspect_ratio_policy_attr->s();
    if (str == "stretch") {
      keep_aspect_ratio_policy = KeepAspectRatioPolicy::STRETCH;
    } else if (str == "not_larger") {
      keep_aspect_ratio_policy = KeepAspectRatioPolicy::NOT_LARGER;
    } else if (str == "not_smaller") {
      keep_aspect_ratio_policy = KeepAspectRatioPolicy::NOT_SMALLER;
    } else {
      fail_shape_inference("Unknown value for `keep_aspect_ratio_policy`: ", str, ".");
    }
  }

  if (hasScalesInput && keep_aspect_ratio_policy != KeepAspectRatioPolicy::STRETCH) {
    fail_shape_inference(
        "Providing `scales` is incompatible with a `keep_aspect_ratio_policy` other than \"stretch\".");
  }

  if (output_shape->dim_size() > 0) {
    if (output_shape->dim_size() != input_shape.dim_size()) {
      fail_shape_inference(
          "Ranks inferred (",
          input_shape.dim_size(),
          ") is not equal to the existing rank value (",
          output_shape->dim_size(),
          ").");
    }
  } else { // Infer the rank of output anyway
    for (int i = 0; i < input_shape.dim_size(); ++i) {
      output_shape->add_dim();
    }
  }

  const auto* const axes_attr = ctx.getAttribute("axes");
  size_t rank_x = input_shape.dim_size();
  std::vector<int64_t> axes;
  if (axes_attr) {
    axes = RetrieveValues<int64_t>(*axes_attr);
    checkAxesRange(axes, static_cast<int>(rank_x));
    adjustNegativeAxes(axes, static_cast<int>(rank_x));
    checkDuplicateAxes(axes, static_cast<int>(rank_x));
  }
  if (hasSizesInput) {
    if (!axes.empty()) {
      if (sizes_data.size() != axes.size()) {
        fail_shape_inference(
            "Number of elements of input 'sizes' (",
            sizes_data.size(),
            ") does not match the number of axes (",
            axes.size(),
            ").");
      }
    } else {
      // sizes_data contains scales for all axes
      if (sizes_data.size() != rank_x) {
        fail_shape_inference(
            "Number of elements of input 'sizes' (",
            sizes_data.size(),
            ") must be same as rank of input 'X' (",
            rank_x,
            ").");
      }
    }

    // Process sizes_data according to the selected policy
    KeepAspectRatioHelper(keep_aspect_ratio_policy, input_shape, axes, sizes_data);

    // If axes subset is provided, populate new sizes_data with all dims
    if (!axes.empty()) {
      std::vector<int64_t> tmp(rank_x);
      for (size_t i = 0; i < rank_x; i++) {
        tmp[i] = input_shape.dim(static_cast<int>(i)).has_dim_value() ? input_shape.dim(static_cast<int>(i)).dim_value()
                                                                      : -1;
      }
      for (size_t i = 0; i < axes.size(); i++) {
        int d = static_cast<int>(axes[i]);
        tmp[d] = sizes_data[i];
      }
      std::swap(tmp, sizes_data);
    }

    resizeShapeInferenceHelper(input_shape, sizes_data, output_shape);
  } else if (nullptr != scales) {
    // Infer output shape's dimension value if 'scales' is known.
    if (scales->data_type() == TensorProto::FLOAT) {
      auto scales_data = ParseData<float>(scales);

      if (!axes.empty()) {
        // scales_data contains scales for a subset of axes. The rest should not be resized
        if (scales_data.size() != axes.size()) {
          fail_shape_inference(
              "Number of elements of input 'scales' (",
              scales_data.size(),
              ") does not match the number of axes (",
              axes.size(),
              ").");
        }

        std::vector<float> tmp(rank_x, 1.0f);
        for (size_t i = 0; i < axes.size(); i++) {
          int d = static_cast<int>(axes[i]);
          tmp[d] = scales_data[i];
        }
        std::swap(tmp, scales_data);
      } else {
        // scales_data contains scales for all axes
        if (scales_data.size() != static_cast<size_t>(input_shape.dim_size())) {
          fail_shape_inference("Number of elements of input 'scales' must be same as rank of input 'X'");
        }
      }
      resizeShapeInferenceHelper(input_shape, scales_data, output_shape);
    } else {
      fail_shape_inference("Input 'scales' must have float element type.");
    }
  } // nullptr != scales
}

void resizeShapeInference_opset18_to_19(InferenceContext& ctx) {
  resizeShapeInferenceVersioned(ctx, 19);
}

void resizeShapeInference_opset13_to_18(InferenceContext& ctx) {
  resizeShapeInferenceVersioned(ctx, 13);
}

void resizeShapeInference_opset11_to_12(InferenceContext& ctx) {
  resizeShapeInferenceVersioned(ctx, 11);
}

void resizeShapeInferenceHelper_opset7_to_10(
    const TensorShapeProto& input_shape,
    const std::vector<float>& scales_data,
    TensorShapeProto* output_shape) {
  for (int i = 0; i < input_shape.dim_size(); ++i) {
    auto* dim = output_shape->mutable_dim(i);
    // If input_shape has dim_value, we calculate the scaled result
    // If input_shape doesn's have one, we leave it here
    if (input_shape.dim(i).has_dim_value()) {
      int64_t dim_value = static_cast<int64_t>(
          std::floor(static_cast<double>(input_shape.dim(i).dim_value()) * static_cast<double>(scales_data[i])));
      // If output_shape has dim_value, we validate the calculated result
      // If output_shape doesn's have one, we set it to the scaled result
      if (dim->has_dim_value()) {
        if (static_cast<int64_t>(dim->dim_value()) != dim_value) {
          fail_shape_inference(
              "Dimension value inferred (",
              dim_value,
              ") is not equal to the existing dim value (",
              dim->dim_value(),
              ").");
        }
      } else {
        dim->set_dim_value(dim_value);
      } // dim->has_dim_value()
    } // input_shape.dim(i).has_dim_value()
  }
}

void resizeShapeInference_opset7_to_10(InferenceContext& ctx) {
  propagateElemTypeFromInputToOutput(ctx, 0, 0);
  if (!hasNInputShapes(ctx, 1)) {
    return;
  }
  const auto& input_shape = getInputShape(ctx, 0);
  auto* output_shape = getOutputShape(ctx, 0);
  const auto* const scales = ctx.getInputData(1);

  if (output_shape->dim_size() > 0) {
    if (output_shape->dim_size() != input_shape.dim_size()) {
      fail_shape_inference(
          "Ranks inferred (",
          input_shape.dim_size(),
          ") is not equal to the existing rank value (",
          output_shape->dim_size(),
          ").");
    }
  } else { // Infer the rank of output anyway
    for (int i = 0; i < input_shape.dim_size(); ++i) {
      output_shape->add_dim();
    }
  }

  if (nullptr != scales) {
    // Infer output shape's dimension value if 'scales' is known.
    if (scales->data_type() == TensorProto::FLOAT) {
      const auto scales_data = ParseData<float>(scales);
      if (scales_data.size() != static_cast<size_t>(input_shape.dim_size())) {
        fail_shape_inference("Number of elements of input 'scales' must be same as rank of input 'X'");
      }
      resizeShapeInferenceHelper_opset7_to_10(input_shape, scales_data, output_shape);
    } else {
      fail_shape_inference("Input 'scales' must have float element type.");
    } // nullptr != scales
  }
}

std::function<void(OpSchema&)> PadDocGenerator(
    const char* description,
    const char* mode_description,
    std::vector<std::string> op_schema,
    std::string op_schema_description) {
  return [=, op_schema = std::move(op_schema), op_schema_description = std::move(op_schema_description)](
             OpSchema& schema) {
    schema.SetDoc(description);
    schema.Attr("mode", mode_description, AttributeProto::STRING, std::string("constant"));
    schema.Input(0, "data", "Input tensor.", "T", OpSchema::Single, true, 1, OpSchema::Differentiable);
    schema.Input(
        1,
        "pads",
        "Tensor of integers indicating the number of padding elements to add or remove (if negative) "
        "at the beginning and end of each axis. For 2D input tensor, it is the number of pixels. "
        "`pads` should be a 1D tensor of shape [2 * num_axes] where `num_axes` refers to the number "
        "of elements in the `axes` input or the input rank if `axes` are not provided explicitly. "
        "`pads` format should be: [x1_begin, x2_begin, ..., x1_end, x2_end,...], "
        "where xi_begin is the number of pad values added at the beginning of axis `axes[i]` and "
        "xi_end, the number of pad values added at the end of axis `axes[i]`.",
        "tensor(int64)",
        OpSchema::Single,
        true,
        1,
        OpSchema::NonDifferentiable);
    schema.Input(
        2,
        "constant_value",
        "(Optional) A scalar value to be used if the mode chosen is `constant` (by default it is 0, "
        "empty string or False).",
        "T",
        OpSchema::Optional,
        true,
        1,
        OpSchema::NonDifferentiable);
    schema.Input(
        3,
        "axes",
        "1-D tensor of axes that `pads` apply to. Negative value means counting dimensions "
        "from the back. Accepted range is [-r, r-1] where r = rank(data). Behavior is undefined if an "
        "axis is repeated. If not provided, all axes are assumed (`[0, 1, ..., input_rank-1]`).",
        "Tind",
        OpSchema::Optional,
        true,
        1,
        OpSchema::NonDifferentiable);

    schema.Output(0, "output", "Tensor after padding.", "T", OpSchema::Single, true, 1, OpSchema::Differentiable);
    schema.TypeConstraint("T", op_schema, op_schema_description);
    schema.TypeConstraint("Tind", {types::Int32, types::Int64}, "Constrain indices to integer types");
    schema.TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
      // Type inference
      propagateElemTypeFromInputToOutput(ctx, 0, 0);
      // Shape inference needs the input data shape
      if (!hasNInputShapes(ctx, 1)) {
        return;
      }
      const auto& input_shape = ctx.getInputTypeOrFail(0).tensor_type().shape();
      const auto input_rank = input_shape.dim_size();

      std::vector<int64_t> axes;
      if (hasInputShape(ctx, 3)) { //'axes' input
        const auto* const axes_initializer = ctx.getInputData(3);
        if (axes_initializer == nullptr)
          return; // can't do shape inference then

        axes = ParseData<int64_t>(axes_initializer);
        checkAxesRange(axes, input_rank);
        adjustNegativeAxes(axes, input_rank);
        checkDuplicateAxes(axes, input_rank);
      } else {
        axes.resize(input_rank);
        std::iota(axes.begin(), axes.end(), 0);
      }

      auto num_axes = axes.size();
      auto* output_shape = ctx.getOutputType(0)->mutable_tensor_type()->mutable_shape();

      // Populating default dims
      std::vector<TensorShapeProto_Dimension*> out_dims(input_rank);
      for (int i = 0; i < input_rank; ++i) {
        out_dims[i] = output_shape->add_dim();
      }

      // Shape Inference if
      //     1. 'pads' are available.
      // and 2. 'axes' are available, or default.
      const TensorProto* pads_initializer = ctx.getInputData(1);
      if (nullptr != pads_initializer && !axes.empty()) {
        if (pads_initializer->dims_size() != 1 || pads_initializer->data_type() != TensorProto::INT64) {
          fail_shape_inference("'pads' input must be a 1D (shape: [2 * num_axes]) tensor of type int64");
        }

        const auto pads_data = ParseData<int64_t>(pads_initializer);
        if (pads_data.size() != 2 * num_axes) {
          fail_shape_inference(
              "Pads has incorrect number of values. Expected 2 * ",
              num_axes,
              " values. Got ",
              pads_data.size(),
              " values.");
        }

        // Set default dim values
        for (int i = 0; i < input_rank; ++i) {
          const auto& input_dim = input_shape.dim(i);
          if (input_dim.has_dim_value()) {
            out_dims[i]->set_dim_value(input_dim.dim_value());
          }
        }

        for (size_t i = 0; i < num_axes; ++i) {
          auto axis = axes[i];
          const auto& input_dim = input_shape.dim(static_cast<int>(axis));
          auto& out_dim = *out_dims[axis];
          auto total_pad = checkedAdd(pads_data[i], pads_data[num_axes + i]);
          if (input_dim.has_dim_value()) {
            out_dim.set_dim_value(checkedAdd(input_dim.dim_value(), total_pad));
          } else if (total_pad == 0) {
            out_dim = input_dim;
          }
        }
      }
    });
  };
}

void oneHotShapeInference(InferenceContext& ctx, int version) {
  // Check that the node has three inputs.
  if (ctx.getNumInputs() != 3) {
    fail_type_inference("OneHot node must have three inputs.");
  }
  // Before opset 11, 'indices' were required to be non-negative; opset 11
  // relaxed this to allow negative indices that wrap around. We can only
  // enforce the older constraint when 'indices' is available as a constant.
  if (version < 11) {
    if (const TensorProto* indices_data = ctx.getInputData(0)) {
      auto is_negative = [](auto index) { return index < 0; };
      bool has_negative = false;
      if (indices_data->data_type() == TensorProto::INT64) {
        const auto indices = ParseData<int64_t>(indices_data);
        has_negative = std::any_of(indices.begin(), indices.end(), is_negative);
      } else if (indices_data->data_type() == TensorProto::INT32) {
        const auto indices = ParseData<int32_t>(indices_data);
        has_negative = std::any_of(indices.begin(), indices.end(), is_negative);
      } else if (indices_data->data_type() == TensorProto::FLOAT) {
        const auto indices = ParseData<float>(indices_data);
        has_negative = std::any_of(indices.begin(), indices.end(), is_negative);
      } else if (indices_data->data_type() == TensorProto::DOUBLE) {
        const auto indices = ParseData<double>(indices_data);
        has_negative = std::any_of(indices.begin(), indices.end(), is_negative);
      }
      if (has_negative) {
        fail_shape_inference("Input 'indices' must be non-negative for OneHot opset < 11.");
      }
    }
  }
  // Input 'depth' must be a scalar or a single-element vector.
  // TODO(ONNX): Ideally to match spec for this input only Scalar should
  // be allowed. Making this change now can affect backward
  // compatibility for this op. Since this does not seem like a good
  // justification to update version for this op, allowing both scalar
  // and 1 element vector for now. In future when version update for
  // this op is done we should only allow scalar or change the spec to
  // allow both.
  std::optional<int64_t> depth_value;
  if (hasInputShape(ctx, 1)) {
    const auto& depth_shape = getInputShape(ctx, 1);
    if (depth_shape.dim_size() != 0 && depth_shape.dim_size() != 1) {
      fail_type_inference("Input 'depth' must be a scalar or rank 1 tensor.");
    }
    // A rank-1 'depth' must hold at most one element. A zero-element tensor is
    // tolerated here (the output depth dimension is simply left unknown) rather
    // than rejected, but more than one element is an error.
    if (depth_shape.dim_size() == 1 && depth_shape.dim(0).has_dim_value() && depth_shape.dim(0).dim_value() > 1) {
      fail_type_inference("Input 'depth' must have at most one element.");
    }
    if (const TensorProto* depth_data = ctx.getInputData(1)) {
      // Read the concrete 'depth' value from the parsed data rather than
      // trusting the declared shape: the two can disagree (e.g. a scalar or
      // dynamic-rank-1 value_info backed by a zero-element initializer). Guard
      // the index so an empty parse leaves 'depth' unknown instead of reading
      // out of bounds.
      if (depth_data->data_type() == TensorProto::INT64) {
        const auto depth_data_parsed = ParseData<int64_t>(depth_data);
        if (!depth_data_parsed.empty()) {
          depth_value = depth_data_parsed[0];
        }
      } else if (depth_data->data_type() == TensorProto::INT32) {
        const auto depth_data_parsed = ParseData<int32_t>(depth_data);
        if (!depth_data_parsed.empty()) {
          depth_value = depth_data_parsed[0];
        }
      } else if (depth_data->data_type() == TensorProto::FLOAT) {
        const auto depth_data_parsed = ParseData<float>(depth_data);
        if (!depth_data_parsed.empty()) {
          depth_value = static_cast<int64_t>(depth_data_parsed[0]);
        }
      }
      // A negative 'depth' cannot describe a valid output dimension.
      if (depth_value && *depth_value < 0) {
        fail_shape_inference("Input 'depth' must be non-negative.");
      }
    }
  }
  // Input 'values' must be a two-element vector.
  if (hasInputShape(ctx, 2)) {
    const auto& values_shape = getInputShape(ctx, 2);
    if (values_shape.dim_size() != 1) {
      fail_type_inference("Input 'values' must be rank 1 tensor.");
    }
    if (values_shape.dim(0).has_dim_value() && values_shape.dim(0).dim_value() != 2) {
      fail_type_inference("Input 'values' must have exactly two elements.");
    }
  }
  // Set output type to be the same as the third input, 'values'.
  propagateElemTypeFromInputToOutput(ctx, 2, 0);
  // Set the output shape, if input 0 (indices) shape is available.
  if (hasInputShape(ctx, 0)) {
    const TensorShapeProto& indices_shape = ctx.getInputTypeOrFail(0).tensor_type().shape();
    int r = indices_shape.dim_size();
    if (r < 1) {
      fail_shape_inference("Indices tensor must have rank >= 1");
    }
    int out_rank = r + 1;
    int64_t axis = getAttribute(ctx, "axis", -1);
    if (axis < -out_rank || axis >= out_rank) {
      // 'axis' may address any slot in the output (rank out_rank = rank(indices) + 1),
      // including the newly inserted one, so the valid range is [-out_rank, out_rank-1].
      fail_shape_inference("'axis' must be in [-rank(indices)-1, rank(indices)]");
    }
    if (axis < 0) {
      axis += out_rank;
    }
    auto* output_shape = getOutputShape(ctx, 0);
    for (int i = 0; i < out_rank; ++i) {
      auto* dim = output_shape->add_dim();
      if (i < axis) {
        if (indices_shape.dim(i).has_dim_value()) {
          dim->set_dim_value(indices_shape.dim(i).dim_value());
        } else if (indices_shape.dim(i).has_dim_param()) {
          dim->set_dim_param(indices_shape.dim(i).dim_param());
        }
      } else if (i > axis) {
        if (indices_shape.dim(i - 1).has_dim_value()) {
          dim->set_dim_value(indices_shape.dim(i - 1).dim_value());
        } else if (indices_shape.dim(i - 1).has_dim_param()) {
          dim->set_dim_param(indices_shape.dim(i - 1).dim_param());
        }
      } else if (depth_value) {
        dim->set_dim_value(*depth_value);
      }
    }
  }
}

static bool BuildDepthToSpaceFunctionBody(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto,
    int functionOpsetVersion) {
  ONNX_ASSERT(functionOpsetVersion == 10 || functionOpsetVersion == 14)
  const auto* blocksize_attr = ctx.getAttribute("blocksize");
  if (blocksize_attr == nullptr || !blocksize_attr->has_i() || blocksize_attr->i() <= 0) {
    return false;
  }
  const auto blocksize = blocksize_attr->i();
  const auto block_area = checkedMultiply(blocksize, blocksize);
  const auto* mode_attr = ctx.getAttribute("mode");
  const std::string mode = (mode_attr != nullptr && mode_attr->has_s()) ? mode_attr->s() : "DCR";
  if (mode != "DCR" && mode != "CRD") {
    return false;
  }

  if (functionOpsetVersion < 14) {
    // Reshape before opset 14 has no 'allowzero' attribute and instead treats
    // zeros in the target shape as a copy of the input dimension at the same
    // index. This body is only correct when C, H, and W are statically known
    // to be non-zero: a zero C_block, H, or W would copy an unrelated (or
    // out-of-range) input dimension. A zero batch size is safe because N sits
    // at index 0 of every reshape target, where the copy reads the batch dim.
    const auto* input_type = ctx.getInputType(0);
    if (input_type == nullptr || !input_type->has_tensor_type() || !input_type->tensor_type().has_shape() ||
        input_type->tensor_type().shape().dim_size() != 4) {
      return false;
    }
    for (int i = 1; i < 4; ++i) {
      const auto& dim = input_type->tensor_type().shape().dim(i);
      if (!dim.has_dim_value() || dim.dim_value() <= 0) {
        return false;
      }
    }
  }

  FunctionBuilder builder(functionProto);
  builder.Const1D("blocksize", blocksize)
      .Const1D("block_area", block_area)
      .Const1D("zero", int64_t{0})
      .Const1D("one", int64_t{1})
      .Const1D("two", int64_t{2})
      .Const1D("three", int64_t{3})
      .Const1D("four", int64_t{4})
      .Add("input_shape = Shape (input)")
      .Add("N = Slice (input_shape, zero, one)")
      .Add("C = Slice (input_shape, one, two)")
      .Add("H = Slice (input_shape, two, three)")
      .Add("W = Slice (input_shape, three, four)")
      .Add("H_block = Mul (H, blocksize)")
      .Add("W_block = Mul (W, blocksize)")
      .Add("C_block = Div (C, block_area)");
  if (mode == "DCR") {
    builder.Add("tmp_shape = Concat <axis = 0> (N, blocksize, blocksize, C_block, H, W)");
  } else {
    builder.Add("tmp_shape = Concat <axis = 0> (N, C_block, blocksize, blocksize, H, W)");
  }
  builder.Add("tmp = Reshape (input, tmp_shape)");
  // 'allowzero' is only available since Reshape-14; before that Reshape treats
  // zeros in the target shape as dimension copies.
  if (functionOpsetVersion == 14) {
    builder.AddAttributeToNode("allowzero", int64_t{1});
  }
  if (mode == "DCR") {
    builder.Add("tmp_transposed = Transpose <perm = [0, 3, 4, 1, 5, 2]> (tmp)");
  } else {
    builder.Add("tmp_transposed = Transpose <perm = [0, 1, 4, 2, 5, 3]> (tmp)");
  }
  builder.Add("output_shape = Concat <axis = 0> (N, C_block, H_block, W_block)")
      .Add("output = Reshape (tmp_transposed, output_shape)");
  if (functionOpsetVersion == 14) {
    builder.AddAttributeToNode("allowzero", int64_t{1});
  }
  schema.BuildFunction(functionProto);
  return true;
}

bool BuildDepthToSpaceFunctionBody_opset10(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto) {
  return BuildDepthToSpaceFunctionBody(ctx, schema, functionProto, 10);
}

bool BuildDepthToSpaceFunctionBody_opset14(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto) {
  return BuildDepthToSpaceFunctionBody(ctx, schema, functionProto, 14);
}
} // namespace ONNX_NAMESPACE
