// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx/defs/math/utils.h"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx/common/safe_math.h"
#include "onnx/defs/doc_strings.h"
#include "onnx/defs/type_builders.h"

namespace ONNX_NAMESPACE::defs::math::utils {

std::string FloatConstantNode(std::string_view name, double value) {
  std::ostringstream text;
  text.imbue(std::locale::classic());
  text << std::setprecision(std::numeric_limits<double>::max_digits10) << name << " = Constant <value = float {"
       << value << "}>()";
  return text.str();
}

std::function<void(OpSchema&)> TopKOpGenerator(std::vector<std::string> allowed_types) {
  return [allowed_types = std::move(allowed_types)](OpSchema& schema) {
    schema.SetDoc(kDoc_TopK_ver11)
        .Input(
            0,
            "X",
            "Tensor of shape [a_0, a_1, ..., a_{n-1}]",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Input(
            1,
            "K",
            "A 1-D tensor containing a single positive value corresponding to the number of top elements to retrieve",
            "tensor(int64)",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(
            0,
            "Values",
            "Tensor of shape [a_0, a_1, ..., a_{axis-1}, k, a_{axis+1}, ... a_{n-1}] "
            "containing top K values from the input tensor",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Output(
            1,
            "Indices",
            "Tensor of shape [a_0, a_1, ..., a_{axis-1}, k, a_{axis+1}, ... a_{n-1}] "
            "containing the corresponding input tensor indices for the top K "
            "values.",
            "I",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .TypeConstraint("T", allowed_types, "Constrain input and output types to numeric tensors.")
        .TypeConstraint("I", {types::Int64}, "Constrain index tensor to int64")
        .Attr(
            "axis",
            "Dimension on which to do the sort. Negative value means counting dimensions "
            "from the back. Accepted range is [-r, r-1] where r = rank(input).",
            AttributeProto::INT,
            static_cast<int64_t>(-1))
        .Attr(
            "largest",
            "Whether to return the top-K largest or smallest elements.",
            AttributeProto::INT,
            static_cast<int64_t>(1))
        .Attr("sorted", "Whether to return the elements in sorted order.", AttributeProto::INT, static_cast<int64_t>(1))
        .TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
          // Type inference:
          propagateElemTypeFromInputToOutput(ctx, 0, 0);
          updateOutputElemType(ctx, 1, TensorProto::INT64);
          // Shape inference:
          if (!hasInputShape(ctx, 0))
            return;
          const auto& input_shape = getInputShape(ctx, 0);
          int64_t rank = input_shape.dim_size();
          int64_t axis = getAttribute(ctx, "axis", -1);
          if (axis < 0)
            axis += rank;
          if (axis < 0 || axis >= rank) {
            fail_shape_inference("Invalid value for attribute axis");
          }

          const auto& axis_dim = input_shape.dim(static_cast<int>(axis));
          const auto* const k = ctx.getInputData(1);

          int64_t k_value = 0;
          if (nullptr != k) {
            if (k->dims_size() != 1 || k->dims(0) != 1) {
              fail_shape_inference("K input must be a one-dimensional tensor of size 1.");
            }
            if (k->data_type() == TensorProto::INT64) {
              const auto data = ParseData<int64_t>(k);
              k_value = data[0];
            } else {
              fail_shape_inference("K input must be of type int64.");
            }
            if (k_value <= 0) {
              fail_shape_inference("K input must contain a single positive value.");
            }
          }

          // Infer output shape if:
          // (1) 'K' is available
          // (2) axis_dim has dim value
          // Otherwise cannot reliably compute output shape as axis dim value is
          // unknown and hence cannot determine if axis dim value >= k (which
          // should be enforced)
          if (nullptr != k && axis_dim.has_dim_value()) {
            if (axis_dim.dim_value() < k_value) {
              fail_shape_inference("Axis has less than the requested k elements.");
            }

            TensorShapeProto result_shape = input_shape;
            result_shape.mutable_dim(static_cast<int>(axis))->set_dim_value(k_value);

            updateOutputShape(ctx, 0, result_shape);
            updateOutputShape(ctx, 1, result_shape);

            return;
          }

          // Infer output shapes' rank in any case
          auto* output_shape_0 = getOutputShape(ctx, 0);
          auto* output_shape_1 = getOutputShape(ctx, 1);
          for (int i = 0; i < input_shape.dim_size(); ++i) {
            output_shape_0->add_dim();
            output_shape_1->add_dim();
          }

          return;
        });
  };
}

std::function<void(OpSchema&)>
UnaryFloatMathOpGenerator(const char* doc, const char* output_description, std::vector<std::string> allowed_types) {
  return [doc, output_description, allowed_types = std::move(allowed_types)](OpSchema& schema) {
    schema.SetDoc(doc)
        .Input(0, "input", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "output", output_description, "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", allowed_types, "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput);
  };
}

int64_t MathOpTwoIntegers(std::string_view op_type, int64_t a, int64_t b) {
  bool (*checked_op)(int64_t, int64_t, int64_t*) = nullptr;
  if (op_type == "Add") {
    checked_op = checked_add_overflow;
  } else if (op_type == "Sub") {
    checked_op = checked_sub_overflow;
  } else if (op_type == "Mul") {
    checked_op = checked_mul_overflow;
  } else {
    fail_shape_inference("Wrong op_type name for running propagation: ", op_type);
  }

  int64_t result = 0;
  if (checked_op(a, b, &result)) {
    fail_shape_inference("Integer overflow in ", op_type, " during data propagation");
  }
  return result;
}

void MatMulShapeInference(ONNX_NAMESPACE::InferenceContext& ctx, int input1Idx, int input2Idx) {
  if (!hasInputShape(ctx, input1Idx) || !hasInputShape(ctx, input2Idx)) {
    return;
  }

  const auto shape0 = ctx.getInputTypeOrFail(input1Idx).tensor_type().shape();
  const auto shape1 = ctx.getInputTypeOrFail(input2Idx).tensor_type().shape();

  if (shape0.dim_size() == 0 || shape1.dim_size() == 0) {
    fail_shape_inference("Input tensors of wrong rank (0).");
  }

  ONNX_NAMESPACE::TensorShapeProto shapeL, shapeR;

  // First promote each shape to at least rank-2. This logic is
  // specific to matmul, not generic broadcasting.
  {
    if (shape0.dim_size() == 1) {
      shapeL.add_dim()->set_dim_value(1);
      *shapeL.add_dim() = shape0.dim(0);
    } else {
      *shapeL.mutable_dim() = shape0.dim();
    }
    if (shape1.dim_size() == 1) {
      *shapeR.add_dim() = shape1.dim(0);
      shapeR.add_dim()->set_dim_value(1);
    } else {
      *shapeR.mutable_dim() = shape1.dim();
    }
  }

  // Check for compatible matrix multiply dimensions
  {
    const auto& dimL = shapeL.dim(shapeL.dim_size() - 1);
    const auto& dimR = shapeR.dim(shapeR.dim_size() - 2);
    if (dimL.has_dim_value() && dimR.has_dim_value() && dimL.dim_value() != dimR.dim_value()) {
      fail_shape_inference("Incompatible dimensions for matrix multiplication");
    }
  }

  ONNX_NAMESPACE::TensorShapeProto resultShape;

  // Now call out to generic multidimensional broadcasting for
  // the broadcastable prefixes.
  {
    ONNX_NAMESPACE::TensorShapeProto prefixShapeL, prefixShapeR;
    for (int i = 0; i < shapeL.dim_size() - 2; ++i) {
      *prefixShapeL.add_dim() = shapeL.dim(i);
    }
    for (int i = 0; i < shapeR.dim_size() - 2; ++i) {
      *prefixShapeR.add_dim() = shapeR.dim(i);
    }
    bidirectionalBroadcastShapeInference(prefixShapeL, prefixShapeR, resultShape);
  }

  // Back to matmul-specific. Add the trailing dimensions back in.
  {
    if (shape0.dim_size() != 1) {
      *resultShape.add_dim() = shapeL.dim(shapeL.dim_size() - 2);
    }
    if (shape1.dim_size() != 1) {
      *resultShape.add_dim() = shapeR.dim(shapeR.dim_size() - 1);
    }
  }

  *ctx.getOutputType(0)->mutable_tensor_type()->mutable_shape() = std::move(resultShape);
}

void QLinearMatMulShapeInference(ONNX_NAMESPACE::InferenceContext& ctx) {
  const auto* const a_type = ctx.getInputType(0);
  const auto* const b_type = ctx.getInputType(3);
  if (nullptr == a_type || nullptr == b_type || a_type->value_case() != ONNX_NAMESPACE::TypeProto::kTensorType ||
      b_type->value_case() != ONNX_NAMESPACE::TypeProto::kTensorType) {
    fail_type_inference("inputs are expected to have tensor type.");
  }

  const auto* const a_zero_point_type = ctx.getInputType(2);
  if (nullptr == a_zero_point_type ||
      a_zero_point_type->tensor_type().elem_type() != a_type->tensor_type().elem_type()) {
    fail_type_inference("input and zero_point pair is expected to have be same type.");
  }

  const auto* const b_zero_point_type = ctx.getInputType(5);
  if (nullptr == b_zero_point_type ||
      b_zero_point_type->tensor_type().elem_type() != b_type->tensor_type().elem_type()) {
    fail_type_inference("input and zero_point pair is expected to have same type.");
  }

  propagateElemTypeFromInputToOutput(ctx, 7, 0);

  MatMulShapeInference(ctx, 0, 3);
}

static void einsumShapeInference(ONNX_NAMESPACE::InferenceContext& ctx, std::string_view equation) {
  // Only accept letters for indices
  auto is_letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };

  const size_t num_inputs = ctx.getNumInputs();
  if (num_inputs < 1 || !hasNInputShapes(ctx, num_inputs)) {
    return;
  }
  ONNX_NAMESPACE::TensorShapeProto output_shape;
  const auto mid_index = equation.find("->");
  auto left_equation = equation.substr(0, mid_index);

  size_t num_operands = 0;
  size_t num_ellipsis = 0;
  size_t num_ellipsis_indices = 0;
  size_t first_ellipsis_operand = 0;

  // Parse the left-hand side
  std::map<char, int> label_maps;
  std::unordered_set<char> repeated_labels;
  ONNX_NAMESPACE::TensorShapeProto dims_value, ellipsis_dims_value;
  int num_labels = 0;
  bool ellipsis_flag = true;

  while (true) {
    const auto comma = left_equation.find(',');
    const auto term = left_equation.substr(0, comma);
    auto ellipsis_index = term.find("...");
    if (num_inputs <= num_operands) {
      fail_shape_inference("Number of input tensors does not match the operands in the equation.");
    }
    const auto& shape = ctx.getInputTypeOrFail(num_operands).tensor_type().shape();
    size_t rank = shape.dim_size();
    size_t ellipsis_dims = 0;

    size_t term_size = 0; // number of legal indices for the current term
    size_t num_illegal_char = 0; // number of illegal char before the current 'index' in the current term

    for (char index : term) {
      if (is_letter(index)) {
        term_size += 1;
      }
    }

    // Validate that term_size is compatible with rank before accessing dimensions
    if (ellipsis_index != std::string_view::npos) {
      // For ellipsis case, rank must be at least term_size
      if (rank < term_size) {
        fail_shape_inference(
            "Ellipsis represents incompatible dimensions for input ",
            num_operands,
            ". Rank ",
            rank,
            " is less than term size ",
            term_size,
            ".");
      }
      // Every occurrence of an ellipsis must cover the same number of dimensions.
      // This has to be validated before the loop below records or unifies the
      // ellipsis dimensions, so its indexing remains in bounds.
      if (num_ellipsis == 0) {
        num_ellipsis_indices = rank - term_size;
        first_ellipsis_operand = num_operands;
      } else if (num_ellipsis_indices != rank - term_size) {
        fail_shape_inference(
            "Ellipsis for input ",
            num_operands,
            " represents ",
            rank - term_size,
            " dimensions, but ellipsis for input ",
            first_ellipsis_operand,
            " represents ",
            num_ellipsis_indices,
            " dimensions.");
      }
      num_ellipsis++;
    } else {
      // For non-ellipsis case, rank must equal term_size
      if (rank != term_size) {
        fail_shape_inference(
            "Rank of input ", num_operands, " (", rank, ") does not match the equation indices (", term_size, ").");
      }
    }

    for (size_t index = 0; index < term.size();) {
      if (index == ellipsis_index) {
        // find ellipsis and record the dims represented by ellipsis
        ellipsis_dims = rank - term_size;
        if (ellipsis_flag) {
          ellipsis_flag = false;
          for (size_t i = 0; i < ellipsis_dims; i++) {
            *ellipsis_dims_value.add_dim() = shape.dim(static_cast<int>(index + i - num_illegal_char));
          }
        } else {
          for (size_t i = 0; i < ellipsis_dims; i++) {
            const auto shape_dim = shape.dim(static_cast<int>(index + i - num_illegal_char));
            auto* const current_dim = ellipsis_dims_value.mutable_dim(static_cast<int>(i));
            if (shape_dim.has_dim_value() && current_dim->has_dim_value() &&
                shape_dim.dim_value() > current_dim->dim_value() && current_dim->dim_value() == 1) {
              current_dim->set_dim_value(shape_dim.dim_value());
            }
          }
        }
        index += 3; // skip the ellipsis
        num_illegal_char += 3;
        continue;

      } else if (!is_letter(term[index])) {
        fail_shape_inference(
            "Einsum equation has an unsupported character '",
            term[index],
            "' in the term for input ",
            num_operands,
            ". Only letters and one ellipsis are allowed.");
      }

      const auto inserted = label_maps.emplace(term[index], num_labels).second;
      if (inserted) {
        *dims_value.add_dim() = shape.dim(static_cast<int>(index + ellipsis_dims - num_illegal_char));
        ++num_labels;
      } else {
        repeated_labels.insert(term[index]);
      }
      ++index;
    }

    num_operands++;
    if (comma == std::string_view::npos)
      break;
    // Keep empty terms, including a trailing scalar operand.
    left_equation.remove_prefix(comma + 1);
  }

  if (num_inputs != num_operands) {
    fail_shape_inference("Number of input tensors does not match the operands in the equation.");
  }

  // Parse the provided right-hand side
  if (mid_index != std::string_view::npos) {
    const auto right_equation = equation.substr(mid_index + 2);
    auto right_ellipsis_index = right_equation.find("...");

    for (size_t index = 0; index < right_equation.size();) {
      // If there's an ellipsis, add its corresponding dimensions
      if (index == right_ellipsis_index) {
        for (size_t i = 0; i < num_ellipsis_indices; i++) {
          *output_shape.add_dim() = ellipsis_dims_value.dim(static_cast<int>(i));
        }
        index += 3; // skip the ellipsis
        continue;
      }

      if (is_letter(right_equation[index])) {
        auto it = label_maps.find(right_equation[index]);
        if (it == label_maps.end()) {
          fail_shape_inference("Equation output contains a label missing from the inputs");
        }
        *output_shape.add_dim() = dims_value.dim(it->second);
      }
      ++index;
    }
  } else { // Infer the dimension for right-hand side
    // If there's an ellipsis, add its corresponding dimensions
    for (size_t i = 0; i < num_ellipsis_indices; i++) {
      *output_shape.add_dim() = ellipsis_dims_value.dim(static_cast<int>(i));
    }
    // If no explicit output was given, generate an implicit output by ordering all the
    // labels in alphabetic order (by ASCII value consistent with numpy, so Z < a).
    // Exclude any labels that occurred more than once, as these cancel out.
    for (const auto& [label, dim_idx] : label_maps) {
      if (!repeated_labels.contains(label)) {
        *output_shape.add_dim() = dims_value.dim(dim_idx);
      }
    }
  }

  updateOutputShape(ctx, 0, output_shape);
}

std::function<void(OpSchema&)> EinsumOpGenerator(std::vector<std::string> allowed_types) {
  return [allowed_types = std::move(allowed_types)](OpSchema& schema) {
    schema.SetDoc(kDoc_Einsum_ver12)
        .Attr("equation", "Einsum expression string.", AttributeProto::STRING)
        .Input(0, "Inputs", "Operands", "T", OpSchema::Variadic, true, 1, OpSchema::Differentiable)
        .Output(0, "Output", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", allowed_types, "Constrain input and output types to all numerical tensor types.")
        .TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
          // Type inference
          propagateElemTypeFromInputToOutput(ctx, 0, 0);
          std::string equation = getAttribute(ctx, "equation", "");
          if (equation.empty()) {
            return;
          }

          equation.erase(std::remove(equation.begin(), equation.end(), ' '),
                         equation.end()); // Remove space char
          einsumShapeInference(ctx, equation);
        });
  };
}

std::function<void(OpSchema&)> CosineSumWindowOpDocGenerator(const char* name) {
  return [=](OpSchema& schema) {
    std::string doc;
    POPULATE_OP_DOC_STR(
        doc = R"DOC(
Generates a {name} window as described in the paper https://ieeexplore.ieee.org/document/1455106.
)DOC";
        ReplaceAll(doc, "{name}", name););

    schema.SetDoc(doc);
    schema.Attr(
        "output_datatype",
        "The data type of the output tensor. "
        "Strictly must be one of the values from DataType enum in TensorProto whose values correspond to T2. "
        "The default value is 1 = FLOAT. ",
        AttributeProto::INT,
        static_cast<int64_t>(TensorProto_DataType_FLOAT));
    schema.Attr(
        "periodic",
        "If 1, returns a periodic window of length size, equivalent to the first size elements of a symmetric window "
        "of length size + 1. If 0, returns a symmetric window of length size. The default value is 1.",
        AttributeProto::INT,
        static_cast<int64_t>(1));
    schema.Input(
        0,
        "size",
        "A scalar value indicating the length of the window.",
        "T1",
        OpSchema::Single,
        true,
        1,
        OpSchema::NonDifferentiable);
    std::string output_doc("A {name} window with length: size. The output has the shape: [size].");
    ReplaceAll(output_doc, "{name}", name);
    schema.Output(0, "output", output_doc, "T2", OpSchema::Single, true, 1, OpSchema::NonDifferentiable);
    schema.TypeAndShapeInferenceFunction([](ONNX_NAMESPACE::InferenceContext& ctx) {
      // Update the output data type to the output_datatype
      auto output_datatype = getAttribute(ctx, "output_datatype", static_cast<int64_t>(TensorProto_DataType_FLOAT));
      updateOutputElemType(ctx, 0, narrow<int32_t>(output_datatype));

      if (!hasInputShape(ctx, 0)) {
        // If no shape is available for the input, skip shape inference.
        return;
      }

      const auto* const size = ctx.getInputData(0);
      if (size == nullptr) {
        // Size is not available, so return early
        return;
      }

      if (size->dims_size() != 0) {
        fail_shape_inference("size input must be a scalar.");
      }

      auto size_value = defs::math::utils::GetScalarValueFromTensor<int64_t>(size);
      if (size_value <= 0) {
        fail_shape_inference("size input must be greater than 0.");
      }

      ONNX_NAMESPACE::TensorShapeProto result_shape;
      result_shape.add_dim()->set_dim_value(size_value);
      updateOutputShape(ctx, 0, result_shape);
    });
  };
}

std::function<void(OpSchema&)> STFTOpGenerator(bool allow_rank2) {
  return [allow_rank2](OpSchema& schema) {
    std::string signal_description = "Input tensor representing a real or complex valued signal. ";
    signal_description += allow_rank2
        ? "For real input, the following shapes are expected: [batch_size][signal_length] or [batch_size][signal_length][1]. "
        : "For real input, the following shape is expected: [batch_size][signal_length][1]. ";
    signal_description +=
        "For complex input, the following shape is expected: [batch_size][signal_length][2], where "
        "[batch_size][signal_length][0] represents the real component and [batch_size][signal_length][1] represents the imaginary component of the signal. ";
    signal_description += allow_rank2
        ? "Real-valued signals may have rank 2 or 3; complex-valued signals must have rank 3."
        : "The tensor is expected to have rank 3.";
    schema.SetDoc(kDoc_STFT_ver17)
        .Attr(
            "onesided",
            "If onesided is 1, only values for w in [0, 1, 2, ..., floor(n_fft/2) + 1] are returned because "
            "the real-to-complex Fourier transform satisfies the conjugate symmetry, i.e., X[m, w] = X[m, n_fft-w]*. "
            "Note if the input or window tensors are complex, then onesided output is not possible. "
            "Enabling onesided with real inputs performs a Real-valued fast Fourier transform (RFFT). "
            "When invoked with real or complex valued input, the default value is 1. "
            "Values can be 0 or 1.",
            AttributeProto::INT,
            static_cast<int64_t>(1))
        .Input(0, "signal", signal_description, "T1", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Input(
            1,
            "frame_step",
            "A scalar representing the number of samples to step between successive DFTs.",
            "T2",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            2,
            "window",
            "An optional 1-D tensor representing the window function to be applied to each frame of the signal before computing the DFT. "
            "The length of the window (window.shape[0]) determines the frame length when `frame_length` is not specified. "
            "If both `window` and `frame_length` are provided, the length of the `window` must equal `frame_length`. "
            "When omitted, a rectangular (all-ones) window of length `frame_length` is used.",
            "T1",
            OpSchema::Optional,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            3,
            "frame_length",
            "An optional scalar representing the length of each frame (i.e., the DFT size). "
            "When omitted and `window` is provided, `frame_length` is inferred from `window.shape[0]`. "
            "When both `window` and `frame_length` are omitted, `frame_length` defaults to `signal_length`. "
            "If both `frame_length` and `window` are provided, the length of the `window` must equal `frame_length`.",
            "T2",
            OpSchema::Optional,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(
            0,
            "output",
            "The Short-time Fourier Transform of the signal. "
            "The number of frames in the output is `frames = floor((signal_length - frame_length) / frame_step) + 1`. "
            "If onesided is 1, the output has the shape: [batch_size][frames][dft_unique_bins][2], where dft_unique_bins is frame_length // 2 + 1 (the unique components of the DFT). "
            "If onesided is 0, the output has the shape: [batch_size][frames][frame_length][2], where frame_length is the length of the DFT. "
            "The last dimension of size 2 represents the real and imaginary parts of each complex value.",
            "T1",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .TypeConstraint(
            "T1",
            {types::Float, types::Float16, types::Double, types::BFloat16},
            "Constrain signal and output to float tensors.")
        .TypeConstraint("T2", {types::Int32, types::Int64}, "Constrain scalar length types to int64_t.")
        .TypeAndShapeInferenceFunction([allow_rank2](ONNX_NAMESPACE::InferenceContext& ctx) {
          propagateElemTypeFromInputToOutput(ctx, 0, 0);
          if (!hasInputShape(ctx, 0)) {
            return;
          }

          const auto& input_shape = getInputShape(ctx, 0);
          if (input_shape.dim_size() != 3 && !(allow_rank2 && input_shape.dim_size() == 2)) {
            fail_shape_inference("Input 0 (signal) must have rank ", allow_rank2 ? "2 or 3." : "3.");
          }

          const int64_t onesided = getAttribute(ctx, "onesided", 1);
          if (onesided != 0 && onesided != 1) {
            fail_shape_inference("Attribute onesided must be 0 or 1.");
          }
          if (input_shape.dim_size() == 3) {
            const auto& complex_dim = input_shape.dim(2);
            if (complex_dim.has_dim_value() && complex_dim.dim_value() != 1 && complex_dim.dim_value() != 2) {
              fail_shape_inference("The last dimension of signal must have size 1 (real) or 2 (complex).");
            }
            if (onesided == 1 && complex_dim.has_dim_value() && complex_dim.dim_value() != 1) {
              fail_shape_inference("One-sided STFT requires real input (signal's last dimension must be 1).");
            }
          }

          const auto& signal_dim = input_shape.dim(1);
          const int64_t signal_size = signal_dim.has_dim_value() ? signal_dim.dim_value() : -1;

          // Preserve compatibility with existing models that use a single-element vector.
          if (hasInputShape(ctx, 1)) {
            const auto& frame_step_shape = getInputShape(ctx, 1);
            if (frame_step_shape.dim_size() > 1 ||
                (frame_step_shape.dim_size() == 1 && frame_step_shape.dim(0).has_dim_value() &&
                 frame_step_shape.dim(0).dim_value() != 1)) {
              fail_shape_inference("Input 1 (frame_step) must be a scalar or a single-element vector.");
            }
          }

          const auto* frame_step = ctx.getInputData(1);
          int64_t frame_step_value = -1;
          if (frame_step != nullptr) {
            if (frame_step->dims_size() > 1 || (frame_step->dims_size() == 1 && frame_step->dims(0) != 1)) {
              fail_shape_inference("Input 1 (frame_step) must be a scalar or a single-element vector.");
            }
            frame_step_value = GetScalarValueFromTensor<int64_t>(frame_step);
            if (frame_step_value <= 0) {
              fail_shape_inference("frame_step must be greater than 0.");
            }
          }

          const bool has_window = ctx.hasInput(2);
          const auto* window_shape = has_window ? getOptionalInputShape(ctx, 2) : nullptr;
          int64_t window_length = -1;
          if (window_shape != nullptr) {
            if (window_shape->dim_size() != 1) {
              fail_shape_inference("Input 2 (window) must have rank 1.");
            }
            if (window_shape->dim(0).has_dim_value()) {
              window_length = window_shape->dim(0).dim_value();
              if (window_length <= 0) {
                fail_shape_inference("window must have a positive length.");
              }
            }
          }

          const bool has_frame_length = ctx.hasInput(3);
          if (has_frame_length && hasInputShape(ctx, 3) && getInputShape(ctx, 3).dim_size() != 0) {
            fail_shape_inference("Input 3 (frame_length) must be a scalar.");
          }

          const auto* frame_length = has_frame_length ? ctx.getInputData(3) : nullptr;
          int64_t frame_length_value = -1;
          if (frame_length != nullptr) {
            if (frame_length->dims_size() != 0) {
              fail_shape_inference("Input 3 (frame_length) must be a scalar.");
            }
            frame_length_value = GetScalarValueFromTensor<int64_t>(frame_length);
            if (frame_length_value <= 0) {
              fail_shape_inference("frame_length must be greater than 0.");
            }
            if (window_length >= 0 && window_length != frame_length_value) {
              fail_type_inference(
                  "If STFT has both a window input and frame_length specified, the dimension of the window "
                  "must match the frame_length specified.");
            }
          }

          const bool frame_length_defaults_to_signal = !has_window && !has_frame_length;
          int64_t dft_size = frame_length_value;
          if (dft_size < 0 && window_length >= 0) {
            dft_size = window_length;
          } else if (dft_size < 0 && frame_length_defaults_to_signal) {
            dft_size = signal_size;
          }

          // The output has the following shape: [batch_size][frames][dft_unique_bins][2]
          ONNX_NAMESPACE::TensorShapeProto result_shape_proto;
          *result_shape_proto.add_dim() = input_shape.dim(0);

          if (frame_length_defaults_to_signal) {
            result_shape_proto.add_dim()->set_dim_value(1);
          } else if (frame_step_value > 0 && signal_size >= dft_size && dft_size > 0) {
            result_shape_proto.add_dim()->set_dim_value(((signal_size - dft_size) / frame_step_value) + 1);
          } else {
            result_shape_proto.add_dim();
          }

          if (dft_size > 0) {
            result_shape_proto.add_dim()->set_dim_value(onesided == 1 ? ((dft_size / 2) + 1) : dft_size);
          } else {
            result_shape_proto.add_dim();
          }
          result_shape_proto.add_dim()->set_dim_value(2);
          updateOutputShape(ctx, 0, result_shape_proto);
        });
  };
}

} // namespace ONNX_NAMESPACE::defs::math::utils
