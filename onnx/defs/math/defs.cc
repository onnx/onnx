// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <limits>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx/common/assertions.h"
#include "onnx/defs/doc_strings.h"
#include "onnx/defs/function.h"
#include "onnx/defs/math/utils.h"
#include "onnx/defs/printer.h"
#include "onnx/defs/schema.h"
#include "onnx/defs/type_builders.h"

namespace ONNX_NAMESPACE {

static void MathOpDataPropagator(DataPropagationContext& ctx, std::string_view op_type) {
  const auto* const input_0 = ctx.getInputData(0);
  const auto* const input_1 = ctx.getInputData(1);
  if (input_0 == nullptr || input_1 == nullptr) {
    return;
  }
  int size_0 = input_0->dim_size();
  int size_1 = input_1->dim_size();
  // Fails to broadcast if the ranks are different and no any rank is 1
  if (size_0 != size_1 && size_0 != 1 && size_1 != 1) {
    fail_shape_inference("Invalid rank for ", op_type, " broadcasting: (", size_0, ") vs (", size_1, ").");
  }
  TensorShapeProto tsp;
  int size_out = size_0 == 1 ? size_1 : size_0;
  for (int i = 0; i < size_out; ++i) {
    const auto& input_dim_0 = input_0->dim(size_0 == 1 ? 0 : i);
    const auto& input_dim_1 = input_1->dim(size_1 == 1 ? 0 : i);
    if (input_dim_0.has_dim_value() && input_dim_1.has_dim_value()) {
      tsp.mutable_dim()->Add()->set_dim_value(
          defs::math::utils::MathOpTwoIntegers(op_type, input_dim_0.dim_value(), input_dim_1.dim_value()));
    } else {
      // Cannot compute the value; simply add an empty dim without value and param
      tsp.mutable_dim()->Add();
    }
  }
  ctx.addOutputData(0, std::move(tsp));
}

static std::function<void(OpSchema&)> MathDocGenerator(const char* name) {
  return [=](OpSchema& schema) {
    std::string doc;
    if (std::string(name) == "division") {
      POPULATE_OP_DOC_STR(
          doc = R"DOC(
Performs element-wise binary {name} (with Numpy-style broadcasting support).

{broadcast_doc}

For integer inputs, the result is computed using truncating division (rounding toward zero). For example, `-11 / 3` yields `-3`.
(Opset 14 change): Extend supported types to include uint8, int8, uint16, and int16.
)DOC";
          ReplaceAll(doc, "{name}", name);
          ReplaceAll(doc, "{broadcast_doc}", GenerateBroadcastingDocMul().c_str()););
    } else {
      POPULATE_OP_DOC_STR(
          doc = R"DOC(
Performs element-wise binary {name} (with Numpy-style broadcasting support).

{broadcast_doc}

(Opset 14 change): Extend supported types to include uint8, int8, uint16, and int16.
)DOC";
          ReplaceAll(doc, "{name}", name);
          ReplaceAll(doc, "{broadcast_doc}", GenerateBroadcastingDocMul().c_str()););
    }
    schema.SetDoc(doc);
    schema.Input(0, "A", "First operand.", "T", OpSchema::Single, true, 1, OpSchema::Differentiable);
    schema.Input(1, "B", "Second operand.", "T", OpSchema::Single, true, 1, OpSchema::Differentiable);
    schema.Output(
        0,
        "C",
        "Result, has same element type as two inputs",
        "T",
        OpSchema::Single,
        true,
        1,
        OpSchema::Differentiable);
    schema.TypeConstraint(
        "T", OpSchema::all_numeric_types_ir4(), "Constrain input and output types to all numeric tensors.");
    schema.TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
      propagateElemTypeFromInputToOutput(ctx, 0, 0);
      if (hasNInputShapes(ctx, 2))
        bidirectionalBroadcastShapeInference(
            ctx.getInputTypeOrFail(0).tensor_type().shape(),
            ctx.getInputTypeOrFail(1).tensor_type().shape(),
            *ctx.getOutputType(0)->mutable_tensor_type()->mutable_shape());
    });
  };
}

ONNX_OPERATOR_SET_SCHEMA(
    Add,
    14,
    OpSchema().FillUsing(MathDocGenerator("addition")).PartialDataPropagationFunction([](DataPropagationContext& ctx) {
      MathOpDataPropagator(ctx, "Add");
    }));

ONNX_OPERATOR_SET_SCHEMA(
    Sub,
    14,
    OpSchema()
        .FillUsing(MathDocGenerator("subtraction"))
        .PartialDataPropagationFunction([](DataPropagationContext& ctx) { MathOpDataPropagator(ctx, "Sub"); }));

ONNX_OPERATOR_SET_SCHEMA(
    Mod,
    28,
    OpSchema()
        .SetDoc(kDoc_Mod_ver28)
        .Attr(
            "fmod",
            "Whether the operator should use floor (0) or truncation (1) to calculate the quotient.",
            AttributeProto::INT,
            static_cast<int64_t>(0))
        .Input(0, "A", "Dividend tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Input(1, "B", "Divisor tensor", "T", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Output(0, "C", "Remainder tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_numeric_types_ir4(), "Constrain input and output types to numeric tensors.")
        .TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
          propagateElemTypeFromInputToOutput(ctx, 0, 0);
          if (hasNInputShapes(ctx, 2))
            bidirectionalBroadcastShapeInference(
                ctx.getInputTypeOrFail(0).tensor_type().shape(),
                ctx.getInputTypeOrFail(1).tensor_type().shape(),
                *ctx.getOutputType(0)->mutable_tensor_type()->mutable_shape());
        }));

ONNX_OPERATOR_SET_SCHEMA(
    Mul,
    14,
    OpSchema()
        .FillUsing(MathDocGenerator("multiplication"))
        .PartialDataPropagationFunction([](DataPropagationContext& ctx) { MathOpDataPropagator(ctx, "Mul"); }));

ONNX_OPERATOR_SET_SCHEMA(Div, 14, OpSchema().FillUsing(MathDocGenerator("division")));

ONNX_OPERATOR_SET_SCHEMA(
    Neg,
    13,
    OpSchema()
        .SetDoc(kDoc_Neg_ver6)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float,
             types::Int32,
             types::Int8,
             types::Int16,
             types::Int64,
             types::Float16,
             types::Double,
             types::BFloat16},
            "Constrain input and output types to signed numeric tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    Abs,
    13,
    OpSchema()
        .SetDoc(kDoc_Abs_ver13)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            OpSchema::all_numeric_types_ir4(),
            "Constrain input and output types to all numeric tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    Reciprocal,
    13,
    OpSchema()
        .SetDoc(kDoc_Reciprocal_ver6)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    Floor,
    13,
    OpSchema()
        .SetDoc(kDoc_Floor_ver13)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    Ceil,
    13,
    OpSchema()
        .SetDoc(kDoc_Ceil_ver13)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    Sqrt,
    13,
    OpSchema()
        .SetDoc(kDoc_Sqrt_ver6)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    Relu,
    14,
    OpSchema()
        .SetDoc(kDoc_Relu_ver6)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float,
             types::Int32,
             types::Int8,
             types::Int16,
             types::Int64,
             types::Float16,
             types::Double,
             types::BFloat16},
            "Constrain input and output types to signed numeric tensors.")
        .FunctionBody(
            R"ONNX(
          {
            Zero = Constant <value = float {0.0}>()
            ZeroCast = CastLike (Zero, X)
            Y = Max (X, ZeroCast)
          }
        )ONNX",
            18)
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    LeakyRelu,
    16,
    OpSchema()
        .Attr("alpha", "Coefficient of leakage.", AttributeProto::FLOAT, 0.01f)
        .SetDoc(kDoc_LeakyRelu_ver1)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::BFloat16, types::Float16, types::Float, types::Double},
            "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput)
        .FunctionBody(R"ONNX(
          {
            Alpha = Constant <value_float: float = @alpha>()
            AlphaCast = CastLike (Alpha, X)
            Zero = Constant <value = float {0.0}>()
            ZeroCast = CastLike(Zero, X)
            XLessThanZero = Less(X, ZeroCast)
            AlphaMulX = Mul (AlphaCast, X)
            Y = Where (XLessThanZero, AlphaMulX, X)
          }
        )ONNX"));

ONNX_OPERATOR_SET_SCHEMA(
    ThresholdedRelu,
    22,
    OpSchema()
        .SetDoc(kDoc_ThresholdedRelu_ver10)
        .Attr("alpha", "Threshold value", AttributeProto::FLOAT, 1.0f)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput)
        .FunctionBody(
            R"ONNX(
          {
            Alpha = Constant <value_float: float = @alpha>()
            AlphaCast = CastLike (Alpha, X)
            Zero = Constant <value = float {0.0}>()
            ZeroCast = CastLike (Zero, X)
            AlphaLessThanX = Less(AlphaCast, X)
            Y = Where(AlphaLessThanX, X, ZeroCast)
          }
        )ONNX",
            18));

ONNX_OPERATOR_SET_SCHEMA(
    Selu,
    22,
    OpSchema()
        .Attr(
            "alpha",
            "Coefficient of SELU default to 1.67326319217681884765625 "
            "(i.e., float32 approximation of 1.6732632423543772848170429916717).",
            AttributeProto::FLOAT,
            1.67326319217681884765625f)
        .Attr(
            "gamma",
            "Coefficient of SELU default to 1.05070102214813232421875 "
            "(i.e., float32 approximation of 1.0507009873554804934193349852946).",
            AttributeProto::FLOAT,
            1.05070102214813232421875f)
        .SetDoc(kDoc_Selu_ver6)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput)
        .FunctionBody(
            R"ONNX(
          {
            Alpha = Constant <value_float: float = @alpha>()
            AlphaCast = CastLike (Alpha, X)
            Gamma = Constant <value_float: float = @gamma>()
            GammaCast = CastLike (Gamma, X)
            Zero = Constant <value = float {0.0}>()
            ZeroCast = CastLike (Zero, X)
            ExpX = Exp (X)
            AlphaMulExpX = Mul(AlphaCast, ExpX)
            AlphaMulExpXSubAlpha = Sub (AlphaMulExpX, AlphaCast)
            Neg = Mul (GammaCast, AlphaMulExpXSubAlpha)
            Pos = Mul (GammaCast, X)
            XLessThanZero = Less (X, ZeroCast)
            Y = Where(XLessThanZero, Neg, Pos)
          }
        )ONNX",
            18));

ONNX_OPERATOR_SET_SCHEMA(
    Elu,
    22,
    OpSchema()
        .Attr("alpha", "Coefficient of ELU.", AttributeProto::FLOAT, 1.0f)
        .SetDoc(kDoc_Elu_ver6)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput)
        .FunctionBody(
            R"ONNX(
          {
            Alpha = Constant <value_float: float = @alpha>()
            AlphaCast = CastLike (Alpha, X)
            Zero = Constant <value = float {0.0}>()
            ZeroCast = CastLike (Zero, X)
            One = Constant <value = float {1.0}>()
            OneCast = CastLike (One, X)
            XLessThanZero = Less (X, ZeroCast)
            ExpX = Exp (X)
            ExpXSubOne = Sub (ExpX, OneCast)
            AlphaMulExpXSubOne = Mul (AlphaCast, ExpXSubOne)
            Y = Where(XLessThanZero, AlphaMulExpXSubOne, X)
          }
        )ONNX",
            18));

ONNX_OPERATOR_SET_SCHEMA(
    Mish,
    22,
    OpSchema()
        .SetDoc(kDoc_mish_ver18)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input X and output types to float tensors.")
        .FunctionBody(R"ONNX(
          {
            Softplus_X = Softplus (X)
            TanHSoftplusX = Tanh (Softplus_X)
            Y = Mul (X, TanHSoftplusX)
           }
        )ONNX")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    Celu,
    28,
    OpSchema()
        .SetDoc(kDoc_celu_ver28)
        .Attr(
            "alpha",
            "The Alpha value in Celu formula which control the shape of "
            "the unit. The default value is 1.0.",
            AttributeProto::FLOAT,
            1.0f)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .SetNodeDeterminism(OpSchema::NodeDeterminism::Deterministic)
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput)
        .FunctionBody(
            R"ONNX(
          {
            Alpha = Constant <value_float: float = @alpha>()
            AlphaCast = CastLike (Alpha, X)
            XScaled = Div (X, AlphaCast)
            EluResult = Elu <alpha = 1.0> (XScaled)
            Y = Mul (AlphaCast, EluResult)
          }
        )ONNX"));

static constexpr const char* gelu_default_approx = "none";

static bool BuildContextDependentFunctionBodyGelu(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto) {
  const auto* const approx_attr_proto = ctx.getAttribute("approximate");
  std::string approximate =
      approx_attr_proto != nullptr && approx_attr_proto->has_s() ? approx_attr_proto->s() : gelu_default_approx;
  FunctionBuilder builder(functionProto);

  if (approximate == "tanh") {
    builder.Add(R"(
              Half = Constant <value = float {0.5}>()
              HalfCast = CastLike (Half, X)
              One = Constant <value = float {1.0}>()
              OneCast = CastLike (One, X)
              TwoOverPi = Constant <value = float {0.63661977236}>()
              TwoOverPiCast = CastLike (TwoOverPi, X)
              C0 = Constant <value = float {0.044715}>()
              C0Cast = CastLike (C0, X)
              SqrtTwoOverPi = Sqrt (TwoOverPiCast)
              Three = Constant <value = float {3.0}>()
              ThreeCast = CastLike (Three, X)
              XCubed = Pow (X, ThreeCast)
              XCubedC0 = Mul (C0Cast, XCubed)
              XC0XCubed = Sum (X, XCubedC0)
              TanhInput = Mul (SqrtTwoOverPi, XC0XCubed)
              ErfApprox = Tanh (TanhInput)
              PhiApprox = Sum (OneCast, ErfApprox)
              MultX = Mul (HalfCast, X)
              Y = Mul (MultX, PhiApprox)
              )");
  } else {
    builder.Add(R"(
              Half = Constant <value = float {0.5}>()
              HalfCast = CastLike (Half, X)
              One = Constant <value = float {1.0}>()
              OneCast = CastLike (One, X)
              Two = Constant <value = float {2.0}>()
              TwoCast = CastLike (Two, X)
              SqrtTwo = Sqrt (TwoCast)
              XSqrt = Div (X, SqrtTwo)
              ErfXSqrt = Erf(XSqrt)
              Phi = Sum (OneCast, ErfXSqrt)
              MultX = Mul (HalfCast, X)
              Y = Mul (MultX, Phi)
              )");
  }
  schema.BuildFunction(functionProto);
  return true;
}

ONNX_OPERATOR_SET_SCHEMA(
    Gelu,
    20,
    OpSchema()
        .SetDoc(kDoc_gelu_ver20)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Attr(
            "approximate",
            "Gelu approximation algorithm: `\"tanh\"`, `\"none\"`(default)."
            "`\"none\"`: do not use approximation."
            "`\"tanh\"`: use tanh approximation.",
            AttributeProto::STRING,
            gelu_default_approx)
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input and output types to float tensors.")
        .SetNodeDeterminism(OpSchema::NodeDeterminism::Deterministic)
        .SetContextDependentFunctionBodyBuilder(BuildContextDependentFunctionBodyGelu)
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    Swish,
    24,
    OpSchema()
        .Attr("alpha", "Coefficient to multiply with input before sigmoid.", AttributeProto::FLOAT, 1.0f)
        .SetDoc(kDoc_Swish_ver24)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::BFloat16, types::Double},
            "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput)
        .FunctionBody(
            R"ONNX(
            {
                Alpha = Constant <value_float: float = @alpha>()
                AlphaCast = CastLike (Alpha, X)
                AlphaMulX = Mul (AlphaCast, X)
                SigmoidAlphaMulX = Sigmoid(AlphaMulX)
                Y = Mul (X, SigmoidAlphaMulX)
            }
            )ONNX"));

// Shared by the two-input gated activations (SwiGLU, GeGLU), which have an
// identical gate/value shape contract.
static void GatedActivationShapeInference(InferenceContext& ctx) {
  propagateElemTypeFromInputToOutput(ctx, 0, 0);
  if (!hasNInputShapes(ctx, 2)) {
    return;
  }
  // A and B must have identical shapes: no broadcasting, no rank expansion, no
  // size-1 stretching. Seed the output with A's shape and merge B into it, which
  // fails on any rank mismatch or conflicting static dimension while merging
  // symbolic/unknown dimensions toward the more-specified one.
  auto* output_type = ctx.getOutputType(0)->mutable_tensor_type();
  *output_type->mutable_shape() = ctx.getInputTypeOrFail(0).tensor_type().shape();
  mergeInShapeInfo(ctx.getInputTypeOrFail(1).tensor_type(), *output_type);
}

ONNX_OPERATOR_SET_SCHEMA(
    SwiGLU,
    28,
    OpSchema()
        .SetDoc(kDoc_SwiGLU_ver28)
        .Attr(
            "alpha",
            "Coefficient that scales the gate input inside the sigmoid of the Swish activation. "
            "The default value is 1.0.",
            AttributeProto::FLOAT,
            1.0f)
        .Input(0, "A", "Gate input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Input(1, "B", "Linear (value) input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .SetNodeDeterminism(OpSchema::NodeDeterminism::Deterministic)
        .TypeAndShapeInferenceFunction(GatedActivationShapeInference)
        .FunctionBody(
            R"ONNX(
          {
            SwishGate = Swish <alpha : float = @alpha> (A)
            Y = Mul (SwishGate, B)
          }
        )ONNX"));

static std::string GetGeGLUApproximate(const AttributeProto* approx_attr_proto) {
  return approx_attr_proto != nullptr && approx_attr_proto->has_s() ? approx_attr_proto->s() : gelu_default_approx;
}

static void GeGLUShapeInference(InferenceContext& ctx) {
  const std::string approximate = GetGeGLUApproximate(ctx.getAttribute("approximate"));
  if (approximate != "none" && approximate != "tanh") {
    fail_shape_inference("GeGLU: 'approximate' must be \"none\" or \"tanh\", got \"", approximate, "\".");
  }
  GatedActivationShapeInference(ctx);
}

// Gelu's body computes in T. In float16 its 1 + Erf(A / sqrt(2)) term loses
// nearly all precision for negative A (about 8% error at A = -3, zero below
// about -4), so float16 and bfloat16 inputs are computed in float32 here.
static bool BuildContextDependentFunctionBodyGeGLU(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto) {
  const auto* const tp = ctx.getInputType(0);
  if ((tp == nullptr) || (!tp->has_tensor_type())) {
    return false;
  }
  const int64_t T = tp->tensor_type().elem_type();

  FunctionBuilder builder(functionProto);
  if (T == TensorProto_DataType_FLOAT16 || T == TensorProto_DataType_BFLOAT16) {
    const int64_t U = TensorProto_DataType_FLOAT;
    builder.Add("A32 = Cast (A)", "to", U)
        .Add("B32 = Cast (B)", "to", U)
        .Add("GeluGate = Gelu <approximate: string = @approximate> (A32)")
        .Add("Y32 = Mul (GeluGate, B32)")
        .Add("Y = Cast (Y32)", "to", T);
  } else {
    builder.Add("GeluGate = Gelu <approximate: string = @approximate> (A)").Add("Y = Mul (GeluGate, B)");
  }
  schema.BuildFunction(functionProto);
  return true;
}

ONNX_OPERATOR_SET_SCHEMA(
    GeGLU,
    29,
    OpSchema()
        .SetDoc(kDoc_GeGLU_ver29)
        .Attr(
            "approximate",
            "Gelu approximation algorithm used for the gate: `\"none\"` (default) or `\"tanh\"`. "
            "Any other value is invalid.",
            AttributeProto::STRING,
            gelu_default_approx)
        .Input(0, "A", "Gate input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Input(1, "B", "Linear (value) input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .SetNodeDeterminism(OpSchema::NodeDeterminism::Deterministic)
        .TypeAndShapeInferenceFunction(GeGLUShapeInference)
        .SetContextDependentFunctionBodyBuilder(BuildContextDependentFunctionBodyGeGLU));

ONNX_OPERATOR_SET_SCHEMA(
    Exp,
    13,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Exp_ver6,
            "The exponential of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Log,
    13,
    OpSchema()
        .SetDoc(kDoc_Log_ver6)
        .Input(0, "input", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(
            0,
            "output",
            "The natural log of the input tensor computed "
            "element-wise",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

static constexpr const char* kDoc_Expm1_ver29 = R"DOC(
Computes `exp(x) - 1` element-wise, where `exp` is the exponential to base `e`.
The input may have any shape, including a scalar or an empty tensor. The output
has the same shape and element type as the input.

For finite nonzero `x`, the output is a floating-point approximation of the
real-valued function `exp(x) - 1` at the exact value represented by `x`.
The computation must preserve nonzero results representable in the output type
when an intermediate floating-point `exp(x)` would round to `1`. For example,
a FLOAT input `1e-8` produces a result approximately equal to `1e-8`, rather
than zero.

Special values are defined element-wise as follows:

| Input `x` | Output `y` |
| --- | --- |
| Positive zero | Positive zero |
| Negative zero | Negative zero |
| Negative infinity | `-1` |
| Positive infinity | Positive infinity |
| NaN | NaN |

The sign and payload of an output NaN are unspecified. Finite positive inputs
whose results overflow the output type produce positive infinity.

)DOC";

ONNX_OPERATOR_SET_SCHEMA(
    Expm1,
    29,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Expm1_ver29,
            "The exponential of the input minus one, computed element-wise")));

static constexpr const char* kDoc_Log1p_ver29 = R"DOC(
Computes `y = ln(1 + x)` element-wise, where `ln` is the natural logarithm.
The output has the same shape and element type as the input, including for
scalar and empty inputs.

For finite `x > -1`, the result is a floating-point approximation of `ln(1 + x)`,
with `1 + x` evaluated as an exact real sum. Small nonzero results representable
in the output type must be preserved even when floating-point addition would
round `1 + x` to `1`. For example, a FLOAT input of `1e-8` produces approximately
`1e-8`.

Special values are defined element-wise as follows:

| Input `x` | Output `y` |
| --- | --- |
| Positive zero | Positive zero |
| Negative zero | Negative zero |
| `-1` | Negative infinity |
| Finite `x < -1` | NaN |
| Negative infinity | NaN |
| Positive infinity | Positive infinity |
| NaN | NaN |

The sign and payload of an output NaN are unspecified.
)DOC";

ONNX_OPERATOR_SET_SCHEMA(
    Log1p,
    29,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Log1p_ver29,
            "The natural logarithm of one plus the input, computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Tanh,
    13,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Tanh_ver6,
            "The hyperbolic tangent values of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Pow,
    15,
    OpSchema()
        .SetDoc(GET_OP_DOC_STR(std::string(kDoc_Pow_ver13) + GenerateBroadcastingDocMul()))
        .Input(0, "X", "First operand, base of the exponent.", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Input(
            1,
            "Y",
            "Second operand, power of the exponent.",
            "T1",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Output(0, "Z", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Int32, types::Int64, types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input X and output types to float/int tensors.")
        .TypeConstraint(
            "T1",
            {types::UInt8,
             types::UInt16,
             types::UInt32,
             types::UInt64,
             types::Int8,
             types::Int16,
             types::Int32,
             types::Int64,
             types::Float16,
             types::Float,
             types::Double,
             types::BFloat16},
            "Constrain input Y types to float/int tensors.")
        .TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
          propagateElemTypeFromInputToOutput(ctx, 0, 0);
          if (hasNInputShapes(ctx, 2))
            bidirectionalBroadcastShapeInference(
                ctx.getInputTypeOrFail(0).tensor_type().shape(),
                ctx.getInputTypeOrFail(1).tensor_type().shape(),
                *ctx.getOutputType(0)->mutable_tensor_type()->mutable_shape());
        }));

ONNX_OPERATOR_SET_SCHEMA(
    PRelu,
    16,
    OpSchema()
        .SetDoc(
            GET_OP_DOC_STR(std::string(kDoc_PRelu_ver7) + GenerateBroadcastingDocUni("tensor slope", "input tensor X")))
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Input(
            1,
            "slope",
            "Slope tensor. The shape of slope can be smaller than first input X; "
            "if so, its shape must be unidirectional broadcastable to X",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor (same size as X)", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::BFloat16,
             types::Float16,
             types::Float,
             types::Double,
             types::UInt32,
             types::UInt64,
             types::Int32,
             types::Int64},
            "Constrain input and output types to float/int tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput)
        .FunctionBody(R"ONNX(
        {
          Zero = Constant <value = float {0.0}>()
          ZeroCast = CastLike(Zero, X)
          XLessThanZero = Less (X, ZeroCast)
          SlopeMulX = Mul (slope, X)
          Y = Where(XLessThanZero, SlopeMulX, X)
        }
        )ONNX"));

ONNX_OPERATOR_SET_SCHEMA(
    Sigmoid,
    13,
    OpSchema()
        .SetDoc(kDoc_Sigmoid_ver6)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    HardSigmoid,
    22,
    OpSchema()
        .Attr("alpha", "Value of alpha.", AttributeProto::FLOAT, 0.2f)
        .Attr("beta", "Value of beta.", AttributeProto::FLOAT, 0.5f)
        .SetDoc(kDoc_HardSigmoid_ver6)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput)
        .FunctionBody(
            R"ONNX(
          {
            Alpha = Constant <value_float: float = @alpha>()
            AlphaCast = CastLike (Alpha, X)
            Beta = Constant <value_float: float = @beta>()
            BetaCast = CastLike (Beta, X)
            Zero = Constant <value = float {0.0}>()
            ZeroCast = CastLike (Zero, X)
            One = Constant <value = float {1.0}>()
            OneCast = CastLike (One, X)
            AlphaMulX = Mul (X, AlphaCast)
            AlphaMulXAddBeta = Add (AlphaMulX, BetaCast)
            MinOneOrAlphaMulXAddBeta = Min (AlphaMulXAddBeta, OneCast)
            Y = Max(MinOneOrAlphaMulXAddBeta, ZeroCast)
          }
        )ONNX",
            18));

ONNX_OPERATOR_SET_SCHEMA(
    HardSwish,
    22,
    OpSchema()
        .SetDoc(kDoc_HardSwish_ver14)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput)
        .FunctionBody(R"ONNX(
          {
            HS_X = HardSigmoid<alpha = 0.16666667163372, beta = 0.5>(X)
            Y = Mul (X, HS_X)
          }
        )ONNX"));

// Generate opschema for element-wise ops. Leaves type constraint "T"
// unspecified.
static std::function<void(OpSchema&)> ElementwiseMultiOpDocGenerator(const char* name) {
  return [=](OpSchema& schema) {
    std::string doc;
    POPULATE_OP_DOC_STR(
        doc = R"DOC(
Element-wise {name} of each of the input tensors (with Numpy-style broadcasting support).
All inputs and outputs must have the same data type.
{broadcast_doc}
)DOC";
        ReplaceAll(doc, "{name}", name);
        ReplaceAll(doc, "{broadcast_doc}", GenerateBroadcastingDocMul().c_str()););
    schema.SetDoc(doc);
    schema.Input(
        0,
        "data_0",
        "List of tensors for " + std::string(name) + ".",
        "T",
        OpSchema::Variadic,
        true,
        1,
        OpSchema::Differentiable);
    schema.Output(0, name, "Output tensor.", "T", OpSchema::Single, true, 1, OpSchema::Differentiable);
    schema.TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
      propagateElemTypeFromInputToOutput(ctx, 0, 0);
      int num_inputs = static_cast<int>(ctx.getNumInputs());
      std::vector<const TensorShapeProto*> shapes;
      shapes.reserve(num_inputs);
      for (int i = 0; i < num_inputs; ++i) {
        const auto* const input_type = ctx.getInputType(i);
        if (nullptr == input_type || !input_type->has_tensor_type() || !input_type->tensor_type().has_shape()) {
          return;
        }
        shapes.push_back(&input_type->tensor_type().shape());
      }

      multidirectionalBroadcastShapeInference(shapes, *ctx.getOutputType(0)->mutable_tensor_type()->mutable_shape());
    });
  };
}

ONNX_OPERATOR_SET_SCHEMA(
    Max,
    13,
    OpSchema()
        .FillUsing(ElementwiseMultiOpDocGenerator("max"))
        .TypeConstraint(
            "T",
            OpSchema::all_numeric_types_ir4(),
            "Constrain input and output types to numeric tensors."));

ONNX_OPERATOR_SET_SCHEMA(
    Min,
    13,
    OpSchema()
        .FillUsing(ElementwiseMultiOpDocGenerator("min"))
        .TypeConstraint(
            "T",
            OpSchema::all_numeric_types_ir4(),
            "Constrain input and output types to numeric tensors."));

ONNX_OPERATOR_SET_SCHEMA(
    Sum,
    13,
    OpSchema()
        .FillUsing(ElementwiseMultiOpDocGenerator("sum"))
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input and output types to float tensors."));

ONNX_OPERATOR_SET_SCHEMA(
    Mean,
    13,
    OpSchema()
        .FillUsing(ElementwiseMultiOpDocGenerator("mean"))
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input and output types to float tensors."));

static bool BuildContextDependentFunctionBodyClip(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto) {
  bool has_min = ctx.hasInput(1);
  bool has_max = ctx.hasInput(2);

  FunctionBuilder builder(functionProto);
  if (!has_min && !has_max) {
    builder.Add("output = Identity (input)");
  } else if (has_min && !has_max) {
    builder.Add("input_less_than_min = Less (input, min)");
    builder.Add("output = Where (input_less_than_min, min, input)");
  } else if (!has_min && has_max) {
    builder.Add("input_large_than_max = Less (max, input)");
    builder.Add("output = Where (input_large_than_max, max, input)");
  } else {
    builder.Add("input_less_than_min = Less (input, min)");
    builder.Add("tmp = Where (input_less_than_min, min, input)");
    builder.Add("output_large_than_max = Less (max, tmp)");
    builder.Add("output = Where (output_large_than_max, max, tmp)");
  }

  schema.BuildFunction(functionProto);
  return true;
}

ONNX_OPERATOR_SET_SCHEMA(
    Clip,
    13,
    OpSchema()
        .SetDoc(kDoc_Clip_ver13)
        .Input(
            0,
            "input",
            "Input tensor whose elements to be clipped",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Input(
            1,
            "min",
            "Minimum value, under which element is replaced by min. "
            "It must be a scalar(tensor of empty shape).",
            "T",
            OpSchema::Optional,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            2,
            "max",
            "Maximum value, above which element is replaced by max. "
            "It must be a scalar(tensor of empty shape).",
            "T",
            OpSchema::Optional,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(
            0,
            "output",
            "Output tensor with clipped input elements",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            OpSchema::all_numeric_types_ir4(),
            "Constrain input and output types to all numeric tensors.")
        .SetNodeDeterminism(OpSchema::NodeDeterminism::Deterministic)
        .SetContextDependentFunctionBodyBuilder(BuildContextDependentFunctionBodyClip)
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

static std::function<void(OpSchema&)>
SoftmaxFamilyDocGenerator(const char* name, const char* description, const char* equation) {
  return [=](OpSchema& schema) {
    std::string doc;
    POPULATE_OP_DOC_STR(
        doc = R"DOC(
The operator computes the {description} values for the given input:

 {equation}

The "axis" attribute indicates the dimension along which {name}
will be performed. The output tensor has the same shape
and contains the {name} values of the corresponding input.
)DOC";
        ReplaceAll(doc, "{name}", name);
        ReplaceAll(doc, "{description}", description);
        ReplaceAll(doc, "{equation}", equation););
    std::string axis_attr;
    POPULATE_OP_DOC_STR(
        axis_attr = R"DOC(
Describes the dimension {name} will be performed on.
Negative value means counting dimensions
from the back. Accepted range is [-r, r-1] where r = rank(input).
)DOC";
        ReplaceAll(axis_attr, "{name}", name););
    schema.SetDoc(doc);
    schema.Attr("axis", axis_attr, AttributeProto::INT, static_cast<int64_t>(-1));
    schema.Input(
        0, "input", "The input tensor of rank >= axis.", "T", OpSchema::Single, true, 1, OpSchema::Differentiable);
    schema.Output(
        0,
        "output",
        "The output values with the same shape as the input tensor.",
        "T",
        OpSchema::Single,
        true,
        1,
        OpSchema::Differentiable);
    schema.TypeConstraint(
        "T",
        {types::Float16, types::Float, types::Double, types::BFloat16},
        "Constrain input and output types to float tensors.");
    schema.TypeAndShapeInferenceFunction([name](InferenceContext& ctx) {
      // Type inference
      propagateElemTypeFromInputToOutput(ctx, 0, 0);

      // Shape inference starts
      if (!hasNInputShapes(ctx, 1)) {
        return;
      }

      // Validate the value of 'axis'
      const TensorShapeProto& input_shape = ctx.getInputTypeOrFail(0).tensor_type().shape();
      int r = input_shape.dim_size();
      if (r == 0) {
        fail_shape_inference("Input rank must be >= 1 for ", name, ".");
      }
      int axis = static_cast<int>(getAttribute(ctx, "axis", -1));
      if (axis < -r || axis >= r) {
        fail_shape_inference("'axis' must be in [", -r, " , ", (r - 1), "]. Its actual value is: ", axis);
      }

      // Shape inference
      propagateShapeFromInputToOutput(ctx, 0, 0);
    });
  };
}

ONNX_OPERATOR_SET_SCHEMA(
    Softmax,
    13,
    OpSchema()
        .FillUsing(SoftmaxFamilyDocGenerator(
            "Softmax",
            "normalized exponential",
            "Softmax(input, axis) = Exp(input) / ReduceSum(Exp(input), axis=axis, keepdims=1) "))
        .SetNodeDeterminism(OpSchema::NodeDeterminism::Deterministic)
        // function body builder for opset version 13 (the default opset version is the same
        // as the operator's since_version.
        .SetContextDependentFunctionBodyBuilder(
            [](const FunctionBodyBuildContext& ctx, const OpSchema& schema, FunctionProto& functionProto) -> bool {
              int64_t axis = ctx.getAttribute("axis") != nullptr ? ctx.getAttribute("axis")->i() : -1;
              FunctionBuilder builder(functionProto);
              builder.Const1D("axes", axis)
                  .Add("X_ReduceMax = ReduceMax <keepdims = 1> (input)", "axes", std::vector<int64_t>({axis}))
                  .Add(R"(
                    X_Sub = Sub (input, X_ReduceMax)
                    X_Exp = Exp (X_Sub)
                    X_ReduceSum = ReduceSum <keepdims = 1> (X_Exp, axes)
                    output = Div (X_Exp, X_ReduceSum)
                )");

              schema.BuildFunction(functionProto);
              return true;
            })
        // function body builder for opset version 18.
        // ReduceSum is updated in opset 18 to have axes as the second input.
        // Therefore function body for opset version 18
        // is different than the one defined using opset version 13.
        .SetContextDependentFunctionBodyBuilder(
            [](const FunctionBodyBuildContext& ctx, const OpSchema& schema, FunctionProto& functionProto) -> bool {
              int64_t axis = ctx.getAttribute("axis") != nullptr ? ctx.getAttribute("axis")->i() : -1;
              FunctionBuilder builder(functionProto);
              builder.Const1D("axes", axis).Add("X_ReduceMax = ReduceMax <keepdims = 1> (input, axes)").Add(R"(
                    X_Sub = Sub (input, X_ReduceMax)
                    X_Exp = Exp (X_Sub)
                    X_ReduceSum = ReduceSum <keepdims = 1> (X_Exp, axes)
                    output = Div (X_Exp, X_ReduceSum)
                )");

              schema.BuildFunction(functionProto);
              return true;
            },
            18));

// An opset 29 decomposition can use Log1p without rounding away the small
// normalization term. Earlier function bodies retain their original dependencies.
static bool BuildContextDependentFunctionBodyLogSoftmax29(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto) {
  const auto* input_type = ctx.getInputType(0);
  if (input_type == nullptr) {
    return false;
  }
  const auto elem_type = input_type->tensor_type().elem_type();
  const bool promote = elem_type == TensorProto::FLOAT16 || elem_type == TensorProto::BFLOAT16;
  const int64_t axis = ctx.getAttribute("axis") != nullptr ? ctx.getAttribute("axis")->i() : -1;
  FunctionBuilder builder(functionProto);
  // Keep 16-bit inputs in float through exponentiation and normalization.
  builder.Add(promote ? "X = Cast <to = 1> (input)" : "X = Identity (input)");
  builder.Const1D("axes", axis).Const("OneInt", static_cast<int64_t>(1)).Const("ZeroFloat", 0.0f).Add(R"(
        Zero = CastLike (ZeroFloat, X)
        MaxLogit = ReduceMax <keepdims = 1> (X, axes)
        Shifted = Sub (X, MaxLogit)
        Exponentials = Exp (Shifted)
        IsMax = Equal (Shifted, Zero)
        Others = Where (IsMax, Zero, Exponentials)
        IsMaxInt = Cast <to = 7> (IsMax)
        MaxCount = ReduceSum <keepdims = 1> (IsMaxInt, axes)
        RemainingMaxCount = Sub (MaxCount, OneInt)
        TiedMaxima = CastLike (RemainingMaxCount, X)
      )");
  // Remove all maxima before summation, then restore all but one. Subtracting
  // one from the full exponential sum would lose the small normalization term.
  builder.Add(R"(
        OtherSum = ReduceSum <keepdims = 1> (Others, axes)
        NormalizerInput = Add (OtherSum, TiedMaxima)
        Normalizer = Log1p (NormalizerInput)
        OutputWide = Sub (Shifted, Normalizer)
        output = CastLike (OutputWide, input)
      )");
  schema.BuildFunction(functionProto);
  return true;
}

ONNX_OPERATOR_SET_SCHEMA(
    LogSoftmax,
    13,
    OpSchema()
        .FillUsing(SoftmaxFamilyDocGenerator(
            "LogSoftmax",
            "log of softmax",
            "LogSoftmax(input, axis) = Log(Softmax(input, axis=axis))"))
        .SetNodeDeterminism(OpSchema::NodeDeterminism::Deterministic)
        // Function for opset 13
        .SetContextDependentFunctionBodyBuilder(
            [](const FunctionBodyBuildContext& ctx, const OpSchema& schema, FunctionProto& functionProto) -> bool {
              const int64_t axis = ctx.getAttribute("axis") != nullptr ? ctx.getAttribute("axis")->i() : -1;
              FunctionBuilder builder(functionProto);
              builder.Const1D("axes", axis)
                  .Add("X_ReduceMax = ReduceMax <keepdims = 1> (input)", "axes", std::vector<int64_t>({axis}))
                  .Add(R"(
                    X_Sub = Sub (input, X_ReduceMax)
                    X_Exp = Exp (X_Sub)
                    X_ReduceSum = ReduceSum <keepdims = 1> (X_Exp, axes)
                    X_Log = Log (X_ReduceSum)
                    output = Sub (X_Sub, X_Log)
                )");

              schema.BuildFunction(functionProto);
              return true;
            },
            13)
        // Function for opset 18
        .SetContextDependentFunctionBodyBuilder(
            [](const FunctionBodyBuildContext& ctx, const OpSchema& schema, FunctionProto& functionProto) -> bool {
              const int64_t axis = ctx.getAttribute("axis") != nullptr ? ctx.getAttribute("axis")->i() : -1;
              FunctionBuilder builder(functionProto);
              builder.Const1D("axes", axis).Add("X_ReduceMax = ReduceMax <keepdims = 1> (input, axes)").Add(R"(
                    X_Sub = Sub (input, X_ReduceMax)
                    X_Exp = Exp (X_Sub)
                    X_ReduceSum = ReduceSum <keepdims = 1> (X_Exp, axes)
                    X_Log = Log (X_ReduceSum)
                    output = Sub (X_Sub, X_Log)
                )");

              schema.BuildFunction(functionProto);
              return true;
            },
            18)
        .SetContextDependentFunctionBodyBuilder(BuildContextDependentFunctionBodyLogSoftmax29, 29));

ONNX_OPERATOR_SET_SCHEMA(
    Hardmax,
    13,
    OpSchema().FillUsing(SoftmaxFamilyDocGenerator(
        "Hardmax",
        "hardmax",
        "Hardmax(element in input, axis) = 1 if the element is the first maximum value along the specified axis, 0 otherwise")));

ONNX_OPERATOR_SET_SCHEMA(
    Softsign,
    22,
    OpSchema()
        .SetDoc(kDoc_Softsign_ver1)
        .Input(0, "input", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(
            0,
            "output",
            "The softsign (x/(1+|x|)) values of the input tensor computed element-wise",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput)
        .FunctionBody(
            R"ONNX(
          {
            One = Constant <value = float {1.0}>()
            OneCast = CastLike (One, input)
            AbsInput = Abs(input)
            OneAddAbsInput = Add (OneCast, AbsInput)
            output = Div(input, OneAddAbsInput)
          }
        )ONNX",
            18));

ONNX_OPERATOR_SET_SCHEMA(
    Softplus,
    22,
    OpSchema()
        .SetDoc(kDoc_Softplus_ver1)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput)
        .FunctionBody(
            R"ONNX(
            {
              exp_x = Exp (X)
              one = Constant <value = float {1.0}>()
              one_cast = CastLike (one, X)
              exp_x_add_one = Add (exp_x, one_cast)
              Y = Log (exp_x_add_one)
            }
            )ONNX",
            18));

static void GemmShapeInference(InferenceContext& ctx) {
  propagateElemTypeFromInputToOutput(ctx, 0, 0);
  const bool transA = getAttribute(ctx, "transA", int64_t{0}) != 0;
  const bool transB = getAttribute(ctx, "transB", int64_t{0}) != 0;
  if (hasInputShape(ctx, 1) && getInputShape(ctx, 1).dim_size() != 2) {
    const auto& b_shape = getInputShape(ctx, 1);
    fail_shape_inference(
        "Gemm input B must have rank 2, but has rank ", b_shape.dim_size(), " and shape ", b_shape, ".");
  }
  Dim K, N;
  if (transB) {
    ctx.unifyInputShape(1, {N, K});
  } else {
    ctx.unifyInputShape(1, {K, N});
  }
  if (!hasInputShape(ctx, 0)) {
    return;
  }
  auto shape = getInputShape(ctx, 0);
  const int rank = shape.dim_size();
  if (rank == 0) {
    fail_shape_inference("Gemm input A must have rank at least 1, but has rank 0 and shape ", shape, ".");
  }
  if (transA && rank > 1) {
    shape.mutable_dim()->SwapElements(rank - 2, rank - 1);
  }
  const auto& a_k = shape.dim(rank - 1);
  if (a_k.has_dim_value() && K.has_dim_value() && a_k.dim_value() != K.dim_value()) {
    fail_shape_inference(
        "Gemm inputs have incompatible contraction dimensions: A has shape ",
        getInputShape(ctx, 0),
        " with transA=",
        transA,
        ", B has shape ",
        getInputShape(ctx, 1),
        " with transB=",
        transB,
        ". After transposition, A's last dimension is ",
        a_k.dim_value(),
        " but B's first dimension is ",
        K.dim_value(),
        "; these dimensions must match.");
  }
  *shape.mutable_dim(rank - 1) = N;
  if (hasInputShape(ctx, 2)) {
    const auto& bias = getInputShape(ctx, 2);
    if (bias.dim_size() > rank) {
      fail_shape_inference(
          "Gemm input C with shape ",
          bias,
          " must be unidirectionally broadcastable to output shape ",
          shape,
          ", but C has rank ",
          bias.dim_size(),
          " greater than output rank ",
          rank,
          ".");
    }
    for (int i = 0; i < bias.dim_size(); ++i) {
      const auto& c_dim = bias.dim(i);
      const auto& y_dim = shape.dim(rank - bias.dim_size() + i);
      if (c_dim.has_dim_value() && y_dim.has_dim_value() && c_dim.dim_value() != 1 &&
          c_dim.dim_value() != y_dim.dim_value()) {
        fail_shape_inference(
            "Gemm input C with shape ",
            bias,
            " must be unidirectionally broadcastable to output shape ",
            shape,
            ", but C dimension ",
            i,
            " has size ",
            c_dim.dim_value(),
            " instead of 1 or ",
            y_dim.dim_value(),
            " (output dimension ",
            rank - bias.dim_size() + i,
            ").");
      }
    }
  }
  updateOutputShape(ctx, 0, shape);
}

static bool BuildContextDependentFunctionBodyGemm(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto) {
  const auto* a_type = ctx.getInputType(0);
  if (a_type == nullptr) {
    return false;
  }
  const auto elem_type = a_type->tensor_type().elem_type();
  if (elem_type != TensorProto::FLOAT && elem_type != TensorProto::DOUBLE && elem_type != TensorProto::FLOAT16 &&
      elem_type != TensorProto::BFLOAT16) {
    return false;
  }
  const auto* transA = ctx.getAttribute("transA");
  const auto* transB = ctx.getAttribute("transB");
  FunctionBuilder builder(functionProto);
  if (transA != nullptr && transA->i() != 0) {
    if (!a_type->tensor_type().has_shape()) {
      return false;
    }
    const int rank = a_type->tensor_type().shape().dim_size();
    std::vector<int64_t> perm;
    perm.reserve(rank);
    for (int i = 0; i < rank; ++i) {
      perm.push_back(i);
    }
    if (rank > 1) {
      std::swap(perm[rank - 2], perm[rank - 1]);
    }
    builder.Add("AT = Transpose (A)", "perm", perm);
  } else {
    builder.Add("AT = Identity (A)");
  }
  builder.Add(transB != nullptr && transB->i() != 0 ? "BT = Transpose <perm = [1, 0]> (B)" : "BT = Identity (B)");
  builder.Add(R"ONNX(
    Product = MatMul (AT, BT)
    Alpha = Constant <value_float: float = @alpha> ()
    AlphaCast = CastLike (Alpha, A)
    ScaledProduct = Mul (Product, AlphaCast)
  )ONNX");
  const auto* beta = ctx.getAttribute("beta");
  if (ctx.hasInput(2) && (beta == nullptr || beta->f() != 0.0f)) {
    builder.Add(R"ONNX(
      Beta = Constant <value_float: float = @beta> ()
      BetaCast = CastLike (Beta, A)
      ScaledBias = Mul (C, BetaCast)
      Y = Add (ScaledProduct, ScaledBias)
    )ONNX");
  } else {
    builder.Add("Y = Identity (ScaledProduct)");
  }
  schema.BuildFunction(functionProto);
  return true;
}

ONNX_OPERATOR_SET_SCHEMA(
    Gemm,
    29,
    OpSchema()
        .SetDoc(GET_OP_DOC_STR(
            std::string(kDoc_Gemm_ver29) + GenerateBroadcastingDocUni("tensor C", "tensor A' * B'") + "\n" +
            GenerateOptionalArgumentsDoc()))
        .Input(
            0,
            "A",
            "Input tensor A. "
            "Rank >= 1 tensor. After applying transA, its shape is (..., K).",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Input(
            1,
            "B",
            "Input tensor B. "
            "The shape of B should be (K, N) if transB is 0, "
            "or (N, K) if transB is non-zero.",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Input(
            2,
            "C",
            "Optional input tensor C. "
            "If not specified, the computation is done as if C is a scalar 0. "
            "The shape of C must be unidirectionally broadcastable to the output shape (..., N).",
            "T",
            OpSchema::Optional,
            true,
            1,
            OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor of shape (..., N).", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float16,
             types::Float,
             types::Double,
             types::UInt32,
             types::UInt64,
             types::Int32,
             types::Int64,
             types::BFloat16},
            "Constrain input and output types to float/int tensors.")
        .Attr(
            "transA",
            "Whether to swap the last two axes of A. Has no effect on rank-1 A.",
            AttributeProto::INT,
            static_cast<int64_t>(0))
        .Attr("transB", "Whether B should be transposed", AttributeProto::INT, static_cast<int64_t>(0))
        .Attr("alpha", "Scalar multiplier for the product of input tensors A * B.", AttributeProto::FLOAT, 1.0f)
        .Attr("beta", "Scalar multiplier for input tensor C.", AttributeProto::FLOAT, 1.0f)
        .TypeAndShapeInferenceFunction(GemmShapeInference)
        .SetContextDependentFunctionBodyBuilder(BuildContextDependentFunctionBodyGemm));

ONNX_OPERATOR_SET_SCHEMA(
    MatMul,
    13,
    OpSchema()
        .Input(0, "A", "N-dimensional matrix A", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Input(1, "B", "N-dimensional matrix B", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Matrix multiply results from A * B", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float16,
             types::Float,
             types::Double,
             types::UInt32,
             types::UInt64,
             types::Int32,
             types::Int64,
             types::BFloat16},
            "Constrain input and output types to float/int tensors.")
        .SetDoc(kDoc_MatMul_ver9)
        .TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
          propagateElemTypeFromInputToOutput(ctx, 0, 0);
          defs::math::utils::MatMulShapeInference(ctx, 0, 1);
        }));

static void GroupedMatMulShapeInference(InferenceContext& ctx) {
  propagateElemTypeFromInputToOutput(ctx, 0, 0);

  Dim M, K, G, N, S;
  ctx.unifyInputShape(0, {M, K});
  if (getAttribute(ctx, "transB", int64_t{0}) != 0) {
    ctx.unifyInputShape(1, {G, N, K});
  } else {
    ctx.unifyInputShape(1, {G, K, N});
  }
  ctx.unifyInputShape(2, {M, S});
  if (ctx.hasInput(3)) {
    ctx.unifyInputShape(3, {G, N});
  }
  updateOutputShape(ctx, 0, {M, S, N});
}

static bool BuildContextDependentFunctionBodyGroupedMatMul(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto) {
  const auto* transB_attr = ctx.getAttribute("transB");
  if (transB_attr != nullptr && !transB_attr->ref_attr_name().empty()) {
    return false;
  }
  const bool transB = transB_attr != nullptr && transB_attr->i() != 0;
  FunctionBuilder builder(functionProto);
  builder.Const1D("index_zero", int64_t{0})
      .Const1D("index_one", int64_t{1})
      .Const1D("index_two", int64_t{2})
      .Add("input_shape = Shape (input)")
      .Add("weights_shape = Shape (weights)")
      .Add("indices_shape = Shape (group_indices)")
      .Add("M = Gather <axis = 0> (input_shape, index_zero)")
      .Add("K = Gather <axis = 0> (input_shape, index_one)")
      .Add(
          transB ? "N = Gather <axis = 0> (weights_shape, index_one)"
                 : "N = Gather <axis = 0> (weights_shape, index_two)")
      .Add("S = Gather <axis = 0> (indices_shape, index_one)")
      .Add("MS = Mul (M, S)")
      .Add("indices_flat = Reshape <allowzero = 1> (group_indices, MS)");
  if (transB) {
    builder.Add("gathered_weights = Gather <axis = 0> (weights, indices_flat)")
        .Add("selected_weights = Transpose <perm = [0, 2, 1]> (gathered_weights)");
  } else {
    builder.Add("selected_weights = Gather <axis = 0> (weights, indices_flat)");
  }
  builder.Add("input_unsqueezed = Unsqueeze (input, index_one)")
      .Add("expanded_shape = Concat <axis = 0> (M, S, K)")
      .Add("input_expanded = Expand (input_unsqueezed, expanded_shape)")
      .Add("matmul_input_shape = Concat <axis = 0> (MS, index_one, K)")
      .Add("matmul_input = Reshape <allowzero = 1> (input_expanded, matmul_input_shape)")
      .Add("matmul_result = MatMul (matmul_input, selected_weights)")
      .Add("output_shape = Concat <axis = 0> (M, S, N)")
      .Add("result = Reshape <allowzero = 1> (matmul_result, output_shape)");

  if (ctx.hasInput(3)) {
    builder.Add("selected_bias = Gather <axis = 0> (bias, indices_flat)")
        .Add("reshaped_bias = Reshape <allowzero = 1> (selected_bias, output_shape)")
        .Add("output = Add (result, reshaped_bias)");
  } else {
    builder.Add("output = Identity (result)");
  }

  schema.BuildFunction(functionProto);
  return true;
}

ONNX_OPERATOR_SET_SCHEMA(
    GroupedMatMul,
    29,
    OpSchema()
        .SetDoc(kDoc_GroupedMatMul_ver29)
        .Attr(
            "transB",
            "Whether to transpose the last two axes of weights before multiplication. "
            "If zero, weights has shape [G, K, N]; if non-zero, weights has shape [G, N, K].",
            AttributeProto::INT,
            int64_t{0})
        .Input(0, "input", "Token matrix with shape [M, K].", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Input(
            1,
            "weights",
            "Stack of G group weight matrices with shape [G, K, N] if transB is zero, "
            "or [G, N, K] if transB is non-zero.",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Input(
            2,
            "group_indices",
            "Group index for each token and selection, with shape [M, S]. Values outside [0, G) are invalid input.",
            "Tind",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            3,
            "bias",
            "Optional per-group bias with shape [G, N].",
            "T",
            OpSchema::Optional,
            true,
            1,
            OpSchema::Differentiable)
        .Output(
            0,
            "output",
            "Per-group matrix multiplication results with shape [M, S, N].",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input, weights, bias, and output to floating-point tensors.")
        .TypeConstraint("Tind", {types::Int32, types::Int64}, "Constrain group indices to int32 or int64 tensors.")
        .SetNodeDeterminism(OpSchema::NodeDeterminism::Deterministic)
        .TypeAndShapeInferenceFunction(GroupedMatMulShapeInference)
        .SetContextDependentFunctionBodyBuilder(BuildContextDependentFunctionBodyGroupedMatMul));

ONNX_OPERATOR_SET_SCHEMA(
    TopK,
    24,
    OpSchema().FillUsing(defs::math::utils::TopKOpGenerator(OpSchema::all_numeric_types_ir4())));

ONNX_OPERATOR_SET_SCHEMA(
    Sin,
    22,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Sin_ver7,
            "The sine of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Cos,
    22,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Cos_ver7,
            "The cosine of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Tan,
    22,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Tan_ver7,
            "The tangent of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Asin,
    22,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Asin_ver7,
            "The arcsine of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Acos,
    22,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Acos_ver7,
            "The arccosine of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Atan,
    22,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Atan_ver7,
            "The arctangent of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Expand,
    13,
    OpSchema()
        .SetDoc(kDoc_Expand_ver8)
        .Input(0, "input", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Input(
            1,
            "shape",
            "A 1-D tensor indicates the shape you want to expand to, following the broadcast rule",
            "tensor(int64)",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(0, "output", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint("T", OpSchema::all_tensor_types_ir4(), "Constrain input and output types to all tensors.")
        .TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
          // Type inference
          propagateElemTypeFromInputToOutput(ctx, 0, 0);

          // Shape inference
          // For shape inference, we need both input shape
          if (hasNInputShapes(ctx, 2)) {
            const auto& input_shape = ctx.getInputTypeOrFail(0).tensor_type().shape();
            bool found = false;
            TensorShapeProto second_shape = getShapeInput(ctx, 1, found);
            if (found) {
              bidirectionalBroadcastShapeInference(input_shape, second_shape, *getOutputShape(ctx, 0));
            }
          }
        }));

ONNX_OPERATOR_SET_SCHEMA(
    Sinh,
    22,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Sinh_ver9,
            "The hyperbolic sine values of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Cosh,
    22,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Cosh_ver9,
            "The hyperbolic cosine values of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Asinh,
    22,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Asinh_ver9,
            "The hyperbolic arcsine values of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Acosh,
    22,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Acosh_ver9,
            "The hyperbolic arccosine values of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Atanh,
    22,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Atanh_ver9,
            "The hyperbolic arctangent values of the input tensor computed element-wise")));

ONNX_OPERATOR_SET_SCHEMA(
    Sign,
    13,
    OpSchema()
        .SetDoc(kDoc_Sign_ver9)
        .Input(0, "input", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Output(
            0,
            "output",
            "The sign of the input tensor "
            "computed element-wise. It has the same shape and type of the input.",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .TypeConstraint(
            "T",
            OpSchema::all_numeric_types_ir4(),
            "Constrain input and output types to all numeric tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    Erf,
    13,
    OpSchema().FillUsing(
        defs::math::utils::UnaryFloatMathOpGenerator(
            kDoc_Erf_ver9,
            "The error function of the input tensor computed element-wise. "
            "It has the same shape and type of the input.")));

ONNX_OPERATOR_SET_SCHEMA(
    QLinearMatMul,
    21,
    OpSchema()
        .SetDoc(kDoc_QLinearMatMul_ver10)
        .Input(0, "a", "N-dimensional quantized matrix a", "T1", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Input(1, "a_scale", "scale of quantized input a", "TS", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Input(
            2,
            "a_zero_point",
            "zero point of quantized input a",
            "T1",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(3, "b", "N-dimensional quantized matrix b", "T2", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Input(4, "b_scale", "scale of quantized input b", "TS", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Input(
            5,
            "b_zero_point",
            "zero point of quantized input b",
            "T2",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            6,
            "y_scale",
            "scale of quantized output y",
            "TS",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            7,
            "y_zero_point",
            "zero point of quantized output y",
            "T3",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(
            0,
            "y",
            "Quantized matrix multiply results from a * b",
            "T3",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .TypeConstraint("TS", {types::Float, types::Float16, types::BFloat16}, "Constrain scales.")
        .TypeConstraint(
            "T1",
            {types::Int8,
             types::UInt8,
             types::Float8E4M3FN,
             types::Float8E4M3FNUZ,
             types::Float8E5M2,
             types::Float8E5M2FNUZ},
            "The type of input a and its zeropoint.")
        .TypeConstraint(
            "T2",
            {types::Int8,
             types::UInt8,
             types::Float8E4M3FN,
             types::Float8E4M3FNUZ,
             types::Float8E5M2,
             types::Float8E5M2FNUZ},
            "The type of input b and its zeropoint.")
        .TypeConstraint(
            "T3",
            {types::Int8,
             types::UInt8,
             types::Float8E4M3FN,
             types::Float8E4M3FNUZ,
             types::Float8E5M2,
             types::Float8E5M2FNUZ},
            "The type of the output and its zeropoint.")
        .TypeAndShapeInferenceFunction(defs::math::utils::QLinearMatMulShapeInference));

ONNX_OPERATOR_SET_SCHEMA(
    MatMulInteger,
    10,
    OpSchema()
        .SetDoc(kDoc_MatMulInteger_ver10)
        .Input(0, "A", "N-dimensional matrix A", "T1", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Input(1, "B", "N-dimensional matrix B", "T2", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Input(
            2,
            "a_zero_point",
            "Zero point tensor for input 'A'. It's optional and default value is 0. It could be a scalar or N-D tensor. "
            "Scalar refers to per tensor quantization whereas N-D refers to per row quantization. "
            "If the input is 2D of shape [M, K] then zero point tensor may be an M element vector [zp_1, zp_2, ..., zp_M]. "
            "If the input is N-D tensor with shape [D1, D2, M, K] then zero point tensor may have shape [D1, D2, M, 1]. ",
            "T1",
            OpSchema::Optional,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            3,
            "b_zero_point",
            "Zero point tensor for input 'B'. It's optional and default value is 0. It could be a scalar or a N-D tensor, "
            "Scalar refers to per tensor quantization whereas N-D refers to per col quantization. "
            "If the input is 2D of shape [K, N] then zero point tensor may be an N element vector [zp_1, zp_2, ..., zp_N]. "
            "If the input is N-D tensor with shape [D1, D2, K, N] then zero point tensor may have shape [D1, D2, 1, N]. ",
            "T2",
            OpSchema::Optional,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(
            0,
            "Y",
            "Matrix multiply results from A * B",
            "T3",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .TypeConstraint("T1", {types::Int8, types::UInt8}, "Constrain input A data type to 8-bit integer tensor.")
        .TypeConstraint("T2", {types::Int8, types::UInt8}, "Constrain input B data type to 8-bit integer tensor.")
        .TypeConstraint("T3", {types::Int32}, "Constrain output Y data type as 32-bit integer tensor.")
        .TypeAndShapeInferenceFunction([](ONNX_NAMESPACE::InferenceContext& ctx) {
          auto a_type = ctx.getInputType(0);
          auto b_type = ctx.getInputType(1);
          auto y_type = ctx.getOutputType(0);
          if (nullptr == a_type || nullptr == b_type || nullptr == y_type ||
              a_type->value_case() != ONNX_NAMESPACE::TypeProto::kTensorType ||
              b_type->value_case() != ONNX_NAMESPACE::TypeProto::kTensorType) {
            fail_type_inference("inputs are expected to have tensor type and output type should not be null.");
          }

          // Right now we only support int32
          y_type->mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto::INT32);

          defs::math::utils::MatMulShapeInference(ctx, 0, 1);
        }));

ONNX_OPERATOR_SET_SCHEMA(
    CumProd,
    26,
    OpSchema()
        .SetDoc(kDoc_CumProd_ver26)
        .Attr(
            "exclusive",
            "If set to 1 will return exclusive product in which the top element is not included."
            " In other terms, if set to 1, the j-th output element would be the product of the first (j-1) elements."
            " Otherwise, it would be the product of the first j elements.",
            AttributeProto::INT,
            static_cast<int64_t>(0))
        .Attr(
            "reverse",
            "If set to 1 will perform the products in reverse direction.",
            AttributeProto::INT,
            static_cast<int64_t>(0))
        .Input(
            0,
            "x",
            "An input tensor that is to be processed.",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Input(
            1,
            "axis",
            "A 0-D tensor. Must be in the range [-rank(x), rank(x)-1]. "
            "Negative value means counting dimensions from the back.",
            "T2",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(
            0,
            "y",
            "Output tensor of the same type as 'x' with cumulative products of the x's elements",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            OpSchema::numeric_types_for_math_reduction_ir4(),
            "Constrain input and output types to numeric tensors.")
        .TypeConstraint("T2", {types::Int32, types::Int64}, "axis tensor can be int32 or int64 only")
        .TypeAndShapeInferenceFunction(ONNX_NAMESPACE::propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    CumSum,
    14,
    OpSchema()
        .SetDoc(kDoc_CumSum_ver11)
        .Attr(
            "exclusive",
            "If set to 1 will return exclusive sum in which the top element is not included."
            " In other terms, if set to 1, the j-th output element would be the sum of the first (j-1) elements."
            " Otherwise, it would be the sum of the first j elements.",
            AttributeProto::INT,
            static_cast<int64_t>(0))
        .Attr(
            "reverse",
            "If set to 1 will perform the sums in reverse direction.",
            AttributeProto::INT,
            static_cast<int64_t>(0))
        .Input(
            0,
            "x",
            "An input tensor that is to be processed.",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Input(
            1,
            "axis",
            "A 0-D tensor. Must be in the range [-rank(x), rank(x)-1]. "
            "Negative value means counting dimensions from the back.",
            "T2",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(
            0,
            "y",
            "Output tensor of the same type as 'x' with cumulative sums of the x's elements",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            OpSchema::numeric_types_for_math_reduction_ir4(),
            "Constrain input and output types to numeric tensors.")
        .TypeConstraint("T2", {types::Int32, types::Int64}, "axis tensor can be int32 or int64 only")
        .TypeAndShapeInferenceFunction(ONNX_NAMESPACE::propagateShapeAndTypeFromFirstInput));

static void LogCumSumExpShapeInference(InferenceContext& ctx) {
  propagateShapeAndTypeFromFirstInput(ctx);
  if (!hasNInputShapes(ctx, 1)) {
    return;
  }
  const auto rank = getInputShape(ctx, 0).dim_size();
  const auto axis = getAttribute(ctx, "axis", int64_t{0});
  if (rank == 0) {
    fail_shape_inference("LogCumSumExp requires rank >= 1; reshape scalar X to a one-element tensor.");
  }
  if (axis < -rank || axis >= rank) {
    fail_shape_inference("LogCumSumExp axis ", axis, " is outside [-", rank, ", ", rank - 1, "] for X.");
  }
}

static bool
BuildLogCumSumExpFunction(const FunctionBodyBuildContext& ctx, const OpSchema& schema, FunctionProto& functionProto) {
  const auto* input_type = ctx.getInputType(0);
  if (input_type == nullptr || !input_type->has_tensor_type()) {
    return false;
  }
  const auto elem_type = input_type->tensor_type().elem_type();
  if (elem_type != TensorProto::FLOAT16 && elem_type != TensorProto::BFLOAT16 && elem_type != TensorProto::FLOAT &&
      elem_type != TensorProto::DOUBLE) {
    return false;
  }
  const bool use_double = elem_type == TensorProto::DOUBLE;
  FunctionBuilder builder(functionProto);
  builder.Add("X_acc = Cast (X)", "to", int64_t{use_double ? TensorProto::DOUBLE : TensorProto::FLOAT});
  builder.Const("negative_infinity_float", -std::numeric_limits<float>::infinity())
      .Add("negative_infinity = CastLike (negative_infinity_float, X_acc)");
  if (ctx.getAttribute("axis") == nullptr) {
    builder.Const("axis_value", int64_t{0});
  } else {
    builder.Add("axis_value = Constant <value_int: int = @axis> ()");
  }
  const std::string prefix = R"ONNX(
        scalar_zero = Constant <value = int64 {0}> ()
        zero = Constant <value = int64[1] {0}> ()
        one = Constant <value = int64[1] {1}> ()
        end = Constant <value = int64[1] {9223372036854775807}> ()
        X_shape = Shape (X)
        rank = Size (X_shape)
        axis_negative = Less (axis_value, zero)
        axis_from_end = Add (axis_value, rank)
        axis_normalized = Where (axis_negative, axis_from_end, axis_value)
        size = Size (X)
        empty = Equal (size, scalar_zero)
        Y_acc = If (empty) <
          then_branch = empty_input () => (empty_output) {
            empty_output = Identity (X_acc)
          },
          else_branch = nonempty_input () => (nonempty_output) {
            axis_end = Add (axis_normalized, one)
            before_shape = Slice (X_shape, zero, axis_normalized)
            after_shape = Slice (X_shape, axis_end, end)
            before = ReduceProd <keepdims = 1> (before_shape)
            after = ReduceProd <keepdims = 1> (after_shape)
            length = Gather <axis = 0> (X_shape, axis_normalized)
            scan_shape = Concat <axis = 0> (before, length, after)
            state_shape = Concat <axis = 0> (before, after)
            reshaped = Reshape (X_acc, scan_shape)
            scan_input = Transpose <perm = [1, 0, 2]> (reshaped)
            initial = Expand (negative_infinity, state_shape)
      )ONNX";
  // Flatten the dimensions before and after the axis so the Scan always uses axis 0,
  // including when X's rank is unknown at function-building time.
  // The log1p correction below retains exp(difference) when 1 + exp(difference)
  // rounds to 1; its argument is in [0, 1], so the correction is well-conditioned.
  const std::string acc_type = use_double ? "double" : "float";
  builder.Add((prefix + R"ONNX(
            final_state, scanned = Scan (initial, scan_input) <
              num_scan_inputs = 1,
              body = prefix ()ONNX" +
               acc_type + "[?, ?] previous, " + acc_type + "[?, ?] current) => (" + acc_type + "[?, ?] next, " +
               acc_type + R"ONNX([?, ?] output) {
                zero_acc = Constant <value = float {0}> ()
                one_acc = Constant <value = float {1}> ()
                zero_t = CastLike (zero_acc, previous)
                one_t = CastLike (one_acc, previous)
                maximum = Max (previous, current)
                minimum = Min (previous, current)
                infinite = IsInf (maximum)
                safe_maximum = Where (infinite, zero_t, maximum)
                safe_minimum = Where (infinite, zero_t, minimum)
                difference = Sub (safe_minimum, safe_maximum)
                exponential = Exp (difference)
                sum = Add (one_t, exponential)
                logarithm = Log (sum)
                rounded_exponential = Sub (sum, one_t)
                error = Sub (exponential, rounded_exponential)
                correction = Div (error, sum)
                log_one_plus = Add (logarithm, correction)
                finite_result = Add (safe_maximum, log_one_plus)
                result = Where (infinite, maximum, finite_result)
                previous_nan = IsNaN (previous)
                current_nan = IsNaN (current)
                any_nan = Or (previous_nan, current_nan)
                nan_value = Where (previous_nan, previous, current)
                next = Where (any_nan, nan_value, result)
                output = Identity (next)
              }
            >
            restored = Transpose <perm = [1, 0, 2]> (scanned)
            nonempty_output = Reshape <allowzero = 1> (restored, X_shape)
          }
        >
        Y = CastLike (Y_acc, X)
      )ONNX")
                  .c_str());
  schema.BuildFunction(functionProto);
  return true;
}

static constexpr const char* LogCumSumExp_doc = R"DOC(
Computes the inclusive, forward cumulative log-sum-exp of `X` along `axis`.
Let `r = rank(X)`, where `r >= 1`. The attribute `axis` defaults to 0 and must
be in `[-r, r-1]`. The normalized axis is `a = axis` if `axis >= 0`, and
`a = axis + r` otherwise.

For each fixed choice of indices in the dimensions other than `a`, let
`x[0], ..., x[n-1]` be the input slice along `a`, where `n = X.shape[a]`.
The corresponding output slice is defined by
`y[j] = log(sum(exp(x[k]), k = 0, ..., j))` for `0 <= j < n`.
Thus, each prefix includes the current element and all preceding elements,
and excludes subsequent elements. The output `Y` has the same shape and
element type as `X`. If any dimension of `X` is zero, `Y` is empty.

The following rules apply independently to each prefix, in order:

* If the prefix contains NaN, its output is NaN.
* Otherwise, if the prefix contains positive infinity, its output is positive infinity.
* Otherwise, if every element in the prefix is negative infinity, its output is negative infinity.

Negative infinity contributes zero to the sum of exponentials.

Accumulation must be numerically stable and use at least float32 precision
for float16, bfloat16 and float32 inputs, and at least float64 precision for
float64 inputs. Each prefix result is converted to the element type of `X`
to form `Y`; this conversion must not reduce the precision of the intermediate
accumulation for subsequent prefixes. The floating-point accumulation order
is unspecified, and different orders may produce different rounding.
)DOC";

ONNX_OPERATOR_SET_SCHEMA(
    LogCumSumExp,
    29,
    OpSchema()
        .SetDoc(LogCumSumExp_doc)
        .Attr(
            "axis",
            "Axis along which to compute inclusive prefixes, defaulting to 0. "
            "Must be in [-rank(X), rank(X)-1]. A negative value is normalized by adding rank(X).",
            AttributeProto::INT,
            int64_t{0})
        .Input(
            0,
            "X",
            "Floating-point input tensor of rank at least one. Dimensions may be zero.",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Output(
            0,
            "Y",
            "Tensor with the same shape and element type as X, containing inclusive cumulative log-sum-exp values.",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float16, types::BFloat16, types::Float, types::Double},
            "Input and output have the same floating-point element type.")
        .TypeAndShapeInferenceFunction(LogCumSumExpShapeInference)
        .SetContextDependentFunctionBodyBuilder(BuildLogCumSumExpFunction));

ONNX_OPERATOR_SET_SCHEMA(
    Round,
    22,
    OpSchema()
        .SetDoc(kDoc_Round_ver11)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::NonDifferentiable)
        .TypeConstraint("T", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .TypeAndShapeInferenceFunction(propagateShapeAndTypeFromFirstInput));

ONNX_OPERATOR_SET_SCHEMA(
    Det,
    22,
    OpSchema()
        .SetDoc(kDoc_Det_ver11)
        .Input(0, "X", "Input tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Output(0, "Y", "Output tensor", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            OpSchema::all_float_types_ir4(),
            "Constrain input and output types to floating-point tensors.")
        .TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
          // Type inference
          propagateElemTypeFromInputToOutput(ctx, 0, 0);

          // Shape inference: input [..., M, M] -> output [...]
          if (hasInputShape(ctx, 0)) {
            const TensorShapeProto& input_shape = ctx.getInputTypeOrFail(0).tensor_type().shape();
            const int rank = static_cast<int>(input_shape.dim_size());

            if (rank < 2) {
              fail_shape_inference("Input rank must be >= 2.");
            }

            // Validate the inner-most 2 dims are square
            Dim M;
            unifyDim(input_shape.dim(rank - 2), M);
            unifyDim(input_shape.dim(rank - 1), M);

            // Output is the batch prefix (all dims except the last 2)
            TensorShapeProto* output_shape = ctx.getOutputType(0)->mutable_tensor_type()->mutable_shape();
            for (int i = 0; i < rank - 2; ++i) {
              *output_shape->add_dim() = input_shape.dim(i);
            }
          }
        }));

static bool BuildContextDependentFunctionBody(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto) {
  if (ctx.getInputType(0) == nullptr) {
    // we cannot create a correct function body without knowing the input type
    return false;
  }
  auto input_type = ctx.getInputType(0)->tensor_type().elem_type();
  bool float_input = input_type == TensorProto_DataType_FLOAT;
  const auto* const reduction_attr_proto = ctx.getAttribute("reduction");
  std::string reduction_attr =
      reduction_attr_proto != nullptr && reduction_attr_proto->has_s() ? reduction_attr_proto->s() : "mean";

  FunctionBuilder builder(functionProto);
  builder.Const1D("const_zero", static_cast<int64_t>(0))
      .Const1D("const_one", static_cast<int64_t>(1))
      .Const1D("axes", static_cast<int64_t>(1))
      .Add("expanded_target = Unsqueeze (target, axes)");

  if (ctx.getAttribute("ignore_index") == nullptr) {
    builder.Add(R"(
      input_gather_element = GatherElements <axis = 1> (input, expanded_target)
      loss_NCdd = Neg (input_gather_element)
      loss_N1dd = Slice (loss_NCdd, const_zero, const_one, const_one)
    )");

    if (!ctx.hasInput(2)) {
      if (reduction_attr == "none") {
        builder.Add("loss = Squeeze (loss_N1dd, axes)");
      } else {
        builder.Add("loss_Ndd = Squeeze (loss_N1dd, axes)");
        if (reduction_attr == "mean") {
          builder.Add("loss = ReduceMean <keepdims = 0> (loss_Ndd)");
        } else {
          builder.Add("loss = ReduceSum <keepdims = 0> (loss_Ndd)");
        }
      }
    } else {
      builder.Add("weight_gather = Gather (weight, target)");
      builder.Add("loss_unweighted = Squeeze (loss_N1dd, axes)");
      if (reduction_attr == "none") {
        builder.Add("loss = Mul (loss_unweighted, weight_gather)");
      } else {
        builder.Add("loss_Ndd = Mul (loss_unweighted, weight_gather)");
        if (reduction_attr == "mean") {
          builder.Add(R"(
            loss_sum = ReduceSum <keepdims = 0> (loss_Ndd)
            weight_gather_sum = ReduceSum <keepdims = 0> (weight_gather)
            loss = Div (loss_sum, weight_gather_sum)
          )");
        } else {
          builder.Add("loss = ReduceSum <keepdims = 0> (loss_Ndd)");
        }
      }
    }
  } else {
    builder.Const1D("const_ignore_index", ctx.getAttribute("ignore_index")->i());
    builder.Add(R"(
      const_zero_target_typed = Sub (expanded_target, expanded_target)
      expanded_target_int64 = Cast <to = 7> (expanded_target)
      mask = Equal (expanded_target_int64, const_ignore_index)
      transform_targets = Where (mask, const_zero_target_typed, expanded_target)
    )");
    builder.Add("input_gather_element = GatherElements <axis = 1> (input, transform_targets)");
    builder.Const1D("const_zero_float", 0.0f);
    if (!float_input) {
      builder.Add("const_zero_casted = Cast (const_zero_float)", "to", static_cast<int64_t>(input_type))
          .Add("input_gather_element_transform = Where (mask, const_zero_casted, input_gather_element)");
    } else {
      builder.Add("input_gather_element_transform = Where (mask, const_zero_float, input_gather_element)");
    }
    builder.Add("loss_NCdd = Neg (input_gather_element_transform)");
    builder.Add("loss_N1dd = Slice (loss_NCdd, const_zero, const_one, const_one)");

    if (!ctx.hasInput(2)) {
      builder.Add("squeeze_mask = Squeeze (mask, axes)");
      builder.Const1D("const_one_float", 1.0f);
      if (!float_input) {
        builder.Add("const_one_casted = Cast (const_one_float)", "to", static_cast<int64_t>(input_type))
            .Add("weight_gather = Where (squeeze_mask, const_zero_casted, const_one_casted)");
      } else {
        builder.Add("weight_gather = Where (squeeze_mask, const_zero_float, const_one_float)");
      }

    } else {
      builder.Add("weight_gather_temp = Gather (weight, transform_targets)");
      builder.Add(
          float_input ? "weight_gather_temp_1 = Where (mask, const_zero_float, weight_gather_temp)"
                      : "weight_gather_temp_1 = Where (mask, const_zero_casted, weight_gather_temp)");
      builder.Add("weight_gather = Squeeze (weight_gather_temp_1, axes)");
    }

    builder.Add("loss_unweighted = Squeeze (loss_N1dd, axes)");
    if (reduction_attr == "none") {
      builder.Add("loss = Mul (loss_unweighted, weight_gather)");
    } else {
      builder.Add("loss_Ndd = Mul (loss_unweighted, weight_gather)");
      if (reduction_attr == "mean") {
        builder.Add(R"(
            loss_sum = ReduceSum <keepdims = 0> (loss_Ndd)
            weight_gather_sum = ReduceSum <keepdims = 0> (weight_gather)
            loss = Div (loss_sum, weight_gather_sum)
        )");
      } else {
        builder.Add("loss = ReduceSum <keepdims = 0> (loss_Ndd)");
      }
    }
  }

  schema.BuildFunction(functionProto);
  return true;
}

ONNX_OPERATOR_SET_SCHEMA(
    NegativeLogLikelihoodLoss,
    22,
    OpSchema()
        .SetDoc(kDoc_NegativeLogLikelihoodLoss_ver13)
        .Input(
            0,
            "input",
            "Input tensor of shape (N, C) or (N, C, d1, d2, ..., dk).",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Input(
            1,
            "target",
            "Target tensor of shape (N) or (N, d1, d2, ..., dk). Target element value shall be in range of [0, C). "
            "If ignore_index is specified, it may have a value outside [0, C) and the target values should either be "
            "in the range [0, C) or have the value ignore_index.",
            "Tind",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            2,
            "weight",
            "Optional rescaling weight tensor. "
            "If given, it has to be a tensor of size C. Otherwise, it is treated as if having all ones.",
            "T",
            OpSchema::Optional,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(0, "loss", "The negative log likelihood loss", "T", OpSchema::Single, true, 1, OpSchema::Differentiable)
        .Attr(
            "reduction",
            "Type of reduction to apply to loss: none, sum, mean (default). "
            "'none': the output is the loss for each sample. "
            "'sum': the output will be summed. "
            "'mean': the sum of the output will be divided by the sum of applied weights.",
            AttributeProto::STRING,
            std::string("mean"))
        .Attr(
            "ignore_index",
            "Specifies a target value that is ignored and does not contribute to the input gradient. It's an optional value.",
            AttributeProto::INT,
            false)
        .TypeConstraint(
            "T",
            OpSchema::all_float_types_ir4(),
            "Constrain input, weight, and output types to floating-point tensors.")
        .TypeConstraint("Tind", {types::Int32, types::Int64}, "Constrain target to integer types")
        .SetNodeDeterminism(OpSchema::NodeDeterminism::Deterministic)
        .SetContextDependentFunctionBodyBuilder(BuildContextDependentFunctionBody)
        .TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
          // Type inference
          propagateElemTypeFromInputToOutput(ctx, 0, 0);

          // Shape inference
          // input: [N, C, d1, ..., dk], target: [N, d1, ..., dk], weight (optional): [C]
          if (!hasNInputShapes(ctx, 2)) {
            return;
          }

          const TensorShapeProto& input_shape = ctx.getInputTypeOrFail(0).tensor_type().shape();

          const int input_rank = static_cast<int>(input_shape.dim_size());
          const int target_rank = input_rank - 1;

          if (input_rank < 2) {
            fail_shape_inference("Input rank must be >= 2. input_rank=", input_rank);
          }
          checkInputRank(ctx, 1, target_rank);

          // input: [N, C, d1, ..., dk], target: [N, d1, ..., dk]
          // Build dims array for target shape: [N, d1, ..., dk]
          Dim C;
          std::vector<Dim> target_dims(target_rank);
          // Unify target dims against both inputs
          for (int i = 0; i < target_rank; i++) {
            unifyInputDim(ctx, 1, i, target_dims[i]);
            // input[0]=N matches target[0], input[2..]=d1..dk matches target[1..]
            int input_i = (i == 0) ? 0 : i + 1;
            unifyInputDim(ctx, 0, input_i, target_dims[i]);
          }
          unifyInputDim(ctx, 0, 1, C);

          // Optional weight input: shape [C]
          if (ctx.getNumInputs() == 3 && hasInputShape(ctx, 2)) {
            ctx.unifyInputShape(2, {C});
          }

          if (getAttribute(ctx, "reduction", "mean") == "none") {
            // output tensor is of shape (N, d1, d2, ..., dk)
            TensorShapeProto* output_shape = ctx.getOutputType(0)->mutable_tensor_type()->mutable_shape();
            for (int i = 0; i < target_rank; i++) {
              *output_shape->add_dim() = target_dims[i];
            }
          } else {
            // output is a scalar (empty shape)
            ctx.getOutputType(0)->mutable_tensor_type()->mutable_shape();
          }
        }));

ONNX_OPERATOR_SET_SCHEMA(
    Einsum,
    28,
    OpSchema().FillUsing(defs::math::utils::EinsumOpGenerator(OpSchema::all_numeric_types_ir4())));

static constexpr const char* reduction_doc_sce =
    "Type of reduction to apply to loss: none, sum, mean(default). "
    "'none': no reduction will be applied, "
    "'sum': the output will be summed. "
    "'mean': the sum of the output will be divided by the number of "
    "elements in the output.";

static bool BuildContextDependentFunctionBodySCE(
    const FunctionBodyBuildContext& ctx,
    const OpSchema& schema,
    FunctionProto& functionProto) {
  FunctionBuilder builder(functionProto);
  // Using stable implementation of LogSoftmax
  builder //
      .Const("Shape3D", std::vector<int64_t>({0, 0, -1})) //
      .Add(R"(
        X_NCD = Reshape (scores, Shape3D)
        X_NDC = Transpose <perm = [0, 2, 1]> (X_NCD)
        X_LogSM = LogSoftmax <axis = 2> (X_NDC)
        X_LogSM_NCD = Transpose <perm = [0, 2, 1]> (X_LogSM)
        X_shape = Shape (scores)
        X_Log = Reshape (X_LogSM_NCD, X_shape)
      )");

  // Review(mzs): Ideally we want to reuse the output from Log for sub-graph
  // output as well but looking at the graph resolve code it does not include
  // graph outputs as intermediate outputs, hence if intermediate X_log is
  // renamed as log_prob then it will be treated as graph output and will not be
  // available to NegativeLogLikelihoodLoss. May be my understanding is
  // incorrect or there is a bug in function population code in ORTbut I will
  // dig further to be 100%. In the meantime we just replicate the log.
  if (ctx.hasOutput(1)) {
    builder.Add("log_prob = Identity (X_Log)");
  }

  builder.Add(
      ctx.hasInput(2)
          ? "output = NegativeLogLikelihoodLoss <reduction : string = @reduction, ignore_index : int = @ignore_index> (X_Log, labels, weights)"
          : "output = NegativeLogLikelihoodLoss <reduction : string = @reduction, ignore_index : int = @ignore_index> (X_Log, labels)");

  schema.BuildFunction(functionProto);
  return true;
}

ONNX_OPERATOR_SET_SCHEMA(
    SoftmaxCrossEntropyLoss,
    13,
    OpSchema()
        .SetDoc(kDoc_SoftmaxCrossEntropyLoss_ver13)
        .Attr("reduction", reduction_doc_sce, AttributeProto::STRING, std::string("mean"))
        .Attr(
            "ignore_index",
            "Specifies a target value that is ignored and does not contribute to the input gradient. It's an optional value.",
            AttributeProto::INT,
            false)
        .Input(
            0,
            "scores",
            "The predicted outputs with shape [batch_size, class_size], or "
            "[batch_size, class_size, D1, D2 , ..., Dk], where K is the number of dimensions.",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Input(
            1,
            "labels",
            "The ground truth output tensor, with shape [batch_size], or "
            "[batch_size, D1, D2, ..., Dk], where K is the number of dimensions. "
            "Labels element value shall be in range of [0, C). "
            "If ignore_index is specified, it may have a value outside [0, C) and the label values should either be "
            "in the range [0, C) or have the value ignore_index.",
            "Tind",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            2,
            "weights",
            "A manual rescaling weight given to each class. If given, it has to "
            "be a 1D Tensor assigning weight to each of the classes. Otherwise, "
            "it is treated as if having all ones.",
            "T",
            OpSchema::Optional,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(
            0,
            "output",
            "Weighted loss float Tensor. If reduction is 'none', this has the "
            "shape of [batch_size], or [batch_size, D1, D2, ..., Dk] in case of "
            "K-dimensional loss. Otherwise, it is a scalar.",
            "T",
            OpSchema::Single,
            true,
            1,
            OpSchema::Differentiable)
        .Output(
            1,
            "log_prob",
            "Log probability tensor. If the output of softmax is prob, its value is log(prob).",
            "T",
            OpSchema::Optional,
            true,
            1,
            OpSchema::Differentiable)
        .TypeConstraint(
            "T",
            {types::Float16, types::Float, types::Double, types::BFloat16},
            "Constrain input and output types to float tensors.")
        .TypeConstraint("Tind", {types::Int32, types::Int64}, "Constrain target to integer types")
        .SetNodeDeterminism(OpSchema::NodeDeterminism::Deterministic)
        .SetContextDependentFunctionBodyBuilder(BuildContextDependentFunctionBodySCE)
        .TypeAndShapeInferenceFunction([](InferenceContext& ctx) {
          propagateElemTypeFromInputToOutput(ctx, 0, 0);
          std::string reduction = getAttribute(ctx, "reduction", "mean");
          if (reduction == "none") {
            if (hasInputShape(ctx, 1)) {
              propagateShapeFromInputToOutput(ctx, 1, 0);
            }
          } else {
            updateOutputShape(ctx, 0, TensorShapeProto());
          }

          if (ctx.getNumOutputs() == 2) {
            propagateElemTypeFromInputToOutput(ctx, 0, 1);
            propagateShapeFromInputToOutput(ctx, 0, 1);
          }
        }));

ONNX_OPERATOR_SET_SCHEMA(
    DFT,
    20,
    OpSchema()
        .SetDoc(kDoc_DFT_ver20)
        .Attr(
            "onesided",
            "If `onesided` is `1`, only values for `k` in `[0, 1, 2, ..., floor(n_fft/2) + 1]` are used or returned "
            "because the real-to-complex Fourier transform satisfies the conjugate symmetry, i.e., `X[m, k] = X[m, n_fft-k]*`, "
            "where `m` denotes \"all other dimensions\" DFT was not applied on. "
            "When `onesided=1` and `inverse=0` (forward DFT), only real input is supported and a one-sided complex spectrum is returned (RFFT). "
            "When `onesided=1` and `inverse=1` (inverse DFT), only complex input is supported and a full real signal is returned (IRFFT). "
            "Value can be `0` or `1`. Default is `0`.",
            AttributeProto::INT,
            static_cast<int64_t>(0))
        .Attr(
            "inverse",
            "Whether to perform the inverse discrete Fourier Transform. Default is 0, which corresponds to `false`.",
            AttributeProto::INT,
            static_cast<int64_t>(0))
        .Input(
            0,
            "input",
            "For real input, the following shape is expected: `[signal_dim0][signal_dim1][signal_dim2]...[signal_dimN][1]`. "
            "For complex input, the following shape is expected: `[signal_dim0][signal_dim1][signal_dim2]...[signal_dimN][2]`. "
            "The final dimension represents the real and imaginary parts of the value in that order.",
            "T1",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            1,
            "dft_length",
            "The length of the signal as a scalar. "
            "If greater than the axis dimension, the signal will be zero-padded up to `dft_length`. "
            "If less than the axis dimension, only the first `dft_length` values will be used as the signal. "
            "If not provided, the default `dft_length = signal_dim_axis`, except for the IRFFT case (`onesided=1`, `inverse=1`), in which case the default dft_length is `2 * (signal_dim_axis - 1)`.",
            "T2",
            OpSchema::Optional,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            2,
            "axis",
            "The axis as a scalar on which to perform the DFT. Default is `-2` (last signal axis). "
            "Negative value means counting dimensions from the back. Accepted range is $[-r, -2] \\cup [0, r-2]$ where `r = rank(input)`. "
            "The last dimension is for representing complex numbers and thus is an invalid axis.",
            "tensor(int64)",
            OpSchema::Optional,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(
            0,
            "output",
            "The Fourier Transform of the input vector. "
            "For standard DFT (`onesided=0`), the output shape is: `[signal_dim0][signal_dim1][signal_dim2]...[signal_dimN][2]` (complex), with `signal_dim_axis = dft_length`. "
            "For RFFT (`onesided=1`, `inverse=0`), the output shape is: `[signal_dim0][signal_dim1][signal_dim2]...[signal_dimN][2]` (one-sided complex), with `signal_dim_axis = floor(dft_length/2) + 1`. "
            "For IRFFT (`onesided=1`, `inverse=1`), the output shape is: `[signal_dim0][signal_dim1][signal_dim2]...[signal_dimN][1]` (real), where `signal_dim_axis = dft_length`.",
            "T1")
        .TypeConstraint("T1", OpSchema::all_float_types_ir4(), "Constrain input and output types to float tensors.")
        .TypeConstraint("T2", {types::Int32, types::Int64}, "Constrain scalar length types to integers.")
        .TypeAndShapeInferenceFunction([](ONNX_NAMESPACE::InferenceContext& ctx) {
          bool is_onesided = static_cast<bool>(getAttribute(ctx, "onesided", 0));
          bool inverse = static_cast<bool>(getAttribute(ctx, "inverse", 0));

          const size_t input_arg_index = 0;
          const size_t dft_length_arg_index = 1;
          const size_t axis_arg_index = 2;
          const size_t output_index = 0;

          propagateElemTypeFromInputToOutput(ctx, input_arg_index, output_index);
          if (!hasInputShape(ctx, input_arg_index)) {
            // If no shape is available for the input, skip shape inference...
            return;
          }

          auto& input_shape = getInputShape(ctx, input_arg_index);

          // The last dimension is the real and imaginary parts of the value.
          const int64_t rank = input_shape.dim_size();
          if (rank < 2) {
            fail_shape_inference("input tensor must have rank >= 2, including the complex dimension.");
          }

          // check the inputs are correct types for one-sided DFT
          if (is_onesided) {
            auto last_dim = input_shape.dim(rank - 1);
            if (inverse) {
              // Check last dimension is 2 (complex input required)
              if (last_dim.has_dim_value() && last_dim.dim_value() != 2) {
                fail_shape_inference("inverse one-sided DFT requires complex input (last dimension must be 2)");
              }
            } else {
              // Check last dimension is 1 (real input required)
              if (last_dim.has_dim_value() && last_dim.dim_value() != 1) {
                fail_shape_inference("one-sided DFT requires real input (last dimension must be 1)");
              }
            }
          }

          // In general the output shape will match the input shape exactly
          // So initialize the output shape with the input shape
          TensorShapeProto result_shape_proto = input_shape;

          // Handle when axis is an input but is not statically known
          if (ctx.hasInput(axis_arg_index) && ctx.getInputData(axis_arg_index) == nullptr) {
            // Axis is an input but is not statically known
            if (is_onesided || ctx.hasInput(dft_length_arg_index)) {
              // We don't know which axis is the signal dimension, so we cannot infer shape
              // when onesided is enabled or when dft_length_arg_index is provided
              TensorShapeProto new_shape_proto{};
              for (int i = 0; i < rank; ++i) {
                new_shape_proto.add_dim();
              }
              // Set last dimension based on operation type
              ONNX_ASSERTM(
                  rank == static_cast<int64_t>(new_shape_proto.dim_size()),
                  "rank should be equal to new_shape_proto.dim_size()")
              if (inverse && is_onesided) {
                // IRFFT: output is real-valued
                new_shape_proto.mutable_dim(rank - 1)->set_dim_value(1);
              } else {
                // Complex output
                new_shape_proto.mutable_dim(rank - 1)->set_dim_value(2);
              }
              updateOutputShape(ctx, output_index, new_shape_proto);
              return;
            } else {
              // Set last dimension based on operation type
              int dim_size = result_shape_proto.dim_size();
              if (inverse && is_onesided) {
                // IRFFT: output is real-valued
                result_shape_proto.mutable_dim(dim_size - 1)->set_dim_value(1);
              } else {
                // Complex output
                result_shape_proto.mutable_dim(dim_size - 1)->set_dim_value(2);
              }
              updateOutputShape(ctx, output_index, result_shape_proto);
              return;
            }
          }

          // Get the axis where the DFT will be performed
          int64_t axis;
          if (!ctx.hasInput(axis_arg_index)) {
            // axis is not an input. We use -2 by default
            axis = -2;
          } else {
            const TensorProto* axis_tensor = ctx.getInputData(axis_arg_index);
            ONNX_ASSERTM(axis_tensor != nullptr, "axis should not be nullptr at this point")
            // TODO(justinchuby): Create invariance checking functions to ensure shapes and sizes
            // to abstract the following logic out.
            if (axis_tensor->dims_size() != 0) {
              fail_shape_inference("axis input must be a scalar.");
            }
            axis = defs::math::utils::GetScalarValueFromTensor<int64_t>(axis_tensor);
          }

          // NOLINTNEXTLINE(readability-simplify-boolean-expr)
          if (!(-rank <= axis && axis != -1 && axis < rank - 1)) {
            fail_shape_inference(
                "axis attribute value ",
                axis,
                " is invalid for a tensor of rank ",
                rank,
                ". Valid values are '-rank <= axis && axis != -1 && axis < rank - 1'");
          }

          auto axis_idx = (axis >= 0 ? axis : axis + rank);

          // If dft_length is specified, then we should honor the shape.
          // Set the output dimension to match the dft_length on the axis.
          if (ctx.hasInput(dft_length_arg_index)) {
            // dft_length is provided
            const TensorProto* dft_length = ctx.getInputData(dft_length_arg_index);
            if (dft_length == nullptr) {
              // If we cannot read the dft_length, we cannot infer shape on the signal axis
              result_shape_proto.mutable_dim(axis_idx)->clear_dim_value();
            } else {
              if (dft_length->dims_size() != 0) {
                fail_shape_inference("dft_length input must be a scalar.");
              }
              auto dft_length_value = defs::math::utils::GetScalarValueFromTensor<int64_t>(dft_length);

              // For RFFT, output size on signal axis is floor(dft_length/2) + 1
              if (is_onesided && !inverse) {
                // RFFT: one-sided output
                auto half_signal_size = (dft_length_value / 2) + 1;
                result_shape_proto.mutable_dim(axis_idx)->set_dim_value(half_signal_size);
              } else {
                // Standard FFT/IFFT and IRFFT: full length
                result_shape_proto.mutable_dim(axis_idx)->set_dim_value(dft_length_value);
              }
            }
          } else if (is_onesided) {
            auto axis_dimension = result_shape_proto.dim(axis_idx);
            if (axis_dimension.has_dim_value()) {
              auto axis_dimension_value = axis_dimension.dim_value();
              if (inverse) {
                // IRFFT without explicit dft_length: cannot reliably infer full signal length
                // Default to even length: N = 2 * (input_size - 1)
                auto full_signal_size = checkedMultiply(2, checkedSubtract(axis_dimension_value, 1));
                result_shape_proto.mutable_dim(axis_idx)->set_dim_value(full_signal_size);
              } else {
                // RFFT without explicit dft_length: infer one-sided output size from input
                auto half_signal_size = (axis_dimension_value / 2) + 1;
                result_shape_proto.mutable_dim(axis_idx)->set_dim_value(half_signal_size);
              }
            } else {
              result_shape_proto.mutable_dim(axis_idx)->clear_dim_value();
              result_shape_proto.mutable_dim(axis_idx)->clear_dim_param();
            }
          }

          // Set the last dimension based on whether output is real or complex
          if (is_onesided && inverse) {
            // IRFFT: complex input -> real output (last dim = 1)
            result_shape_proto.mutable_dim(static_cast<int>(rank - 1))->set_dim_value(1);
          } else {
            // All other cases: complex output (last dim = 2)
            result_shape_proto.mutable_dim(static_cast<int>(rank - 1))->set_dim_value(2);
          }

          updateOutputShape(ctx, output_index, result_shape_proto);
        }));

static std::function<void(OpSchema&)> CosineSumWindowOpDocGenerator(const char* name) {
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
        "If 1, returns a window to be used as periodic function. If 0, return a symmetric window. "
        "When 'periodic' is specified, hann computes a window of length size + 1 and returns the first size points. "
        "The default value is 1. ",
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

ONNX_OPERATOR_SET_SCHEMA(
    HannWindow,
    17,
    OpSchema()
        .FillUsing(CosineSumWindowOpDocGenerator("Hann"))
        .TypeConstraint("T1", {types::Int32, types::Int64}, "Constrain the input size to int32_t or int64_t.")
        .TypeConstraint("T2", OpSchema::all_numeric_types_ir4(), "Constrain output types to numeric tensors.")
        .FunctionBody(R"ONNX(
        {
          A0 = Constant <value = float {0.5}>()
          A1 = Constant <value = float {0.5}>()
          A2 = Constant <value = float {0.0}>()
          Zero = Constant <value = float {0.0}>()
          One = Constant <value = float {1.0}>()
          Two = Constant <value = float {2.0}>()
          Tau = Constant <value = float {6.2831853}>()
          Periodic_Size_FP = Cast <to = 1> (size)
          Symmetric_Size_FP = Sub(Periodic_Size_FP, One)
          IsPeriodic = Constant <value_int : int = @periodic>()
          IsPeriodic_FP = Cast <to = 1> (IsPeriodic)
          IsSymmetric_FP = Sub(One, IsPeriodic_FP)
          Periodic_Component = Mul(Periodic_Size_FP, IsPeriodic_FP)
          Symmetric_Component = Mul(Symmetric_Size_FP, IsSymmetric_FP)
          Size_FP = Add(Periodic_Component, Symmetric_Component)
          AngularIncrement = Div (Tau, Size_FP)
          Range = Range (Zero, Periodic_Size_FP, One)
          RangeAngular = Mul (Range, AngularIncrement)
          TwoRangeAngular = Mul (RangeAngular, Two)
          CosTwoRangeAngular = Cos (TwoRangeAngular)
          A2_Component = Mul (A2, CosTwoRangeAngular)
          CosRangeAngular = Cos (RangeAngular)
          A1_Component = Mul (A1, CosRangeAngular)
          Temp0 = Sub (A0, A1_Component)
          Temp1 = Add (Temp0, A2_Component)
          output = Cast <to : int = @output_datatype> (Temp1)
        }
        )ONNX"));

ONNX_OPERATOR_SET_SCHEMA(
    HammingWindow,
    17,
    OpSchema()
        .FillUsing(CosineSumWindowOpDocGenerator("Hamming"))
        .TypeConstraint("T1", {types::Int32, types::Int64}, "Constrain the input size to int32_t or int64_t.")
        .TypeConstraint("T2", OpSchema::all_numeric_types_ir4(), "Constrain output types to numeric tensors.")
        .FunctionBody(R"ONNX(
        {
          A0 = Constant <value = float {0.54347826087}>()
          A1 = Constant <value = float {0.45652173913}>()
          A2 = Constant <value = float {0.0}>()
          Zero = Constant <value = float {0.0}>()
          One = Constant <value = float {1.0}>()
          Two = Constant <value = float {2.0}>()
          Tau = Constant <value = float {6.2831853}>()
          Periodic_Size_FP = Cast <to = 1> (size)
          Symmetric_Size_FP = Sub(Periodic_Size_FP, One)
          IsPeriodic = Constant <value_int : int = @periodic>()
          IsPeriodic_FP = Cast <to = 1> (IsPeriodic)
          IsSymmetric_FP = Sub(One, IsPeriodic_FP)
          Periodic_Component = Mul(Periodic_Size_FP, IsPeriodic_FP)
          Symmetric_Component = Mul(Symmetric_Size_FP, IsSymmetric_FP)
          Size_FP = Add(Periodic_Component, Symmetric_Component)
          AngularIncrement = Div (Tau, Size_FP)
          Range = Range (Zero, Periodic_Size_FP, One)
          RangeAngular = Mul (Range, AngularIncrement)
          TwoRangeAngular = Mul (RangeAngular, Two)
          CosTwoRangeAngular = Cos (TwoRangeAngular)
          A2_Component = Mul (A2, CosTwoRangeAngular)
          CosRangeAngular = Cos (RangeAngular)
          A1_Component = Mul (A1, CosRangeAngular)
          Temp0 = Sub (A0, A1_Component)
          Temp1 = Add (Temp0, A2_Component)
          output = Cast <to : int = @output_datatype> (Temp1)
        }
        )ONNX"));

ONNX_OPERATOR_SET_SCHEMA(
    BlackmanWindow,
    17,
    OpSchema()
        .FillUsing(CosineSumWindowOpDocGenerator("Blackman"))
        .TypeConstraint("T1", {types::Int32, types::Int64}, "Constrain the input size to int32_t or int64_t.")
        .TypeConstraint("T2", OpSchema::all_numeric_types_ir4(), "Constrain output types to numeric tensors.")
        .FunctionBody(R"ONNX(
        {
          A0 = Constant <value = float {0.42}>()
          A1 = Constant <value = float {0.5}>()
          A2 = Constant <value = float {0.08}>()
          Zero = Constant <value = float {0.0}>()
          One = Constant <value = float {1.0}>()
          Two = Constant <value = float {2.0}>()
          Tau = Constant <value = float {6.2831853}>()
          Periodic_Size_FP = Cast <to = 1> (size)
          Symmetric_Size_FP = Sub(Periodic_Size_FP, One)
          IsPeriodic = Constant <value_int : int = @periodic>()
          IsPeriodic_FP = Cast <to = 1> (IsPeriodic)
          IsSymmetric_FP = Sub(One, IsPeriodic_FP)
          Periodic_Component = Mul(Periodic_Size_FP, IsPeriodic_FP)
          Symmetric_Component = Mul(Symmetric_Size_FP, IsSymmetric_FP)
          Size_FP = Add(Periodic_Component, Symmetric_Component)
          AngularIncrement = Div (Tau, Size_FP)
          Range = Range (Zero, Periodic_Size_FP, One)
          RangeAngular = Mul (Range, AngularIncrement)
          TwoRangeAngular = Mul (RangeAngular, Two)
          CosTwoRangeAngular = Cos (TwoRangeAngular)
          A2_Component = Mul (A2, CosTwoRangeAngular)
          CosRangeAngular = Cos (RangeAngular)
          A1_Component = Mul (A1, CosRangeAngular)
          Temp0 = Sub (A0, A1_Component)
          Temp1 = Add (Temp0, A2_Component)
          output = Cast <to : int = @output_datatype> (Temp1)
        }
        )ONNX"));

// Negative bin indices wrap from the last row; later nonnegative
// writes take precedence when both indices address the same row.
static constexpr const char* kMelWeightMatrixFunctionBody29 = R"ONNX(
        {
          Zero = Constant <value = int64 {0}>()
          One = Constant <value = int64 {1}>()
          Two = Constant <value = int64 {2}>()
          Axis1 = Constant <value = int64[1] {1}>()
          ZeroDouble = Constant <value = double {0}>()
          SevenHundred = Constant <value = double {700}>()
          MelScale = Constant <value = double {2595}>()
          Ten = Constant <value = double {10}>()
          LogTen = Log (Ten)
          EdgeScale = CastLike (SevenHundred, lower_edge_hertz)
          EdgeMelScale = CastLike (MelScale, lower_edge_hertz)
          LowRatio = Div (lower_edge_hertz, EdgeScale)
          HighRatio = Div (upper_edge_hertz, EdgeScale)
          LowLog = Log1p (LowRatio)
          HighLog = Log1p (HighRatio)
          LowScaled = Mul (LowLog, EdgeMelScale)
          HighScaled = Mul (HighLog, EdgeMelScale)
          LowDouble = Cast <to = 11> (LowScaled)
          HighDouble = Cast <to = 11> (HighScaled)
          LowMel = Div (LowDouble, LogTen)
          HighMel = Div (HighDouble, LogTen)
          Bands = Cast <to = 7> (num_mel_bins)
          DftLength = Cast <to = 7> (dft_length)
          SampleRate = Cast <to = 11> (sample_rate)
          PointCount = Add (Bands, Two)
          PointCountDouble = Cast <to = 11> (PointCount)
          MelSpan = Sub (HighMel, LowMel)
          MelStep = Div (MelSpan, PointCountDouble)
          PointIndices = Range (Zero, PointCount, One)
          PointIndicesDouble = Cast <to = 11> (PointIndices)
          MelOffsets = Mul (PointIndicesDouble, MelStep)
          MelPoints = Add (MelOffsets, LowMel)
          InverseScaled = Div (MelPoints, MelScale)
          Exponents = Mul (InverseScaled, LogTen)
          FrequenciesUnscaled = Expm1 (Exponents)
          Frequencies = Mul (FrequenciesUnscaled, SevenHundred)
          DftPlusOne = Add (DftLength, One)
          DftScale = Cast <to = 11> (DftPlusOne)
          ScaledFrequencies = Mul (DftScale, Frequencies)
          BinRatios = Div (ScaledFrequencies, SampleRate)
          BinFloors = Floor (BinRatios)
          Bins = Cast <to = 7> (BinFloors)
          BandIndices = Range (Zero, Bands, One)
          CenterIndices = Add (BandIndices, One)
          RightIndices = Add (BandIndices, Two)
          Left = Gather (Bins, BandIndices)
          Center = Gather (Bins, CenterIndices)
          Right = Gather (Bins, RightIndices)
          HalfDftLength = Div (DftLength, Two)
          RowCount = Add (HalfDftLength, One)
          Rows = Range (Zero, RowCount, One)
          RowsColumn = Unsqueeze (Rows, Axis1)
          WrappedRows = Sub (RowsColumn, RowCount)
          RightLast = Sub (Right, One)
          LastWritten = Max (Center, RightLast)
          AboveLeft = GreaterOrEqual (RowsColumn, Left)
          BelowLast = LessOrEqual (RowsColumn, LastWritten)
          PositiveWritten = And (AboveLeft, BelowLast)
          LogicalRows = Where (PositiveWritten, RowsColumn, WrappedRows)
          RisingWidth = Sub (Center, Left)
          FallingWidth = Sub (Right, Center)
          SafeRisingWidth = Max (RisingWidth, One)
          SafeFallingWidth = Max (FallingWidth, One)
          RisingDenominator = Cast <to = 11> (SafeRisingWidth)
          FallingDenominator = Cast <to = 11> (SafeFallingWidth)
          RisingOffset = Sub (LogicalRows, Left)
          FallingOffset = Sub (Right, LogicalRows)
          RisingNumerator = Cast <to = 11> (RisingOffset)
          FallingNumerator = Cast <to = 11> (FallingOffset)
          RisingSlope = Div (RisingNumerator, RisingDenominator)
          FallingSlope = Div (FallingNumerator, FallingDenominator)
          HasRising = GreaterOrEqual (Center, Left)
          HasFalling = Greater (Right, Center)
          HasPeak = Or (HasRising, HasFalling)
          PeakValue = Cast <to = 11> (HasPeak)
          BelowCenter = Less (LogicalRows, Center)
          RisingStart = GreaterOrEqual (LogicalRows, Left)
          FallingEnd = Less (LogicalRows, Right)
          AtPeak = Equal (LogicalRows, Center)
          SlopeMask = Where (BelowCenter, RisingStart, FallingEnd)
          SelectedSlope = Where (BelowCenter, RisingSlope, FallingSlope)
          SlopeOutput = Where (SlopeMask, SelectedSlope, ZeroDouble)
          Weights = Where (AtPeak, PeakValue, SlopeOutput)
          output = Cast <to : int = @output_datatype> (Weights)
        }
        )ONNX";

ONNX_OPERATOR_SET_SCHEMA(
    MelWeightMatrix,
    17,
    OpSchema()
        .SetDoc(kDoc_MelWeightMatrix_ver17)
        .Attr(
            "output_datatype",
            "The data type of the output tensor. "
            "Strictly must be one of the values from DataType enum in TensorProto whose values correspond to T3. "
            "The default value is 1 = FLOAT. ",
            AttributeProto::INT,
            static_cast<int64_t>(TensorProto_DataType_FLOAT))
        .Input(
            0,
            "num_mel_bins",
            "The number of bands in the mel spectrum.",
            "T1",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            1,
            "dft_length",
            "The size of the original DFT. "
            "The size of the original DFT is used to infer the size of the onesided DFT, which is understood to be floor(dft_length/2) + 1, i.e. the spectrogram only contains the nonredundant DFT bins.",
            "T1",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            2,
            "sample_rate",
            "Samples per second of the input signal used to create the spectrogram. Used to figure out the frequencies corresponding to each spectrogram bin, which dictates how they are mapped into the mel scale.",
            "T1",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            3,
            "lower_edge_hertz",
            "Lower bound on the frequencies to be included in the mel spectrum. This corresponds to the lower edge of the lowest triangular band.",
            "T2",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Input(
            4,
            "upper_edge_hertz",
            "The desired top edge of the highest frequency band.",
            "T2",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .Output(
            0,
            "output",
            "The Mel Weight Matrix. "
            "The output has the shape: [floor(dft_length/2) + 1][num_mel_bins].",
            "T3",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
        .TypeConstraint("T1", {types::Int32, types::Int64}, "Constrain to integer tensors.")
        .TypeConstraint(
            "T2",
            {types::Float, types::Float16, types::Double, types::BFloat16},
            "Constrain to float tensors")
        .TypeConstraint("T3", OpSchema::all_numeric_types_ir4(), "Constrain to any numerical types.")
        .TypeAndShapeInferenceFunction([](ONNX_NAMESPACE::InferenceContext& ctx) {
          auto output_datatype = getAttribute(ctx, "output_datatype", static_cast<int64_t>(TensorProto_DataType_FLOAT));
          updateOutputElemType(ctx, 0, narrow<int32_t>(output_datatype));

          if (!hasInputShape(ctx, 0) || !hasInputShape(ctx, 1)) {
            return;
          }

          const auto num_mel_bins = ctx.getInputData(0);
          const auto dft_length = ctx.getInputData(1);
          if (nullptr == num_mel_bins || nullptr == dft_length) {
            return;
          }

          int64_t num_mel_bins_value = -1;
          int64_t dft_length_value = -1;
          if (num_mel_bins->dims_size() != 0) {
            fail_shape_inference("num_mel_bins input must be scalar.");
          }
          num_mel_bins_value = defs::math::utils::GetScalarValueFromTensor<int64_t>(num_mel_bins);

          if (dft_length->dims_size() != 0) {
            fail_shape_inference("dft_length input must be scalar.");
          }
          dft_length_value = defs::math::utils::GetScalarValueFromTensor<int64_t>(dft_length);

          if (num_mel_bins_value > 0 && dft_length_value > 0) {
            ONNX_NAMESPACE::TensorShapeProto result_shape;
            result_shape.add_dim()->set_dim_value(static_cast<int64_t>((dft_length_value / 2) + 1));
            result_shape.add_dim()->set_dim_value(num_mel_bins_value);
            updateOutputShape(ctx, 0, result_shape);
          }
        })
        .FunctionBody(kMelWeightMatrixFunctionBody29, 29));

ONNX_OPERATOR_SET_SCHEMA(
    STFT,
    17,
    OpSchema()
        .SetDoc(kDoc_STFT_ver17)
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
        .Input(
            0,
            "signal",
            "Input tensor representing a real or complex valued signal. "
            "For real input, the following shape is expected: [batch_size][signal_length][1]. "
            "For complex input, the following shape is expected: [batch_size][signal_length][2], where "
            "[batch_size][signal_length][0] represents the real component and [batch_size][signal_length][1] represents the imaginary component of the signal. "
            "The tensor is expected to have rank 3.",
            "T1",
            OpSchema::Single,
            true,
            1,
            OpSchema::NonDifferentiable)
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
        .TypeAndShapeInferenceFunction([](ONNX_NAMESPACE::InferenceContext& ctx) {
          propagateElemTypeFromInputToOutput(ctx, 0, 0);
          if (!hasInputShape(ctx, 0)) {
            return;
          }

          auto& input_shape = getInputShape(ctx, 0);
          if (input_shape.dim_size() != 3) {
            fail_shape_inference("Input 0 (signal) must have rank 3.");
          }

          const auto& complex_dim = input_shape.dim(2);
          if (complex_dim.has_dim_value() && complex_dim.dim_value() != 1 && complex_dim.dim_value() != 2) {
            fail_shape_inference("The last dimension of signal must have size 1 (real) or 2 (complex).");
          }

          const int64_t onesided = getAttribute(ctx, "onesided", 1);
          if (onesided != 0 && onesided != 1) {
            fail_shape_inference("Attribute onesided must be 0 or 1.");
          }
          if (onesided == 1 && complex_dim.has_dim_value() && complex_dim.dim_value() != 1) {
            fail_shape_inference("One-sided STFT requires real input (signal's last dimension must be 1).");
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
            frame_step_value = defs::math::utils::GetScalarValueFromTensor<int64_t>(frame_step);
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
            frame_length_value = defs::math::utils::GetScalarValueFromTensor<int64_t>(frame_length);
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
        }));
} // namespace ONNX_NAMESPACE
