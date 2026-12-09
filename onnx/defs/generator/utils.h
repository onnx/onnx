// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

#include "onnx/defs/schema.h"
#include "onnx/defs/tensor_proto_util.h"

namespace ONNX_NAMESPACE {

void ConstantOpInference(InferenceContext& ctx);

template <typename T>
int64_t compute_output_dim_for_range(const TensorProto* start, const TensorProto* limit, const TensorProto* delta) {
  if (!start->dims().empty() || !limit->dims().empty() || !delta->dims().empty()) {
    fail_shape_inference("Input to 'Range' op should be scalars (Tensor with only one element and shape empty)");
  }

  const auto start_data = ParseData<T>(start);
  const auto limit_data = ParseData<T>(limit);
  const auto delta_data = ParseData<T>(delta);

  if constexpr (std::is_integral_v<T>) {
    const auto start_value = start_data[0];
    const auto limit_value = limit_data[0];
    const auto delta_value = delta_data[0];
    if (delta_value == 0) {
      fail_shape_inference("Input 'delta' of 'Range' must not be zero");
    }
    const bool increasing = delta_value > 0;
    if ((increasing && limit_value <= start_value) || (!increasing && limit_value >= start_value)) {
      return 0;
    }

    // Unsigned subtraction gives the exact distance across the signed boundary,
    // and can also represent the magnitude of the minimum negative step.
    using U = std::make_unsigned_t<T>;
    const U distance = increasing ? static_cast<U>(limit_value) - static_cast<U>(start_value)
                                  : static_cast<U>(start_value) - static_cast<U>(limit_value);
    const U step = increasing ? static_cast<U>(delta_value) : U{0} - static_cast<U>(delta_value);
    const U n = distance / step + (distance % step != 0);
    if (n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      fail_shape_inference("The output dimension of 'Range' exceeds int64");
    }
    return static_cast<int64_t>(n);
  }

  // Converting a NaN, an infinity or a value past the int64 range is undefined behaviour,
  // so reject those inputs the way the integral path does.
  if (!std::isfinite(start_data[0]) || !std::isfinite(limit_data[0]) || !std::isfinite(delta_data[0])) {
    fail_shape_inference("Inputs 'start', 'limit' and 'delta' of 'Range' must be finite");
  }
  if (delta_data[0] == 0) {
    fail_shape_inference("Input 'delta' of 'Range' must not be zero");
  }

  const double count = ceil((1.0 * (limit_data[0] - start_data[0])) / delta_data[0]);
  if (!std::isfinite(count)) {
    fail_shape_inference("The output dimension of 'Range' is not finite");
  }
  if (count <= 0) {
    return 0;
  }
  // 2^63 is exactly representable as a double; int64 max is not.
  if (count >= 9223372036854775808.0) {
    fail_shape_inference("The output dimension of 'Range' exceeds int64");
  }
  return static_cast<int64_t>(count);
}

} // namespace ONNX_NAMESPACE
