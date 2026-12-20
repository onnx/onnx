// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#if defined(__has_include)
#if __has_include(<bit>)
#include <bit>
#endif
#endif

namespace ONNX_NAMESPACE {

// Determine if the processor is little endian or not
#if defined(__cpp_lib_endian) && __cpp_lib_endian >= 201907L
constexpr bool is_processor_little_endian() noexcept {
  return std::endian::native == std::endian::little;
}
#else
inline bool is_processor_little_endian() noexcept {
  constexpr std::int32_t value = 1;
  return reinterpret_cast<const std::uint8_t*>(&value)[0] == 1;
}
#endif

} // namespace ONNX_NAMESPACE
