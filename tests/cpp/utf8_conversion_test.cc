// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#ifdef _WIN32
#include <string>

#include "gtest/gtest.h"
#include "onnx/common/path.h"
namespace ONNX_NAMESPACE::Test {

// "世界，你好！" as UTF-8 bytes: a u8 literal has type const char8_t[] in C++20.
constexpr const char* kUtf8Text = "\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x8c\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x81";

TEST(UTF8Test, WideStringConversion) {
  std::string utf8_str(kUtf8Text);
  EXPECT_EQ(ONNX_NAMESPACE::wstring_to_utf8str(ONNX_NAMESPACE::utf8str_to_wstring(utf8_str)), utf8_str);
}

#ifndef ONNX_NO_EXCEPTIONS
TEST(UTF8Test, InvalidUtf8Rejected) {
  // Raw wchar_t bytes are not valid UTF-8 — must be rejected (fail-closed).
  std::string utf8_str(kUtf8Text);
  auto wstr = ONNX_NAMESPACE::utf8str_to_wstring(utf8_str);
  std::string raw_bytes(reinterpret_cast<const char*>(wstr.c_str()), sizeof(std::wstring::value_type) * wstr.size());
  EXPECT_THROW(ONNX_NAMESPACE::utf8str_to_wstring(raw_bytes), ONNX_NAMESPACE::checker::ValidationError);
}
#endif
} // namespace ONNX_NAMESPACE::Test
#endif
