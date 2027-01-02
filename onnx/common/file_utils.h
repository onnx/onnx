// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>

#include <filesystem> // NOLINT(build/c++17)
#include <fstream>
#include <limits>
#include <string>

#ifdef _WIN32
#include "onnx/common/path.h"
#else
#include <fcntl.h>
#include <sys/stat.h>

#include "onnx/common/scoped_resource.h"
#endif
#include "onnx/checker.h"

namespace ONNX_NAMESPACE {

namespace detail {
struct ProtoParseResult {
  bool parsed;
  bool has_remaining_data;
};

template <typename T>
ProtoParseResult ParseWholeProto(google::protobuf::io::ZeroCopyInputStream& input, T& proto, int total_bytes_limit) {
  bool parsed = false;
  {
    google::protobuf::io::CodedInputStream coded_input(&input);
    coded_input.SetTotalBytesLimit(total_bytes_limit);
    parsed = proto.ParseFromCodedStream(&coded_input) && coded_input.ConsumedEntireMessage();
  }
  // The coded stream returns any unread bytes to input on destruction. Check
  // for physical EOF too, since reaching its byte limit can end parsing early.
  const void* remaining_data = nullptr;
  int remaining_size = 0;
  const bool has_remaining_data = input.Next(&remaining_data, &remaining_size);
  return {.parsed = parsed, .has_remaining_data = has_remaining_data};
}
} // namespace detail

template <typename T>
void LoadProtoFromPath(const std::string& proto_path, T& proto) {
  constexpr int total_bytes_limit = std::numeric_limits<int>::max();
#ifdef _WIN32
  std::filesystem::path proto_u8_path(utf8str_to_wstring(proto_path));
  std::fstream proto_stream(proto_u8_path, std::ios::in | std::ios::binary);
  if (!proto_stream.good()) {
    fail_check("Unable to open proto file: ", proto_path, ". Please check if it is a valid proto. ");
  }
  std::error_code size_ec;
  const std::uintmax_t file_size = std::filesystem::file_size(proto_u8_path, size_ec);
  if (!size_ec && file_size > static_cast<std::uintmax_t>(total_bytes_limit)) {
    fail_check(
        "Unable to parse proto from file: ", proto_path, ". Please check if it is a valid protobuf file of proto. ");
  }
  google::protobuf::io::IstreamInputStream input(&proto_stream);
  const auto result = detail::ParseWholeProto(input, proto, total_bytes_limit);
  const bool read_failed = proto_stream.bad() || (proto_stream.fail() && !proto_stream.eof());
#else
  // A blocking open of a FIFO waits until a writer appears, possibly forever.
  // Open without blocking, then restore blocking reads so a pipe with a writer
  // (such as /dev/stdin) is still read to its end.
  ScopedFd fd(open(proto_path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC));
  const int fd_flags = fd.get() < 0 ? -1 : fcntl(fd.get(), F_GETFL);
  const int blocking_flags =
      static_cast<int>(static_cast<unsigned int>(fd_flags) & ~static_cast<unsigned int>(O_NONBLOCK));
  if (fd_flags < 0 || fcntl(fd.get(), F_SETFL, blocking_flags) != 0) {
    fail_check("Unable to open proto file: ", proto_path, ". Please check if it is a valid proto. ");
  }
  struct stat file_stat{};
  if (fstat(fd.get(), &file_stat) == 0 && S_ISREG(file_stat.st_mode) &&
      file_stat.st_size > static_cast<off_t>(total_bytes_limit)) {
    fail_check(
        "Unable to parse proto from file: ", proto_path, ". Please check if it is a valid protobuf file of proto. ");
  }
  google::protobuf::io::FileInputStream input(fd.get());
  input.SetCloseOnDelete(false);
  const auto result = detail::ParseWholeProto(input, proto, total_bytes_limit);
  const bool read_failed = input.GetErrno() != 0;
#endif
  if (read_failed) {
    fail_check("Unable to read proto file: ", proto_path, ". Please check if it is a valid proto. ");
  }
  if (!result.parsed || result.has_remaining_data) {
    fail_check(
        "Unable to parse proto from file: ", proto_path, ". Please check if it is a valid protobuf file of proto. ");
  }
}
} // namespace ONNX_NAMESPACE
