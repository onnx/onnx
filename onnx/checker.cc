// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx/checker.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cstdint>
#include <filesystem> // NOLINT(build/c++17)
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx/common/file_utils.h"
#include "onnx/common/path.h"
#include "onnx/common/proto_util.h"
#include "onnx/common/safe_math.h"
#include "onnx/common/scoped_resource.h"
#include "onnx/defs/tensor_proto_util.h"
#include "onnx/shape_inference/implementation.h"

#ifdef _WIN32
#include <Windows.h>
#include <fcntl.h>
#include <io.h>
// onnx/common/path.h undefines OPTIONAL to avoid a protobuf enum conflict;
// winternl.h still uses it as a parameter annotation.
#ifndef OPTIONAL
#define OPTIONAL
#define ONNX_UNDEF_OPTIONAL_AFTER_WINTERNL
#endif
#include <winternl.h>
#ifdef ONNX_UNDEF_OPTIONAL_AFTER_WINTERNL
#undef OPTIONAL
#undef ONNX_UNDEF_OPTIONAL_AFTER_WINTERNL
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// Kernel-level path containment: prefer openat2 (Linux 5.6+) or
// O_RESOLVE_BENEATH (FreeBSD 13+, macOS 15+) when available.
#ifdef __linux__
#include <sys/syscall.h>
#ifdef SYS_openat2
#define ONNX_HAS_OPENAT2
#if __has_include(<linux/openat2.h>)
#include <linux/openat2.h>
#else
struct open_how {
  uint64_t flags;
  uint64_t mode;
  uint64_t resolve;
};
#define RESOLVE_NO_SYMLINKS 0x04
#define RESOLVE_BENEATH 0x08
#endif
#endif // SYS_openat2
#endif // __linux__

#ifdef O_RESOLVE_BENEATH
#define ONNX_HAS_RESOLVE_BENEATH
#endif

#endif // _WIN32

namespace ONNX_NAMESPACE::checker {

#define enforce_has_field(proto, field)                                                                          \
  do {                                                                                                           \
    if (!(proto).has_##field()) {                                                                                \
      fail_check_with_code(                                                                                      \
          error_code::kRequiredFieldMissing, "Field '", #field, "' of '", #proto, "' is required but missing."); \
    }                                                                                                            \
  } while (0)

#define enforce_non_empty_field(proto, field)                                                                      \
  do {                                                                                                             \
    if ((proto).field().empty()) {                                                                                 \
      fail_check_with_code(                                                                                        \
          error_code::kRequiredFieldEmpty, "Field '", #field, "' of '", #proto, "' is required to be non-empty."); \
    }                                                                                                              \
  } while (0)

// Returns the IR version that introduced the given tensor data type, or 0 for
// data types that have been available since the first IR version.
static int min_ir_version_for_data_type(int32_t data_type) {
  switch (data_type) {
    case TensorProto::BFLOAT16:
      return 0x00000004;
    case TensorProto::FLOAT8E4M3FN:
    case TensorProto::FLOAT8E4M3FNUZ:
    case TensorProto::FLOAT8E5M2:
    case TensorProto::FLOAT8E5M2FNUZ:
      return 0x00000009;
    case TensorProto::UINT4:
    case TensorProto::INT4:
      return 0x0000000A;
    case TensorProto::FLOAT4E2M1:
      return 0x0000000B;
    case TensorProto::FLOAT8E8M0:
      return 0x0000000C;
    case TensorProto::UINT2:
    case TensorProto::INT2:
      return 0x0000000D;
    case TensorProto::FLOAT6E2M3:
    case TensorProto::FLOAT6E3M2:
      return 0x0000000E;
    default:
      return 0;
  }
}

static void check_data_type_ir_version(int32_t data_type, std::string_view name, const CheckerContext& ctx) {
  if (data_type != TensorProto::UNDEFINED && !TensorProto::DataType_IsValid(data_type)) {
    fail_check("Data type ", data_type, " used by '", name, "' is not a valid TensorProto::DataType.");
  }
  const int min_ir_version = min_ir_version_for_data_type(data_type);
  // A non-positive IR version means the context does not carry one (e.g. a
  // default-constructed CheckerContext), so there is nothing to check against.
  if (ctx.get_ir_version() > 0 && ctx.get_ir_version() < min_ir_version) {
    fail_check_with_code(
        error_code::kDataTypeRequiresNewerIrVersion,
        "Data type ",
        Utils::DataTypeUtils::ToDataTypeString(data_type),
        " used by '",
        name,
        "' requires IR version >= ",
        min_ir_version,
        ", but the IR version is ",
        ctx.get_ir_version(),
        ".");
  }
}

static void check_type_ir_version(const TypeProto& type, std::string_view name, const CheckerContext& ctx) {
  switch (type.value_case()) {
    case TypeProto::kTensorType:
      check_data_type_ir_version(type.tensor_type().elem_type(), name, ctx);
      break;
    case TypeProto::kSparseTensorType:
      check_data_type_ir_version(type.sparse_tensor_type().elem_type(), name, ctx);
      break;
    case TypeProto::kSequenceType:
      check_type_ir_version(type.sequence_type().elem_type(), name, ctx);
      break;
    case TypeProto::kOptionalType:
      check_type_ir_version(type.optional_type().elem_type(), name, ctx);
      break;
    case TypeProto::kMapType:
      check_data_type_ir_version(type.map_type().key_type(), name, ctx);
      check_type_ir_version(type.map_type().value_type(), name, ctx);
      break;
    default:
      break;
  }
}

void check_value_info(const ValueInfoProto& value_info, const CheckerContext& ctx) {
  enforce_non_empty_field(value_info, name);
  check_type_ir_version(value_info.type(), value_info.name(), ctx);
  // Relax constraint for subgraph input/output.
  if (!ctx.is_main_graph())
    return;
  enforce_has_field(value_info, type);
  const auto value_case = value_info.type().value_case();
  switch (value_case) {
    case TypeProto::kTensorType: {
      const auto& type = value_info.type().tensor_type();
      enforce_has_field(type, elem_type);
      if (type.elem_type() == TensorProto::UNDEFINED) {
        fail_check("Field 'elem_type' of 'tensor_type' must not be UNDEFINED.");
      }
      enforce_has_field(type, shape);
    } break;
    case TypeProto::kOptionalType: {
      const auto& type = value_info.type().optional_type();
      enforce_has_field(type, elem_type);
    } break;
    case TypeProto::kSequenceType: {
      const auto& type = value_info.type().sequence_type();
      enforce_has_field(type, elem_type);
    } break;
    case TypeProto::kMapType: {
      const auto& type = value_info.type().map_type();
      enforce_has_field(type, key_type);
      if (type.key_type() == TensorProto::UNDEFINED) {
        fail_check("Field 'key_type' of 'map_type' must not be UNDEFINED.");
      }
      enforce_has_field(type, value_type);
    } break;
    case TypeProto::kOpaqueType: {
      const auto& type = value_info.type().opaque_type();
      enforce_non_empty_field(type, name);
    } break;
    case TypeProto::kSparseTensorType: {
      const auto& type = value_info.type().sparse_tensor_type();
      enforce_has_field(type, elem_type);
      if (type.elem_type() == TensorProto::UNDEFINED) {
        fail_check("Field 'elem_type' of 'sparse_tensor_type' must not be UNDEFINED.");
      }
      enforce_has_field(type, shape);
    } break;

    default:
      fail_check("Unrecognized type value case (value_info name: ", value_info.name(), "): ", value_case);
  }
}

// Returns the number of bytes the tensor's data must have for its declared shape and
// type: either a packed sub-byte type (2, 4 or 4/3 elements per byte) or a regular,
// byte-aligned type. Returns 0 for types without a fixed size, such as STRING.
static int64_t expected_raw_data_bytes(const TensorProto& tensor, int64_t nelem) {
  const int64_t bit_width = ElementBitWidth(tensor.data_type());
  if (bit_width < 0) {
    return 0;
  }
  if (bit_width == 2 || bit_width == 4) {
    const int64_t elements_per_byte = 8 / bit_width;
    return (nelem / elements_per_byte) + (nelem % elements_per_byte != 0);
  }
  if (bit_width == 6) {
    int64_t expected_bits = 0;
    if (checked_mul_overflow(nelem, bit_width, &expected_bits)) {
      fail_check(
          "TensorProto (tensor name: ", tensor.name(), ") has a shape too large to validate against its data type.");
    }
    return (expected_bits / 8) + (expected_bits % 8 != 0);
  }
  int64_t expected_bytes = 0;
  if (checked_mul_overflow(nelem, bit_width / 8, &expected_bytes)) {
    fail_check(
        "TensorProto (tensor name: ", tensor.name(), ") has a shape too large to validate against its data type.");
  }
  return expected_bytes;
}

// Parses the value of an external_data "offset" or "length" entry, which must be a
// non-negative decimal integer.
static int64_t parse_external_data_integer(const StringStringEntryProto& entry, std::string_view tensor_name) {
  const std::string& value = entry.value();
  const char* end = value.data() + value.size();
  int64_t result = -1;
  const auto [ptr, ec] = std::from_chars(value.data(), end, result);
  if (ec != std::errc() || ptr != end || result < 0) {
    fail_check_with_code(
        error_code::kExternalDataEntryInvalid,
        "External data ",
        entry.key(),
        " of TensorProto (tensor name: ",
        tensor_name,
        ") must be a non-negative integer, but it is '",
        value,
        "'.");
  }
  return result;
}

// True if `pred` holds for a component of a lexically normalized path. '\\'
// separates components on every platform, as it does on Windows, so that a
// location such as "..\\data.bin" written on Linux or macOS cannot point outside
// the model directory once it is read on Windows.
template <typename Pred>
static bool any_path_component(const std::filesystem::path& normalized_path, Pred pred) {
  // A Windows drive prefix is not part of the first component: "C:..\\data.bin"
  // must be checked as "..\\data.bin", not as a component named "C:..".
  const std::string path_str = path_to_utf8(normalized_path.relative_path());
  std::string_view rest = path_str;
  while (true) {
    const auto end = rest.find_first_of("/\\");
    if (pred(rest.substr(0, end))) {
      return true;
    }
    if (end == std::string_view::npos) {
      return false;
    }
    rest.remove_prefix(end + 1);
  }
}

// True if a lexically normalized path still has a '..' component, so it points
// outside the directory it is relative to. Names that merely contain two dots,
// such as "model..weights.bin", do not count.
static bool has_parent_directory_component(const std::filesystem::path& normalized_path) {
  return any_path_component(normalized_path, [](std::string_view part) { return part == ".."; });
}

// True if a path has a component made only of dots and spaces, such as "..." or
// ".. ". Windows trims trailing dots and spaces from each component, so it reads
// such a component as the current or parent directory.
static bool has_dots_and_spaces_component(const std::filesystem::path& normalized_path) {
  return any_path_component(normalized_path, [](std::string_view part) {
    return !part.empty() && part.find_first_not_of(". ") == std::string_view::npos;
  });
}

#ifndef _WIN32
namespace {

// The model directory that check_model(path) keeps open on this thread. It is
// not a member of CheckerContext, so that the layout of that public class does
// not change for callers built with older headers.
struct PinnedModelDir {
  int fd = -1;
  std::string path;
};
thread_local PinnedModelDir pinned_model_dir;

class PinnedModelDirScope final {
 public:
  PinnedModelDirScope(int fd, const std::string& path) : previous_(std::move(pinned_model_dir)) {
    pinned_model_dir.fd = fd;
    pinned_model_dir.path = path;
  }
  ~PinnedModelDirScope() {
    pinned_model_dir = std::move(previous_);
  }
  PinnedModelDirScope(const PinnedModelDirScope&) = delete;
  PinnedModelDirScope& operator=(const PinnedModelDirScope&) = delete;
  PinnedModelDirScope(PinnedModelDirScope&&) = delete;
  PinnedModelDirScope& operator=(PinnedModelDirScope&&) = delete;

 private:
  PinnedModelDir previous_;
};

// Returns -1 if the directory of this context is not kept open.
int get_model_dir_fd(const CheckerContext& ctx) {
  return ctx.model_dir_from_path() && ctx.get_model_dir() == pinned_model_dir.path ? pinned_model_dir.fd : -1;
}

} // namespace
#endif

#ifdef _WIN32
// NtCreateFile uses NT names, while the lexical path checks use Win32 names.
// Apply the same name rules to every component below a possible drive prefix.
static void check_windows_component_names(
    const std::filesystem::path& relative_path,
    const std::string& location,
    const std::string& tensor_name) {
  for (const auto& component : relative_path.relative_path()) {
    const auto name = component.native();
    if (!name.empty() && (name.back() == L'.' || name.back() == L' ' || name.find(L':') != std::wstring::npos)) {
      fail_check_with_code(
          error_code::kExternalDataLocationInvalid,
          "Tensor ",
          tensor_name,
          " external data path has a Windows-ambiguous component: ",
          location);
    }
  }
}

// Win32 calls open a device instead of a file for names such as "NUL", while
// NtCreateFile would create a file that those calls cannot open again. Which
// names are affected depends on the Windows version, so ask Windows.
static void check_not_windows_device(
    const std::filesystem::path& data_path,
    const std::string& location,
    const std::string& tensor_name) {
  std::error_code ec;
  const auto full_path = std::filesystem::absolute(data_path, ec).native();
  // A device is "\\.\NUL". A longer "\\.\C:\..." path can name a file.
  if (ec || (full_path.starts_with(L"\\\\.\\") && full_path.find_first_of(L"\\/", 4) == std::wstring::npos)) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Tensor ",
        tensor_name,
        " external data path names a Windows device: ",
        location);
  }
}
#endif

// Checks what can be known about an external data location without the file
// system: it must be a non-empty relative path that names a file and has no '..'
// component. Returns the location in normalized form. Used both when reading
// and when writing external data.
static std::filesystem::path check_external_data_location_syntax(
    const std::string& base_dir,
    const std::string& location,
    const std::string& tensor_name) {
  // The system calls that open the file end a name at the first NUL byte, so
  // they would see a different path than the checks below.
  if (location.find('\0') != std::string::npos) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Location of external TensorProto ( tensor name: ",
        tensor_name,
        ") should not contain NUL bytes.");
  }
  auto file_path = utf8_to_path(location);
  if (file_path.empty()) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Location of external TensorProto ( tensor name: ",
        tensor_name,
        ") should not be empty.");
  }
  if (file_path.is_absolute()) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Location of external TensorProto ( tensor name: ",
        tensor_name,
        ") should be a relative path, but it is an absolute path: ",
        location);
  }
  auto relative_path = file_path.lexically_normal().make_preferred();
  if (has_parent_directory_component(relative_path)) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Data of TensorProto ( tensor name: ",
        tensor_name,
        ") should be file inside '",
        base_dir,
        "', but '",
        location,
        "' points outside the directory.");
  }
  // ".", "sub/..", "weights/" and "weights\\" name a directory, never a file.
  // On POSIX, has_filename() does not recognize '\\' as a separator.
  if (relative_path == std::filesystem::path(".") || !relative_path.has_filename() || location.back() == '\\') {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Location of external TensorProto ( tensor name: ",
        tensor_name,
        ") should name a file, but it is: ",
        location);
  }
  if (has_dots_and_spaces_component(relative_path)) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Location of external TensorProto ( tensor name: ",
        tensor_name,
        ") should name a file, but it has a component made only of dots and spaces, which Windows reads as the "
        "current or parent directory: ",
        location);
  }
#ifdef _WIN32
  // Without a model directory, a '#' location refers to in-memory data. Its
  // name is never opened, so file name rules do not apply.
  if (!base_dir.empty() || relative_path.native().front() != L'#') {
    check_windows_component_names(relative_path, location, tensor_name);
    check_not_windows_device(utf8_to_path(base_dir) / relative_path, location, tensor_name);
  }
#endif
  return relative_path;
}

// Without the file system, the containment check of resolve_external_data_location
// cannot run. What can be decided from the path alone: on Windows, a location with
// a root directory ("\data.bin") or with a drive other than the model directory's
// ("D:data.bin") resolves outside the model directory. A location on the model
// directory's drive ("C:data.bin" next to "C:\models\") resolves inside it.
static void check_external_data_location_in_model_dir(
    const std::string& base_dir,
    const std::filesystem::path& relative_path,
    const std::string& tensor_name) {
  if (relative_path.has_root_directory() ||
      (relative_path.has_root_name() && relative_path.root_name() != utf8_to_path(base_dir).root_name())) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Tensor ",
        tensor_name,
        " external data resolves outside model directory.");
  }
}

// Checks offset and length against the size of the external data file, as the
// Python loader does before reading it, and that the data they describe is large
// enough for the tensor's declared shape and type. Without the file
// (file_size is empty), offset, length and the data the tensor needs must still
// fit in a file of the largest possible size, INT64_MAX bytes.
static void check_external_data_size(
    const TensorProto& tensor,
    int64_t nelem,
    std::optional<std::uintmax_t> file_size,
    std::optional<int64_t> offset,
    std::optional<int64_t> length) {
  const auto start = static_cast<std::uintmax_t>(offset.value_or(0));
  std::uintmax_t available = 0;
  if (file_size.has_value()) {
    if (start > *file_size) {
      fail_check_with_code(
          error_code::kExternalDataOutOfRange,
          "External data offset (",
          start,
          ") exceeds file size (",
          *file_size,
          ") for tensor ",
          tensor.name(),
          ".");
    }
    available = *file_size - start;
  } else {
    // offset is a non-negative int64_t, so this does not wrap.
    available = static_cast<std::uintmax_t>(std::numeric_limits<int64_t>::max()) - start;
  }
  if (length.has_value()) {
    const auto requested = static_cast<std::uintmax_t>(*length);
    if (requested > available) {
      if (file_size.has_value()) {
        fail_check_with_code(
            error_code::kExternalDataOutOfRange,
            "External data length (",
            requested,
            ") exceeds available data (",
            available,
            " bytes from offset ",
            start,
            ") for tensor ",
            tensor.name(),
            ".");
      } else {
        fail_check_with_code(
            error_code::kExternalDataOutOfRange,
            "External data offset (",
            start,
            ") plus length (",
            requested,
            ") of TensorProto (tensor name: ",
            tensor.name(),
            ") exceeds the largest possible file size.");
      }
    }
    available = requested;
  }
  const int64_t expected_bytes = expected_raw_data_bytes(tensor, nelem);
  if (expected_bytes > 0 && std::cmp_less(available, expected_bytes)) {
    if (file_size.has_value() || length.has_value()) {
      fail_check_with_code(
          error_code::kExternalDataOutOfRange,
          "External data of TensorProto (tensor name: ",
          tensor.name(),
          ") is ",
          available,
          " bytes, which is too small for the declared shape and type (",
          expected_bytes,
          " bytes required).");
    } else {
      fail_check_with_code(
          error_code::kExternalDataOutOfRange,
          "External data offset (",
          start,
          ") plus the ",
          expected_bytes,
          " bytes the declared shape and type of TensorProto (tensor name: ",
          tensor.name(),
          ") require exceeds the largest possible file size.");
    }
  }
}

void check_tensor(const TensorProto& tensor, const CheckerContext& ctx) {
  enforce_has_field(tensor, data_type);
  if (!TensorProto_DataType_IsValid(tensor.data_type())) {
    fail_check("Unrecognized data_type (tensor name: ", tensor.name(), "): ", tensor.data_type());
  }
  if (tensor.data_type() == TensorProto::UNDEFINED) {
    fail_check("setting data_type field (tensor name: ", tensor.name(), ") to UNDEFINED is not allowed");
  }
  check_data_type_ir_version(tensor.data_type(), tensor.name(), ctx);

  int num_value_fields = 0;

  const char* value_field = nullptr;

#define check_data_field(field)               \
  bool has_##field = !tensor.field().empty(); \
  if (has_##field) {                          \
    ++num_value_fields;                       \
    value_field = #field;                     \
  }

  check_data_field(float_data);
  check_data_field(int32_data);
  check_data_field(string_data);
  check_data_field(int64_data);
  check_data_field(raw_data);
  check_data_field(double_data);
  check_data_field(uint64_data);

#undef check_data_field

  const int64_t full_nelem =
      safe_dim_product(tensor.dims(), [&](const char* msg) { fail_check(msg, " (tensor name: ", tensor.name(), ")"); });
  // Dims describe the full tensor, while segment describes the stored chunk for every payload type.
  int64_t nelem = full_nelem;
  if (tensor.has_segment()) {
    const auto& seg = tensor.segment();
    if (!seg.has_begin() || !seg.has_end()) {
      fail_check("TensorProto segment must set begin and end (tensor name: ", tensor.name(), ")");
    }
    const int64_t begin = seg.begin();
    const int64_t end = seg.end();
    if (begin < 0 || end < begin || end > full_nelem) {
      fail_check(
          "Invalid TensorProto segment (tensor name: ",
          tensor.name(),
          "): [",
          begin,
          ", ",
          end,
          ") out of [0, ",
          full_nelem,
          ")");
    }
    nelem = end - begin;
  }
  bool stored_externally = tensor.has_data_location() && tensor.data_location() == TensorProto::EXTERNAL;
  if (stored_externally) {
    if (num_value_fields != 0) {
      fail_check_with_code(
          error_code::kExternalDataEntryInvalid,
          "Data of TensorProto ( tensor name: ",
          tensor.name(),
          ") is stored externally and should not have data field.",
          value_field);
    }
    // External data holds the bytes raw_data would hold, and raw_data cannot
    // represent strings.
    if (tensor.data_type() == TensorProto::STRING) {
      fail_check("STRING data (tensor name: ", tensor.name(), ") should not be stored externally");
    }

    // Every location is validated, but, as in the Python loader, the last value
    // of each key is the one that describes the data.
    bool has_location = false;
    std::filesystem::path data_path;
#ifndef _WIN32
    std::optional<std::uintmax_t> pinned_file_size;
#endif
    const StringStringEntryProto* offset_entry = nullptr;
    const StringStringEntryProto* length_entry = nullptr;
    for (const StringStringEntryProto& entry : tensor.external_data()) {
      if (!entry.has_key()) {
        continue;
      }
      if (entry.key() == "location") {
        has_location = true;
        // An in-memory model has no model directory, so an external data
        // location must not be resolved against the current working
        // directory. (A '#' location refers to in-memory data, not a
        // file, and is unaffected.)
        // Classify the location after the same lexical normalization
        // resolve_external_data_location applies: '#unused/../data.bin'
        // normalizes to 'data.bin' and refers to a file, so only a
        // location that still starts with '#' once normalized is
        // in-memory data.
        const auto normalized_location = path_to_utf8(utf8_to_path(entry.value()).lexically_normal().make_preferred());
        if (!ctx.model_dir_from_path() && !normalized_location.empty() && normalized_location[0] != '#') {
          fail_check(
              "Data of TensorProto ( tensor name: ",
              tensor.name(),
              ") is stored externally, but the model was not checked from a file path, so its external data location '",
              entry.value(),
              "' cannot be resolved. Pass a model path to check_model to check external data.");
        }
        if (ctx.check_external_data_files()) {
#ifdef _WIN32
          data_path = resolve_external_data_location(ctx.get_model_dir(), entry.value(), tensor.name());
#else
          if (get_model_dir_fd(ctx) < 0) {
            data_path = resolve_external_data_location(ctx.get_model_dir(), entry.value(), tensor.name());
          } else {
            const auto relative_path =
                check_external_data_location_syntax(ctx.get_model_dir(), entry.value(), tensor.name());
            data_path = utf8_to_path(ctx.get_model_dir()) / relative_path;
            const ONNX_NAMESPACE::ScopedFd file_guard(
                static_cast<int>(open_external_data_at(get_model_dir_fd(ctx), entry.value(), tensor.name())));
            struct stat file_stat{};
            if (fstat(file_guard.get(), &file_stat) != 0) {
              fail_check("Unable to get the size of external data file for tensor ", tensor.name());
            }
            pinned_file_size = static_cast<std::uintmax_t>(file_stat.st_size);
          }
#endif
        } else {
          const auto relative_path =
              check_external_data_location_syntax(ctx.get_model_dir(), entry.value(), tensor.name());
          check_external_data_location_in_model_dir(ctx.get_model_dir(), relative_path, tensor.name());
          data_path = utf8_to_path(ctx.get_model_dir()) / relative_path;
        }
      } else if (entry.key() == "offset") {
        offset_entry = &entry;
      } else if (entry.key() == "length") {
        length_entry = &entry;
      }
    }
    if (!has_location) {
      fail_check_with_code(
          error_code::kExternalDataEntryInvalid,
          "TensorProto ( tensor name: ",
          tensor.name(),
          ") is stored externally but doesn't have a location.");
    }
    std::optional<int64_t> offset;
    if (offset_entry != nullptr) {
      offset = parse_external_data_integer(*offset_entry, tensor.name());
    }
    std::optional<int64_t> length;
    if (length_entry != nullptr) {
      length = parse_external_data_integer(*length_entry, tensor.name());
    }
    // As in resolve_external_data_location, a location starting with '#' refers to
    // in-memory data rather than a file.
    const auto data_path_str = path_to_utf8(data_path);
    if (data_path_str.empty() || data_path_str[0] == '#') {
      return;
    }
    std::optional<std::uintmax_t> file_size;
    if (ctx.check_external_data_files()) {
#ifdef _WIN32
      std::error_code ec;
      file_size = std::filesystem::file_size(data_path, ec);
      if (ec) {
        fail_check(
            "Unable to get the size of external data file ",
            data_path_str,
            " (tensor name: ",
            tensor.name(),
            "): ",
            ec.message());
      }
#else
      if (get_model_dir_fd(ctx) < 0) {
        std::error_code ec;
        file_size = std::filesystem::file_size(data_path, ec);
        if (ec) {
          fail_check("Unable to get the size of external data file for tensor ", tensor.name(), ": ", ec.message());
        }
      } else {
        file_size = pinned_file_size;
      }
#endif
    }
    check_external_data_size(tensor, nelem, file_size, offset, length);
    return;
  }
  if (nelem == 0 && num_value_fields != 0) {
    fail_check("TensorProto (tensor name: ", tensor.name(), ") is 0-element but contains data!");
  }
  if (nelem != 0 && num_value_fields != 1) {
    fail_check("TensorProto (tensor name: ", tensor.name(), ") should contain one and only one value field.");
  }
  if (has_raw_data) {
    if (tensor.data_type() == TensorProto::STRING) {
      fail_check("STRING data (tensor name: ", tensor.name(), ") should not be stored in raw_data field");
    }
    const int64_t expected_bytes = expected_raw_data_bytes(tensor, nelem);
    if (expected_bytes > 0 && std::cmp_less(tensor.raw_data().size(), expected_bytes)) {
      fail_check(
          "TensorProto (tensor name: ",
          tensor.name(),
          ") raw_data size (",
          tensor.raw_data().size(),
          " bytes) is too small for the declared shape and type (",
          expected_bytes,
          " bytes required).");
    }
    if (tensor.data_type() == TensorProto::FLOAT6E2M3 || tensor.data_type() == TensorProto::FLOAT6E3M2) {
      // expected_raw_data_bytes() already rejected counts where nelem * 6 overflows.
      const auto used_bits = static_cast<uint8_t>((nelem * 6) % 8);
      if (expected_bytes > 0 && used_bits != 0) {
        const auto last_byte = static_cast<uint8_t>(tensor.raw_data()[expected_bytes - 1]);
        const auto unused_bits_mask = static_cast<uint8_t>(0xFFU << used_bits);
        if ((last_byte & unused_bits_mask) != 0) {
          fail_check(
              "TensorProto (tensor name: ",
              tensor.name(),
              ") has non-zero padding bits in its packed FLOAT6 raw_data.");
        }
      }
    }
    return;
  } else {
#define check_field(field)               \
  if (nelem != 0 && !has_##field) {      \
    fail_check(                          \
        "values of data_type '",         \
        tensor.data_type(),              \
        "' should be stored in field '", \
        #field,                          \
        "' instead of '",                \
        value_field,                     \
        "'");                            \
  }

    switch (tensor.data_type()) {
      case TensorProto::FLOAT:
      case TensorProto::COMPLEX64:
        check_field(float_data);
        if (nelem > 0) {
          // COMPLEX64 stores interleaved real/imaginary parts: 2 float_data entries per element.
          int64_t expected_floats = 0;
          if (checked_mul_overflow(nelem, tensor.data_type() == TensorProto::COMPLEX64 ? 2 : 1, &expected_floats)) {
            fail_check(
                "TensorProto (tensor name: ",
                tensor.name(),
                ") has a shape too large to validate against its data type.");
          }
          if (static_cast<int64_t>(tensor.float_data().size()) < expected_floats) {
            fail_check(
                "TensorProto (tensor name: ",
                tensor.name(),
                ") float_data size (",
                tensor.float_data().size(),
                ") is too small for the declared shape (",
                expected_floats,
                " float values required).");
          }
        }
        break;

      case TensorProto::DOUBLE:
      case TensorProto::COMPLEX128:
        check_field(double_data);
        if (nelem > 0) {
          // COMPLEX128 stores interleaved real/imaginary parts: 2 double_data entries per element.
          int64_t expected_doubles = 0;
          if (checked_mul_overflow(nelem, tensor.data_type() == TensorProto::COMPLEX128 ? 2 : 1, &expected_doubles)) {
            fail_check(
                "TensorProto (tensor name: ",
                tensor.name(),
                ") has a shape too large to validate against its data type.");
          }
          if (static_cast<int64_t>(tensor.double_data().size()) < expected_doubles) {
            fail_check(
                "TensorProto (tensor name: ",
                tensor.name(),
                ") double_data size (",
                tensor.double_data().size(),
                ") is too small for the declared shape (",
                expected_doubles,
                " double values required).");
          }
        }
        break;

      case TensorProto::INT32:
      case TensorProto::UINT8:
      case TensorProto::INT8:
      case TensorProto::UINT16:
      case TensorProto::INT16:
      case TensorProto::BOOL:
      case TensorProto::FLOAT16:
      case TensorProto::BFLOAT16:
      case TensorProto::FLOAT8E4M3FN:
      case TensorProto::FLOAT8E4M3FNUZ:
      case TensorProto::FLOAT8E5M2:
      case TensorProto::FLOAT8E5M2FNUZ:
      case TensorProto::FLOAT8E8M0:
      case TensorProto::FLOAT6E2M3:
      case TensorProto::FLOAT6E3M2:
        check_field(int32_data);
        if (nelem > 0) {
          // These types are not packed: each element occupies one int32_data entry.
          const int64_t expected_int32s = nelem;
          if (static_cast<int64_t>(tensor.int32_data().size()) < expected_int32s) {
            fail_check(
                "TensorProto (tensor name: ",
                tensor.name(),
                ") int32_data size (",
                tensor.int32_data().size(),
                ") is too small for the declared shape (",
                expected_int32s,
                " int32 values required).");
          }
          if (tensor.data_type() == TensorProto::FLOAT6E2M3 || tensor.data_type() == TensorProto::FLOAT6E3M2) {
            for (const auto value : tensor.int32_data()) {
              if (value < 0 || value > 0x3F) {
                fail_check(
                    "TensorProto (tensor name: ", tensor.name(), ") FLOAT6 int32_data values must use only bits 0-5.");
              }
            }
          }
        }
        break;

      case TensorProto::UINT4:
      case TensorProto::INT4:
      case TensorProto::FLOAT4E2M1:
        check_field(int32_data);
        if (nelem > 0) {
          // Each int32_data entry stores one byte = two 4-bit elements (see TensorProto.int32_data).
          const int64_t expected_int32s = (nelem / 2) + (nelem % 2 != 0);
          if (static_cast<int64_t>(tensor.int32_data().size()) < expected_int32s) {
            fail_check(
                "TensorProto (tensor name: ",
                tensor.name(),
                ") int32_data size (",
                tensor.int32_data().size(),
                ") is too small for the declared shape and packed type (",
                expected_int32s,
                " int32 values required).");
          }
        }
        break;
      case TensorProto::UINT2:
      case TensorProto::INT2:
        check_field(int32_data);
        if (nelem > 0) {
          // Each int32_data entry stores one byte = four 2-bit elements (see TensorProto.int32_data).
          const int64_t expected_int32s = (nelem / 4) + (nelem % 4 != 0);
          if (static_cast<int64_t>(tensor.int32_data().size()) < expected_int32s) {
            fail_check(
                "TensorProto (tensor name: ",
                tensor.name(),
                ") int32_data size (",
                tensor.int32_data().size(),
                ") is too small for the declared shape and packed type (",
                expected_int32s,
                " int32 values required).");
          }
        }
        break;

      case TensorProto::INT64:
        check_field(int64_data);
        if (nelem > 0 && static_cast<int64_t>(tensor.int64_data().size()) < nelem) {
          fail_check(
              "TensorProto (tensor name: ",
              tensor.name(),
              ") int64_data size (",
              tensor.int64_data().size(),
              ") is too small for the declared shape (",
              nelem,
              " int64 values required).");
        }
        break;

      case TensorProto::UINT32:
      case TensorProto::UINT64:
        check_field(uint64_data);
        if (nelem > 0 && static_cast<int64_t>(tensor.uint64_data().size()) < nelem) {
          fail_check(
              "TensorProto (tensor name: ",
              tensor.name(),
              ") uint64_data size (",
              tensor.uint64_data().size(),
              ") is too small for the declared shape (",
              nelem,
              " uint64 values required).");
        }
        break;

      case TensorProto::STRING:
        check_field(string_data);
        if (nelem > 0 && static_cast<int64_t>(tensor.string_data_size()) < nelem) {
          fail_check(
              "TensorProto (tensor name: ",
              tensor.name(),
              ") string_data size (",
              tensor.string_data_size(),
              ") is too small for the declared shape (",
              nelem,
              " string values required).");
        }
        break;

      default:
        fail_check("Unrecognized data_type (tensor name: ", tensor.name(), "): ", tensor.data_type());
    }
  }

#undef check_field
}

void check_sequence(const SequenceProto& sequence, const CheckerContext& ctx) {
  enforce_has_field(sequence, elem_type);
  if (sequence.elem_type() == SequenceProto::TENSOR) {
    for (const TensorProto& tensor : sequence.tensor_values()) {
      check_tensor(tensor, ctx);
    }
  } else if (sequence.elem_type() == SequenceProto::SPARSE_TENSOR) {
    for (const SparseTensorProto& sparse_tensor : sequence.sparse_tensor_values()) {
      check_sparse_tensor(sparse_tensor, ctx);
    }
  } else if (sequence.elem_type() == SequenceProto::SEQUENCE) {
    for (const SequenceProto& seq : sequence.sequence_values()) {
      check_sequence(seq, ctx);
    }
  } else if (sequence.elem_type() == SequenceProto::MAP) {
    for (const MapProto& map : sequence.map_values()) {
      check_map(map, ctx);
    }
  } else {
    fail_check(
        "Sequence ( Structure name: ",
        sequence.name(),
        ", elem_type: ",
        sequence.elem_type(),
        ") is not have a valid element type.");
  }
}

void check_optional(const OptionalProto& optional, const CheckerContext& ctx) {
  enforce_has_field(optional, elem_type);
  if (optional.elem_type() == OptionalProto::UNDEFINED) {
    return;
  } else if (optional.elem_type() == OptionalProto::TENSOR) {
    if (optional.has_tensor_value())
      check_tensor(optional.tensor_value(), ctx);
  } else if (optional.elem_type() == OptionalProto::SPARSE_TENSOR) {
    if (optional.has_sparse_tensor_value())
      check_sparse_tensor(optional.sparse_tensor_value(), ctx);
  } else if (optional.elem_type() == OptionalProto::SEQUENCE) {
    if (optional.has_sequence_value())
      check_sequence(optional.sequence_value(), ctx);
  } else if (optional.elem_type() == OptionalProto::MAP) {
    if (optional.has_map_value())
      check_map(optional.map_value(), ctx);
  } else {
    fail_check(
        "Optional ( Structure name: ",
        optional.name(),
        ", elem_type: ",
        optional.elem_type(),
        ") is not have a valid element type.");
  }
}

void check_map(const MapProto& map, const CheckerContext& ctx) {
  enforce_has_field(map, key_type);
  if (map.key_type() == TensorProto::UNDEFINED) {
    fail_check("setting key_type field (map name: ", map.name(), ") to UNDEFINED is not allowed");
  }
  // Check if key is a valid type, specifically INT8, INT16, INT32, INT64,
  // UINT8, UINT16, UINT32, UINT64, or STRING.
  if ((map.key_type() == TensorProto::FLOAT) || (map.key_type() == TensorProto::BOOL) ||
      (map.key_type() == TensorProto::FLOAT16) || (map.key_type() == TensorProto::COMPLEX64) ||
      (map.key_type() == TensorProto::COMPLEX128)) {
    fail_check(
        "setting key_type field (map name: ",
        map.name(),
        ") to invalid TensorProto key_type ",
        map.key_type(),
        " is not allowed");
  }

  // MapProto will use either keys or string_keys, so only one should be > 0.
  if ((map.keys_size() > 0) && (map.string_keys_size() > 0)) {
    fail_check("Map (name: ", map.name(), ") should not contain more than one keys field.");
  }

  int num_keys = map.keys_size() + map.string_keys_size();
  int num_values = 0;

  enforce_has_field(map, values);
  check_sequence(map.values(), ctx);

  if (map.values().elem_type() == SequenceProto::TENSOR) {
    num_values = map.values().tensor_values_size();
  } else if (map.values().elem_type() == SequenceProto::SPARSE_TENSOR) {
    num_values = map.values().sparse_tensor_values_size();
  } else if (map.values().elem_type() == SequenceProto::SEQUENCE) {
    num_values = map.values().sequence_values_size();
  } else if (map.values().elem_type() == SequenceProto::MAP) {
    num_values = map.values().map_values_size();
  }

  if (num_keys != num_values) {
    fail_check("Length of map keys and map values are not the same (map name: ", map.name(), ")");
  }
}

// Check that the index data stored in a SparseTensorProto is valid.
// indices: a 1-dimensional tensor; indices[i] represents the
// linearized index value for the i-th nonzero value.
static void
check_sparse_tensor_indices_1(const TensorProto& indices, const SparseTensorProto& sparse_tensor_proto, size_t nnz) {
  int dense_rank = sparse_tensor_proto.dims_size();
  int64_t dense_size = 1;
  bool dense_size_overflowed = false;
  for (int i = 0; i < dense_rank; ++i) {
    if (checked_mul_overflow(dense_size, sparse_tensor_proto.dims(i), &dense_size)) {
      dense_size_overflowed = true;
      break;
    }
  }

  // Check if indices appear in ascending order, and if they have valid
  // values. The i-th value in index_data is the linear index of the i-th
  // non-zero value.
  const std::vector<int64_t> index_data = ParseData<int64_t>(&indices);

  int64_t prev_index = -1;
  for (size_t i = 0; i < nnz; ++i) {
    int64_t curr_index = index_data[i]; // linearized index of i-th value
    if (curr_index < 0) {
      fail_check("Sparse tensor (", indices.name(), ") index value at position [", i, "] must be non-negative.");
    }
    if (!dense_size_overflowed && curr_index >= dense_size) {
      fail_check(
          "Sparse tensor (",
          indices.name(),
          ") index value at position [",
          i,
          "] out of range [0, ",
          dense_size - 1,
          "]");
    }
    if (curr_index <= prev_index) {
      fail_check("Sparse tensor (", indices.name(), ") index value at position [", i, "] not in sorted order.");
    }
    prev_index = curr_index;
  }
}

// Check that the index data stored in a SparseTensorProto is valid.
// indices: a 2-dimensional tensor; indices[i,j] represents the j-th
// index value for the i-th nonzero value.
static void
check_sparse_tensor_indices_2(const TensorProto& indices, const SparseTensorProto& sparse_tensor_proto, size_t nnz) {
  int dense_rank = sparse_tensor_proto.dims_size();
  // Check if indices appear in ascending order, and if they have valid
  // values.
  const std::vector<int64_t> index_data = ParseData<int64_t>(&indices);
  const auto row_width = static_cast<size_t>(dense_rank);
  for (size_t i = 0; i < nnz; ++i) {
    const auto row_begin = index_data.cbegin() + static_cast<std::ptrdiff_t>(i * row_width);
    const auto row_end = row_begin + static_cast<std::ptrdiff_t>(row_width);
    for (int j = 0; j < dense_rank; ++j) {
      auto index_ij = row_begin[j];
      if ((index_ij < 0) || (index_ij >= sparse_tensor_proto.dims(j))) {
        fail_check("Sparse tensor (", indices.name(), ") index value at position [", i, ",", j, "] out of range.");
      }
    }
    if (i > 0) {
      const auto previous_row_begin = row_begin - static_cast<std::ptrdiff_t>(row_width);
      if (!std::lexicographical_compare(previous_row_begin, row_begin, row_begin, row_end)) {
        fail_check(
            "Sparse tensor (",
            indices.name(),
            ") index value at position [",
            i,
            "] not in lexicographic sorted order.");
      }
    }
  }
}

void check_sparse_tensor(const SparseTensorProto& sparse_tensor_proto, const CheckerContext& ctx) {
  enforce_has_field(sparse_tensor_proto, values);

  const TensorProto& values = sparse_tensor_proto.values();
  check_tensor(values, ctx);

  // values must be a tensor of shape [NNZ]
  // Currently we restrict the value associated with a particular index-tuple
  // to be a single value. In the future, if there is a requirement,
  // we may extend this to permit the value to be a "sub-tensor", in which
  // case values will have dimension > 1.
  if (values.dims_size() != 1) {
    fail_check("Sparse tensor values (", values.name(), ") must have rank 1.");
  }
  size_t nnz = static_cast<size_t>(values.dims(0));
  int dense_rank = sparse_tensor_proto.dims_size();
  if (dense_rank == 0) {
    fail_check("Sparse tensor (", values.name(), ") must have a dense-rank > 0");
  }
  for (int i = 0; i < dense_rank; ++i) {
    if (sparse_tensor_proto.dims(i) <= 0) {
      fail_check("Sparse tensor (", values.name(), ") dimensions are not positive.");
    }
  }

  if (sparse_tensor_proto.has_indices()) {
    const TensorProto& indices = sparse_tensor_proto.indices();
    check_tensor(indices, ctx);
    if (indices.data_type() != TensorProto::INT64) {
      fail_check("Sparse tensor indices (", indices.name(), ") must have INT64 type.");
    }
    switch (indices.dims().size()) {
      case 1:
        // Indices in linearized format
        if (std::cmp_not_equal(indices.dims(0), nnz)) {
          fail_check("Sparse tensor indices (", indices.name(), ") has ", indices.dims(0), " values, but NNZ is ", nnz);
        }
        break;
      case 2:
        // Check COO-style index. E.g., an index for a 3D tensor is a 3-tuple.
        if (std::cmp_not_equal(indices.dims(0), nnz)) {
          fail_check("Sparse tensor indices (", indices.name(), ") first dimension size does not equal NNZ.");
        }
        if (indices.dims(1) != dense_rank) {
          fail_check(
              "Sparse tensor indices (", indices.name(), ") second dimension size does not match rank of tensor.");
        }
        break;
      default:
        fail_check("Sparse tensor indices (", indices.name(), ") must have rank 1 or 2.");
    }
    // The order and range of the index values can only be checked from the values
    // themselves, and the checker does not read external data. Without the files,
    // only the shape checks above and the NNZ bound below can run; with them,
    // reject such indices rather than accept index values that were never checked.
    if (indices.data_location() == TensorProto::EXTERNAL) {
      if (ctx.check_external_data_files()) {
        fail_check(
            "Sparse tensor indices (",
            indices.name(),
            ") are stored externally, so the checker cannot check their order and range.");
      }
      // Indices that are distinct and in range, as the checks of inline indices
      // require, address at most one value per element of the dense tensor.
      int64_t dense_size = 1;
      for (int i = 0; i < dense_rank; ++i) {
        if (checked_mul_overflow(dense_size, sparse_tensor_proto.dims(i), &dense_size)) {
          dense_size = std::numeric_limits<int64_t>::max();
          break;
        }
      }
      if (std::cmp_greater(nnz, dense_size)) {
        fail_check(
            "Sparse tensor (",
            values.name(),
            ") has ",
            nnz,
            " values, more than the number of elements of its dense shape (",
            dense_size,
            ").");
      }
      return;
    }
    if (indices.dims().size() == 1) {
      check_sparse_tensor_indices_1(indices, sparse_tensor_proto, nnz);
    } else {
      check_sparse_tensor_indices_2(indices, sparse_tensor_proto, nnz);
    }
    return;
  } else if (nnz != 0) {
    fail_check("Sparse tensor (", values.name(), ") has no index values.");
  }
}

// Attributes of the function whose body is being checked, so that check_attribute
// can resolve ref_attr_name. Kept out of CheckerContext so this bookkeeping does
// not become part of the public API; set only by FunctionAttributesScope.
namespace {

struct FunctionAttribute {
  // nullptr if the attribute is declared without a default value.
  const AttributeProto* default_value = nullptr;
  bool referenced = false;
  bool default_checked = false;
};
using FunctionAttributes = std::unordered_map<std::string, FunctionAttribute>;

// Points to a local of check_function only while a FunctionAttributesScope created
// there is alive: the scope restores the previous value when it is destroyed,
// including during stack unwinding when a check fails, so the pointer never
// outlives the attributes it points to.
thread_local FunctionAttributes* current_function_attributes = nullptr;

// True while the default value of a function attribute is checked. References
// nested in a default are never bound: function expansion and the inliner
// substitute the default as it is, without resolving references inside it.
thread_local bool checking_function_default = false;

class FunctionAttributesScope final {
 public:
  explicit FunctionAttributesScope(FunctionAttributes* attributes) {
    current_function_attributes = attributes;
  }
  ~FunctionAttributesScope() {
    current_function_attributes = previous_;
  }
  FunctionAttributesScope(const FunctionAttributesScope&) = delete;
  FunctionAttributesScope& operator=(const FunctionAttributesScope&) = delete;

 private:
  // Initialized before the constructor body replaces current_function_attributes.
  FunctionAttributes* previous_ = current_function_attributes;
};

// Scope for checking a function attribute's default value: no function
// attributes are in scope, and references inside the default are rejected.
class FunctionDefaultScope final {
 public:
  FunctionDefaultScope() {
    checking_function_default = true;
  }
  ~FunctionDefaultScope() {
    checking_function_default = previous_;
  }
  FunctionDefaultScope(const FunctionDefaultScope&) = delete;
  FunctionDefaultScope& operator=(const FunctionDefaultScope&) = delete;

 private:
  FunctionAttributesScope no_function_attributes_{nullptr};
  // Initialized before the constructor body sets checking_function_default.
  bool previous_ = checking_function_default;
};

} // namespace

// A default replaces a reference as it is. Unlike a scalar, whose unset value
// field means an implicit zero, an unset message field has no value at all, so a
// singular message-valued default must carry its value. Empty repeated defaults
// remain valid.
static void check_function_default_has_value(const FunctionProto& function, const AttributeProto& attr) {
  bool has_value = true;
  switch (attr.type()) {
    case AttributeProto::TENSOR:
      has_value = attr.has_t();
      break;
    case AttributeProto::GRAPH:
      has_value = attr.has_g();
      break;
    case AttributeProto::SPARSE_TENSOR:
      has_value = attr.has_sparse_tensor();
      break;
    case AttributeProto::TYPE_PROTO:
      has_value = attr.has_tp();
      break;
    default:
      break;
  }
  if (!has_value) {
    fail_check(
        "function (",
        function.name(),
        ") default attribute '",
        attr.name(),
        "' of type ",
        AttributeProto_AttributeType_Name(attr.type()),
        " has no value.");
  }
}

// Resolves a reference to an attribute of the enclosing function and checks the
// default value it would be substituted with.
static void check_function_attribute_reference(
    const AttributeProto& attr,
    FunctionAttributes& attributes,
    const CheckerContext& ctx,
    const LexicalScopeContext& lex_ctx) {
  const auto it = attributes.find(attr.ref_attr_name());
  if (it == attributes.end()) {
    fail_check(
        "Attribute (name: ",
        attr.name(),
        ") refers to function attribute '",
        attr.ref_attr_name(),
        "', which the function does not declare.");
  }
  auto& function_attr = it->second;
  function_attr.referenced = true;
  if (function_attr.default_value == nullptr) {
    return;
  }
  const auto& default_attr = *function_attr.default_value;

  // A graph-valued default is checked at every reference, where it would be
  // substituted, so it may capture only the values visible there, including values
  // of enclosing subgraphs. Other defaults do not depend on the scope; check them once.
  // The default is checked before the types are compared, so a malformed default is
  // reported as such. References inside a graph default are rejected.
  const bool is_graph = default_attr.has_g() || default_attr.graphs_size() > 0;
  if (is_graph || !function_attr.default_checked) {
    FunctionDefaultScope default_scope;
    check_attribute(default_attr, ctx, lex_ctx);
    function_attr.default_checked = true;
  }

  if (attr.type() != AttributeProto::UNDEFINED && default_attr.type() != AttributeProto::UNDEFINED &&
      attr.type() != default_attr.type()) {
    fail_check(
        "Attribute (name: ",
        attr.name(),
        ") refers to function attribute '",
        attr.ref_attr_name(),
        "' of type ",
        AttributeProto_AttributeType_Name(default_attr.type()),
        ", but is declared as ",
        AttributeProto_AttributeType_Name(attr.type()),
        ".");
  }
}

// NB: This is a generic "attribute well-formedness" check, it doesn't
// actually test if an attribute is valid per a schema
void check_attribute(const AttributeProto& attr, const CheckerContext& ctx, const LexicalScopeContext& lex_ctx) {
  enforce_non_empty_field(attr, name);

  if (ctx.get_ir_version() >= 0x00000002) {
    enforce_has_field(attr, type);
  }

  int used_fields = 0;

#define check_type(expected_type)                                                     \
  if (attr.has_type() && attr.type() != (expected_type)) {                            \
    fail_check("type field and data field mismatch in attribute ", attr.name(), "."); \
  }

#define check_singular_field(field, type) \
  if (attr.has_##field()) {               \
    ++used_fields;                        \
    check_type(type);                     \
  }

#define check_repeated_field(field, type) \
  if (attr.field##_size() > 0) {          \
    ++used_fields;                        \
    check_type(type);                     \
  }

  check_singular_field(f, AttributeProto::FLOAT);
  check_singular_field(i, AttributeProto::INT);
  check_singular_field(s, AttributeProto::STRING);
  check_singular_field(t, AttributeProto::TENSOR);
  check_singular_field(g, AttributeProto::GRAPH);
  check_singular_field(tp, AttributeProto::TYPE_PROTO);
  check_singular_field(sparse_tensor, AttributeProto::SPARSE_TENSOR);
  check_repeated_field(floats, AttributeProto::FLOATS);
  check_repeated_field(ints, AttributeProto::INTS);
  check_repeated_field(strings, AttributeProto::STRINGS);
  check_repeated_field(tensors, AttributeProto::TENSORS);
  check_repeated_field(graphs, AttributeProto::GRAPHS);
  check_repeated_field(sparse_tensors, AttributeProto::SPARSE_TENSORS);
  check_repeated_field(type_protos, AttributeProto::TYPE_PROTOS);

#undef check_type
#undef check_singular_field
#undef check_repeated_field

  // Normally, used_fields is expected to be 1.
  // In proto3, when the value to be set is type default value (say 0 for
  // int), used_fields may be 0.
  if (used_fields > 1) {
    fail_check("Attribute (name: ", attr.name(), ") should not contain more than one value field.");
  }

  // As in the IR spec and schema verification, only a nonempty ref_attr_name
  // makes an attribute a reference.
  const bool is_reference = !attr.ref_attr_name().empty();
  if ((!ctx.is_main_graph()) && (is_reference && used_fields != 0))
  // It's an attribute of a node in function body.
  {
    // The attribute proto is supposed to refer to data outside and does not
    // have its own value field set.
    fail_check("Attribute (name: ", attr.name(), ") should refer to attribute in parent node.");
  }

  if (is_reference && checking_function_default) {
    fail_check(
        "Attribute (name: ",
        attr.name(),
        ") in the default value of a function attribute must not refer to function attribute '",
        attr.ref_attr_name(),
        "'.");
  }
  if (is_reference && current_function_attributes != nullptr) {
    check_function_attribute_reference(attr, *current_function_attributes, ctx, lex_ctx);
  }

  if (attr.has_t()) {
    check_tensor(attr.t(), ctx);
  }

  if (attr.has_sparse_tensor()) {
    check_sparse_tensor(attr.sparse_tensor(), ctx);
  }

  if (attr.has_g()) {
    CheckerContext subgraph_ctx(ctx);
    subgraph_ctx.set_is_main_graph(false);
    check_graph(attr.g(), subgraph_ctx, lex_ctx);
  }

  for (const auto& tensor : attr.tensors()) {
    check_tensor(tensor, ctx);
  }
  for (const auto& sparse_tensor : attr.sparse_tensors()) {
    check_sparse_tensor(sparse_tensor, ctx);
  }
  if (!attr.graphs().empty()) {
    CheckerContext subgraph_ctx(ctx);
    subgraph_ctx.set_is_main_graph(false);
    for (const auto& graph : attr.graphs()) {
      check_graph(graph, subgraph_ctx, lex_ctx);
    }
  }
}

static void print_warning_if_has_experimental(const std::unordered_set<std::string>& used_experimental_ops) {
  if (!used_experimental_ops.empty()) {
    std::string all_experimental_ops;
    for (const auto& op : used_experimental_ops) {
      all_experimental_ops += " " + op + ",";
    }
    // Remove the last comma which is unnecessary
    all_experimental_ops.pop_back();
    std::cout << "Warning: Model contains experimental ops:" + all_experimental_ops << '\n';
  }
}

void check_node(const NodeProto& node, const CheckerContext& ctx, const LexicalScopeContext& lex_ctx) {
  enforce_non_empty_field(node, op_type);

  if (node.input().empty() && node.output().empty()) {
    fail_check("NodeProto (name: ", node.name(), ", type: ", node.op_type(), ") has zero input and zero output.");
  }

  // Resolve domain for node
  const auto& opset_imports = ctx.get_opset_imports();
  auto dit = opset_imports.find(node.domain());
  if (dit == opset_imports.end()) {
    // Both "" (ONNX_DOMAIN) and "ai.onnx" (AI_ONNX_DOMAIN) refer to the default ONNX domain
    if (node.domain() == ONNX_DOMAIN) {
      dit = opset_imports.find(AI_ONNX_DOMAIN);
    }
    if (dit == opset_imports.end()) {
      fail_check_with_code(error_code::kOpsetImportMissing, "No opset import for domain '" + node.domain() + "'");
    }
  }
  auto domain_version = dit->second;

  // for ops referencing local functions, there is no schema to verify it.
  // will add a check to verify consistency between these ops and local functions.
  std::unordered_set<std::string> seen_attr_names{};
  for (const auto& attr : node.attribute()) {
    if (!seen_attr_names.insert(attr.name()).second) {
      fail_check_with_code(error_code::kNodeSchemaMismatch, "Attribute '", attr.name(), "' appeared multiple times.");
    }

    check_attribute(attr, ctx, lex_ctx);
  }

  // This issue will be caught by check_graph instead
  if (check_is_experimental_op(node)) {
    return;
  }

  const auto* const schema = ctx.get_schema_registry()->GetSchema(node.op_type(), domain_version, node.domain());
  if (!schema) {
    if (node.domain() == ONNX_DOMAIN || node.domain() == AI_ONNX_ML_DOMAIN || node.domain() == "ai.onnx" ||
        node.domain() == AI_ONNX_TRAINING_DOMAIN || ctx.check_custom_domain()) {
      // fail the checker if op is in built-in domains or if it has no schema when `check_custom_domain` is true
      fail_check_with_code(
          error_code::kOperatorNotRegistered,
          "No Op registered for " + node.op_type() + " with domain_version of " +
              ONNX_NAMESPACE::to_string(domain_version));
    }
  } else if (schema->Deprecated()) {
    fail_check_with_code(
        error_code::kOperatorDeprecated,
        "Op registered for " + node.op_type() + " is deprecated in domain_version of " +
            ONNX_NAMESPACE::to_string(domain_version));
  } else {
    schema->Verify(node);
  }
}

void check_graph(const GraphProto& graph, const CheckerContext& ctx, const LexicalScopeContext& parent_lex) {
  enforce_non_empty_field(graph, name);

  for (const auto& value_info : graph.input()) {
    check_value_info(value_info, ctx);
  }
  for (const auto& value_info : graph.output()) {
    check_value_info(value_info, ctx);
  }
  // Intermediate value_info entries are optional annotations and are not
  // otherwise validated, but they must not use data types newer than the IR version.
  for (const auto& value_info : graph.value_info()) {
    check_type_ir_version(value_info.type(), value_info.name(), ctx);
  }

  // Inherit values available in outer scope
  // Note that we do not allow shadowing, so the presence of an already-defined
  // name is always an error.
  LexicalScopeContext lex_ctx{parent_lex};

  for (const auto& value_info : graph.input()) {
    // TODO(ONNX): If shadowing isn't allowed, this should maybe use
    // this_or_ancestor_graph_has
    if (lex_ctx.this_graph_has(value_info.name())) {
      fail_check_with_code(
          error_code::kNotSsa,
          "Graph must be in single static assignment (SSA) form, however '",
          value_info.name(),
          "' has been used as graph input names multiple times.");
    }
    lex_ctx.add(value_info.name());
  }

  std::unordered_set<std::string> initializer_name_checker;

  for (const auto& init : graph.initializer()) {
    enforce_has_field(init, name);
    const auto& name = init.name();
    if (name.empty()) {
      fail_check_with_code(error_code::kRequiredFieldEmpty, "Tensor initializers must have a non-empty name");
    }

    if (!initializer_name_checker.emplace(name).second) {
      fail_check_with_code(error_code::kNotSsa, name + " initializer name is not unique");
    }

    check_tensor(init, ctx);

    if (ctx.get_ir_version() <= 0x00000003) {
      // Initializers are a subset of graph inputs for IR_VERSION <= 3
      if (!lex_ctx.this_graph_has(name)) {
        fail_check(name + " in initializer but not in graph input");
      }
    } else {
      // An initializer is allowed to have the same name as an input,
      // but is not required to (for IR_VERSION >= 4)
      lex_ctx.add(name);
    }
  }

  for (const auto& sparse_init : graph.sparse_initializer()) {
    const auto& values = sparse_init.values();
    enforce_has_field(values, name);
    const auto& name = values.name();
    if (name.empty()) {
      fail_check_with_code(error_code::kRequiredFieldEmpty, "Sparse tensor initializers must have a non-empty name");
    }
    if (!initializer_name_checker.insert(name).second) {
      fail_check_with_code(
          error_code::kNotSsa,
          name + " sparse initializer name is not unique across initializers and sparse_initializers");
    }
    check_sparse_tensor(sparse_init, ctx);
    lex_ctx.add(name);
  }
  std::unordered_set<std::string> used_experimental_ops;
  for (const auto& node : graph.node()) {
    // nodes must be in topologically sorted order
    for (const auto& input : node.input()) {
      // explicit optional input
      if (input.empty()) {
        continue;
      }
      if (!lex_ctx.this_or_ancestor_graph_has(input)) {
        fail_check_with_code(
            error_code::kInputNotDefined,
            "Nodes in a graph must be topologically sorted, however input '",
            input,
            "' of node: \n",
            "name: ",
            node.name(),
            " OpType: ",
            node.op_type(),
            "\n is not output of any previous nodes.");
      }
    }

    if (check_is_experimental_op(node)) {
      used_experimental_ops.insert(node.op_type());
    }

    // This needs to happen before SSA check since we don't want to recurse and
    // find that outputs from control flow ops are colliding with names in the
    // inner block

    ONNX_TRY {
      check_node(node, ctx, lex_ctx);
    }
    ONNX_CATCH(ValidationError & ex) {
      ONNX_HANDLE_EXCEPTION([&]() {
        ex.AppendContext("Bad node spec for node. Name: " + node.name() + " OpType: " + node.op_type());
        // Rethrow without copying to avoid triggering
        // bugprone-exception-copy-constructor-throws.
        // The in-place AppendContext modification is preserved because
        // `ex` is a reference to the active exception object.
        throw;
      });
    }
    // check for SSA form
    for (const auto& output : node.output()) {
      // optional output
      if (output.empty()) {
        continue;
      }

      if (lex_ctx.this_or_ancestor_graph_has(output)) {
        fail_check_with_code(
            error_code::kNotSsa,
            "Graph must be in single static assignment (SSA) form, however '",
            output,
            "' has been used as output names multiple times.");
      }
      lex_ctx.add(output);
    }
  }
  for (const auto& value_info : graph.output()) {
    if (!lex_ctx.this_graph_has(value_info.name())) {
      fail_check_with_code(
          error_code::kGraphOutputNotProduced,
          "Graph output '",
          value_info.name(),
          "' is not an output of any node in graph.");
    }
  }

  print_warning_if_has_experimental(used_experimental_ops);
}

// Converts a proto opset version to int, rejecting values that do not fit.
static int checked_opset_version(int64_t version) {
  if (version < std::numeric_limits<int>::min() || version > std::numeric_limits<int>::max()) {
    fail_check("Opset import version ", version, " is out of supported range");
  }
  return static_cast<int>(version);
}

// Utilify function to get the imported version of domain from opset imports
// Returns -1 if requested domain is not found in the opset_imports
static int get_version_for_domain(
    const std::string& domain,
    const std::unordered_map<std::string, int>& opset_imports) {
  auto it = opset_imports.find(domain);
  if (it == opset_imports.end()) {
    return -1;
  }

  return it->second;
}

void check_opset_compatibility(
    const NodeProto& node,
    const CheckerContext& ctx,
    const std::unordered_map<std::string, int>& func_opset_imports,
    const std::unordered_map<std::string, int>& model_opset_imports) {
  auto func_opset_version = get_version_for_domain(node.domain(), func_opset_imports);
  auto model_opset_version = get_version_for_domain(node.domain(), model_opset_imports);

  if (func_opset_version == -1) {
    fail_check_with_code(error_code::kOpsetImportMissing, "No Opset registered for domain " + node.domain());
  }

  if (model_opset_version == -1) {
    // model does not include opset import for a node present in function body.
    // This is ok as along as the opset import is present in function level opset imports.
    return;
  }

  if (func_opset_version == model_opset_version) {
    // both versions are same, no need to verify schema.
    return;
  }

  const auto* const schema_for_model_import =
      ctx.get_schema_registry()->GetSchema(node.op_type(), model_opset_version, node.domain());

  const auto* const schema_for_function_import =
      ctx.get_schema_registry()->GetSchema(node.op_type(), func_opset_version, node.domain());

  if (!schema_for_model_import && !schema_for_function_import) {
    // the op belongs to a custom domain so we cannot verify schema
    return;
  }

  // if schema is present for 1 but not other or the schema since versions do not match then raise an error
  if (!schema_for_model_import || !schema_for_function_import ||
      schema_for_function_import->since_version() != schema_for_model_import->since_version()) {
    fail_check(
        "Opset import for domain " + node.domain() + " in function op " + node.op_type() +
        "is not compatible with the version imported by model. FunctionOp imports version " +
        ONNX_NAMESPACE::to_string(func_opset_version) + " whereas model imports version " +
        ONNX_NAMESPACE::to_string(model_opset_version));
  }
}

namespace {

using FuncPtr = const FunctionProto*;
using CallGraph = std::unordered_map<FuncPtr, std::unordered_set<FuncPtr>>;

// Limits to reject obviously malicious models early.
constexpr int kMaxModelLocalFunctions = 10000;
constexpr size_t kMaxFunctionCallDepth = 100;

enum class VisitState : uint8_t { Unvisited, InPath, Done };

// Iterative DFS to detect cycles in the function call graph.
// Uses an explicit stack to avoid stack overflow on deeply-chained models.
void DetectCycleDFS(
    FuncPtr root,
    const CallGraph& call_graph,
    std::unordered_map<FuncPtr, VisitState>& state,
    std::vector<FuncPtr>& path) {
  // Each frame tracks the current function and an iterator into its callees.
  using Iter = std::unordered_set<FuncPtr>::const_iterator;
  struct Frame {
    FuncPtr func;
    Iter cur;
    Iter end;
  };
  std::vector<Frame> stack;

  auto push = [&](FuncPtr func) {
    state[func] = VisitState::InPath;
    path.push_back(func);
    if (path.size() > kMaxFunctionCallDepth) {
      fail_check(
          "Function call chain depth exceeds limit (",
          kMaxFunctionCallDepth,
          "). The model may be malformed or malicious.");
    }
    auto it = call_graph.find(func);
    if (it != call_graph.end()) {
      stack.push_back({.func = func, .cur = it->second.begin(), .end = it->second.end()});
    } else {
      stack.push_back({.func = func, .cur = {}, .end = {}});
    }
  };

  push(root);

  while (!stack.empty()) {
    auto& frame = stack.back();

    if (frame.cur == frame.end) {
      // All callees processed — backtrack.
      path.pop_back();
      state[frame.func] = VisitState::Done;
      stack.pop_back();
      continue;
    }

    FuncPtr callee = *frame.cur;
    ++frame.cur;

    auto s = state[callee];
    if (s == VisitState::InPath) {
      auto start = std::find(path.begin(), path.end(), callee);
      std::string cycle;
      for (auto cit = start; cit != path.end(); ++cit)
        cycle += (cit == start ? "" : " -> ") + GetFunctionImplId(**cit);
      fail_check(
          "Cycle detected in model-local function references: ",
          cycle,
          " -> ",
          GetFunctionImplId(*callee),
          ". Model-local functions must not be recursive.");
    } else if (s == VisitState::Unvisited) {
      push(callee);
    }
  }
}

// Collect callee edges from a list of nodes into the callee set. A node in a
// function body may carry subgraphs (via GRAPH / GRAPHS attributes on control-flow
// ops such as If/Loop/Scan) whose own nodes can also call model-local functions, so
// we descend recursively to detect cycles hidden at any nesting level. This follows the
// same subgraph descent as the existing checker recursion (check_graph -> check_node ->
// check_attribute -> check_graph) and does not add a new unbounded-recursion characteristic.
void CollectCalleeEdges(
    const google::protobuf::RepeatedPtrField<NodeProto>& nodes,
    const std::unordered_map<std::string, FuncPtr>& func_by_key,
    std::unordered_set<FuncPtr>& callees) {
  for (const auto& node : nodes) {
    auto it = func_by_key.find(GetCalleeId(node));
    if (it != func_by_key.end()) {
      callees.insert(it->second);
    }
    // has_g() guards the singular GRAPH attribute; graphs() is the repeated GRAPHS field.
    for (const auto& attr : node.attribute()) {
      if (attr.has_g()) {
        CollectCalleeEdges(attr.g().node(), func_by_key, callees);
      }
      for (const auto& subgraph : attr.graphs()) {
        CollectCalleeEdges(subgraph.node(), func_by_key, callees);
      }
    }
  }
}

} // namespace

void check_function_call_cycles(const ModelProto& model) {
  if (model.functions_size() > kMaxModelLocalFunctions) {
    fail_check(
        "Model contains ",
        model.functions_size(),
        " local functions, exceeding the limit of ",
        kMaxModelLocalFunctions,
        ". The model may be malformed or malicious.");
  }

  // Build function map: callee key -> FunctionProto pointer.
  // Duplicate keys could mask cycles, so reject them here.
  std::unordered_map<std::string, FuncPtr> func_by_key;
  for (const auto& f : model.functions()) {
    const auto function_impl_id = GetFunctionImplId(f);
    const bool inserted = func_by_key.emplace(function_impl_id, &f).second;
    if (!inserted) {
      fail_check("Model contains multiple local functions with the same implementation id '", function_impl_id, "'.");
    }
  }

  // Build adjacency list of FuncPtr edges. FuncPtr points into model.functions(), which
  // outlives this local map, so storing raw pointers as graph nodes is safe here.
  CallGraph call_graph;
  for (const auto& entry : func_by_key) {
    const auto* func = entry.second;
    CollectCalleeEdges(func->node(), func_by_key, call_graph[func]);
  }

  std::unordered_map<FuncPtr, VisitState> state;
  std::vector<FuncPtr> path;
  for (const auto& entry : func_by_key) {
    if (state[entry.second] == VisitState::Unvisited) {
      DetectCycleDFS(entry.second, call_graph, state, path);
    }
  }
}

void check_model_local_functions(
    const ModelProto& model,
    const CheckerContext& ctx,
    const LexicalScopeContext& parent_lex) {
  // make a copy of model opset imports to maintain a main copy of opset imports across the model and
  // all model local functions to verify opset compatibility
  std::unordered_map<std::string, int> model_opset_imports(ctx.get_opset_imports());

  // merge the opset imports from every function in model_opset_imports
  // only add the opset import if an entry for it does not exist in model_opset_imports
  // if there is an entry then the compatibility will be checked later on in check_opset_compatibility
  // called by check_function.
  for (const auto& function_proto : model.functions()) {
    for (const auto& opset_import : function_proto.opset_import()) {
      if (get_version_for_domain(opset_import.domain(), model_opset_imports) == -1) {
        model_opset_imports[opset_import.domain()] = checked_opset_version(opset_import.version());
      }
    }
  }

  check_function_call_cycles(model);

  CheckerContext ctx_copy = ctx;
  ctx_copy.set_opset_imports(model_opset_imports);

  for (const auto& function_proto : model.functions()) {
    check_function(function_proto, ctx_copy, parent_lex);
  }
}

void check_function(const FunctionProto& function, const CheckerContext& ctx, const LexicalScopeContext& parent_lex) {
  enforce_non_empty_field(function, name);

  if (ctx.get_ir_version() >= 0x00000008) {
    enforce_has_field(function, domain);
  }

  const auto& model_opset_imports = ctx.get_opset_imports();
  CheckerContext ctx_copy = ctx;

  std::unordered_map<std::string, int> func_opset_imports;
  for (const auto& relied_opset : function.opset_import()) {
    func_opset_imports[relied_opset.domain()] = checked_opset_version(relied_opset.version());
  }

  ctx_copy.set_opset_imports(func_opset_imports);

  LexicalScopeContext lex_ctx{parent_lex};
  // Only the function inputs, for checking defaults that no node refers to.
  LexicalScopeContext input_lex_ctx{parent_lex};

  for (const auto& input : function.input()) {
    // TODO(ONNX): If shadowing isn't allowed, this should maybe use
    // this_or_ancestor_graph_has
    if (lex_ctx.this_graph_has(input)) {
      fail_check_with_code(
          error_code::kNotSsa,
          "Graph must be in single static assignment (SSA) form, however '",
          input,
          "' has been used multiple times.");
    }
    lex_ctx.add(input);
    input_lex_ctx.add(input);
  }

  std::unordered_set<std::string> outputs;
  for (const auto& output : function.output()) {
    if (!outputs.insert(output).second) {
      fail_check("function (", function.name(), ") should not have duplicate outputs specified.");
    }
  }

  // A function attribute is declared either in `attribute` (no default value)
  // or in `attribute_proto` (with a default value), not both.
  FunctionAttributes attributes;
  for (const auto& attr : function.attribute()) {
    if (!attributes.emplace(attr, FunctionAttribute{}).second) {
      fail_check("function (", function.name(), ") should not have duplicate attributes specified.");
    }
  }
  for (const auto& attr : function.attribute_proto()) {
    if (!attr.ref_attr_name().empty()) {
      fail_check("function (", function.name(), ") default attribute '", attr.name(), "' must not use ref_attr_name.");
    }
    check_function_default_has_value(function, attr);
    if (!attributes.emplace(attr.name(), FunctionAttribute{.default_value = &attr}).second) {
      fail_check("function (", function.name(), ") should not have duplicate attributes specified.");
    }
  }
  // References in the body are resolved, and referenced defaults checked, by check_attribute.
  FunctionAttributesScope attributes_scope(&attributes);
  // Function inputs and outputs are untyped names; their types, if any, are given here.
  for (const auto& value_info : function.value_info()) {
    check_type_ir_version(value_info.type(), value_info.name(), ctx);
  }
  std::unordered_set<std::string> used_experimental_ops;
  for (const auto& node : function.node()) {
    // nodes must be in topologically sorted order
    for (const auto& input : node.input()) {
      // explicit optional input
      if (input.empty()) {
        continue;
      }
      if (!lex_ctx.this_graph_has(input)) {
        fail_check_with_code(
            error_code::kInputNotDefined,
            "Nodes in a function must be topologically sorted, however input '",
            input,
            "' of node: \n",
            "Name: ",
            node.name(),
            " OpType: ",
            node.op_type(),
            "\n is neither output of any previous nodes nor input of the function.");
      }
    }

    // check whether the opset version imported for a domain by function and model are
    // compatible
    if (!ctx_copy.skip_opset_compatibility_check())
      check_opset_compatibility(node, ctx_copy, func_opset_imports, model_opset_imports);
    if (check_is_experimental_op(node)) {
      used_experimental_ops.insert(node.op_type());
    }
    check_node(node, ctx_copy, lex_ctx);

    // check for SSA form
    for (const auto& output : node.output()) {
      // optional output
      if (output.empty()) {
        continue;
      }
      if (lex_ctx.this_or_ancestor_graph_has(output)) {
        fail_check_with_code(
            error_code::kNotSsa,
            "Function must be in single static assignment (SSA) form, however '",
            output,
            "' has been used as output names multiple times.");
      }
      lex_ctx.add(output);
    }
  }

  // Defaults that no node references were not checked above. They are never
  // substituted, so check them for well-formedness with only the function inputs
  // in scope; with node outputs in scope, a graph default reusing one of those
  // names internally would be rejected by the SSA check.
  FunctionDefaultScope default_scope;
  for (const auto& attr : function.attribute_proto()) {
    if (!attributes.at(attr.name()).referenced) {
      check_attribute(attr, ctx_copy, input_lex_ctx);
    }
  }
  print_warning_if_has_experimental(used_experimental_ops);
}

static bool is_valid_utf8(std::string_view s) {
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const unsigned int c = static_cast<unsigned char>(s[i]);
    if (c <= 0x7FU) {
      ++i;
    } else if (c >= 0xC2U && c <= 0xDFU) {
      if (i + 1 >= n) {
        return false;
      }
      const unsigned int c1 = static_cast<unsigned char>(s[i + 1]);
      if ((c1 & 0xC0U) != 0x80U) {
        return false;
      }
      i += 2;
    } else if (c >= 0xE0U && c <= 0xEFU) {
      if (i + 2 >= n) {
        return false;
      }
      const unsigned int c1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned int c2 = static_cast<unsigned char>(s[i + 2]);
      if ((c1 & 0xC0U) != 0x80U || (c2 & 0xC0U) != 0x80U) {
        return false;
      }
      if (c == 0xE0U && c1 < 0xA0U) {
        return false; // Overlong 3-byte sequence
      }
      if (c == 0xEDU && c1 >= 0xA0U) {
        return false; // UTF-16 surrogate half (U+D800..U+DFFF)
      }
      i += 3;
    } else if (c >= 0xF0U && c <= 0xF4U) {
      if (i + 3 >= n) {
        return false;
      }
      const unsigned int c1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned int c2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned int c3 = static_cast<unsigned char>(s[i + 3]);
      if ((c1 & 0xC0U) != 0x80U || (c2 & 0xC0U) != 0x80U || (c3 & 0xC0U) != 0x80U) {
        return false;
      }
      if (c == 0xF0U && c1 < 0x90U) {
        return false; // Overlong 4-byte sequence
      }
      if (c == 0xF4U && c1 > 0x8FU) {
        return false; // Beyond U+10FFFF
      }
      i += 4;
    } else {
      return false;
    }
  }
  return true;
}

static void enforce_valid_utf8(std::string_view value, std::string_view field_path) {
  if (!is_valid_utf8(value)) {
    fail_check("Field '", field_path, "' contains invalid UTF-8.");
  }
}

static void enforce_valid_utf8(std::string_view value, std::string_view prefix, std::string_view suffix) {
  if (!is_valid_utf8(value)) {
    fail_check("Field '", prefix, suffix, "' contains invalid UTF-8.");
  }
}

static void check_utf8_string_entries(
    const google::protobuf::RepeatedPtrField<StringStringEntryProto>& entries,
    std::string_view prefix) {
  for (const auto& entry : entries) {
    enforce_valid_utf8(entry.key(), prefix, ".key");
    enforce_valid_utf8(entry.value(), prefix, ".value");
  }
}

static void check_utf8_tensor(const TensorProto& tensor, std::string_view prefix) {
  enforce_valid_utf8(tensor.name(), prefix, ".name");
  enforce_valid_utf8(tensor.doc_string(), prefix, ".doc_string");
  check_utf8_string_entries(tensor.external_data(), prefix);
  check_utf8_string_entries(tensor.metadata_props(), prefix);
}

static void check_utf8_type(const TypeProto& type, std::string_view prefix) {
  enforce_valid_utf8(type.denotation(), prefix, ".denotation");
  switch (type.value_case()) {
    case TypeProto::kTensorType:
      for (const auto& dim : type.tensor_type().shape().dim()) {
        enforce_valid_utf8(dim.dim_param(), prefix, ".tensor_type.shape.dim.dim_param");
        enforce_valid_utf8(dim.denotation(), prefix, ".tensor_type.shape.dim.denotation");
      }
      break;
    case TypeProto::kSparseTensorType:
      for (const auto& dim : type.sparse_tensor_type().shape().dim()) {
        enforce_valid_utf8(dim.dim_param(), prefix, ".sparse_tensor_type.shape.dim.dim_param");
        enforce_valid_utf8(dim.denotation(), prefix, ".sparse_tensor_type.shape.dim.denotation");
      }
      break;
    case TypeProto::kSequenceType:
      check_utf8_type(type.sequence_type().elem_type(), prefix);
      break;
    case TypeProto::kOptionalType:
      check_utf8_type(type.optional_type().elem_type(), prefix);
      break;
    case TypeProto::kMapType:
      check_utf8_type(type.map_type().value_type(), prefix);
      break;
    case TypeProto::kOpaqueType:
      enforce_valid_utf8(type.opaque_type().domain(), prefix, ".opaque_type.domain");
      enforce_valid_utf8(type.opaque_type().name(), prefix, ".opaque_type.name");
      break;
    default:
      break;
  }
}

static void check_utf8_value_info(const ValueInfoProto& vi, std::string_view prefix) {
  enforce_valid_utf8(vi.name(), prefix, ".name");
  enforce_valid_utf8(vi.doc_string(), prefix, ".doc_string");
  if (vi.has_type()) {
    check_utf8_type(vi.type(), prefix);
  }
  check_utf8_string_entries(vi.metadata_props(), prefix);
}

static void check_utf8_graph(const GraphProto& graph, std::string_view prefix);

static void check_utf8_attribute(const AttributeProto& attr, std::string_view prefix) {
  enforce_valid_utf8(attr.name(), prefix, ".name");
  enforce_valid_utf8(attr.ref_attr_name(), prefix, ".ref_attr_name");
  enforce_valid_utf8(attr.doc_string(), prefix, ".doc_string");
  if (attr.has_t()) {
    check_utf8_tensor(attr.t(), prefix);
  }
  for (const auto& t : attr.tensors()) {
    check_utf8_tensor(t, prefix);
  }
  if (attr.has_sparse_tensor()) {
    check_utf8_tensor(attr.sparse_tensor().values(), prefix);
    check_utf8_tensor(attr.sparse_tensor().indices(), prefix);
  }
  for (const auto& st : attr.sparse_tensors()) {
    check_utf8_tensor(st.values(), prefix);
    check_utf8_tensor(st.indices(), prefix);
  }
  if (attr.has_g()) {
    check_utf8_graph(attr.g(), prefix);
  }
  for (const auto& g : attr.graphs()) {
    check_utf8_graph(g, prefix);
  }
  if (attr.has_tp()) {
    check_utf8_type(attr.tp(), prefix);
  }
  for (const auto& tp : attr.type_protos()) {
    check_utf8_type(tp, prefix);
  }
}

static void check_utf8_node(const NodeProto& node, std::string_view prefix) {
  for (const auto& in : node.input()) {
    enforce_valid_utf8(in, prefix, ".node.input");
  }
  for (const auto& out : node.output()) {
    enforce_valid_utf8(out, prefix, ".node.output");
  }
  enforce_valid_utf8(node.name(), prefix, ".node.name");
  enforce_valid_utf8(node.op_type(), prefix, ".node.op_type");
  enforce_valid_utf8(node.domain(), prefix, ".node.domain");
  enforce_valid_utf8(node.overload(), prefix, ".node.overload");
  enforce_valid_utf8(node.doc_string(), prefix, ".node.doc_string");
  for (const auto& attr : node.attribute()) {
    check_utf8_attribute(attr, prefix);
  }
  check_utf8_string_entries(node.metadata_props(), prefix);
  for (const auto& cfg : node.device_configurations()) {
    enforce_valid_utf8(cfg.configuration_id(), prefix, ".node.device_configurations.configuration_id");
    for (const auto& spec : cfg.sharding_spec()) {
      enforce_valid_utf8(spec.tensor_name(), prefix, ".node.device_configurations.sharding_spec.tensor_name");
    }
  }
}

static void check_utf8_graph(const GraphProto& graph, std::string_view prefix) {
  enforce_valid_utf8(graph.name(), prefix, ".name");
  enforce_valid_utf8(graph.doc_string(), prefix, ".doc_string");
  for (const auto& node : graph.node()) {
    check_utf8_node(node, prefix);
  }
  for (const auto& init : graph.initializer()) {
    check_utf8_tensor(init, prefix);
  }
  for (const auto& sinit : graph.sparse_initializer()) {
    check_utf8_tensor(sinit.values(), prefix);
    check_utf8_tensor(sinit.indices(), prefix);
  }
  for (const auto& in : graph.input()) {
    check_utf8_value_info(in, prefix);
  }
  for (const auto& out : graph.output()) {
    check_utf8_value_info(out, prefix);
  }
  for (const auto& vi : graph.value_info()) {
    check_utf8_value_info(vi, prefix);
  }
  for (const auto& ann : graph.quantization_annotation()) {
    enforce_valid_utf8(ann.tensor_name(), prefix, ".quantization_annotation.tensor_name");
    check_utf8_string_entries(ann.quant_parameter_tensor_names(), prefix);
  }
  check_utf8_string_entries(graph.metadata_props(), prefix);
}

static void check_utf8_strings(const ModelProto& model) {
  enforce_valid_utf8(model.producer_name(), "model.producer_name");
  enforce_valid_utf8(model.producer_version(), "model.producer_version");
  enforce_valid_utf8(model.domain(), "model.domain");
  enforce_valid_utf8(model.doc_string(), "model.doc_string");
  for (const auto& opset : model.opset_import()) {
    enforce_valid_utf8(opset.domain(), "model.opset_import.domain");
  }
  check_utf8_string_entries(model.metadata_props(), "model.metadata_props");
  if (model.has_graph()) {
    check_utf8_graph(model.graph(), "model.graph");
  }
  for (const auto& fn : model.functions()) {
    enforce_valid_utf8(fn.name(), "model.functions.name");
    enforce_valid_utf8(fn.domain(), "model.functions.domain");
    enforce_valid_utf8(fn.overload(), "model.functions.overload");
    enforce_valid_utf8(fn.doc_string(), "model.functions.doc_string");
    for (const auto& in : fn.input()) {
      enforce_valid_utf8(in, "model.functions.input");
    }
    for (const auto& out : fn.output()) {
      enforce_valid_utf8(out, "model.functions.output");
    }
    for (const auto& attr : fn.attribute()) {
      enforce_valid_utf8(attr, "model.functions.attribute");
    }
    for (const auto& attr : fn.attribute_proto()) {
      check_utf8_attribute(attr, "model.functions.attribute_proto");
    }
    for (const auto& node : fn.node()) {
      check_utf8_node(node, "model.functions");
    }
    for (const auto& opset : fn.opset_import()) {
      enforce_valid_utf8(opset.domain(), "model.functions.opset_import.domain");
    }
    for (const auto& vi : fn.value_info()) {
      check_utf8_value_info(vi, "model.functions.value_info");
    }
    check_utf8_string_entries(fn.metadata_props(), "model.functions.metadata_props");
  }
  for (const auto& ti : model.training_info()) {
    if (ti.has_initialization()) {
      check_utf8_graph(ti.initialization(), "model.training_info.initialization");
    }
    if (ti.has_algorithm()) {
      check_utf8_graph(ti.algorithm(), "model.training_info.algorithm");
    }
    check_utf8_string_entries(ti.initialization_binding(), "model.training_info.initialization_binding");
    check_utf8_string_entries(ti.update_binding(), "model.training_info.update_binding");
  }
  for (const auto& cfg : model.configuration()) {
    enforce_valid_utf8(cfg.name(), "model.configuration.name");
    for (const auto& dev : cfg.device()) {
      enforce_valid_utf8(dev, "model.configuration.device");
    }
  }
}

static void check_model(const ModelProto& model, CheckerContext& ctx) {
  check_utf8_strings(model);
  if (!model.ir_version()) {
    fail_check_with_code(error_code::kIrVersionMissing, "The model does not have an ir_version set properly.");
  }
  if (model.ir_version() < 0) {
    fail_check_with_code(
        error_code::kIrVersionInvalid,
        "Your model ir_version ",
        model.ir_version(),
        " is invalid; ir_version must be a positive integer.");
  }
  if (model.ir_version() > IR_VERSION) {
    fail_check_with_code(
        error_code::kIrVersionUnsupported,
        "Your model ir_version ",
        model.ir_version(),
        " is higher than the checker's (",
        IR_VERSION,
        ").");
  }
  if (model.metadata_props_size() > 1) {
    std::unordered_set<std::string> keys;
    for (const StringStringEntryProto& entry : model.metadata_props()) {
      auto i = keys.insert(entry.key());
      if (!i.second) {
        fail_check_with_code(
            error_code::kMetadataPropsDuplicateKey, "Your model has duplicate keys in metadata_props.");
      }
    }
  }
  ctx.set_ir_version(static_cast<int>(model.ir_version()));
  std::unordered_map<std::string, int> opset_imports;
  for (const auto& opset_import : model.opset_import()) {
    opset_imports[opset_import.domain()] = checked_opset_version(opset_import.version());
  }
  if (model.ir_version() >= 3) {
    if (opset_imports.empty()) {
      fail_check_with_code(
          error_code::kOpsetImportMissing, "model with IR version >= 3 must specify opset_import for ONNX");
    }
  } else {
    if (opset_imports.empty()) {
      opset_imports[ONNX_DOMAIN] = 1;
    } else {
      fail_check("model with IR version < 3 cannot have opset_import specified");
    }
  }
  ctx.set_opset_imports(opset_imports);
  LexicalScopeContext lex_ctx;
  check_graph(model.graph(), ctx, lex_ctx);

  if (ctx.get_ir_version() >= 0x00000008) {
    check_model_local_functions(model, ctx, lex_ctx);
    // TODO(ONNX): check consistency between local functions and ops referencing it.
  }
}

void check_model(
    const std::string& model_path,
    bool full_check,
    bool skip_opset_compatibility_check,
    bool check_custom_domain,
    bool check_external_data_files) {
  ModelProto model;
#ifdef _WIN32
  LoadProtoFromPath(model_path, model);
#endif

  CheckerContext ctx;
  // Keep the effective model directory, including its Windows drive, for all
  // relative model paths ("model.onnx", "./model.onnx", "sub/model.onnx").
  // absolute() does not resolve symlinks or access the external data files.
  std::error_code ec;
  const auto absolute_model_path = std::filesystem::absolute(utf8_to_path(model_path), ec);
  if (ec) {
    fail_check("Unable to determine the model directory for ", model_path, ": ", ec.message());
  }
#ifndef _WIN32
  // Only external-data checks need a pinned directory. O_PATH allows an
  // execute-only model directory on platforms that provide it.
  int dir_flags = O_DIRECTORY | O_CLOEXEC;
#ifdef O_PATH
  // POSIX open flags are int bitmasks.
  // NOLINTNEXTLINE(bugprone-signed-bitwise)
  dir_flags |= O_PATH;
#elif defined(O_SEARCH)
  // NOLINTNEXTLINE(bugprone-signed-bitwise)
  dir_flags |= O_SEARCH;
#else
  dir_flags |= O_RDONLY;
#endif
  ONNX_NAMESPACE::ScopedFd dir_guard(
      check_external_data_files ? open(absolute_model_path.parent_path().c_str(), dir_flags) : -1);
  const bool model_dir_pinned = dir_guard.get() >= 0;
  // Both codes mean that access was denied, like PermissionError in Python.
  if (check_external_data_files && dir_guard.get() < 0 && errno != EACCES && errno != EPERM) {
    fail_check("Unable to open model directory for ", model_path);
  }
  if (dir_guard.get() < 0) {
    LoadProtoFromPath(model_path, model);
  } else {
    ONNX_NAMESPACE::ScopedFd model_guard(
        openat(dir_guard.get(), absolute_model_path.filename().c_str(), O_RDONLY | O_CLOEXEC));
    if (model_guard.get() < 0) {
      fail_check("Unable to open proto file: ", model_path, ". Please check if it is a valid proto. ");
    }
    struct stat model_stat{};
    if (fstat(model_guard.get(), &model_stat) != 0 || model_stat.st_size > std::numeric_limits<int>::max()) {
      fail_check(
          "Unable to parse proto from file: ", model_path, ". Please check if it is a valid protobuf file of proto. ");
    }
    google::protobuf::io::FileInputStream input(model_guard.get());
    input.SetCloseOnDelete(false);
    bool parsed = false;
    {
      google::protobuf::io::CodedInputStream coded_input(&input);
      coded_input.SetTotalBytesLimit(std::numeric_limits<int>::max());
      parsed = model.ParseFromCodedStream(&coded_input) && coded_input.ConsumedEntireMessage();
    }
    const void* remaining_data = nullptr;
    int remaining_size = 0;
    const bool has_remaining_data = input.Next(&remaining_data, &remaining_size);
    if (!parsed || has_remaining_data || input.GetErrno() != 0) {
      fail_check(
          "Unable to parse proto from file: ", model_path, ". Please check if it is a valid protobuf file of proto. ");
    }
  }
#endif
  ctx.set_model_dir(path_to_utf8(absolute_model_path.parent_path()));
  ctx.set_skip_opset_compatibility_check(skip_opset_compatibility_check);
  ctx.set_check_custom_domain(check_custom_domain);
  ctx.set_check_external_data_files(check_external_data_files);
#ifndef _WIN32
  const PinnedModelDirScope pinned_scope(model_dir_pinned ? dir_guard.get() : -1, ctx.get_model_dir());
#endif
  check_model(model, ctx);

  if (full_check) {
    ShapeInferenceOptions options{true, 1, false};
    ONNX_NAMESPACE::shape_inference::InferShapes(model, ctx.get_schema_registry(), options);
  }
}

void check_model(
    const ModelProto& model,
    bool full_check,
    bool skip_opset_compatibility_check,
    bool check_custom_domain,
    bool check_external_data_files) {
  CheckerContext ctx;
  ctx.set_skip_opset_compatibility_check(skip_opset_compatibility_check);
  ctx.set_check_custom_domain(check_custom_domain);
  ctx.set_check_external_data_files(check_external_data_files);
  check_model(model, ctx);
  if (full_check) {
    ShapeInferenceOptions options{true, 1, false};
    // Do not update the model in place by the check from shape inference
    // because checker should not modify the original model
    ModelProto copy = model;
    ONNX_NAMESPACE::shape_inference::InferShapes(copy, ctx.get_schema_registry(), options);
  }
}

void check_model(
    const std::string& model_path,
    bool full_check,
    bool skip_opset_compatibility_check,
    bool check_custom_domain) {
  check_model(model_path, full_check, skip_opset_compatibility_check, check_custom_domain, true);
}

void check_model(
    const ModelProto& model,
    bool full_check,
    bool skip_opset_compatibility_check,
    bool check_custom_domain) {
  check_model(model, full_check, skip_opset_compatibility_check, check_custom_domain, true);
}

using ONNX_NAMESPACE::ScopedFd;
using ONNX_NAMESPACE::utf8_to_path;
#ifdef _WIN32
using ONNX_NAMESPACE::ScopedHandle;
#endif

// Canonicalize data_path, verify containment within base_dir.
static std::filesystem::path verify_path_containment(
    const std::filesystem::path& data_path,
    const std::string& base_dir,
    const std::string& tensor_name) {
  std::error_code ec;
  auto canonical_data = std::filesystem::weakly_canonical(data_path, ec);
  if (ec) {
    fail_check("Tensor ", tensor_name, " external data path could not be canonicalized: ", ec.message());
  }
  // An empty base_dir means the current working directory. Passing an empty
  // path to weakly_canonical can leave the containment prefix empty, which
  // would accept every external-data path.
  const auto normalized_base_dir = base_dir.empty() ? std::string(".") : base_dir;
  auto canonical_base = std::filesystem::weakly_canonical(utf8_to_path(normalized_base_dir), ec);
  if (ec) {
    fail_check("Tensor ", tensor_name, " base directory could not be canonicalized: ", ec.message());
  }
  auto base_str = canonical_base.native();
  if (!base_str.empty() && base_str.back() != std::filesystem::path::preferred_separator) {
    base_str += std::filesystem::path::preferred_separator;
  }
  if (!canonical_data.native().starts_with(base_str) && canonical_data != canonical_base) { // NOSONAR
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Tensor ",
        tensor_name,
        " external data resolves outside model directory.");
  }
  return canonical_data;
}

// The openers do not follow links below the model directory. Reject them here
// as well, so that checking, loading and saving agree on every platform and
// name the reason. This works on path strings, so it does not replace the
// checks of the openers.
static void check_no_linked_subdirectory(
    const std::string& base_dir,
    const std::filesystem::path& relative_path,
    const std::string& tensor_name) {
  auto directory = utf8_to_path(base_dir);
  for (const auto& component : relative_path.parent_path()) {
    directory /= component;
    std::error_code ec;
    const auto type = std::filesystem::symlink_status(directory, ec).type();
    bool is_link = type == std::filesystem::file_type::symlink;
#ifdef _MSC_VER
    is_link = is_link || type == std::filesystem::file_type::junction;
#endif
    if (is_link) {
      fail_check_with_code(
          error_code::kExternalDataLocationInvalid,
          "Tensor ",
          tensor_name,
          " external data path passes through a symbolic link: ",
          path_to_utf8(directory));
    }
  }
}

std::filesystem::path resolve_external_data_location(
    const std::string& base_dir,
    const std::string& location,
    const std::string& tensor_name) {
  auto base_dir_path = utf8_to_path(base_dir);
  auto relative_path = check_external_data_location_syntax(base_dir, location, tensor_name);
  auto data_path = base_dir_path / relative_path;
  auto data_path_str = path_to_utf8(data_path);
  // Do not allow symlinks or directories. An error, such as a cycle of links in
  // the path, is reported by the containment check below.
  std::error_code symlink_ec;
  if (data_path.empty() || std::filesystem::is_symlink(data_path, symlink_ec)) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Data of TensorProto ( tensor name: ",
        tensor_name,
        ") should be stored in ",
        data_path_str,
        ", but it is a symbolic link.");
  }
  // Verify canonical containment (catches parent-dir symlinks).
  if (data_path_str[0] != '#') {
    verify_path_containment(data_path, base_dir, tensor_name);
    check_no_linked_subdirectory(base_dir, relative_path, tensor_name);
    // One status call tells a missing file apart from a directory or other file type.
    std::error_code ec;
    const auto data_status = std::filesystem::status(data_path, ec);
    if (!std::filesystem::is_regular_file(data_status)) {
      fail_check_with_code(
          data_status.type() == std::filesystem::file_type::not_found ? error_code::kExternalDataFileMissing
                                                                      : error_code::kExternalDataLocationInvalid,
          "Data of TensorProto ( tensor name: ",
          tensor_name,
          ") should be stored in ",
          data_path_str,
          ", but it is not regular file.");
    }
  }
  // Do not allow hardlinks, as they can be used to read arbitrary files.
  if (data_path_str[0] != '#' && std::filesystem::hard_link_count(data_path) > 1) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Data of TensorProto ( tensor name: ",
        tensor_name,
        ") should be stored in ",
        data_path_str,
        ", but it has multiple hard links, indicating a potential hardlink attack.");
  }
  return data_path;
}

// A location that is written must pass the same lexical checks as one that is
// read, so that saving never produces a model that cannot be loaded.
static std::filesystem::path
validate_write_location(const std::string& base_dir, const std::string& location, const std::string& tensor_name) {
  return utf8_to_path(base_dir) / check_external_data_location_syntax(base_dir, location, tensor_name);
}

#ifdef _WIN32

// Open one component relative to a held directory handle. OBJ_DONT_REPARSE
// rejects junctions and symlinks before the open can traverse them.
static HANDLE open_external_data_component(
    HANDLE parent,
    const std::filesystem::path& component,
    const std::string& tensor_name,
    bool directory,
    bool read_only) {
  const auto name = component.native();
  if (name.size() >= USHRT_MAX / sizeof(wchar_t)) {
    fail_check("External data path component is too long for tensor ", tensor_name);
  }
  UNICODE_STRING unicode_name{};
  unicode_name.Buffer = const_cast<PWSTR>(name.c_str());
  unicode_name.Length = static_cast<USHORT>(name.size() * sizeof(wchar_t));
  unicode_name.MaximumLength = static_cast<USHORT>(unicode_name.Length + sizeof(wchar_t));
  OBJECT_ATTRIBUTES attributes{};
  InitializeObjectAttributes(&attributes, &unicode_name, OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE, parent, nullptr);
  IO_STATUS_BLOCK io_status{};
  HANDLE child = INVALID_HANDLE_VALUE;
  static auto nt_create_file =
      reinterpret_cast<decltype(&NtCreateFile)>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtCreateFile"));
  if (nt_create_file == nullptr) {
    fail_check("Cannot safely open external data for tensor ", tensor_name);
  }
  // A directory handle is only the root of the next open. That needs neither
  // list nor traverse permission, so do not ask for them.
  const ACCESS_MASK access = directory
      ? (FILE_READ_ATTRIBUTES | SYNCHRONIZE)
      : (read_only ? (GENERIC_READ | SYNCHRONIZE) : (GENERIC_READ | GENERIC_WRITE | SYNCHRONIZE));
  const ULONG disposition = directory || read_only ? FILE_OPEN : FILE_OPEN_IF;
  const ULONG options = (directory ? FILE_DIRECTORY_FILE : FILE_NON_DIRECTORY_FILE) | FILE_SYNCHRONOUS_IO_NONALERT;
  const ULONG share = directory ? (FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE) : FILE_SHARE_READ;
  const NTSTATUS status = nt_create_file(
      &child, access, &attributes, &io_status, nullptr, FILE_ATTRIBUTE_NORMAL, share, disposition, options, nullptr, 0);
  if (status < 0) {
    if (status == static_cast<NTSTATUS>(0xC000000D)) { // STATUS_INVALID_PARAMETER
      fail_check(
          "Cannot safely open external data for tensor ",
          tensor_name,
          ": OBJ_DONT_REPARSE requires Windows 10 version 1803 or later.");
    }
    fail_check("Cannot open external data for tensor ", tensor_name);
  }
  ScopedHandle guard(child);
  BY_HANDLE_FILE_INFORMATION info{};
  if (!GetFileInformationByHandle(child, &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
      (directory && !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))) {
    fail_check("Tensor ", tensor_name, " external data is not a regular path component.");
  }
  return guard.release();
}

int64_t open_external_data(
    const std::string& base_dir,
    const std::string& location,
    const std::string& tensor_name,
    bool read_only) {
  std::filesystem::path data_path;
  if (read_only) {
    data_path = resolve_external_data_location(base_dir, location, tensor_name);
  } else {
    data_path = validate_write_location(base_dir, location, tensor_name);
    // Pre-open parent-dir check (final-component-only flags don't protect parents).
    verify_path_containment(data_path.parent_path(), base_dir, tensor_name);
  }

  auto relative_path = check_external_data_location_syntax(base_dir, location, tensor_name);
  check_no_linked_subdirectory(base_dir, relative_path, tensor_name);
  // This function opens the name even if it starts with '#'.
  check_windows_component_names(relative_path, location, tensor_name);
  const auto normalized_base_dir = base_dir.empty() ? std::string(".") : base_dir;
  const auto absolute_base = std::filesystem::absolute(utf8_to_path(normalized_base_dir));
  check_external_data_location_in_model_dir(path_to_utf8(absolute_base), relative_path, tensor_name);
  // A same-drive spelling such as "C:data.bin" is relative to the model
  // directory after joining. Use only its relative portion below the handle.
  relative_path = relative_path.relative_path();
  HANDLE dir = CreateFileW(
      utf8_to_path(normalized_base_dir).native().c_str(),
      FILE_READ_ATTRIBUTES | SYNCHRONIZE,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      nullptr,
      OPEN_EXISTING,
      FILE_FLAG_BACKUP_SEMANTICS,
      nullptr);
  if (dir == INVALID_HANDLE_VALUE) {
    fail_check("Cannot open external data base directory for tensor ", tensor_name);
  }
  ONNX_NAMESPACE::ScopeExit dir_guard([&dir]() noexcept { CloseHandle(dir); });
  for (const auto& component : relative_path.parent_path()) {
    HANDLE next = open_external_data_component(dir, component, tensor_name, true, true);
    CloseHandle(dir);
    dir = next;
  }
  HANDLE h = open_external_data_component(dir, relative_path.filename(), tensor_name, false, read_only);
  ScopedHandle guard(h);

  BY_HANDLE_FILE_INFORMATION file_info{};
  if (!GetFileInformationByHandle(h, &file_info)) {
    fail_check("Tensor ", tensor_name, " external data: cannot query file information.");
  }

  // Hardlink check (fail closed).
  if (file_info.nNumberOfLinks > 1) {
    fail_check("Tensor ", tensor_name, " external data has multiple hard links (possible hardlink attack).");
  }

  // Convert HANDLE → CRT fd so callers get a uniform fd on all platforms.
  HANDLE h_released = guard.release();
  int flags = read_only ? (_O_RDONLY | _O_BINARY) : (_O_RDWR | _O_BINARY);
  int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h_released), flags);
  if (fd < 0) {
    CloseHandle(h_released);
    fail_check("Cannot convert handle to fd for tensor ", tensor_name);
  }
  return static_cast<int64_t>(fd);
}

#else // POSIX

namespace {

// Owns a directory file descriptor while a path is walked.
class DirFd {
 public:
  DirFd() = default;
  ~DirFd() {
    reset(-1);
  }
  DirFd(const DirFd&) = delete;
  DirFd& operator=(const DirFd&) = delete;
  int get() const {
    return fd_;
  }
  void reset(int fd) {
    if (fd_ >= 0) {
      ::close(fd_);
    }
    fd_ = fd;
  }
  int release() {
    int fd = fd_;
    fd_ = -1;
    return fd;
  }

 private:
  int fd_ = -1;
};

// Directories on the path are only used for lookups, so do not require read
// permission on them where the platform allows it.
// POSIX open flags are int bitmasks.
// NOLINTBEGIN(bugprone-signed-bitwise)
#if defined(O_PATH)
constexpr int kDirLookupFlags = O_PATH | O_DIRECTORY | O_CLOEXEC;
#elif defined(O_SEARCH)
constexpr int kDirLookupFlags = O_SEARCH | O_DIRECTORY | O_CLOEXEC;
#else
constexpr int kDirLookupFlags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
#endif
// NOLINTEND(bugprone-signed-bitwise)

// Whether a symbolic link found in a directory can be followed without letting
// another user choose its target. Another user can replace an entry when the
// directory is owned by someone other than root or the current user, or when it
// is group- or world-writable. In a sticky directory (such as /tmp) other users
// cannot replace entries they do not own, so a link owned by root or the
// current user is still safe there.
bool symlink_is_trusted(const struct stat& dir_st, const struct stat& link_st) {
  const uid_t euid = geteuid();
  if (dir_st.st_uid != 0 && dir_st.st_uid != euid) {
    return false;
  }
  // POSIX permission bits are int bitmasks.
  // NOLINTNEXTLINE(bugprone-signed-bitwise)
  if ((dir_st.st_mode & (S_IWGRP | S_IWOTH)) == 0) {
    return true;
  }
  return (dir_st.st_mode & S_ISVTX) != 0 && (link_st.st_uid == 0 || link_st.st_uid == euid);
}

// Splits path at '/' and inserts its non-empty components at the front of pending.
void prepend_components(const std::string& path, std::vector<std::string>& pending) {
  std::vector<std::string> parts;
  size_t start = 0;
  while (start <= path.size()) {
    const size_t end = path.find('/', start);
    const size_t stop = end == std::string::npos ? path.size() : end;
    if (stop > start) {
      parts.emplace_back(path.substr(start, stop - start));
    }
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  pending.insert(pending.begin(), parts.begin(), parts.end());
}

std::string read_link_at(int dirfd, const std::string& name, const std::string& tensor_name) {
  std::vector<char> buf(256);
  for (;;) {
    const ssize_t len = readlinkat(dirfd, name.c_str(), buf.data(), buf.size());
    if (len < 0) {
      fail_check("Tensor ", tensor_name, " model directory: cannot read a symbolic link in its path.");
    }
    if (static_cast<size_t>(len) < buf.size()) {
      return std::string(buf.data(), static_cast<size_t>(len));
    }
    buf.resize(buf.size() * 2);
  }
}

// Opens base_dir as a directory file descriptor. The path is walked one
// component at a time with O_NOFOLLOW, so the directory that is opened is the
// one the external data file is later opened relative to. A symbolic link on
// the path is followed only when no other user can replace it (see
// symlink_is_trusted). This keeps a user who can rename entries next to the
// model directory, or next to any directory above it, from redirecting it.
int open_model_directory(const std::string& base_dir, const std::string& tensor_name) {
  constexpr int kMaxSymlinks = 40;
  const std::string path = base_dir.empty() ? std::string(".") : base_dir;
  DirFd cur;
  cur.reset(open(path[0] == '/' ? "/" : ".", kDirLookupFlags));
  if (cur.get() < 0) {
    fail_check("Tensor ", tensor_name, " model directory could not be opened.");
  }
  std::vector<std::string> pending;
  prepend_components(path, pending);
  int symlinks_followed = 0;
  while (!pending.empty()) {
    const std::string name = pending.front();
    pending.erase(pending.begin());
    if (name == ".") {
      continue;
    }
    // NOLINTNEXTLINE(bugprone-signed-bitwise)
    const int next = openat(cur.get(), name.c_str(), kDirLookupFlags | O_NOFOLLOW);
    if (next >= 0) {
      cur.reset(next);
      continue;
    }
    struct stat link_st{};
    if (fstatat(cur.get(), name.c_str(), &link_st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISLNK(link_st.st_mode)) {
      fail_check("Tensor ", tensor_name, " model directory could not be opened.");
    }
    struct stat dir_st{};
    if (fstat(cur.get(), &dir_st) != 0) {
      fail_check("Tensor ", tensor_name, " model directory: fstat failed.");
    }
    if (!symlink_is_trusted(dir_st, link_st)) {
      fail_check_with_code(
          error_code::kExternalDataLocationInvalid,
          "Tensor ",
          tensor_name,
          " model directory path passes through a symbolic link in a directory that other users can modify.");
    }
    if (++symlinks_followed > kMaxSymlinks) {
      fail_check("Tensor ", tensor_name, " model directory path has too many levels of symbolic links.");
    }
    const std::string target = read_link_at(cur.get(), name, tensor_name);
    if (target.empty()) {
      fail_check("Tensor ", tensor_name, " model directory path contains an empty symbolic link.");
    }
    if (target[0] == '/') {
      cur.reset(open("/", kDirLookupFlags));
      if (cur.get() < 0) {
        fail_check("Tensor ", tensor_name, " model directory could not be opened.");
      }
    }
    prepend_components(target, pending);
  }
  return cur.release();
}

} // namespace

// Try kernel-level contained open beneath a pinned directory.
// Returns fd >= 0 on success, -1 if feature unavailable (fall through to legacy).
// Calls fail_check on kernel rejection (symlink, escape) — does NOT fall through.
static int try_kernel_contained_open(
    [[maybe_unused]] int base_dir_fd,
    const std::string& location,
    [[maybe_unused]] const std::string& tensor_name,
    [[maybe_unused]] bool read_only) {
  auto rel = std::filesystem::path(location).lexically_normal().string();
  int fd = -1;

#ifdef ONNX_HAS_OPENAT2
  static thread_local bool openat2_supported = true;
  if (openat2_supported) {
    struct open_how how = {};
    // O_NONBLOCK: a FIFO must reach the regular-file check instead of blocking.
    how.flags = read_only ? static_cast<uint64_t>(O_RDONLY | O_NONBLOCK | O_CLOEXEC)
                          : static_cast<uint64_t>(O_CREAT | O_RDWR | O_CLOEXEC);
    how.mode = read_only ? 0 : 0600;
    how.resolve = RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS;
    fd = static_cast<int>(syscall(SYS_openat2, base_dir_fd, rel.c_str(), &how, sizeof(how)));
    if (fd < 0) {
      if (errno == ENOSYS) {
        openat2_supported = false; // kernel too old, fall through
      } else {
        fail_check("Cannot open external data for tensor ", tensor_name, " (kernel rejected path)");
      }
    }
  }
#elif defined(ONNX_HAS_RESOLVE_BENEATH)
  // POSIX open flags are int bitmasks.
  // NOLINTBEGIN(bugprone-signed-bitwise)
  int flags = O_RESOLVE_BENEATH | O_CLOEXEC;
#ifdef O_NOFOLLOW
  flags |= O_NOFOLLOW;
#endif
  if (read_only) {
    fd = openat(base_dir_fd, rel.c_str(), flags | O_RDONLY | O_NONBLOCK);
  } else {
    fd = openat(base_dir_fd, rel.c_str(), flags | O_CREAT | O_RDWR, 0600);
  }
  // NOLINTEND(bugprone-signed-bitwise)
  if (fd < 0) {
    fail_check("Cannot open external data for tensor ", tensor_name);
  }
#endif

  return fd;
}

// Open every component relative to a held directory fd when a kernel-level
// contained open is unavailable. O_NOFOLLOW on the final component alone does
// not protect intermediate directories from a concurrent symlink swap.
static int open_external_data_from_dirfd(
    int base_dir_fd,
    const std::filesystem::path& relative_path,
    const std::string& tensor_name,
    bool read_only) {
#ifndef O_NOFOLLOW
  fail_check("Cannot safely open external data for tensor ", tensor_name, " (O_NOFOLLOW unavailable)");
#else
  int dirfd = fcntl(base_dir_fd, F_DUPFD_CLOEXEC, 0);
  if (dirfd < 0) {
    fail_check("Cannot open external data base directory for tensor ", tensor_name);
  }
  ONNX_NAMESPACE::ScopeExit dirfd_guard([&dirfd]() noexcept { close(dirfd); });

  for (const auto& component : relative_path.parent_path()) {
    // NOLINTNEXTLINE(bugprone-signed-bitwise)
    int nextfd = openat(dirfd, component.c_str(), kDirLookupFlags | O_NOFOLLOW);
    if (nextfd < 0) {
      if (errno == ENOENT) {
        fail_check_with_code(
            error_code::kExternalDataFileMissing, "Cannot find external data for tensor ", tensor_name);
      }
      if (errno == ELOOP || errno == ENOTDIR) {
        fail_check_with_code(
            error_code::kExternalDataLocationInvalid,
            "External data path of tensor ",
            tensor_name,
            " passes through a symbolic link or a file: ",
            path_to_utf8(relative_path));
      }
      fail_check("Cannot open external data directory for tensor ", tensor_name);
    }
    close(dirfd);
    dirfd = nextfd;
  }

  // Avoid blocking on a FIFO before the regular-file check in open_external_data_at().
  // NOLINTNEXTLINE(bugprone-signed-bitwise)
  const int flags = (read_only ? (O_RDONLY | O_NONBLOCK) : (O_CREAT | O_RDWR)) | O_CLOEXEC | O_NOFOLLOW;
  int fd = read_only ? openat(dirfd, relative_path.filename().c_str(), flags)
                     : openat(dirfd, relative_path.filename().c_str(), flags, 0600);
  if (fd < 0) {
    if (errno == ENOENT) {
      fail_check_with_code(error_code::kExternalDataFileMissing, "Cannot find external data for tensor ", tensor_name);
    }
    if (errno == ELOOP || errno == ENOTDIR) {
      fail_check_with_code(
          error_code::kExternalDataLocationInvalid, "Invalid external data path for tensor ", tensor_name);
    }
    fail_check("Cannot open external data for tensor ", tensor_name);
  }
  return fd;
#endif
}

int64_t open_external_data_at(int base_dir_fd, const std::string& location, const std::string& tensor_name) {
  const auto relative_path = check_external_data_location_syntax("", location, tensor_name);
  ScopedFd guard(open_external_data_from_dirfd(base_dir_fd, relative_path, tensor_name, true));
  struct stat fd_stat{};
  if (fstat(guard.get(), &fd_stat) != 0 || !S_ISREG(fd_stat.st_mode)) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid, "Tensor ", tensor_name, " external data is not a regular file.");
  }
  if (fd_stat.st_nlink > 1) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Tensor ",
        tensor_name,
        " external data has multiple hard links (possible hardlink attack).");
  }
  return guard.release();
}

int64_t open_external_data(
    const std::string& base_dir,
    const std::string& location,
    const std::string& tensor_name,
    bool read_only) {
  // Pre-open validation gives specific errors for missing files, symbolic
  // links and hard links. It works on path strings, so it is not what keeps
  // the open inside the model directory; the pinned directory below is.
  if (read_only) {
    resolve_external_data_location(base_dir, location, tensor_name);
  } else {
    const auto data_path = validate_write_location(base_dir, location, tensor_name);
    // Pre-open parent-dir check (final-component-only flags don't protect parents).
    verify_path_containment(data_path.parent_path(), base_dir, tensor_name);
    check_no_linked_subdirectory(
        base_dir, check_external_data_location_syntax(base_dir, location, tensor_name), tensor_name);
  }

  // Pin the model directory once and open the file relative to it, so that
  // renaming the model directory, or a directory above it, after validation
  // cannot redirect the open.
  const ScopedFd dir_guard(open_model_directory(base_dir, tensor_name));
  int fd = try_kernel_contained_open(dir_guard.get(), location, tensor_name, read_only);
  if (fd < 0) {
    const auto relative_path = check_external_data_location_syntax(base_dir, location, tensor_name);
    fd = open_external_data_from_dirfd(dir_guard.get(), relative_path, tensor_name, read_only);
  }
  ScopedFd guard(fd);

  // Post-open checks (fail closed).
  struct stat fd_stat{};
  if (fstat(fd, &fd_stat) != 0) {
    fail_check("Tensor ", tensor_name, " external data: fstat failed.");
  }
  if (!S_ISREG(fd_stat.st_mode)) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid, "Tensor ", tensor_name, " external data is not a regular file.");
  }
  if (fd_stat.st_nlink > 1) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Tensor ",
        tensor_name,
        " external data has multiple hard links (possible hardlink attack).");
  }

  return guard.release();
}

#endif

static const std::unordered_set<std::string> experimental_ops = {
    "ATen",
    "Affine",
    "ConstantFill",
    "Crop",
    "DynamicSlice",
    "GRUUnit",
    "GivenTensorFill",
    "ImageScaler",
    "ParametricSoftplus",
    "Scale",
    "ScaledTanh"};

bool check_is_experimental_op(const NodeProto& node) {
  return (node.domain() == ONNX_DOMAIN || node.domain() == "ai.onnx") && experimental_ops.contains(node.op_type());
}

#undef enforce_has_field
#undef enforce_non_empty_field

} // namespace ONNX_NAMESPACE::checker
