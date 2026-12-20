// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx/common/external_data.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "onnx/checker.h"
#include "onnx/common/path.h"
#include "onnx/common/scoped_resource.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
// path.h undefines the SDK annotation to avoid conflicts with ONNX enums.
#ifndef OPTIONAL
#define OPTIONAL
#define ONNX_DEFINED_WINDOWS_OPTIONAL
#endif
#include <winternl.h>
#ifdef ONNX_DEFINED_WINDOWS_OPTIONAL
#undef OPTIONAL
#undef ONNX_DEFINED_WINDOWS_OPTIONAL
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// NOLINTBEGIN(bugprone-signed-bitwise) -- System APIs require signed flag bitmasks.

namespace ONNX_NAMESPACE::checker {
using ONNX_NAMESPACE::path_to_utf8;
using ONNX_NAMESPACE::ScopedFd;
using ONNX_NAMESPACE::utf8_to_path;
#ifdef _WIN32
using ONNX_NAMESPACE::ScopedHandle;
#endif

namespace {

constexpr size_t kSha1BlockSize = 64;
constexpr size_t kSha1DigestSize = 20;

uint32_t rotate_left(uint32_t value, unsigned int count) {
  return (value << count) | (value >> (32U - count));
}

// SHA1 is implemented here solely because the ONNX external-data format
// specifies it. It is used for file-integrity compatibility, not as a modern
// cryptographic primitive.
class Sha1 final {
 public:
  void update(const uint8_t* data, size_t size) {
    total_bytes_ += size;
    if (buffer_size_ != 0) {
      const size_t copied = std::min(size, kSha1BlockSize - buffer_size_);
      std::copy_n(data, copied, buffer_.begin() + static_cast<std::ptrdiff_t>(buffer_size_));
      buffer_size_ += copied;
      data += copied;
      size -= copied;
      if (buffer_size_ == kSha1BlockSize) {
        process_block(buffer_.data());
        buffer_size_ = 0;
      }
    }
    while (size >= kSha1BlockSize) {
      process_block(data);
      data += kSha1BlockSize;
      size -= kSha1BlockSize;
    }
    if (size != 0) {
      std::copy_n(data, size, buffer_.begin());
      buffer_size_ = size;
    }
  }

  std::array<uint8_t, kSha1DigestSize> finish() {
    const uint64_t bit_count = total_bytes_ * 8U;
    const uint8_t marker = 0x80;
    const uint8_t zero = 0;
    update(&marker, 1);
    while (buffer_size_ != 56) {
      update(&zero, 1);
    }
    std::array<uint8_t, 8> encoded_length{};
    for (size_t i = 0; i < encoded_length.size(); ++i) {
      encoded_length[encoded_length.size() - 1 - i] = static_cast<uint8_t>(bit_count >> (i * 8U));
    }
    update(encoded_length.data(), encoded_length.size());

    std::array<uint8_t, kSha1DigestSize> digest{};
    for (size_t i = 0; i < state_.size(); ++i) {
      for (size_t byte = 0; byte < 4; ++byte) {
        digest[(i * 4) + byte] = static_cast<uint8_t>(state_[i] >> ((3U - byte) * 8U));
      }
    }
    return digest;
  }

 private:
  void process_block(const uint8_t* block) {
    std::array<uint32_t, 80> words{};
    for (size_t i = 0; i < 16; ++i) {
      words[i] = (static_cast<uint32_t>(block[i * 4]) << 24U) | (static_cast<uint32_t>(block[(i * 4) + 1]) << 16U) |
          (static_cast<uint32_t>(block[(i * 4) + 2]) << 8U) | static_cast<uint32_t>(block[(i * 4) + 3]);
    }
    for (size_t i = 16; i < words.size(); ++i) {
      words[i] = rotate_left(words[i - 3] ^ words[i - 8] ^ words[i - 14] ^ words[i - 16], 1);
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    for (size_t i = 0; i < words.size(); ++i) {
      uint32_t function = 0;
      uint32_t constant = 0;
      if (i < 20) {
        function = (b & c) | ((~b) & d);
        constant = 0x5A827999U;
      } else if (i < 40) {
        function = b ^ c ^ d;
        constant = 0x6ED9EBA1U;
      } else if (i < 60) {
        function = (b & c) | (b & d) | (c & d);
        constant = 0x8F1BBCDCU;
      } else {
        function = b ^ c ^ d;
        constant = 0xCA62C1D6U;
      }
      const uint32_t next = rotate_left(a, 5) + function + e + constant + words[i];
      e = d;
      d = c;
      c = rotate_left(b, 30);
      b = a;
      a = next;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
  }

  std::array<uint32_t, 5> state_{0x67452301U, 0xEFCDAB89U, 0x98BADCFEU, 0x10325476U, 0xC3D2E1F0U};
  std::array<uint8_t, kSha1BlockSize> buffer_{};
  size_t buffer_size_ = 0;
  uint64_t total_bytes_ = 0;
};

bool is_hex_digit(char value) {
  return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f') || (value >= 'A' && value <= 'F');
}

char lowercase_hex(char value) {
  return value >= 'A' && value <= 'F' ? static_cast<char>(value - 'A' + 'a') : value;
}

int checked_file_descriptor(int64_t file_descriptor, const std::string& tensor_name) {
  if (file_descriptor < 0 || file_descriptor > std::numeric_limits<int>::max()) {
    fail_check("Invalid external data file descriptor for tensor ", tensor_name, ".");
  }
  return static_cast<int>(file_descriptor);
}

void rewind_external_data(int file_descriptor, const std::string& tensor_name) {
#ifdef _WIN32
  if (_lseeki64(file_descriptor, 0, SEEK_SET) < 0) {
#else
  if (lseek(file_descriptor, 0, SEEK_SET) < 0) {
#endif
    fail_check("Cannot seek external data for tensor ", tensor_name, ".");
  }
}

int64_t read_external_data(int file_descriptor, uint8_t* buffer, size_t size, const std::string& tensor_name) {
  while (true) {
#ifdef _WIN32
    const int64_t read_count = _read(file_descriptor, buffer, static_cast<unsigned int>(size));
#else
    const int64_t read_count = read(file_descriptor, buffer, size);
#endif
    if (read_count >= 0) {
      return read_count;
    }
    if (errno != EINTR) {
      fail_check("Cannot read external data for tensor ", tensor_name, ".");
    }
  }
}

std::string sha1_file(int file_descriptor, const std::string& tensor_name) {
  Sha1 sha1;
  std::array<uint8_t, static_cast<size_t>(64U * 1024U)> buffer{};
  while (true) {
    const int64_t read_count = read_external_data(file_descriptor, buffer.data(), buffer.size(), tensor_name);
    if (read_count == 0) {
      break;
    }
    sha1.update(buffer.data(), static_cast<size_t>(read_count));
  }
  constexpr char kHexDigits[] = "0123456789abcdef";
  const auto digest = sha1.finish();
  std::string result;
  result.reserve(digest.size() * 2);
  for (uint8_t byte : digest) {
    result.push_back(kHexDigits[byte >> 4U]);
    result.push_back(kHexDigits[byte & 0x0FU]);
  }
  return result;
}

// Size and modification time identify an unchanged file for the checksum cache.
// A std::pair rather than a struct in this anonymous namespace: Impl stores it,
// and GCC rejects that in unity builds (-Wsubobject-linkage).
using ExternalDataFileStamp = std::pair<std::uintmax_t, int64_t>;

ExternalDataFileStamp external_data_file_stamp(int file_descriptor, const std::string& tensor_name) {
#ifdef _WIN32
  struct _stat64 file_stat{};
  if (_fstat64(file_descriptor, &file_stat) != 0 || file_stat.st_size < 0) {
#else
  struct stat file_stat{};
  if (fstat(file_descriptor, &file_stat) != 0 || file_stat.st_size < 0) {
#endif
    fail_check("Cannot determine external data file size for tensor ", tensor_name, ".");
  }
  return {static_cast<std::uintmax_t>(file_stat.st_size), static_cast<int64_t>(file_stat.st_mtime)};
}

} // namespace

void check_external_data_checksum(const std::string& checksum, const std::string& tensor_name) {
  if (checksum.size() != kSha1DigestSize * 2 ||
      !std::all_of(checksum.begin(), checksum.end(), [](char value) { return is_hex_digit(value); })) {
    fail_check_with_code(
        error_code::kExternalDataEntryInvalid,
        "External data checksum of TensorProto (tensor name: ",
        tensor_name,
        ") must be a 40-character hexadecimal SHA1 digest.");
  }
}

// Treat both separators as path boundaries for portable lexical validation.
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

// Checks what can be known about an external data location without the file
// system: it must be a non-empty relative path that names a file and has no '..'
// component. Returns the location in normalized form. Used both when reading
// and when writing external data.
std::filesystem::path check_external_data_location_syntax(
    const std::string& base_dir,
    const std::string& location,
    const std::string& tensor_name) {
  auto file_path = utf8_to_path(location);
  if (file_path.empty()) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Location of external TensorProto ( tensor name: ",
        tensor_name,
        ") should not be empty.");
  }
  // Native opens stop at the first NUL, so the file opened would not be the
  // location validated here. Python's open() rejects such paths as well.
  if (location.find('\0') != std::string::npos) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Location of external TensorProto ( tensor name: ",
        tensor_name,
        ") must not contain a NUL character.");
  }
  if (file_path.is_absolute()) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Location of external TensorProto ( tensor name: ",
        tensor_name,
        ") should be a relative path, but it is an absolute path: ",
        location);
  }
  // Locations are relative POSIX paths. On Windows, ':' selects an NTFS alternate
  // data stream ("data.bin:stream") or makes a path drive-relative ("C:data.bin"),
  // so the file opened would not be the one the location appears to name.
  if (location.find(':') != std::string::npos) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Location of external TensorProto ( tensor name: ",
        tensor_name,
        ") must not contain ':', which Windows reads as a drive or an alternate data stream: ",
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
  return relative_path;
}

// Without the file system, the containment check of resolve_external_data_location
// cannot run. What can be decided from the path alone: on Windows, a location with
// a root directory ("\data.bin") resolves outside the model directory. Drive
// prefixes ("D:data.bin") are already rejected by the ':' check in
// check_external_data_location_syntax; the root-name comparison remains as a
// second line of defense.
void check_external_data_location_in_model_dir(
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

static std::vector<std::filesystem::path> external_data_path_components(
    const std::string& base_dir,
    const std::string& location,
    const std::string& tensor_name) {
  auto relative_path = check_external_data_location_syntax(base_dir, location, tensor_name);
  check_external_data_location_in_model_dir(base_dir, relative_path, tensor_name);
  relative_path = relative_path.relative_path();
  std::vector<std::filesystem::path> components;
  for (const auto& component : relative_path) {
    if (component.empty() || component == std::filesystem::path(".") || component == std::filesystem::path("..")) {
      fail_check_with_code(
          error_code::kExternalDataLocationInvalid,
          "External data location for tensor ",
          tensor_name,
          " has an invalid path component: ",
          location);
    }
    components.push_back(component);
  }
  if (components.empty()) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "External data location for tensor ",
        tensor_name,
        " does not name a file: ",
        location);
  }
  return components;
}

struct ExternalDataContext::Impl {
  struct CachedDigest {
    ExternalDataFileStamp stamp;
    std::string digest;
  };
  std::string base_dir;
  // Whole-file SHA1 digests keyed by location. Guarded by checksum_mutex
  // because Python callers release the GIL while hashing.
  std::mutex checksum_mutex;
  std::map<std::string, CachedDigest> checksum_cache;
#ifdef _WIN32
  HANDLE base_handle = INVALID_HANDLE_VALUE;
#else
  int base_fd = -1;
#endif
};

#ifdef _WIN32

using NtCreateFileFn = NTSTATUS(NTAPI*)(
    PHANDLE,
    ACCESS_MASK,
    POBJECT_ATTRIBUTES,
    PIO_STATUS_BLOCK,
    PLARGE_INTEGER,
    ULONG,
    ULONG,
    ULONG,
    ULONG,
    PVOID,
    ULONG);
using RtlNtStatusToDosErrorFn = ULONG(NTAPI*)(NTSTATUS);
// STATUS_FILE_IS_A_DIRECTORY; ntstatus.h conflicts with windows.h.
constexpr NTSTATUS kStatusFileIsADirectory = static_cast<NTSTATUS>(0xC00000BAL);

static NtCreateFileFn get_nt_create_file() {
  static const auto nt_create_file =
      reinterpret_cast<NtCreateFileFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtCreateFile"));
  if (nt_create_file == nullptr) {
    fail_check("Secure external-data opening is unavailable on this Windows system.");
  }
  return nt_create_file;
}

static ULONG nt_status_to_dos_error(NTSTATUS status) {
  static const auto convert = reinterpret_cast<RtlNtStatusToDosErrorFn>(
      GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlNtStatusToDosError"));
  return convert == nullptr ? ERROR_GEN_FAILURE : convert(status);
}

// Opens one path component relative to root. Returns the NTSTATUS and leaves
// error reporting to the caller.
static NTSTATUS nt_open_relative(
    HANDLE root,
    const std::wstring& name,
    ACCESS_MASK access,
    ULONG disposition,
    ULONG options,
    ULONG share_access,
    HANDLE* handle) {
  UNICODE_STRING unicode_name{};
  unicode_name.Buffer = const_cast<PWSTR>(name.data());
  unicode_name.Length = static_cast<USHORT>(name.size() * sizeof(wchar_t));
  unicode_name.MaximumLength = unicode_name.Length;
  OBJECT_ATTRIBUTES attributes{};
  attributes.Length = sizeof(attributes);
  attributes.RootDirectory = root;
  attributes.ObjectName = &unicode_name;
  attributes.Attributes = OBJ_CASE_INSENSITIVE;
  IO_STATUS_BLOCK io_status{};
  *handle = INVALID_HANDLE_VALUE;
  return get_nt_create_file()(
      handle,
      access,
      &attributes,
      &io_status,
      nullptr,
      FILE_ATTRIBUTE_NORMAL,
      share_access,
      disposition,
      options,
      nullptr,
      0);
}

static HANDLE open_windows_component(
    HANDLE root,
    const std::filesystem::path& component,
    ACCESS_MASK access,
    ULONG disposition,
    ULONG options,
    ULONG share_access,
    const std::string& tensor_name) {
  const auto& name = component.native();
  if (name.size() > std::numeric_limits<USHORT>::max() / sizeof(wchar_t)) {
    fail_check("External data path component is too long for tensor ", tensor_name, ".");
  }
  HANDLE handle = INVALID_HANDLE_VALUE;
  const NTSTATUS status = nt_open_relative(root, name, access, disposition, options, share_access, &handle);
  if (status < 0 || handle == INVALID_HANDLE_VALUE) {
    const ULONG error = nt_status_to_dos_error(status);
    fail_check_with_code(
        error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? error_code::kExternalDataFileMissing
                                                                       : error_code::kExternalDataLocationInvalid,
        "Cannot open external data path component for tensor ",
        tensor_name,
        ".");
  }
  return handle;
}

static BY_HANDLE_FILE_INFORMATION
validate_windows_handle(HANDLE handle, const std::string& tensor_name, bool expect_directory) {
  BY_HANDLE_FILE_INFORMATION info{};
  if (!GetFileInformationByHandle(handle, &info)) {
    fail_check("Tensor ", tensor_name, " external data: cannot query file information.");
  }
  if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Tensor ",
        tensor_name,
        " external data path contains a reparse point.");
  }
  const bool is_directory = (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
  if (is_directory != expect_directory) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid,
        "Tensor ",
        tensor_name,
        " external data path has an unexpected file type.");
  }
  return info;
}

// The main model is opened through links. A reparse attribute that remains on
// the opened file belongs to a reparse point that the file system resolves
// transparently, such as a cloud-file placeholder or a deduplicated file, so it
// is accepted here, unlike for external data.
static void validate_windows_model_handle(HANDLE handle, const std::string& location) {
  BY_HANDLE_FILE_INFORMATION info{};
  if (!GetFileInformationByHandle(handle, &info)) {
    fail_check("Cannot query model file information: ", location);
  }
  if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 || GetFileType(handle) != FILE_TYPE_DISK) {
    fail_check("Model path is not a regular file: ", location);
  }
}

static HANDLE open_windows_leaf(
    HANDLE base_handle,
    const std::vector<std::filesystem::path>& components,
    ACCESS_MASK access,
    ULONG disposition,
    const std::string& tensor_name) {
  std::vector<HANDLE> directories;
  ONNX_NAMESPACE::ScopeExit close_directories([&]() noexcept {
    for (HANDLE handle : directories) {
      CloseHandle(handle);
    }
  });
  HANDLE parent = base_handle;
  for (size_t i = 0; i + 1 < components.size(); ++i) {
    HANDLE directory = open_windows_component(
        parent,
        components[i],
        FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
        FILE_OPEN,
        FILE_DIRECTORY_FILE | FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        tensor_name);
    ScopedHandle directory_guard(directory);
    validate_windows_handle(directory, tensor_name, true);
    directories.push_back(directory);
    directory_guard.release();
    parent = directory;
  }
  return open_windows_component(
      parent,
      components.back(),
      access,
      disposition,
      FILE_NON_DIRECTORY_FILE | FILE_SYNCHRONOUS_IO_NONALERT | FILE_OPEN_REPARSE_POINT,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      tensor_name);
}

#else // POSIX

static int directory_open_flags() {
  int flags = O_DIRECTORY;
#ifdef O_CLOEXEC
  flags |= O_CLOEXEC;
#endif
#ifdef O_PATH
  flags |= O_PATH;
#elif defined(O_SEARCH)
  flags |= O_SEARCH;
#else
  flags |= O_RDONLY;
#endif
  return flags;
}

static int open_posix_parent(
    int base_fd,
    const std::vector<std::filesystem::path>& components,
    const std::string& tensor_name,
    std::vector<int>& opened_directories) {
  int parent = base_fd;
  for (size_t i = 0; i + 1 < components.size(); ++i) {
    int flags = directory_open_flags();
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#else
    fail_check("Secure external-data opening requires O_NOFOLLOW for tensor ", tensor_name, ".");
#endif
    const int directory = openat(parent, components[i].c_str(), flags);
    if (directory < 0) {
      fail_check_with_code(
          errno == ENOENT ? error_code::kExternalDataFileMissing : error_code::kExternalDataLocationInvalid,
          "Cannot open external data directory component for tensor ",
          tensor_name,
          ".");
    }
    ScopedFd directory_guard(directory);
    opened_directories.push_back(directory);
    directory_guard.release();
    parent = directory;
  }
  return parent;
}

static void validate_posix_file(const struct stat& file_stat, const std::string& tensor_name) {
  if (!S_ISREG(file_stat.st_mode)) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid, "Tensor ", tensor_name, " external data is not a regular file.");
  }
  if (file_stat.st_nlink > 1) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid, "Tensor ", tensor_name, " external data has multiple hard links.");
  }
}

#endif

ExternalDataContext::ExternalDataContext(const std::string& base_dir) : impl_(std::make_unique<Impl>()) {
  const auto normalized_base_dir = base_dir.empty() ? std::string(".") : base_dir;
  std::error_code ec;
  impl_->base_dir = path_to_utf8(std::filesystem::absolute(utf8_to_path(normalized_base_dir), ec));
  if (ec) {
    fail_check("Cannot resolve external data base directory: ", ec.message());
  }
#ifdef _WIN32
  HANDLE base_handle = CreateFileW(
      utf8_to_path(impl_->base_dir).native().c_str(),
      FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      nullptr,
      OPEN_EXISTING,
      FILE_FLAG_BACKUP_SEMANTICS,
      nullptr);
  if (base_handle == INVALID_HANDLE_VALUE) {
    fail_check("Cannot open external data base directory.");
  }
  ScopedHandle base_guard(base_handle);
  validate_windows_handle(base_handle, "base directory", true);
  impl_->base_handle = base_guard.release();
#else
  impl_->base_fd = ::open(impl_->base_dir.c_str(), directory_open_flags());
  if (impl_->base_fd < 0) {
    fail_check("Cannot open external data base directory.");
  }
  struct stat base_stat{};
  if (fstat(impl_->base_fd, &base_stat) != 0 || !S_ISDIR(base_stat.st_mode)) {
    close(impl_->base_fd);
    impl_->base_fd = -1;
    fail_check("External data base path is not a directory.");
  }
#endif
}

ExternalDataContext::~ExternalDataContext() {
#ifdef _WIN32
  if (impl_->base_handle != INVALID_HANDLE_VALUE) {
    CloseHandle(impl_->base_handle);
  }
#else
  if (impl_->base_fd >= 0) {
    close(impl_->base_fd);
  }
#endif
}

int64_t ExternalDataContext::open(const std::string& location, const std::string& tensor_name, bool read_only) const {
  const auto components = external_data_path_components(impl_->base_dir, location, tensor_name);
#ifdef _WIN32
  HANDLE handle = open_windows_leaf(
      impl_->base_handle,
      components,
      (read_only ? GENERIC_READ : (GENERIC_READ | GENERIC_WRITE)) | SYNCHRONIZE,
      read_only ? FILE_OPEN : FILE_OPEN_IF,
      tensor_name);
  ScopedHandle guard(handle);
  const auto info = validate_windows_handle(handle, tensor_name, false);
  if (info.nNumberOfLinks > 1) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid, "Tensor ", tensor_name, " external data has multiple hard links.");
  }
  HANDLE released = guard.release();
  const int flags = read_only ? (_O_RDONLY | _O_BINARY) : (_O_RDWR | _O_BINARY);
  const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(released), flags);
  if (fd < 0) {
    CloseHandle(released);
    fail_check("Cannot convert external data handle to fd for tensor ", tensor_name, ".");
  }
  return static_cast<int64_t>(fd);
#else
  std::vector<int> directories;
  ONNX_NAMESPACE::ScopeExit close_directories([&]() noexcept {
    for (int fd : directories) {
      close(fd);
    }
  });
  const int parent = open_posix_parent(impl_->base_fd, components, tensor_name, directories);
  // A FIFO must reach regular-file validation without waiting for a writer.
  int flags = read_only ? (O_RDONLY | O_NONBLOCK) : (O_CREAT | O_RDWR);
#ifdef O_CLOEXEC
  flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
  flags |= O_NOFOLLOW;
#else
  fail_check("Secure external-data opening requires O_NOFOLLOW for tensor ", tensor_name, ".");
#endif
  const int fd = read_only ? openat(parent, components.back().c_str(), flags)
                           : openat(parent, components.back().c_str(), flags, 0600);
  if (fd < 0) {
    fail_check_with_code(
        read_only && errno == ENOENT ? error_code::kExternalDataFileMissing : error_code::kExternalDataLocationInvalid,
        "Cannot open external data for tensor ",
        tensor_name,
        ".");
  }
  ScopedFd guard(fd);
  struct stat fd_stat{};
  if (fstat(fd, &fd_stat) != 0) {
    fail_check("Tensor ", tensor_name, " external data: fstat failed.");
  }
  validate_posix_file(fd_stat, tensor_name);
  return guard.release();
#endif
}

static std::filesystem::path model_filename(const std::string& location) {
  // Native opens stop at the first NUL and would open a different file.
  if (location.find('\0') != std::string::npos) {
    fail_check("Model filename must not contain a NUL character.");
  }
  const auto path = utf8_to_path(location);
  if (path.empty() || path.has_parent_path() || path.has_root_name() || path == "." || path == "..") {
    fail_check("Model filename must be a single filename: ", location);
  }
  return path;
}

int64_t ExternalDataContext::open_model_file(const std::string& location) const {
  return open_model_file_impl(location, ModelFileOpenMode::kRead);
}

int64_t ExternalDataContext::open_existing_model_file_for_write(const std::string& location) const {
  return open_model_file_impl(location, ModelFileOpenMode::kWriteExisting);
}

int64_t ExternalDataContext::create_model_file(const std::string& location) const {
  return open_model_file_impl(location, ModelFileOpenMode::kCreateNew);
}

int64_t ExternalDataContext::open_model_file_impl(const std::string& location, ModelFileOpenMode mode) const {
  const auto filename = model_filename(location);
  const bool read_only = mode == ModelFileOpenMode::kRead;
#ifdef _WIN32
  // The caller's main model may be a symlink; sidecars remain relative to the
  // supplied directory. External data itself never follows links.
  const auto& name = filename.native();
  if (name.size() > std::numeric_limits<USHORT>::max() / sizeof(wchar_t)) {
    fail_check("Model filename is too long: ", location);
  }
  const ULONG disposition = mode == ModelFileOpenMode::kCreateNew ? FILE_CREATE : FILE_OPEN;
  HANDLE raw_handle = INVALID_HANDLE_VALUE;
  // Handle validation needs metadata access even for write-only model streams.
  const NTSTATUS status = nt_open_relative(
      impl_->base_handle,
      name,
      (read_only ? GENERIC_READ : GENERIC_WRITE) | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
      disposition,
      FILE_NON_DIRECTORY_FILE | FILE_SYNCHRONOUS_IO_NONALERT |
          (mode == ModelFileOpenMode::kCreateNew ? FILE_OPEN_REPARSE_POINT : 0),
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      &raw_handle);
  if (status < 0 || raw_handle == INVALID_HANDLE_VALUE) {
    if (status == kStatusFileIsADirectory) {
      fail_check("Model path is not a regular file: ", location);
    }
    const ULONG error = nt_status_to_dos_error(status);
    // Keep the missing-file code: callers use it to tell a missing model from
    // other open failures. check_model(path) reports a missing model itself.
    fail_check_with_code(
        error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? error_code::kExternalDataFileMissing
                                                                       : error_code::kExternalDataLocationInvalid,
        "Cannot open model file: ",
        location);
  }
  ScopedHandle guard(raw_handle);
  validate_windows_model_handle(raw_handle, location);
  HANDLE released = guard.release();
  const int flags = read_only ? (_O_RDONLY | _O_BINARY) : (_O_WRONLY | _O_BINARY); // typos: ignore
  const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(released), flags);
  if (fd < 0) {
    CloseHandle(released);
    fail_check("Cannot convert model file handle to fd.");
  }
  return static_cast<int64_t>(fd);
#else
  // Neither reading nor writing a FIFO should block before type validation.
  int flags = (read_only ? O_RDONLY : O_WRONLY) | O_NONBLOCK;
  if (mode == ModelFileOpenMode::kCreateNew) {
    flags |= O_CREAT | O_EXCL;
  }
#ifdef O_CLOEXEC
  flags |= O_CLOEXEC;
#endif
  const int fd = (flags & O_CREAT) != 0 ? openat(impl_->base_fd, filename.c_str(), flags, 0666)
                                        : openat(impl_->base_fd, filename.c_str(), flags);
  if (fd < 0) {
    // Keep the missing-file code: callers use it to tell a missing model from
    // other open failures. check_model(path) reports a missing model itself.
    fail_check_with_code(
        errno == ENOENT ? error_code::kExternalDataFileMissing : error_code::kExternalDataLocationInvalid,
        "Cannot open model file: ",
        location);
  }
  ScopedFd guard(fd);
  struct stat fd_stat{};
  if (fstat(fd, &fd_stat) != 0 || !S_ISREG(fd_stat.st_mode)) {
    fail_check("Model path is not a regular file: ", location);
  }
  return guard.release();
#endif
}

std::uintmax_t ExternalDataContext::file_size_and_verify_checksum(
    const std::string& location,
    const std::string& tensor_name,
    const std::string& checksum) const {
  ScopedFd data_fd(checked_file_descriptor(open(location, tensor_name, true), tensor_name));
  verify_checksum(data_fd.get(), location, tensor_name, checksum);
  return external_data_file_stamp(data_fd.get(), tensor_name).first;
}

void ExternalDataContext::verify_checksum(
    int64_t file_descriptor,
    const std::string& location,
    const std::string& tensor_name,
    const std::string& checksum) const {
  check_external_data_checksum(checksum, tensor_name);
  const int fd = checked_file_descriptor(file_descriptor, tensor_name);
  const ExternalDataFileStamp stamp = external_data_file_stamp(fd, tensor_name);
  std::string actual;
  {
    std::lock_guard<std::mutex> lock(impl_->checksum_mutex);
    const auto cached = impl_->checksum_cache.find(location);
    if (cached != impl_->checksum_cache.end() && cached->second.stamp == stamp) {
      actual = cached->second.digest;
    }
  }
  if (actual.empty()) {
    // Hash without holding the lock; concurrent callers may hash the same
    // file, and either result is stored.
    rewind_external_data(fd, tensor_name);
    actual = sha1_file(fd, tensor_name);
    std::lock_guard<std::mutex> lock(impl_->checksum_mutex);
    impl_->checksum_cache[location] = Impl::CachedDigest{stamp, actual};
  }
  rewind_external_data(fd, tensor_name);
  const bool matches = std::equal(checksum.begin(), checksum.end(), actual.begin(), [](char expected, char found) {
    return lowercase_hex(expected) == found;
  });
  if (!matches) {
    fail_check_with_code(
        error_code::kExternalDataChecksumMismatch,
        "External data checksum mismatch for tensor ",
        tensor_name,
        ": expected ",
        checksum,
        ", computed ",
        actual,
        ".");
  }
}

std::uintmax_t ExternalDataContext::file_size(const std::string& location, const std::string& tensor_name) const {
  const auto components = external_data_path_components(impl_->base_dir, location, tensor_name);
#ifdef _WIN32
  ScopedHandle handle(
      open_windows_leaf(impl_->base_handle, components, FILE_READ_ATTRIBUTES | SYNCHRONIZE, FILE_OPEN, tensor_name));
  const auto info = validate_windows_handle(handle.get(), tensor_name, false);
  if (info.nNumberOfLinks > 1) {
    fail_check_with_code(
        error_code::kExternalDataLocationInvalid, "Tensor ", tensor_name, " external data has multiple hard links.");
  }
  ULARGE_INTEGER size{};
  size.HighPart = info.nFileSizeHigh;
  size.LowPart = info.nFileSizeLow;
  return static_cast<std::uintmax_t>(size.QuadPart);
#else
  std::vector<int> directories;
  ONNX_NAMESPACE::ScopeExit close_directories([&]() noexcept {
    for (int fd : directories) {
      close(fd);
    }
  });
  const int parent = open_posix_parent(impl_->base_fd, components, tensor_name, directories);
  struct stat file_stat{};
  if (fstatat(parent, components.back().c_str(), &file_stat, AT_SYMLINK_NOFOLLOW) != 0) {
    fail_check_with_code(
        errno == ENOENT ? error_code::kExternalDataFileMissing : error_code::kExternalDataLocationInvalid,
        "Cannot inspect external data for tensor ",
        tensor_name,
        ".");
  }
  validate_posix_file(file_stat, tensor_name);
  if (file_stat.st_size < 0) {
    fail_check("Tensor ", tensor_name, " external data has a negative file size.");
  }
  return static_cast<std::uintmax_t>(file_stat.st_size);
#endif
}

// NOLINTEND(bugprone-signed-bitwise)

} // namespace ONNX_NAMESPACE::checker
