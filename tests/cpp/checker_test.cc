// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

#ifdef _WIN32
#include <io.h>
#endif

#include "gtest/gtest.h"
#include "onnx/checker.h"
#include "onnx/common/external_data.h"
#include "onnx/common/path.h"
#include "onnx/common/scoped_resource.h"

namespace fs = std::filesystem;

using ONNX_NAMESPACE::ScopedFd;

namespace ONNX_NAMESPACE::Test {

TEST(CHECKER, OptionalMapOfTensors) {
  checker::CheckerContext ctx;
  OptionalProto optional;
  optional.set_elem_type(OptionalProto::MAP);
  checker::check_optional(optional, ctx);

  auto* map = optional.mutable_map_value();
  map->set_key_type(TensorProto::INT64);
  map->add_keys(5);
  auto* values = map->mutable_values();
  values->set_elem_type(SequenceProto::TENSOR);
  auto* tensor = values->add_tensor_values();
  tensor->set_data_type(TensorProto::FLOAT);
  tensor->add_float_data(1.0F);
  checker::check_optional(optional, ctx);

#ifndef ONNX_NO_EXCEPTIONS
  MapProto mixed_keys = *map;
  mixed_keys.add_string_keys("five");
  mixed_keys.mutable_values()->add_tensor_values()->CopyFrom(*tensor);
  EXPECT_THROW(checker::check_map(mixed_keys, ctx), checker::ValidationError);

  MapProto invalid_key_type = *map;
  invalid_key_type.set_key_type(TensorProto::FLOAT);
  EXPECT_THROW(checker::check_map(invalid_key_type, ctx), checker::ValidationError);

  // The key and value counts still match. Validation must reach the nested tensor.
  tensor->clear_data_type();
  EXPECT_THROW(checker::check_optional(optional, ctx), checker::ValidationError);
#endif
}

TEST(CHECKER, ValidDataLocationTest) {
#ifndef ONNX_NO_EXCEPTIONS
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::resolve_external_data_location("localfolder", "..", "tensor_name"),
      ONNX_NAMESPACE::checker::ValidationError);
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::resolve_external_data_location("localfolder", "/usr/any", "tensor_name"),
      ONNX_NAMESPACE::checker::ValidationError);
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::resolve_external_data_location("localfolder", "./sub/example", "tensor_name"),
      ONNX_NAMESPACE::checker::ValidationError);
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::resolve_external_data_location("localfolder", "sub/example", "tensor_name"),
      ONNX_NAMESPACE::checker::ValidationError);
#endif
}

TEST(CHECKER, ValidationErrorCodeTest) {
#ifndef ONNX_NO_EXCEPTIONS
  namespace error_code = ONNX_NAMESPACE::checker::error_code;
  auto code_of = [](const ModelProto& model) -> std::string {
    try {
      ONNX_NAMESPACE::checker::check_model(model);
    } catch (const ONNX_NAMESPACE::checker::ValidationError& e) {
      return std::string(e.code());
    }
    return "<no error>";
  };

  ModelProto model;
  EXPECT_EQ(code_of(model), error_code::kIrVersionMissing);

  model.set_ir_version(-1);
  EXPECT_EQ(code_of(model), error_code::kIrVersionInvalid);
  model.set_ir_version(std::numeric_limits<int64_t>::min());
  EXPECT_EQ(code_of(model), error_code::kIrVersionInvalid);

  model.set_ir_version(10);
  EXPECT_EQ(code_of(model), error_code::kOpsetImportMissing);

  model.add_opset_import()->set_version(21);
  EXPECT_EQ(code_of(model), error_code::kRequiredFieldEmpty);

  try {
    ONNX_NAMESPACE::checker::resolve_external_data_location("localfolder", "..", "tensor_name");
    ADD_FAILURE() << "expected a ValidationError";
  } catch (const ONNX_NAMESPACE::checker::ValidationError& e) {
    EXPECT_EQ(e.code(), error_code::kExternalDataLocationInvalid);
  }

  ONNX_NAMESPACE::checker::ValidationError error("message");
  EXPECT_TRUE(error.code().empty());
  // OpSchema::Verify sets the code itself, so other callers get it too.
  const auto* add_schema = OpSchemaRegistry::Schema("Add", 21);
  ASSERT_NE(add_schema, nullptr);
  NodeProto node;
  node.set_op_type("Add");
  node.add_input("x");
  node.add_output("y");
  try {
    add_schema->Verify(node);
    ADD_FAILURE() << "expected a ValidationError";
  } catch (const ONNX_NAMESPACE::checker::ValidationError& e) {
    EXPECT_EQ(e.code(), error_code::kNodeSchemaMismatch);
  }
#endif
}

TEST(CHECKER, ValidDataLocationSymLinkTest) {
#if !defined(ONNX_NO_EXCEPTIONS) && !defined(_WIN32)
  // Use a temp directory as the base_dir (simulating the model directory).
  // We pass a relative filename as the location so that the absolute-path
  // rejection (checker.cc line 986) is NOT triggered, and the is_symlink()
  // check (checker.cc line 1016) is actually exercised.
  fs::path modelDir = fs::temp_directory_path() / "onnx_symlink_checker_test";
  fs::remove_all(modelDir);
  fs::create_directories(modelDir);

  // Create a regular target file so the symlink has a valid target.
  fs::path target = modelDir / "target.data";
  {
    std::ofstream ofs(target);
    ofs << "test data";
  }

  // Create a symlink pointing to the target file.
  fs::path link = modelDir / "link.data";
  fs::create_symlink(target, link);

  // Pass relative filename "link.data" — the checker resolves it to
  // modelDir/link.data and should reject it because it is a symlink.
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::resolve_external_data_location(modelDir.string(), "link.data", "tensor_name"),
      ONNX_NAMESPACE::checker::ValidationError);

  fs::remove_all(modelDir);
#endif
}

TEST(CHECKER, ValidDataLocationParentDirSymLinkTest) {
#if !defined(ONNX_NO_EXCEPTIONS) && !defined(_WIN32)
  // Test that symlinks in parent directory components are detected.
  // A location like "symlink_subdir/real_file.data" where symlink_subdir
  // is a symlink to an outside directory should be rejected by the
  // canonical path containment check in checker.cc.
  fs::path modelDir = fs::temp_directory_path() / "onnx_parent_symlink_test";
  fs::remove_all(modelDir);
  fs::create_directories(modelDir);

  // Create a target directory outside the model directory.
  fs::path outsideDir = fs::temp_directory_path() / "onnx_outside_target";
  fs::remove_all(outsideDir);
  fs::create_directories(outsideDir);

  // Create a real file in the outside directory.
  fs::path targetFile = outsideDir / "secret.data";
  {
    std::ofstream ofs(targetFile);
    ofs << "sensitive data";
  }

  // Create a directory symlink inside modelDir pointing outside.
  fs::path symlinkSubdir = modelDir / "subdir";
  fs::create_directory_symlink(outsideDir, symlinkSubdir);

  // "subdir/secret.data" is a relative path where "subdir" is a symlink.
  // The canonical path resolves outside modelDir, so this should be rejected.
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::resolve_external_data_location(modelDir.string(), "subdir/secret.data", "tensor_name"),
      ONNX_NAMESPACE::checker::ValidationError);

  fs::remove_all(modelDir);
  fs::remove_all(outsideDir);
#endif
}

TEST(CHECKER, OpenExternalDataTest) {
#ifndef ONNX_NO_EXCEPTIONS
  // Use a UTF-8 directory name (raw bytes for C++20 char8_t compat).
  fs::path dir = fs::temp_directory_path() / utf8_to_path("\xe6\xa8\xa1\xe5\x9e\x8b_onnx_open_test");
  fs::remove_all(dir);
  fs::create_directories(dir);
  std::string dir_utf8 = path_to_utf8(dir);

  // Read existing file (UTF-8 filename)
  std::string utf8_file = "\xe3\x83\x86\xe3\x83\xb3\xe3\x82\xbd\xe3\x83\xab.bin";
  {
    std::ofstream ofs(dir / utf8_to_path(utf8_file), std::ios::binary);
    ofs << "data";
  }
  auto raw = ONNX_NAMESPACE::checker::open_external_data(dir_utf8, utf8_file, "t", true);
  ASSERT_GE(raw, 0);
  {
    ScopedFd fd(static_cast<int>(raw));
    ASSERT_GE(fd.get(), 0);
    char buf[4];
#ifdef _WIN32
    EXPECT_EQ(_read(fd.get(), buf, 4), 4);
#else
    EXPECT_EQ(read(fd.get(), buf, 4), 4);
#endif
    EXPECT_EQ(std::string(buf, 4), "data");
  } // fd closed by ScopedFd

  // Write creates new file
  raw = ONNX_NAMESPACE::checker::open_external_data(dir_utf8, "new.bin", "t", false);
  ASSERT_GE(raw, 0);
  {
    ScopedFd fd(static_cast<int>(raw));
    ASSERT_GE(fd.get(), 0);
  } // fd closed by ScopedFd
  EXPECT_TRUE(fs::exists(dir / "new.bin"));

  // Reject invalid locations
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::open_external_data(dir_utf8, "missing.bin", "t", true),
      ONNX_NAMESPACE::checker::ValidationError);
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::open_external_data(dir_utf8, "/etc/passwd", "t", true),
      ONNX_NAMESPACE::checker::ValidationError);
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::open_external_data(dir_utf8, "../escape", "t", true),
      ONNX_NAMESPACE::checker::ValidationError);
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::open_external_data(dir_utf8, ".", "t", false), ONNX_NAMESPACE::checker::ValidationError);
  // UTF-8 traversal
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::open_external_data(
          dir_utf8, "../\xe3\x83\x86\xe3\x83\xb3\xe3\x82\xbd\xe3\x83\xab.bin", "t", true),
      ONNX_NAMESPACE::checker::ValidationError);
  // ':' names an NTFS alternate data stream or a drive on Windows; it is rejected
  // everywhere, before a write could create the file.
  fs::create_directories(dir / "sub");
  for (const char* location : {"w.bin:stream", "C:w.bin", "sub/a:b"}) {
    for (bool read_only : {true, false}) {
      try {
        ONNX_NAMESPACE::checker::open_external_data(dir_utf8, location, "t", read_only);
        ADD_FAILURE() << "Expected ValidationError for location " << location;
      } catch (const ONNX_NAMESPACE::checker::ValidationError& error) {
        EXPECT_EQ(error.code(), ONNX_NAMESPACE::checker::error_code::kExternalDataLocationInvalid) << location;
      }
    }
  }
  EXPECT_FALSE(fs::exists(dir / "w.bin"));
  EXPECT_TRUE(fs::is_empty(dir / "sub"));

#ifndef _WIN32
  // Symlink to outside directory
  fs::path outside = fs::temp_directory_path() / "onnx_open_ext_outside";
  fs::remove_all(outside);
  fs::create_directories(outside);
  {
    std::ofstream ofs(outside / "secret.data", std::ios::binary);
    ofs << "secret";
  }
  fs::create_symlink(outside / "secret.data", dir / "link.data");
  EXPECT_THROW(
      ONNX_NAMESPACE::checker::open_external_data(dir_utf8, "link.data", "t", true),
      ONNX_NAMESPACE::checker::ValidationError);
  fs::remove_all(outside);
#endif

  fs::remove_all(dir);
#endif
}

TEST(CHECKER, ExternalDataContextPinsBaseDirectoryIdentity) {
#ifndef ONNX_NO_EXCEPTIONS
  fs::path base = fs::temp_directory_path() / "onnx_external_data_authority_test";
  fs::path original = fs::temp_directory_path() / "onnx_external_data_authority_original";
  fs::remove_all(base);
  fs::remove_all(original);
  fs::create_directories(base);
  {
    std::ofstream ofs(base / "data.bin", std::ios::binary);
    ofs << "original";
  }
  {
    std::ofstream ofs(base / "model.onnx", std::ios::binary);
    ofs << "main";
  }

  {
    ONNX_NAMESPACE::checker::ExternalDataContext context(path_to_utf8(base));

    // Replace the pathname after authorization. Later reads, metadata checks,
    // and creations must stay attached to the originally opened directory.
    fs::rename(base, original);
    fs::create_directories(base);
    {
      std::ofstream ofs(base / "data.bin", std::ios::binary);
      ofs << "replacement";
    }
    {
      std::ofstream ofs(base / "model.onnx", std::ios::binary);
      ofs << "evil";
    }

    EXPECT_EQ(context.file_size("data.bin", "t"), 8U);
    const auto raw = context.open("data.bin", "t", true);
    ASSERT_GE(raw, 0);
    {
      ScopedFd fd(static_cast<int>(raw));
      char buf[8];
#ifdef _WIN32
      EXPECT_EQ(_read(fd.get(), buf, 8), 8);
#else
      EXPECT_EQ(read(fd.get(), buf, 8), 8);
#endif
      EXPECT_EQ(std::string(buf, 8), "original");
    }

    const auto created_raw = context.open("created.bin", "t", false);
    ASSERT_GE(created_raw, 0);
    ScopedFd created_fd(static_cast<int>(created_raw));
    EXPECT_TRUE(fs::exists(original / "created.bin"));
    EXPECT_FALSE(fs::exists(base / "created.bin"));


  }

  fs::remove_all(base);
  fs::remove_all(original);
#endif
}

TEST(CHECKER, ExternalDataContextRejectsParentSymlink) {
#if !defined(ONNX_NO_EXCEPTIONS) && !defined(_WIN32)
  fs::path base = fs::temp_directory_path() / "onnx_external_data_parent_test";
  fs::path outside = fs::temp_directory_path() / "onnx_external_data_parent_outside";
  fs::remove_all(base);
  fs::remove_all(outside);
  fs::create_directories(base);
  fs::create_directories(outside);
  {
    std::ofstream ofs(outside / "data.bin", std::ios::binary);
    ofs << "outside";
  }
  fs::create_directory_symlink(outside, base / "nested");

  ONNX_NAMESPACE::checker::ExternalDataContext context(path_to_utf8(base));
  EXPECT_THROW(context.open("nested/data.bin", "t", true), ONNX_NAMESPACE::checker::ValidationError);
  EXPECT_THROW(context.file_size("nested/data.bin", "t"), ONNX_NAMESPACE::checker::ValidationError);

  fs::remove_all(base);
  fs::remove_all(outside);
#endif
}

} // namespace ONNX_NAMESPACE::Test
