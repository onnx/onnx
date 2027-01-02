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

TEST(CHECKER, CheckMapMissingAndUndefinedFields) {
  checker::CheckerContext ctx;
  MapProto valid_map;
  valid_map.set_name("m");
  valid_map.set_key_type(TensorProto::INT64);
  valid_map.add_keys(1);
  auto* values = valid_map.mutable_values();
  values->set_elem_type(SequenceProto::TENSOR);
  auto* tensor = values->add_tensor_values();
  tensor->set_data_type(TensorProto::FLOAT);
  tensor->add_float_data(1.0F);
  checker::check_map(valid_map, ctx);

#ifndef ONNX_NO_EXCEPTIONS
  auto expect_validation_error = [&](const MapProto& map, const char* expected_substr) {
    try {
      checker::check_map(map, ctx);
      FAIL() << "Expected ValidationError containing: " << expected_substr;
    } catch (const checker::ValidationError& e) {
      EXPECT_NE(std::string(e.what()).find(expected_substr), std::string::npos) << e.what();
    }
  };

  MapProto missing_key_type = valid_map;
  missing_key_type.clear_key_type();
  expect_validation_error(missing_key_type, "Field 'key_type' of 'map' is required but missing.");

  MapProto undefined_key_type = valid_map;
  undefined_key_type.set_key_type(TensorProto::UNDEFINED);
  expect_validation_error(undefined_key_type, "UNDEFINED is not allowed");

  MapProto missing_values = valid_map;
  missing_values.clear_values();
  expect_validation_error(missing_values, "Field 'values' of 'map' is required but missing.");

  MapProto mismatched_len = valid_map;
  mismatched_len.add_keys(2);
  expect_validation_error(mismatched_len, "Length of map keys and map values are not the same");
#endif
}

TEST(CHECKER, CheckMapValueElementTypes) {
  checker::CheckerContext ctx;

#ifndef ONNX_NO_EXCEPTIONS
  auto expect_length_mismatch = [&](const MapProto& map) {
    try {
      checker::check_map(map, ctx);
      FAIL() << "Expected ValidationError for key/value length mismatch";
    } catch (const checker::ValidationError& e) {
      EXPECT_NE(std::string(e.what()).find("Length of map keys and map values are not the same"), std::string::npos)
          << e.what();
    }
  };
#endif

  // SPARSE_TENSOR values
  MapProto sparse_map;
  sparse_map.set_name("sparse_map");
  sparse_map.set_key_type(TensorProto::STRING);
  sparse_map.add_string_keys("s0");
  auto* sparse_seq = sparse_map.mutable_values();
  sparse_seq->set_elem_type(SequenceProto::SPARSE_TENSOR);
  auto* sparse_tensor = sparse_seq->add_sparse_tensor_values();
  sparse_tensor->add_dims(2);
  auto* sparse_vals = sparse_tensor->mutable_values();
  sparse_vals->set_data_type(TensorProto::FLOAT);
  sparse_vals->add_dims(1);
  sparse_vals->add_float_data(3.0F);
  auto* sparse_idx = sparse_tensor->mutable_indices();
  sparse_idx->set_data_type(TensorProto::INT64);
  sparse_idx->add_dims(1);
  sparse_idx->add_int64_data(0);
  checker::check_map(sparse_map, ctx);
#ifndef ONNX_NO_EXCEPTIONS
  MapProto sparse_mismatch = sparse_map;
  sparse_mismatch.clear_string_keys();
  expect_length_mismatch(sparse_mismatch);
#endif

  // SEQUENCE values
  MapProto seq_map;
  seq_map.set_name("seq_map");
  seq_map.set_key_type(TensorProto::INT64);
  seq_map.add_keys(1);
  auto* seq_values = seq_map.mutable_values();
  seq_values->set_elem_type(SequenceProto::SEQUENCE);
  seq_values->add_sequence_values()->set_elem_type(SequenceProto::TENSOR);
  checker::check_map(seq_map, ctx);
#ifndef ONNX_NO_EXCEPTIONS
  MapProto seq_mismatch = seq_map;
  seq_mismatch.add_keys(2);
  expect_length_mismatch(seq_mismatch);
#endif

  // MAP values
  MapProto nested_map;
  nested_map.set_name("nested_map");
  nested_map.set_key_type(TensorProto::STRING);
  nested_map.add_string_keys("inner");
  auto* map_values = nested_map.mutable_values();
  map_values->set_elem_type(SequenceProto::MAP);
  auto* inner = map_values->add_map_values();
  inner->set_key_type(TensorProto::INT64);
  inner->mutable_values()->set_elem_type(SequenceProto::TENSOR);
  checker::check_map(nested_map, ctx);
#ifndef ONNX_NO_EXCEPTIONS
  MapProto nested_mismatch = nested_map;
  nested_mismatch.clear_string_keys();
  expect_length_mismatch(nested_mismatch);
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

} // namespace ONNX_NAMESPACE::Test
