// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx/defs/data_type_utils.h"

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace ONNX_NAMESPACE::Utils {
namespace {

// ASCII whitespace only; trimming must not depend on the locale.
std::string_view StripWhitespace(std::string_view str) {
  constexpr std::string_view whitespace = " \t\n\v\f\r";
  const auto first = str.find_first_not_of(whitespace);
  if (first == std::string_view::npos)
    return {};
  return str.substr(first, str.find_last_not_of(whitespace) - first + 1);
}

std::string_view StripParens(std::string_view str) {
  str = StripWhitespace(str);
  if (!str.empty() && str.front() == '(')
    str.remove_prefix(1);
  str = StripWhitespace(str);
  if (!str.empty() && str.back() == ')')
    str.remove_suffix(1);
  return StripWhitespace(str);
}

// Sorted table of DataType strings matching DataTypes defined in onnx.proto.
constexpr std::array<std::pair<std::string_view, int32_t>, 28> kTypeStrToTensorDataType = {{
    {"bfloat16", TensorProto_DataType_BFLOAT16},
    {"bool", TensorProto_DataType_BOOL},
    {"complex128", TensorProto_DataType_COMPLEX128},
    {"complex64", TensorProto_DataType_COMPLEX64},
    {"double", TensorProto_DataType_DOUBLE},
    {"float", TensorProto_DataType_FLOAT},
    {"float16", TensorProto_DataType_FLOAT16},
    {"float4e2m1", TensorProto_DataType_FLOAT4E2M1},
    {"float6e2m3", TensorProto_DataType_FLOAT6E2M3},
    {"float6e3m2", TensorProto_DataType_FLOAT6E3M2},
    {"float8e4m3fn", TensorProto_DataType_FLOAT8E4M3FN},
    {"float8e4m3fnuz", TensorProto_DataType_FLOAT8E4M3FNUZ},
    {"float8e5m2", TensorProto_DataType_FLOAT8E5M2},
    {"float8e5m2fnuz", TensorProto_DataType_FLOAT8E5M2FNUZ},
    {"float8e8m0", TensorProto_DataType_FLOAT8E8M0},
    {"int16", TensorProto_DataType_INT16},
    {"int2", TensorProto_DataType_INT2},
    {"int32", TensorProto_DataType_INT32},
    {"int4", TensorProto_DataType_INT4},
    {"int64", TensorProto_DataType_INT64},
    {"int8", TensorProto_DataType_INT8},
    {"string", TensorProto_DataType_STRING},
    {"uint16", TensorProto_DataType_UINT16},
    {"uint2", TensorProto_DataType_UINT2},
    {"uint32", TensorProto_DataType_UINT32},
    {"uint4", TensorProto_DataType_UINT4},
    {"uint64", TensorProto_DataType_UINT64},
    {"uint8", TensorProto_DataType_UINT8},
}};

static_assert(
    std::is_sorted(
        kTypeStrToTensorDataType.begin(),
        kTypeStrToTensorDataType.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; }),
    "kTypeStrToTensorDataType must be sorted by key");

constexpr std::optional<int32_t> FindTensorDataType(std::string_view type_str) {
  const auto* const end = kTypeStrToTensorDataType.data() + kTypeStrToTensorDataType.size();
  const auto* const it =
      std::lower_bound(kTypeStrToTensorDataType.data(), end, type_str, [](const auto& entry, std::string_view key) {
        return entry.first < key;
      });
  if (it != end && it->first == type_str) {
    return it->second;
  }
  return std::nullopt;
}

// Singleton wrapper around reverse data type mapping.
// This implements construct on first use which is needed to ensure
// static objects are initialized before use. Ops registration does not work
// properly without this.
class TypesWrapper final {
 public:
  static TypesWrapper& GetTypesWrapper();

  const std::unordered_map<int32_t, std::string>& TensorDataTypeToTypeStr() const;

  ~TypesWrapper() = default;
  TypesWrapper(const TypesWrapper&) = delete;
  void operator=(const TypesWrapper&) = delete;

 private:
  TypesWrapper();

  std::unordered_map<int32_t, std::string> tensor_data_type_to_type_str_;
};

int32_t FromDataTypeStringView(std::string_view type_str) {
  if (const auto data_type = FindTensorDataType(type_str)) {
    return *data_type;
  }
  ONNX_THROW_EX(
      std::invalid_argument(
          std::string("DataTypeUtils::FromDataTypeString - Received invalid data type string '")
              .append(type_str)
              .append("'.")));
}

} // namespace

std::unordered_map<std::string, TypeProto>& DataTypeUtils::GetTypeStrToProtoMap() {
  static std::unordered_map<std::string, TypeProto> map;
  return map;
}

std::mutex& DataTypeUtils::GetTypeStrLock() {
  static std::mutex lock;
  return lock;
}

DataType DataTypeUtils::ToType(const TypeProto& type_proto) {
  auto typeStr = ToString(type_proto);
  std::lock_guard<std::mutex> lock(GetTypeStrLock());
  auto it = GetTypeStrToProtoMap().find(typeStr);
  if (it == GetTypeStrToProtoMap().end()) {
    TypeProto type;
    FromString(typeStr, type);
    GetTypeStrToProtoMap()[typeStr] = type;
    it = GetTypeStrToProtoMap().find(typeStr);
  }
  return &it->first;
}

DataType DataTypeUtils::ToType(const std::string& type_str) {
  TypeProto type;
  FromString(type_str, type);
  return ToType(type);
}

const TypeProto& DataTypeUtils::ToTypeProto(const DataType& data_type) {
  std::lock_guard<std::mutex> lock(GetTypeStrLock());
  auto it = GetTypeStrToProtoMap().find(*data_type);
  if (GetTypeStrToProtoMap().end() == it) {
    ONNX_THROW_EX(std::invalid_argument("Invalid data type " + *data_type));
  }
  return it->second;
}

std::string DataTypeUtils::ToString(const TypeProto& type_proto, const std::string& left, const std::string& right) {
  switch (type_proto.value_case()) {
    case TypeProto::ValueCase::kTensorType: {
      // Note: We do not distinguish tensors with zero rank (a shape consisting
      // of an empty sequence of dimensions) here.
      return left + "tensor(" + ToDataTypeString(type_proto.tensor_type().elem_type()) + ")" + right;
    }
    case TypeProto::ValueCase::kSequenceType: {
      return ToString(type_proto.sequence_type().elem_type(), left + "seq(", ")" + right);
    }
    case TypeProto::ValueCase::kOptionalType: {
      return ToString(type_proto.optional_type().elem_type(), left + "optional(", ")" + right);
    }
    case TypeProto::ValueCase::kMapType: {
      std::string map_str = "map(" + ToDataTypeString(type_proto.map_type().key_type()) + ",";
      return ToString(type_proto.map_type().value_type(), left + map_str, ")" + right);
    }
    case TypeProto::ValueCase::kOpaqueType: {
      std::string result;
      const auto& op_type = type_proto.opaque_type();
      result.append(left).append("opaque(");
      if (op_type.has_domain() && !op_type.domain().empty()) {
        result.append(op_type.domain()).append(",");
      }
      if (op_type.has_name() && !op_type.name().empty()) {
        result.append(op_type.name());
      }
      result.append(")").append(right);
      return result;
    }
    case TypeProto::ValueCase::kSparseTensorType: {
      // Note: We do not distinguish tensors with zero rank (a shape consisting
      // of an empty sequence of dimensions) here.
      return left + "sparse_tensor(" + ToDataTypeString(type_proto.sparse_tensor_type().elem_type()) + ")" + right;
    }
    default:
      ONNX_THROW_EX(
          std::invalid_argument("Unsupported type proto value case:" + std::to_string(type_proto.value_case())));
  }
}

std::string DataTypeUtils::ToDataTypeString(int32_t tensor_data_type) {
  TypesWrapper& t = TypesWrapper::GetTypesWrapper();
  auto iter = t.TensorDataTypeToTypeStr().find(tensor_data_type);
  if (t.TensorDataTypeToTypeStr().end() == iter) {
    ONNX_THROW_EX(std::invalid_argument("Invalid tensor data type " + std::to_string(tensor_data_type) + "."));
  }
  return iter->second;
}

void DataTypeUtils::FromString(std::string_view type_str, TypeProto& type_proto) {
  auto s = StripWhitespace(type_str);
  type_proto.Clear();
  if (s.substr(0, 3) == "seq") {
    s = StripParens(s.substr(3));
    FromString(s, *type_proto.mutable_sequence_type()->mutable_elem_type());
    return;
  } else if (s.substr(0, 8) == "optional") {
    s = StripParens(s.substr(8));
    FromString(s, *type_proto.mutable_optional_type()->mutable_elem_type());
    return;
  } else if (s.substr(0, 3) == "map") {
    s = StripParens(s.substr(3));
    const auto key_size = s.find(',');
    const auto key = StripWhitespace(s.substr(0, key_size));
    if (key_size != std::string_view::npos)
      s.remove_prefix(key_size + 1);
    auto key_type = FromDataTypeStringView(key);
    type_proto.mutable_map_type()->set_key_type(key_type);
    FromString(s, *type_proto.mutable_map_type()->mutable_value_type());
    return;
  }
  if (s.substr(0, 6) == "opaque") {
    auto* opaque_type = type_proto.mutable_opaque_type();
    s = StripParens(s.substr(6));
    if (!s.empty()) {
      size_t cm = s.find(',');
      if (cm != std::string_view::npos) {
        if (cm > 0) {
          opaque_type->mutable_domain()->assign(s.substr(0, cm));
        }
        s.remove_prefix(cm + 1); // skip comma
      }
      if (!s.empty()) {
        opaque_type->mutable_name()->assign(s);
      }
    }
    return;
  }
  if (s.substr(0, 13) == "sparse_tensor") {
    s = StripParens(s.substr(13));
    auto e = FromDataTypeStringView(s);
    type_proto.mutable_sparse_tensor_type()->set_elem_type(e);
  } else if (s.substr(0, 6) == "tensor") {
    s = StripParens(s.substr(6));
    auto e = FromDataTypeStringView(s);
    type_proto.mutable_tensor_type()->set_elem_type(e);
  } else {
    // Scalar
    auto e = FromDataTypeStringView(s);
    TypeProto::Tensor* t = type_proto.mutable_tensor_type();
    t->set_elem_type(e);
    // Call mutable_shape() to initialize a shape with no dimension.
    t->mutable_shape();
  }
} // namespace Utils

bool DataTypeUtils::IsValidDataTypeString(const std::string& type_str) {
  return FindTensorDataType(type_str).has_value();
}

int32_t DataTypeUtils::FromDataTypeString(const std::string& type_str) {
  return FromDataTypeStringView(type_str);
}

namespace {

TypesWrapper& TypesWrapper::GetTypesWrapper() {
  static TypesWrapper types;
  return types;
}

const std::unordered_map<int32_t, std::string>& TypesWrapper::TensorDataTypeToTypeStr() const {
  return tensor_data_type_to_type_str_;
}

TypesWrapper::TypesWrapper() {
  tensor_data_type_to_type_str_.reserve(kTypeStrToTensorDataType.size());
  for (const auto& [type_str, data_type] : kTypeStrToTensorDataType) {
    tensor_data_type_to_type_str_.emplace(data_type, type_str);
  }
}

} // namespace

} // namespace ONNX_NAMESPACE::Utils
