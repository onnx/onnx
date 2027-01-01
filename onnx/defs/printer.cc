// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx/defs/printer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "onnx/common/safe_math.h"
#include "onnx/defs/shape_inference.h"
#include "onnx/defs/tensor_proto_util.h"

namespace ONNX_NAMESPACE {
namespace {

using StringStringEntryProtos = google::protobuf::RepeatedPtrField<StringStringEntryProto>;

// Widen a decoded raw_data element to the field type the printer emits.
template <typename Element, typename Widened>
std::vector<Widened> ParseRawIntData(const TensorProto& tensor) {
  const std::vector<Element> elements = ParseRawData<Element>(tensor, /*exact_fit=*/true);
  return std::vector<Widened>(elements.begin(), elements.end());
}

// Decode a complex tensor's raw_data as its interleaved (real, imaginary)
// components, the layout float_data/double_data use and the parser reads back.
template <typename Component>
std::vector<Component> ParseRawComplexData(const TensorProto& tensor) {
  const auto num_elements = static_cast<size_t>(RawDataElementCount(tensor, 2 * sizeof(Component), /*exact_fit=*/true));
  std::vector<Component> values(2 * num_elements);
  if (!values.empty()) {
    std::string bytes = tensor.raw_data();
    // raw_data is little-endian per the ONNX spec.
    if constexpr (std::endian::native != std::endian::little) {
      constexpr auto kComponentSize = static_cast<std::string::difference_type>(sizeof(Component));
      for (auto first = bytes.begin(); first != bytes.end(); first += kComponentSize) {
        std::reverse(first, first + kComponentSize);
      }
    }
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(Component));
  }
  return values;
}

// Check that raw_data holds exactly the bytes needed to pack the tensor's
// elements at `bits` bits each, and return the element count.
size_t CheckPackedRawDataSize(const TensorProto& tensor, int bits) {
  const auto num_elements = static_cast<uint64_t>(safe_dim_product(
      tensor.dims(), [&](const char* msg) { fail_shape_inference(msg, " for tensor: ", tensor.name()); }));
  // ceil(num_elements * bits / 8), split so the product cannot overflow.
  const auto bit_width = static_cast<uint64_t>(bits);
  const uint64_t required = ((num_elements / 8) * bit_width) + ((((num_elements % 8) * bit_width) + 7) / 8);
  if (tensor.raw_data().size() != required) {
    fail_shape_inference(
        "Data size mismatch. Tensor: ",
        tensor.name(),
        " has ",
        tensor.raw_data().size(),
        " bytes of raw_data for ",
        num_elements,
        " elements of ",
        bits,
        " bits");
  }
  return static_cast<size_t>(num_elements);
}

// 4-bit and 2-bit types store their elements packed, both in raw_data and in
// int32_data (one byte per entry), the first element in the least significant
// bits. Tensor literals list one value per element, so unpack them: signed
// types as signed values and the others as unsigned bit codes.
std::vector<int32_t> UnpackSubByteData(const TensorProto& tensor, int bits, bool is_signed) {
  size_t num_elements = 0;
  if (tensor.has_raw_data()) {
    num_elements = CheckPackedRawDataSize(tensor, bits);
  } else {
    const auto count = static_cast<uint64_t>(safe_dim_product(
        tensor.dims(), [&](const char* msg) { fail_shape_inference(msg, " for tensor: ", tensor.name()); }));
    const uint64_t elements_per_entry = 8 / static_cast<uint64_t>(bits);
    const uint64_t required = (count / elements_per_entry) + (count % elements_per_entry != 0 ? 1 : 0);
    if (std::cmp_not_equal(tensor.int32_data_size(), required)) {
      fail_shape_inference(
          "Data size mismatch. Tensor: ",
          tensor.name(),
          " has ",
          tensor.int32_data_size(),
          " int32_data entries for ",
          count,
          " elements of ",
          bits,
          " bits");
    }
    num_elements = static_cast<size_t>(count);
  }
  const auto bit_width = static_cast<uint32_t>(bits);
  const size_t elements_per_byte = 8 / static_cast<size_t>(bits);
  const uint32_t mask = (uint32_t{1} << bit_width) - 1;
  const uint32_t sign_bit = uint32_t{1} << (bit_width - 1);
  std::vector<int32_t> values(num_elements);
  for (size_t i = 0; i < num_elements; ++i) {
    const size_t entry = i / elements_per_byte;
    const uint32_t byte = tensor.has_raw_data()
        ? static_cast<uint32_t>(static_cast<uint8_t>(tensor.raw_data()[entry]))
        : static_cast<uint32_t>(tensor.int32_data(static_cast<int>(entry))) & 0xFFU;
    const auto shift = static_cast<uint32_t>((i % elements_per_byte) * bit_width);
    const uint32_t code = (byte >> shift) & mask;
    if (is_signed && (code & sign_bit) != 0) {
      values[i] = static_cast<int32_t>(code) - static_cast<int32_t>(mask + 1);
    } else {
      values[i] = static_cast<int32_t>(code);
    }
  }
  return values;
}

// 6-bit types pack their raw_data as an LSB-first bit stream but store one
// element per entry in int32_data, so unpack the stream.
std::vector<int32_t> ParseRawData6Bit(const TensorProto& tensor) {
  const size_t num_elements = CheckPackedRawDataSize(tensor, 6);
  const std::string& raw = tensor.raw_data();
  std::vector<int32_t> values(num_elements);
  for (size_t i = 0; i < num_elements; ++i) {
    const size_t bit = i * 6;
    const size_t byte = bit / 8;
    const size_t shift = bit % 8;
    uint32_t value = static_cast<uint8_t>(raw[byte]) >> shift;
    if (shift > 2) {
      value |= static_cast<uint32_t>(static_cast<uint8_t>(raw[byte + 1])) << (8 - shift);
    }
    values[i] = static_cast<int32_t>(value & 0x3FU);
  }
  return values;
}

// Apple's libc++ only provides floating-point to_chars from macOS 13.3 and
// iOS 16.3.
#if defined(__APPLE__) &&                                        \
    ((defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) &&  \
      __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ < 130300) || \
     (defined(__ENVIRONMENT_IPHONE_OS_VERSION_MIN_REQUIRED__) && \
      __ENVIRONMENT_IPHONE_OS_VERSION_MIN_REQUIRED__ < 160300))
constexpr bool kHasFloatingPointToChars = false;
#else
constexpr bool kHasFloatingPointToChars = true;
#endif

// Format numbers with std::to_chars: locale-independent and, for floating
// point, the shortest form that round-trips through the parser.
template <typename T>
void PrintNumber(std::ostream& os, T value) {
  if constexpr (std::is_floating_point_v<T>) {
    // Normalize NaN: MSVC's to_chars emits payload forms like "nan(ind)"
    // that the parser does not accept.
    if (std::isnan(value)) {
      os << (std::signbit(value) ? "-nan" : "nan");
      return;
    }
  }
  if constexpr (std::is_floating_point_v<T> && !kHasFloatingPointToChars) {
    // Fall back to a classic-locale stream with enough digits to round-trip.
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::setprecision(std::numeric_limits<T>::max_digits10) << value;
    os << stream.str();
  } else {
    std::array<char, 32> buf{};
    const auto res = std::to_chars(buf.data(), buf.data() + buf.size(), value);
    os.write(buf.data(), res.ptr - buf.data());
  }
}

bool IsValidIdentifier(std::string_view str) {
  // Check if str is a valid identifier
  if (str.empty())
    return false; // empty string is not a valid identifier
  if (!IsAlpha(str.front()) && str.front() != '_')
    return false; // first character must be a letter or '_'
  str.remove_prefix(1);
  for (char ch : str) {
    if (!IsAlnum(ch) && ch != '_')
      return false;
  }
  return true;
}

bool IsValidDotIdentifier(std::string_view str) {
  if (str.empty())
    return false;
  while (true) {
    const auto dot = str.find('.');
    if (!IsValidIdentifier(str.substr(0, dot)))
      return false;
    if (dot == std::string_view::npos)
      return true;
    str.remove_prefix(dot + 1);
  }
}

class ProtoPrinter {
 public:
  explicit ProtoPrinter(std::ostream& os) : output_(os) {}

  void print(const TensorShapeProto_Dimension& dim);

  void print(const TensorShapeProto& shape);

  void print(const TypeProto_Tensor& tensortype);

  void print(const TypeProto& type);

  void print(const TypeProto_Sequence& seqType);

  void print(const TypeProto_Map& mapType);

  void print(const TypeProto_Optional& optType);

  void print(const TypeProto_SparseTensor& sparseType);

  void print(const TypeProto_Opaque& opaqueType);

  void print(const TensorProto& tensor, bool is_initializer = false);

  void print(const ValueInfoProto& value_info);

  void print(const ValueInfoList& vilist);

  void print(const AttributeProto& attr);

  void print(const AttrList& attrlist);

  void print(const NodeProto& node);

  void print(const NodeList& nodelist);

  void print(const GraphProto& graph);

  void print(const FunctionProto& fn);

  void print(const ModelProto& model);

  void print(const OperatorSetIdProto& opset);

  void print(const OpsetIdList& opsets);

  void print(const StringStringEntryProtos& stringStringProtos) {
    printSet("[", ", ", "]", stringStringProtos);
  }

  void print(const StringStringEntryProto& metadata) {
    printQuoted(metadata.key());
    output_ << ": ";
    printQuoted(metadata.value());
  }

 private:
  void printId(std::string_view str) {
    if (IsValidIdentifier(str))
      output_ << str;
    else
      printQuoted(str);
  }

  void printDotId(std::string_view str) {
    if (IsValidDotIdentifier(str))
      output_ << str;
    else
      printQuoted(str);
  }

  template <typename T>
  void print(const T& prim) {
    if constexpr (std::is_arithmetic_v<T>) {
      PrintNumber(output_, prim);
    } else {
      output_ << prim;
    }
  }

  void printQuoted(std::string_view str) {
    output_ << '"';
    for (auto pos = str.find_first_of("\\\""); pos != std::string_view::npos; pos = str.find_first_of("\\\"")) {
      output_ << str.substr(0, pos) << '\\' << str[pos];
      str.remove_prefix(pos + 1);
    }
    output_ << str << '"';
  }

  template <typename T>
  void printKeyValuePair(KeyWordMap::KeyWord key, const T& val, bool addsep = true) {
    if (addsep)
      output_ << "," << '\n';
    output_ << std::setw(indent_level) << ' ' << KeyWordMap::ToString(key) << ": ";
    print(val);
  }

  void printKeyValuePair(KeyWordMap::KeyWord key, const std::string& val) {
    output_ << "," << '\n';
    output_ << std::setw(indent_level) << ' ' << KeyWordMap::ToString(key) << ": ";
    printQuoted(val);
  }

  template <typename Collection, typename Fn>
  void
  printDelimited(const char* open, const char* separator, const char* close, const Collection& coll, const Fn& emit) {
    const char* sep = "";
    output_ << open;
    for (const auto& elt : coll) {
      output_ << sep;
      emit(elt);
      sep = separator;
    }
    output_ << close;
  }

  template <typename Collection>
  void printSet(const char* open, const char* separator, const char* close, const Collection& coll) {
    printDelimited(open, separator, close, coll, [this](const auto& elt) { this->print(elt); });
  }

  template <typename Collection>
  void printIdSet(const char* open, const char* separator, const char* close, const Collection& coll) {
    printDelimited(open, separator, close, coll, [this](const auto& elt) { this->printId(elt); });
  }

  template <typename Collection>
  void printQuotedSet(const char* open, const char* separator, const char* close, const Collection& coll) {
    printDelimited(open, separator, close, coll, [this](const auto& elt) { this->printQuoted(elt); });
  }

  std::ostream& output_;
  int indent_level = 3;

  void indent() {
    indent_level += 3;
  }

  void outdent() {
    indent_level -= 3;
  }
};

void ProtoPrinter::print(const TensorShapeProto_Dimension& dim) {
  if (dim.has_dim_value()) {
    print(dim.dim_value());
  } else if (dim.has_dim_param()) {
    if (IsValidIdentifier(dim.dim_param()))
      output_ << dim.dim_param();
    else
      printQuoted(dim.dim_param());
  } else {
    output_ << "?";
  }
}

void ProtoPrinter::print(const TensorShapeProto& shape) {
  printSet("[", ",", "]", shape.dim());
}

void ProtoPrinter::print(const TypeProto_Tensor& tensortype) {
  output_ << PrimitiveTypeNameMap::ToString(tensortype.elem_type());
  if (tensortype.has_shape()) {
    if (tensortype.shape().dim_size() > 0) {
      print(tensortype.shape());
    }
  } else {
    output_ << "[]";
  }
}

void ProtoPrinter::print(const TypeProto_Sequence& seqType) {
  output_ << "seq(";
  print(seqType.elem_type());
  output_ << ")";
}

void ProtoPrinter::print(const TypeProto_Map& mapType) {
  output_ << "map(" << PrimitiveTypeNameMap::ToString(mapType.key_type()) << ", ";
  print(mapType.value_type());
  output_ << ")";
}

void ProtoPrinter::print(const TypeProto_Optional& optType) {
  output_ << "optional(";
  print(optType.elem_type());
  output_ << ")";
}

void ProtoPrinter::print(const TypeProto_SparseTensor& sparseType) {
  output_ << "sparse_tensor(" << PrimitiveTypeNameMap::ToString(sparseType.elem_type());
  if (sparseType.has_shape()) {
    if (sparseType.shape().dim_size() > 0) {
      print(sparseType.shape());
    }
  } else {
    output_ << "[]";
  }

  output_ << ")";
}

void ProtoPrinter::print(const TypeProto_Opaque& opaqueType) {
  // Mirrors the grammar accepted by the parser:
  //   opaque()
  //   opaque(name)
  //   opaque(domain,name)
  output_ << "opaque(";
  const bool has_domain = opaqueType.has_domain() && !opaqueType.domain().empty();
  if (has_domain) {
    printDotId(opaqueType.domain());
    output_ << ",";
  }
  if (opaqueType.has_name() && !opaqueType.name().empty()) {
    printDotId(opaqueType.name());
  }
  output_ << ")";
}

void ProtoPrinter::print(const TypeProto& type) {
  if (type.has_tensor_type())
    print(type.tensor_type());
  else if (type.has_sequence_type())
    print(type.sequence_type());
  else if (type.has_map_type())
    print(type.map_type());
  else if (type.has_optional_type())
    print(type.optional_type());
  else if (type.has_sparse_tensor_type())
    print(type.sparse_tensor_type());
  else if (type.has_opaque_type())
    print(type.opaque_type());
}

void ProtoPrinter::print(const TensorProto& tensor, bool is_initializer) {
  output_ << PrimitiveTypeNameMap::ToString(tensor.data_type());
  if (tensor.dims_size() > 0)
    printSet("[", ",", "]", tensor.dims());

  if (!tensor.name().empty()) {
    output_ << " ";
    printId(tensor.name());
  }
  if (is_initializer) {
    output_ << " = ";
  }
  // TODO(ONNX): does not yet handle all types
  if (tensor.has_data_location() && tensor.data_location() == TensorProto_DataLocation_EXTERNAL) {
    print(tensor.external_data());
  } else if (tensor.has_raw_data()) {
    switch (static_cast<TensorProto::DataType>(tensor.data_type())) {
      case TensorProto::DataType::TensorProto_DataType_INT8:
        printSet(" {", ",", "}", ParseRawIntData<int8_t, int32_t>(tensor));
        break;
      case TensorProto::DataType::TensorProto_DataType_UINT8:
      case TensorProto::DataType::TensorProto_DataType_BOOL:
      // FLOAT8 types print their unsigned byte pattern, as FLOAT16 does below.
      case TensorProto::DataType::TensorProto_DataType_FLOAT8E4M3FN:
      case TensorProto::DataType::TensorProto_DataType_FLOAT8E4M3FNUZ:
      case TensorProto::DataType::TensorProto_DataType_FLOAT8E5M2:
      case TensorProto::DataType::TensorProto_DataType_FLOAT8E5M2FNUZ:
      case TensorProto::DataType::TensorProto_DataType_FLOAT8E8M0:
        printSet(" {", ",", "}", ParseRawIntData<uint8_t, int32_t>(tensor));
        break;
      case TensorProto::DataType::TensorProto_DataType_INT16:
        printSet(" {", ",", "}", ParseRawIntData<int16_t, int32_t>(tensor));
        break;
      case TensorProto::DataType::TensorProto_DataType_UINT16:
      // FLOAT16/BFLOAT16 print the unsigned 16-bit pattern, which the parser accepts.
      case TensorProto::DataType::TensorProto_DataType_FLOAT16:
      case TensorProto::DataType::TensorProto_DataType_BFLOAT16:
        printSet(" {", ",", "}", ParseRawIntData<uint16_t, int32_t>(tensor));
        break;
      case TensorProto::DataType::TensorProto_DataType_INT32:
        printSet(" {", ",", "}", ParseRawData<int32_t>(tensor, /*exact_fit=*/true));
        break;
      // UINT32/UINT64 print into uint64_data, matching the non-raw branch.
      case TensorProto::DataType::TensorProto_DataType_UINT32:
        printSet(" {", ",", "}", ParseRawIntData<uint32_t, uint64_t>(tensor));
        break;
      case TensorProto::DataType::TensorProto_DataType_INT64:
        printSet(" {", ",", "}", ParseRawData<int64_t>(tensor, /*exact_fit=*/true));
        break;
      case TensorProto::DataType::TensorProto_DataType_UINT64:
        printSet(" {", ",", "}", ParseRawData<uint64_t>(tensor, /*exact_fit=*/true));
        break;
      case TensorProto::DataType::TensorProto_DataType_FLOAT:
        printSet(" {", ",", "}", ParseRawData<float>(tensor, /*exact_fit=*/true));
        break;
      case TensorProto::DataType::TensorProto_DataType_DOUBLE:
        printSet(" {", ",", "}", ParseRawData<double>(tensor, /*exact_fit=*/true));
        break;
      case TensorProto::DataType::TensorProto_DataType_COMPLEX64:
        printSet(" {", ",", "}", ParseRawComplexData<float>(tensor));
        break;
      case TensorProto::DataType::TensorProto_DataType_COMPLEX128:
        printSet(" {", ",", "}", ParseRawComplexData<double>(tensor));
        break;
      case TensorProto::DataType::TensorProto_DataType_INT4:
        printSet(" {", ",", "}", UnpackSubByteData(tensor, 4, /*is_signed=*/true));
        break;
      case TensorProto::DataType::TensorProto_DataType_UINT4:
      case TensorProto::DataType::TensorProto_DataType_FLOAT4E2M1:
        printSet(" {", ",", "}", UnpackSubByteData(tensor, 4, /*is_signed=*/false));
        break;
      case TensorProto::DataType::TensorProto_DataType_INT2:
        printSet(" {", ",", "}", UnpackSubByteData(tensor, 2, /*is_signed=*/true));
        break;
      case TensorProto::DataType::TensorProto_DataType_UINT2:
        printSet(" {", ",", "}", UnpackSubByteData(tensor, 2, /*is_signed=*/false));
        break;
      case TensorProto::DataType::TensorProto_DataType_FLOAT6E2M3:
      case TensorProto::DataType::TensorProto_DataType_FLOAT6E3M2:
        printSet(" {", ",", "}", ParseRawData6Bit(tensor));
        break;
      default:
        // String tensors never use raw_data.
        output_ << "...";
        break;
    }
  } else {
    switch (static_cast<TensorProto::DataType>(tensor.data_type())) {
      case TensorProto::DataType::TensorProto_DataType_INT8:
      case TensorProto::DataType::TensorProto_DataType_INT16:
      case TensorProto::DataType::TensorProto_DataType_INT32:
      case TensorProto::DataType::TensorProto_DataType_UINT8:
      case TensorProto::DataType::TensorProto_DataType_UINT16:
      case TensorProto::DataType::TensorProto_DataType_BOOL:
      case TensorProto::DataType::TensorProto_DataType_FLOAT16:
      case TensorProto::DataType::TensorProto_DataType_BFLOAT16:
      case TensorProto::DataType::TensorProto_DataType_FLOAT8E4M3FN:
      case TensorProto::DataType::TensorProto_DataType_FLOAT8E4M3FNUZ:
      case TensorProto::DataType::TensorProto_DataType_FLOAT8E5M2:
      case TensorProto::DataType::TensorProto_DataType_FLOAT8E5M2FNUZ:
      case TensorProto::DataType::TensorProto_DataType_FLOAT8E8M0:
      case TensorProto::DataType::TensorProto_DataType_FLOAT6E2M3:
      case TensorProto::DataType::TensorProto_DataType_FLOAT6E3M2:
        printSet(" {", ",", "}", tensor.int32_data());
        break;
      case TensorProto::DataType::TensorProto_DataType_INT4:
        printSet(" {", ",", "}", UnpackSubByteData(tensor, 4, /*is_signed=*/true));
        break;
      case TensorProto::DataType::TensorProto_DataType_UINT4:
      case TensorProto::DataType::TensorProto_DataType_FLOAT4E2M1:
        printSet(" {", ",", "}", UnpackSubByteData(tensor, 4, /*is_signed=*/false));
        break;
      case TensorProto::DataType::TensorProto_DataType_INT2:
        printSet(" {", ",", "}", UnpackSubByteData(tensor, 2, /*is_signed=*/true));
        break;
      case TensorProto::DataType::TensorProto_DataType_UINT2:
        printSet(" {", ",", "}", UnpackSubByteData(tensor, 2, /*is_signed=*/false));
        break;
      case TensorProto::DataType::TensorProto_DataType_INT64:
        printSet(" {", ",", "}", tensor.int64_data());
        break;
      case TensorProto::DataType::TensorProto_DataType_UINT32:
      case TensorProto::DataType::TensorProto_DataType_UINT64:
        printSet(" {", ",", "}", tensor.uint64_data());
        break;
      case TensorProto::DataType::TensorProto_DataType_FLOAT:
      // Complex values are stored as interleaved (real, imaginary) components.
      case TensorProto::DataType::TensorProto_DataType_COMPLEX64:
        printSet(" {", ",", "}", tensor.float_data());
        break;
      case TensorProto::DataType::TensorProto_DataType_COMPLEX128:
      case TensorProto::DataType::TensorProto_DataType_DOUBLE:
        printSet(" {", ",", "}", tensor.double_data());
        break;
      case TensorProto::DataType::TensorProto_DataType_STRING:
        printQuotedSet(" {", ", ", "}", tensor.string_data());
        break;
      default:
        output_ << "...";
        break;
    }
  }
}

void ProtoPrinter::print(const ValueInfoProto& value_info) {
  print(value_info.type());
  output_ << " ";
  printId(value_info.name());
}

void ProtoPrinter::print(const ValueInfoList& vilist) {
  printSet("(", ", ", ")", vilist);
}

AttributeProto_AttributeType InferAttributeType(const AttributeProto& attr) {
  if (attr.type() != AttributeProto_AttributeType_UNDEFINED) {
    return attr.type();
  }
  if (attr.has_f())
    return AttributeProto_AttributeType_FLOAT;
  if (attr.has_i())
    return AttributeProto_AttributeType_INT;
  if (attr.has_s())
    return AttributeProto_AttributeType_STRING;
  if (attr.has_t())
    return AttributeProto_AttributeType_TENSOR;
  if (attr.has_g())
    return AttributeProto_AttributeType_GRAPH;
  if (attr.has_tp())
    return AttributeProto_AttributeType_TYPE_PROTO;
  if (attr.has_sparse_tensor())
    return AttributeProto_AttributeType_SPARSE_TENSOR;
  if (attr.floats_size() > 0)
    return AttributeProto_AttributeType_FLOATS;
  if (attr.ints_size() > 0)
    return AttributeProto_AttributeType_INTS;
  if (attr.strings_size() > 0)
    return AttributeProto_AttributeType_STRINGS;
  if (attr.tensors_size() > 0)
    return AttributeProto_AttributeType_TENSORS;
  if (attr.graphs_size() > 0)
    return AttributeProto_AttributeType_GRAPHS;
  if (attr.sparse_tensors_size() > 0)
    return AttributeProto_AttributeType_SPARSE_TENSORS;
  if (attr.type_protos_size() > 0)
    return AttributeProto_AttributeType_TYPE_PROTOS;
  return AttributeProto_AttributeType_UNDEFINED;
}

void ProtoPrinter::print(const AttributeProto& attr) {
  const auto attr_type = InferAttributeType(attr);
  // Special case of attr-ref:
  if (attr.has_ref_attr_name()) {
    printId(attr.name());
    if (attr_type != AttributeProto_AttributeType_UNDEFINED) {
      output_ << ": " << AttributeTypeNameMap::ToString(attr_type);
    }
    output_ << " = @";
    printId(attr.ref_attr_name());
    return;
  }
  // General case:
  printId(attr.name());
  output_ << ": " << AttributeTypeNameMap::ToString(attr_type) << " = ";
  switch (attr_type) {
    case AttributeProto_AttributeType_INT:
      print(attr.i());
      break;
    case AttributeProto_AttributeType_INTS:
      printSet("[", ", ", "]", attr.ints());
      break;
    case AttributeProto_AttributeType_FLOAT:
      print(attr.f());
      break;
    case AttributeProto_AttributeType_FLOATS:
      printSet("[", ", ", "]", attr.floats());
      break;
    case AttributeProto_AttributeType_STRING:
      printQuoted(attr.s());
      break;
    case AttributeProto_AttributeType_STRINGS:
      printQuotedSet("[", ", ", "]", attr.strings());
      break;
    case AttributeProto_AttributeType_GRAPH:
      indent();
      print(attr.g());
      outdent();
      break;
    case AttributeProto_AttributeType_GRAPHS:
      indent();
      printSet("[", ", ", "]", attr.graphs());
      outdent();
      break;
    case AttributeProto_AttributeType_TENSOR:
      print(attr.t());
      break;
    case AttributeProto_AttributeType_TENSORS:
      printSet("[", ", ", "]", attr.tensors());
      break;
    case AttributeProto_AttributeType_TYPE_PROTO:
      print(attr.tp());
      break;
    case AttributeProto_AttributeType_TYPE_PROTOS:
      printSet("[", ", ", "]", attr.type_protos());
      break;
    default:
      break;
  }
}

void ProtoPrinter::print(const AttrList& attrlist) {
  printSet(" <", ", ", ">", attrlist);
}

void ProtoPrinter::print(const NodeProto& node) {
  output_ << std::setw(indent_level) << ' ';
  if (node.has_name()) {
    output_ << "[";
    printId(node.name());
    output_ << "] ";
  }
  printIdSet("", ", ", "", node.output());
  output_ << " = ";
  if (!node.domain().empty()) {
    printDotId(node.domain());
    output_ << ".";
  }
  printId(node.op_type());
  if (!node.overload().empty()) {
    output_ << ":";
    printId(node.overload());
  }
  bool has_subgraph = false;
  for (const auto& attr : node.attribute())
    if (attr.has_g() || (attr.graphs_size() > 0))
      has_subgraph = true;
  if ((!has_subgraph) && (node.attribute_size() > 0))
    print(node.attribute());
  printIdSet(" (", ", ", ")", node.input());
  if (has_subgraph && (node.attribute_size() > 0))
    print(node.attribute());
  output_ << "\n";
}

void ProtoPrinter::print(const NodeList& nodelist) {
  output_ << "{\n";
  for (const auto& node : nodelist) {
    print(node);
  }
  if (indent_level > 3)
    output_ << std::setw(indent_level - 3) << "   ";
  output_ << "}";
}

void ProtoPrinter::print(const GraphProto& graph) {
  printId(graph.name());
  output_ << " " << graph.input() << " => " << graph.output() << " ";
  if ((graph.initializer_size() > 0) || (graph.value_info_size() > 0)) {
    output_ << '\n' << std::setw(indent_level) << ' ' << '<';
    const char* sep = "";
    for (const auto& init : graph.initializer()) {
      output_ << sep;
      print(init, true);
      sep = ", ";
    }
    for (const auto& vi : graph.value_info()) {
      output_ << sep;
      print(vi);
      sep = ", ";
    }
    output_ << ">" << '\n';
  }
  print(graph.node());
}

void ProtoPrinter::print(const ModelProto& model) {
  output_ << "<\n";
  printKeyValuePair(KeyWordMap::KeyWord::IR_VERSION, model.ir_version(), false);
  printKeyValuePair(KeyWordMap::KeyWord::OPSET_IMPORT, model.opset_import());
  if (model.has_producer_name())
    printKeyValuePair(KeyWordMap::KeyWord::PRODUCER_NAME, model.producer_name());
  if (model.has_producer_version())
    printKeyValuePair(KeyWordMap::KeyWord::PRODUCER_VERSION, model.producer_version());
  if (model.has_domain())
    printKeyValuePair(KeyWordMap::KeyWord::DOMAIN_KW, model.domain());
  if (model.has_model_version())
    printKeyValuePair(KeyWordMap::KeyWord::MODEL_VERSION, model.model_version());
  if (model.has_doc_string())
    printKeyValuePair(KeyWordMap::KeyWord::DOC_STRING, model.doc_string());
  if (model.metadata_props_size() > 0)
    printKeyValuePair(KeyWordMap::KeyWord::METADATA_PROPS, model.metadata_props());
  output_ << '\n' << ">" << '\n';

  print(model.graph());
  for (const auto& fn : model.functions()) {
    output_ << '\n';
    print(fn);
  }
}

void ProtoPrinter::print(const OperatorSetIdProto& opset) {
  printQuoted(opset.domain());
  output_ << " : ";
  print(opset.version());
}

void ProtoPrinter::print(const OpsetIdList& opsets) {
  printSet("[", ", ", "]", opsets);
}

void ProtoPrinter::print(const FunctionProto& fn) {
  output_ << "<\n";
  output_ << "  " << "domain: ";
  printQuoted(fn.domain());
  output_ << ",\n";
  if (!fn.overload().empty()) {
    output_ << "  " << "overload: ";
    printQuoted(fn.overload());
    output_ << ",\n";
  }

  output_ << "  " << "opset_import: ";
  printSet("[", ",", "]", fn.opset_import());
  output_ << "\n>\n";
  printId(fn.name());
  output_ << " ";
  if (fn.attribute_size() > 0 || fn.attribute_proto_size() > 0) {
    // Attributes without a default value are printed as names, attributes
    // with a default value (attribute_proto) as name: type = value.
    output_ << "<";
    const char* sep = "";
    for (const auto& name : fn.attribute()) {
      output_ << sep;
      printId(name);
      sep = ",";
    }
    for (const auto& attr : fn.attribute_proto()) {
      output_ << sep;
      print(attr);
      sep = ",";
    }
    output_ << ">";
  }
  printIdSet("(", ", ", ")", fn.input());
  output_ << " => ";
  printIdSet("(", ", ", ")", fn.output());
  output_ << "\n";
  print(fn.node());
}

} // namespace

// The parameter name must match the declaration in printer.h.
// NOLINTBEGIN(bugprone-macro-parentheses) `param` is a declarator, it cannot be parenthesized
#define DEF_OP(T, param)                                       \
  std::ostream& operator<<(std::ostream& os, const T& param) { \
    ProtoPrinter printer(os);                                  \
    printer.print(param);                                      \
    return os;                                                 \
  }
// NOLINTEND(bugprone-macro-parentheses)

DEF_OP(TensorShapeProto_Dimension, dim)

DEF_OP(TensorShapeProto, shape)

DEF_OP(TypeProto_Tensor, tensortype)

DEF_OP(TypeProto, type)

DEF_OP(TensorProto, tensor)

DEF_OP(ValueInfoProto, value_info)

DEF_OP(ValueInfoList, vilist)

DEF_OP(AttributeProto, attr)

DEF_OP(AttrList, attrlist)

DEF_OP(NodeProto, node)

DEF_OP(NodeList, nodelist)

DEF_OP(GraphProto, graph)

DEF_OP(FunctionProto, fn)

DEF_OP(ModelProto, model)

} // namespace ONNX_NAMESPACE
