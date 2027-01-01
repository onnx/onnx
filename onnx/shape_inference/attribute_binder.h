// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <unordered_map>

#include "onnx/common/visitor.h"

namespace ONNX_NAMESPACE::internal { // internal/private API

using AttributeMap = std::unordered_map<std::string, const AttributeProto*>;

// Class for binding formal attribute-parameters (in a node or graph) to their values.

class AttributeBinder : public MutableVisitor {
 public:
  explicit AttributeBinder(const AttributeMap& attr_map, const AttributeMap* defaults = nullptr)
      : attr_map_(attr_map), defaults_(defaults) {}

  // Returns true if a default declared in a function's attribute_proto carries a value
  // that can replace a reference. A singular message-valued default without its value,
  // or a default without a type, has nothing to substitute.
  static bool DefaultHasValue(const AttributeProto& default_value) {
    switch (default_value.type()) {
      case AttributeProto::UNDEFINED:
        return false;
      case AttributeProto::TENSOR:
        return default_value.has_t();
      case AttributeProto::GRAPH:
        return default_value.has_g();
      case AttributeProto::SPARSE_TENSOR:
        return default_value.has_sparse_tensor();
      case AttributeProto::TYPE_PROTO:
        return default_value.has_tp();
      default:
        return true;
    }
  }

  // Binding a formal attribute-parameter to a value may, as a special case, also
  // remove the attribute from the list of attributes of a node (when the attribute
  // has no specified value). Hence, we need to do the processing at a Node level
  // rather than an attribute level.
  void VisitNode(NodeProto& node) override {
    auto& attributes = *node.mutable_attribute();
    for (auto attr_iter = attributes.begin(); attr_iter != attributes.end();) {
      auto& attr = *attr_iter;
      if (!attr.ref_attr_name().empty()) {
        // Attribute-references must be replaced by the corresponding attribute-value in the call-node
        // if the call-node contains the attribute. Otherwise, this attribute must be removed.
        const AttributeProto* replacement = Lookup(attr);
        if (replacement != nullptr) {
          // Copy value of attribute, but retain original name:
          std::string name = attr.name();
          attr = *replacement;
          attr.set_name(name);
          ++attr_iter;
        } else {
          attr_iter = attributes.erase(attr_iter);
        }
      } else {
        // For regular attributes, we process subgraphs, if present, recursively.
        VisitAttribute(attr);
        ++attr_iter;
      }
    }
  }

  // Updates a FunctionProto by replacing all attribute-references with the corresponding
  // attribute-values in the call-node, if present, or else with the default-value declared
  // in the attribute_proto of the callee, if present. Otherwise, the attribute is removed.
  // A default without a value, or of a type other than the one the reference declares, is
  // ignored, as if the function declared no default.
  static void BindAttributes(const NodeProto& callnode, FunctionProto& callee) {
    AttributeMap defaults;
    for (const auto& default_value : callee.attribute_proto()) {
      if (DefaultHasValue(default_value)) {
        defaults[default_value.name()] = &default_value;
      }
    }
    AttributeMap map;
    for (const auto& attr : callnode.attribute()) {
      map[attr.name()] = &attr;
    }
    AttributeBinder attr_binder(map, &defaults);
    attr_binder.VisitFunction(callee);
  }

 private:
  // Returns the value that replaces the attribute-reference `attr`, or nullptr if there is none.
  const AttributeProto* Lookup(const AttributeProto& attr) const {
    if (auto it = attr_map_.find(attr.ref_attr_name()); it != attr_map_.end()) {
      return it->second;
    }
    if (defaults_ != nullptr) {
      if (auto it = defaults_->find(attr.ref_attr_name()); it != defaults_->end()) {
        const AttributeProto* default_value = it->second;
        if (attr.type() == AttributeProto::UNDEFINED || attr.type() == default_value->type()) {
          return default_value;
        }
      }
    }
    return nullptr;
  }

  const AttributeMap& attr_map_;
  const AttributeMap* defaults_;
};

} // namespace ONNX_NAMESPACE::internal
