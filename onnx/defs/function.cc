// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx/defs/function.h"

#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "onnx/defs/schema.h"
#include "onnx/inliner/inliner.h"

namespace ONNX_NAMESPACE {
void FunctionExpandHelper(
    const NodeProto& node,
    const FunctionProto& func,
    GraphProto& g,
    const std::string& node_prefix) {
  // Create a temporary unique node prefix for tensor names
  std::string uniq_prefix = node_prefix;
  if (uniq_prefix.empty()) {
    const void* address = static_cast<const void*>(&node);
    std::stringstream ss;
    ss << address;
    uniq_prefix = ss.str();
  }
  std::string node_name = node.has_name() ? node.name() : func.name() + uniq_prefix;
  inliner::Renamer renamer(node_name, g);
  std::unordered_map<std::string, AttributeProto> attr_map;

  for (int idx = 0; idx < node.input_size(); ++idx) {
    if (idx >= func.input_size()) {
      ONNX_THROW("Input for function node " + node_name + " is out of bounds");
    }
    renamer.BindName(func.input(idx), node.input(idx));
  }
  for (int idx = node.input_size(); idx < func.input_size(); ++idx) {
    renamer.BindName(func.input(idx), "");
  }
  for (int idx = 0; idx < node.output_size(); ++idx) {
    // If the node output is missing, the corresponding function output should
    // be treated as an internal value (not as missing) because it could also be
    // an intermediate value.
    if (node.output().Get(idx).empty()) {
      continue;
    }
    if (idx >= func.output_size()) {
      ONNX_THROW("Output for function node " + node_name + " is out of bounds");
    }
    renamer.BindName(func.output(idx), node.output(idx));
  }

  for (const auto& attr : node.attribute()) {
    attr_map[attr.name()] = attr;
  }

  // For undefined attributes of the function node
  // add default values obtained from the function schema.
  // get the domain version for function schema
  bool has_domain_version = false;
  int64_t domain_version = 0;
  for (const auto& opset_import : func.opset_import()) {
    if (opset_import.domain() == node.domain()) {
      has_domain_version = true;
      domain_version = opset_import.version();
    }
  }
  if (!has_domain_version) {
    ONNX_THROW("No opset import registered for domain '" + node.domain() + "' in function proto");
  }
  // Schemas are looked up by int version; reject versions that would wrap.
  if (domain_version < 0 || domain_version > std::numeric_limits<int>::max()) {
    ONNX_THROW(
        "Opset import version " + std::to_string(domain_version) + " for domain '" + node.domain() +
        "' in function proto is out of supported range");
  }

  const OpSchemaRegistry* schema_registry = OpSchemaRegistry::Instance();
  const auto* const schema =
      schema_registry->GetSchema(node.op_type(), static_cast<int>(domain_version), node.domain());
  if (schema == nullptr) {
    ONNX_THROW(
        "No schema registered for op '" + node.op_type() + "' in domain '" + node.domain() + "' at version " +
        std::to_string(domain_version) + " while expanding function node " + node_name);
  }
  const auto& default_attrs = schema->attributes();

  for (const auto& [attr_name, attr] : default_attrs) {
    if (!attr_map.contains(attr_name)) {
      attr_map[attr_name] = attr.default_value;
    }
  }

  for (const auto& function_node : func.node()) {
    for (const auto& attr : function_node.attribute()) {
      if (!attr.has_ref_attr_name())
        continue;
      const auto actual = attr_map.find(attr.ref_attr_name());
      if (actual != attr_map.end() &&
          (actual->second.type() == AttributeProto::GRAPH || actual->second.type() == AttributeProto::GRAPHS)) {
        ONNX_THROW(
            "Cannot expand function node '" + node_name + "': graph-valued attribute '" + attr.ref_attr_name() +
            "' referenced by '" + attr.name() +
            "' is unsupported because caller graph captures cannot be safely renamed. "
            "Retain the function call or define the subgraph directly in the function body.");
      }
    }
  }

  for (const auto& function_node : func.node()) {
    NodeProto* new_node = g.add_node();
    new_node->CopyFrom(function_node);
    new_node->clear_attribute();
    for (const auto& attr : function_node.attribute()) {
      if (attr.has_ref_attr_name()) {
        if (attr_map.contains(attr.ref_attr_name())) {
          AttributeProto* new_attr = new_node->add_attribute();
          new_attr->CopyFrom(attr_map[attr.ref_attr_name()]);
          new_attr->set_name(attr.name());
        }
      } else {
        AttributeProto* new_attr = new_node->add_attribute();
        new_attr->CopyFrom(attr);
      }
    }
    renamer.RenameNode(*new_node);
  }
}

std::vector<NodeProto> FunctionBodyHelper::BuildNodes(const std::vector<NodeDef>& node_defs) {
  std::vector<NodeProto> nodes(node_defs.size());

  for (size_t i = 0; i < node_defs.size(); i++) {
    const NodeDef& node = node_defs[i];
    NodeProto& n = nodes[i];

    n.set_op_type(node.op_type);
    n.set_domain(node.domain);
    for (const auto& i : node.inputs) {
      n.add_input(i);
    }
    for (const auto& o : node.outputs) {
      n.add_output(o);
    }
    for (const auto& attr : node.attributes) {
      *n.add_attribute() = attr.proto;
    }
  }

  return nodes;
}

void FunctionBodyHelper::BuildNodes(FunctionProto& functionProto, const std::vector<NodeDef>& node_defs) {
  for (const auto& node : node_defs) {
    auto* np = functionProto.add_node();

    np->set_op_type(node.op_type);
    np->set_domain(node.domain);
    for (const auto& inp : node.inputs) {
      np->add_input(inp);
    }
    for (const auto& o : node.outputs) {
      np->add_output(o);
    }
    for (const auto& attr : node.attributes) {
      *np->add_attribute() = attr.proto;
    }
  }
}

bool FunctionBodyHelper::BuildFunctionProto(
    FunctionProto& functionProto,
    const OpSchema& schema,
    const std::vector<NodeDef>& node_defs,
    const std::vector<OperatorSetIdProto>& relied_opsets) {
  BuildNodes(functionProto, node_defs);

  for (const auto& relied_opset : relied_opsets) {
    *functionProto.mutable_opset_import()->Add() = relied_opset;
  }

  schema.BuildFunction(functionProto);
  return true;
}

FunctionBuilder& FunctionBuilder::AddInlinedCall(
    std::initializer_list<std::string_view> outputs,
    const GraphProto& graph,
    std::initializer_list<std::string_view> inputs,
    std::string_view prefix) {
  // Create a renamer with the given prefix
  inliner::Renamer renamer(std::string(prefix), graph);

  // Bind formal inputs to actual inputs
  const auto* input_it = inputs.begin();
  for (const auto& graph_input : graph.input()) {
    if (input_it != inputs.end()) {
      renamer.BindName(graph_input.name(), std::string(*input_it));
      ++input_it;
    }
  }

  // Bind formal outputs to actual outputs
  const auto* output_it = outputs.begin();
  for (const auto& graph_output : graph.output()) {
    if (output_it != outputs.end()) {
      renamer.BindName(graph_output.name(), std::string(*output_it));
      ++output_it;
    }
  }

  // Add Constant nodes for every initializer in the graph
  for (const auto& initializer : graph.initializer()) {
    std::string const_name = renamer.BindToUniqueName(initializer.name());
    Const(const_name, initializer);
  }

  // Add a copy of every node in the graph with renamed variables
  for (const auto& node : graph.node()) {
    NodeProto new_node;
    new_node.CopyFrom(node);

    // Rename the node using the renamer
    renamer.RenameNode(new_node);

    // Add the node to the function
    *funProto.add_node() = new_node;
  }

  return *this;
}

} // namespace ONNX_NAMESPACE
