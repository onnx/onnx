// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx/version_converter/convert.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "onnx/checker.h"
#include "onnx/common/ir_pb_converter.h"
#include "onnx/shape_inference/implementation.h"

namespace ONNX_NAMESPACE::version_conversion {

namespace {

struct CapturedTensorType {
  int32_t elem_type = TensorProto_DataType_UNDEFINED;
  bool has_sizes = false;
  std::vector<Dimension> sizes;
};

struct CapturedTensorScope {
  const CapturedTensorScope* parent = nullptr;
  std::unordered_map<std::string, CapturedTensorType> values;

  const CapturedTensorType* find(const std::string& name) const {
    for (const auto* scope = this; scope != nullptr; scope = scope->parent) {
      const auto value = scope->values.find(name);
      if (value != scope->values.end()) {
        return &value->second;
      }
    }
    return nullptr;
  }
};

// Runs before all version conversions, not only MVN: captured IR values may lack
// the outer value's metadata even after model-level shape inference.
void PropagateCapturedTensorTypes(const std::shared_ptr<Graph>& graph, const CapturedTensorScope* outer_scope) {
  assertNonNull(graph);
  CapturedTensorScope scope{.parent = outer_scope, .values = {}};
  for (const auto& initializer : graph->initializers()) {
    scope.values[initializer.name()] = {
        .elem_type = initializer.elem_type(),
        .has_sizes = true,
        .sizes = {initializer.sizes().begin(), initializer.sizes().end()}};
  }
  for (auto* input : graph->inputs()) {
    scope.values[input->uniqueName()] = {
        .elem_type = input->elemType(), .has_sizes = input->has_sizes(), .sizes = input->sizes()};
  }
  for (auto* node : graph->nodes()) {
    for (auto* output : node->outputs()) {
      if (node->kind() == kCaptured && outer_scope != nullptr) {
        const auto* source = outer_scope->find(output->uniqueName());
        if (source != nullptr) {
          if (output->elemType() == TensorProto_DataType_UNDEFINED) {
            output->setElemType(source->elem_type);
          }
          if (!output->has_sizes() && source->has_sizes) {
            output->setSizes(source->sizes);
          }
        }
      }
      scope.values[output->uniqueName()] = {
          .elem_type = output->elemType(), .has_sizes = output->has_sizes(), .sizes = output->sizes()};
    }
  }
  for (auto* node : graph->nodes()) {
    for (const auto& attr : node->attributeNames()) {
      if (node->kindOf(attr) == AttributeKind::g) {
        PropagateCapturedTensorTypes(node->g(attr), &scope);
      } else if (node->kindOf(attr) == AttributeKind::gs) {
        for (const auto& subgraph : node->gs(attr)) {
          PropagateCapturedTensorTypes(subgraph, &scope);
        }
      }
    }
  }
}

// IR <= 3 requires every initializer to also be declared as a graph input.
// Register newly introduced top-level initializers (e.g., from Reshape_4_5)
// as typed graph inputs so legacy IR models remain valid after conversion.
void RegisterNewInitializersAsInputsForLegacyIR(const ModelProto& mp_in, ModelProto& mp_out) {
  if (!mp_out.has_ir_version() || mp_out.ir_version() > 3) {
    return;
  }
  std::unordered_set<std::string> existing_inputs;
  for (const auto& input : mp_out.graph().input()) {
    existing_inputs.insert(input.name());
  }
  std::unordered_set<std::string> original_initializers;
  for (const auto& init : mp_in.graph().initializer()) {
    original_initializers.insert(init.name());
  }
  for (const auto& init : mp_out.graph().initializer()) {
    if (!original_initializers.contains(init.name()) && existing_inputs.insert(init.name()).second) {
      auto* input = mp_out.mutable_graph()->add_input();
      input->set_name(init.name());
      auto* tensor_type = input->mutable_type()->mutable_tensor_type();
      tensor_type->set_elem_type(init.data_type());
      auto* shape = tensor_type->mutable_shape();
      for (int64_t dim : init.dims()) {
        shape->add_dim()->set_dim_value(dim);
      }
    }
  }
}

} // namespace

ModelProto ConvertVersion(const ModelProto& mp_in, int target_version) {
#ifndef ONNX_NO_EXCEPTIONS
  bool input_valid = true;
  try {
    checker::check_model(
        mp_in,
        /*full_check=*/true,
        /*skip_opset_compatibility_check=*/false,
        /*check_custom_domain=*/false,
        /*check_external_data_files=*/false);
  } catch (const std::exception&) {
    input_valid = false;
  }
#endif

  ModelProto inferred_model = mp_in;
  shape_inference::InferShapes(inferred_model);

  // Get initial_opsetid from mp_in
  OpSetID initial_struct(0);
  for (const auto& it : inferred_model.opset_import()) {
    if (it.domain().empty() || it.domain() == "ai.onnx") {
      initial_struct.setVersion(it.version());
      break;
    }
  }
  OpSetID target_struct = OpSetID(target_version);
  DefaultVersionConverter v;
  ModelProto mp_out = v.convert_version(inferred_model, initial_struct, target_struct);

#ifndef ONNX_NO_EXCEPTIONS
  if (input_valid) {
    try {
      checker::check_model(
          mp_out,
          /*full_check=*/true,
          /*skip_opset_compatibility_check=*/false,
          /*check_custom_domain=*/false,
          /*check_external_data_files=*/false);
    } catch (const std::exception& e) {
      fail_convert("Converted model failed validation for target opset ", target_version, ": ", e.what());
    }
  }
#endif
  return mp_out;
}

void DefaultVersionConverter::convert_graph(
    const std::shared_ptr<Graph>& g,
    const OpSetID& initial_version,
    const OpSetID& target_version) const {
  assertNonNull(g);

  // TODO(ONNX): Move to Inter-Domain Converter
  // Get initial model versions
  // std::vector<OpSetID> initial_versions = g->opset_versions_mutable();

  // No conversion necessary if Model has single, equivalent opset version
  // if (initial_versions.size() == 1 && initial_versions[0].version ==
  //    target_version.version && initial_versions[0].domain ==
  //    target_version.domain) {
  //  return mp_in;
  // }

  // Check if versions are valid
  assertInVersionRange(initial_version.version());
  assertInVersionRange(target_version.version());

  // Iterate over all versions to target_version for specified
  int64_t curr_version = initial_version.version();
  int64_t step = 0;
  if (target_version.version() > initial_version.version()) {
    step = 1;
  } else {
    step = -1;
  }
  // Identify index of the default domain ("" or "ai.onnx") in g.opset_versions.
  // ImportModelProto preserves domain strings verbatim from the proto, so both
  // spellings must be matched here (ConvertVersion also accepts both).
  std::optional<size_t> domain_index;
  const auto& opset_versions = g->opset_versions_mutable();
  for (size_t i = 0; i < opset_versions.size(); ++i) {
    const std::string& dom = opset_versions[i].domain();
    if (dom.empty() || dom == "ai.onnx") {
      domain_index = i;
      break;
    }
  }
  ONNX_ASSERTM(domain_index.has_value(), "Graph has no default-domain (\"\" or \"ai.onnx\") opset entry")
  while (curr_version != target_version.version()) {
    debug(
        "curr_version: " + ONNX_NAMESPACE::to_string(curr_version) +
        ", next_version: " + ONNX_NAMESPACE::to_string(curr_version + step));
    Node* cur_op = nullptr;
    graph_node_list_iterator it = g->begin();
    // Iterate through and call adapter returned by adapter_lookup for ops from
    // current_version opset. We have to manipulate the iterator explicitly because cur_op
    // might change when applying the adapter (e.g. for deprecated ops)
    while (it != g->end()) {
      cur_op = *it;
      debug(std::string("Finding schema for ") + std::string(cur_op->kind().toString()));
      const std::string op_name = cur_op->kind().toString();
      if (op_name == "ConstantFill") {
        if (DEBUG) {
          std::cerr
              << "Warning: skipping schema search for experimental op 'ConstantFill' and keeping the op as is. "
                 "Please be advised the converted model may not be working properly if target runtime does not support this "
                 "experimental op."
              << '\n';
        }
      } else if (!cur_op->domain().empty() && cur_op->domain() != "ai.onnx") {
        if (DEBUG) {
          std::cerr << "Warning: opset domain '" << cur_op->domain() << "' is not supported." << '\n';
        }
      } else if (op_name != "Undefined" && op_name != "Captured") {
        const auto schema_it = all_schemas.find(op_name);
        ONNX_ASSERTM(
            schema_it != all_schemas.end(),
            "Op '%s' has no registered schema; cannot convert it from version %lld to %lld.",
            op_name.c_str(),
            static_cast<long long>(curr_version),
            static_cast<long long>(target_version.version()));
        const auto& op_domain_map = schema_it->second;
        OpSetID curr_id(curr_version);
        OpSetID next_id(curr_version + step);
        if (searchOpDomainMap(op_domain_map, curr_version, step)) {
          // Op is specifically defined for this domain and version
          const auto& op_adapter = adapter_lookup(cur_op, curr_id, next_id);
          // If adapter_lookup returns null, no adapter is present.
          // Error thrown by adapter_lookup
          if (DEBUG) {
            std::cerr << "Applying adapter" << '\n';
          }
          // adapt should handle replacing node in graph
          // An adapter may destroy the original node and return its replacement.
          const auto metadata_props = cur_op->metadataProps();
          cur_op = op_adapter.adapt(g, cur_op);
          cur_op->setMetadataProps(metadata_props);
          it = graph_node_list_iterator(cur_op, kNextDirection);
        }
        // Recursively convert any subgraph attributes
        for (const auto& attr : cur_op->attributeNames()) {
          if (cur_op->kindOf(attr) == AttributeKind::g) {
            const EnclosingGraphScope scope(g.get());
            convert_graph(cur_op->g(attr), curr_id, next_id);
          }
        }
      }
      ++it;
    }
    // Update model version
    curr_version += step;
    g->opset_versions_mutable()[*domain_index].incrementVersion(step);
  }
}

ModelProto DefaultVersionConverter::convert_version(
    const ModelProto& mp_in,
    const OpSetID& initial_version,
    const OpSetID& target_version) const {
  const std::string& initial_domain = initial_version.domain();
  const std::string& target_domain = target_version.domain();
  ONNX_ASSERTM(
      (initial_domain.empty() || initial_domain == "ai.onnx") && (target_domain.empty() || target_domain == "ai.onnx"),
      "Warning: default onnx version converter can only convert "
      " between default domain opset versions ('' or 'ai.onnx')\n")
  ONNX_ASSERTM(initial_domain == target_domain, "initial_version and target_version must have the same domains")

  for (auto it = mp_in.opset_import().begin(); it != mp_in.opset_import().end(); ++it) {
    if (it->domain() == initial_version.domain()) {
      ONNX_ASSERTM(
          initial_version.version() == it->version(), "initial_version does not reflect current state of model")
    }
  }

  std::shared_ptr<Graph> g(ImportModelProto(mp_in));

  // Imported capture placeholders lack the types inferred in their enclosing scope.
  PropagateCapturedTensorTypes(g, nullptr);
  convert_graph(g, initial_version, target_version);

  // Export g as ModelProto
  debug("Finished conversion; returning model");
  ModelProto mp_out = PrepareOutput(mp_in);
  ExportModelProto(&mp_out, g);
  RegisterNewInitializersAsInputsForLegacyIR(mp_in, mp_out);
  if (mp_out.functions_size() != 0) {
    // Function bodies keep their own imports, but ONNX also requires their
    // operator schemas to agree with the model imports. Do not return an
    // invalid model when conversion crosses such a schema boundary.
    auto checked_version = [](int64_t version) {
      if (version < 0 || version > std::numeric_limits<int>::max()) {
        fail_convert("Version is outside the supported checker range: ", version);
      }
      return static_cast<int>(version);
    };
    checker::CheckerContext ctx;
    // The converter never reads external data, so it may not be present here.
    ctx.set_skip_external_data_check(true);
    ctx.set_check_external_data_files(false);
    ctx.set_ir_version(checked_version(mp_out.ir_version()));
    std::unordered_map<std::string, int> imports;
    for (const auto& import : mp_out.opset_import()) {
      imports[import.domain()] = checked_version(import.version());
    }
    ctx.set_opset_imports(std::move(imports));
    ONNX_TRY {
      checker::check_model_local_functions(mp_out, ctx, checker::LexicalScopeContext{});
    }
    ONNX_CATCH(const checker::ValidationError& error) {
      ONNX_HANDLE_EXCEPTION([&]() {
        fail_convert(
            "Cannot preserve model-local functions at the requested opset; "
            "function-body conversion is not supported: ",
            error.what());
      });
    }
  }
  return mp_out;
}

} // namespace ONNX_NAMESPACE::version_conversion
