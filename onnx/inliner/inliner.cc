// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx/inliner/inliner.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx/checker.h"
#include "onnx/common/assertions.h"
#include "onnx/common/constants.h"
#include "onnx/common/proto_util.h"
#include "onnx/common/visitor.h"
#include "onnx/defs/parser.h"
#include "onnx/shape_inference/attribute_binder.h"
#include "onnx/shape_inference/implementation.h"
#include "onnx/version_converter/convert.h"

namespace ONNX_NAMESPACE::inliner {

namespace { // internal/private API

using OpsetMapBase = std::unordered_map<std::string, int64_t>;

// A representation of the opset versions required by a model or a function.
// Used to check for compatibility between a model and a function or between
// two functions.
struct OpsetMap : public OpsetMapBase {
 public:
  // Construct a map representing the opset versions required by a model.
  explicit OpsetMap(const ModelProto& model) {
    (void)Add(model.opset_import());
  }

  // Adds the opset versions required by a function to the map. Returns true
  // iff the function is compatible with the map, i.e., if the function does
  // not require a different version for any domain already in the map.
  bool Add(const FunctionProto& function) {
    return Add(function.opset_import());
  }

  // Returns the set of mismatches in the opset requirements of given
  // function and the map.
  OpsetMapBase Mismatches(const FunctionProto& function) const {
    return Mismatches(function.opset_import());
  }

 private:
  OpsetMapBase Mismatches(const google::protobuf::RepeatedPtrField<OperatorSetIdProto>& list) const {
    OpsetMapBase result;
    for (const auto& pair : list) {
      auto iter = this->find(NormalizeDomain(pair.domain()));
      if ((iter != this->end()) && (iter->second != pair.version()))
        result.insert(*iter);
    }
    return result;
  }

  bool Add(const google::protobuf::RepeatedPtrField<OperatorSetIdProto>& list) {
    for (const auto& pair : list) {
      auto domain = NormalizeDomain(pair.domain());
      auto version = pair.version();
      auto iter = this->find(domain);
      if (iter != this->end()) {
        if (iter->second != version)
          return false;
      } else {
        (*this)[domain] = version;
      }
    }
    return true;
  }
};

using RepeatedNodeProto = google::protobuf::RepeatedPtrField<NodeProto>;

} // namespace

// NOLINTBEGIN(misc-use-internal-linkage): used by Renamer::Impl (pimpl with external linkage)
class NameGenerator : private internal::Visitor {
 public:
  explicit NameGenerator(const GraphProto& graph) : index_(0) {
    NameGenerator::VisitGraph(graph);
  }

  explicit NameGenerator(const FunctionProto& function) : index_(0) {
    NameGenerator::VisitFunction(function);
  }

  void ResetFor(const GraphProto& graph) {
    index_ = 0;
    existing_names_.clear();
    NameGenerator::VisitGraph(graph);
  }

  void ResetFor(const FunctionProto& function) {
    index_ = 0;
    existing_names_.clear();
    NameGenerator::VisitFunction(function);
  }

  // Creates a new unique name, based on a suggested name, and adds it to the set
  // of existing names. Returns the newly created name.
  std::string CreateNew(const std::string& suggested) {
    std::string name = suggested;
    while (existing_names_.contains(name)) {
      name = suggested + "_" + std::to_string(index_++);
    }
    existing_names_.insert(name);
    return name;
  }

  void Add(const std::string& name) {
    // We don't bother to check for empty string names. Ok to add them.
    existing_names_.insert(name);
  }

 private:
  bool ProcessGraph(const GraphProto& graph) override {
    for (const auto& x : graph.input())
      Add(x.name());
    for (const auto& x : graph.initializer())
      Add(x.name());
    for (const auto& x : graph.sparse_initializer())
      Add(x.values().name());
    // Adding graph outputs is redundant for a valid graph, but we do it anyway,
    // to produce better results for invalid graphs.
    for (const auto& x : graph.output())
      Add(x.name());
    return true;
  }

  bool ProcessFunction(const FunctionProto& function) override {
    for (const auto& x : function.input())
      Add(x);
    for (const auto& x : function.output())
      Add(x);
    return true;
  }

  bool ProcessNode(const NodeProto& node) override {
    // We use a single name-space for node names and variable names, to keep name-generation simple.
    Add(node.name());
    for (const std::string& name : node.input()) {
      Add(name);
    }
    for (const std::string& name : node.output()) {
      Add(name);
    }
    return true;
  }

  unsigned int index_;
  std::unordered_set<std::string> existing_names_;
};

class InliningRenamer : public internal::MutableVisitor {
 private:
  std::string suffix;
  NameGenerator& generator;

 protected:
  std::vector<std::unordered_map<std::string, std::string>> rename_scopes;

 public:
  InliningRenamer(std::string suffix_, NameGenerator& generator_) : suffix(std::move(suffix_)), generator(generator_) {
    // Create an empty mapping for the top-level scope.
    rename_scopes.emplace_back();
  }

  // We use a two-level renaming scheme to generate names for variables when inlined in the
  // main graph. First, we add a suffix (specific to the call-site being inlined).
  // Thus, "temp" in called-function becomes "temp__1" for the first inlined function-call
  // and "temp__2" for the second inlined function-call. In addition, there is a subsequent
  // iterative check that ensures that this names does not clash with any pre-existing names,
  // and tries another counter-based suffix in the case of a clash, stopping when successful.
  std::string MakeUnique(const std::string& name) {
    return generator.CreateNew(name + suffix);
  }

  /**
   * @brief Binds a formal parameter name to an actual parameter name.
   *
   * @param formal_name The formal parameter name to bind.
   * @param actual_name The actual parameter name to bind to.
   */
  void BindFormalToActual(const std::string& formal_name, const std::string& actual_name) {
    generator.Add(actual_name);
    auto& current_scope = rename_scopes.back();
    current_scope[formal_name] = actual_name;
  }

  /**
   * @brief Creates a unique name for the given name and binds it.
   *
   * This method creates a unique name based on the suffix and binds the original
   * name to the unique name for later reference renaming.
   *
   * @param original_name The name to create a unique version of.
   * @return The unique name that was created and bound.
   */
  std::string BindToUniqueName(const std::string& original_name) {
    // First create the unique name using MakeUnique
    std::string unique_name = MakeUnique(original_name);

    // Then bind the original name to the unique name
    auto& current_scope = rename_scopes.back();
    current_scope[original_name] = unique_name;

    return unique_name;
  }

  template <bool isOutput>
  void Bind(
      google::protobuf::RepeatedPtrField<std::string>& formals,
      const google::protobuf::RepeatedPtrField<std::string>& actuals) {
    // Every formal parameter name FP should be replace by the corresponding actual parameter name AP.
    // However, if AP is empty, it is a missing optional parameter. This does not make any difference
    // for inputs. However, for outputs we use a unique dummy name to handle the case that it
    // is used in an output-context where it is not optional.
    int actual_count = actuals.size();
    if constexpr (isOutput) {
      while (actual_count > formals.size() && actuals.Get(actual_count - 1).empty()) {
        --actual_count;
      }
    }
    ONNX_ASSERTM(
        actual_count <= formals.size(), "Number of actual parameters cannot exceed number of formal parameters")
    auto& current_scope = rename_scopes.back();
    int i = 0;
    for (; i < actual_count; ++i) {
      std::string& formal = *formals.Mutable(i);
      std::string rename_as = actuals.Get(i);
      if (isOutput && rename_as.empty())
        rename_as = MakeUnique(formal);
      current_scope[formal] = rename_as;
      if (!rename_as.empty())
        formal = rename_as;
    }
    for (; i < formals.size(); ++i) {
      std::string& formal = *formals.Mutable(i);
      std::string rename_as = isOutput ? MakeUnique(formal) : std::string();
      current_scope[formal] = rename_as;
      if (!rename_as.empty())
        formal = rename_as;
    }
  }

  // Process a node:
  bool ProcessNode(NodeProto& node) override {
    if (!node.name().empty())
      node.set_name(MakeUnique(node.name()));

    for (auto& x : *node.mutable_input()) {
      LookupOrRename(x, false);
    }
    for (auto& y : *node.mutable_output()) {
      LookupOrRename(y, true);
    }
    return true; // Process attribute subgraphs in traversal
  }

  // Process a sub-graph, contained as an attribute in a control-flow op node.
  // Since we need both pre-processing and post-processing in the traversal, we
  // override the VisitGraph method.
  void VisitGraph(GraphProto& graph) override {
    rename_scopes.emplace_back();
    for (auto& x : *graph.mutable_input())
      Rename(*x.mutable_name());
    for (auto& init : *graph.mutable_initializer()) {
      auto binding = rename_scopes.back().find(init.name());
      if (binding != rename_scopes.back().end())
        init.set_name(binding->second);
      else
        Rename(*init.mutable_name());
    }
    for (auto& init : *graph.mutable_sparse_initializer()) {
      auto* values = init.mutable_values();
      auto binding = rename_scopes.back().find(values->name());
      if (binding != rename_scopes.back().end())
        values->set_name(binding->second);
      else
        Rename(*values->mutable_name());
    }
    for (auto& n : *graph.mutable_node())
      VisitNode(n);
    for (auto& y : *graph.mutable_output())
      LookupOrRename(*y.mutable_name(), false);
    for (auto& v : *graph.mutable_value_info())
      LookupOrRename(*v.mutable_name(), false);
    for (auto& annotation : *graph.mutable_quantization_annotation()) {
      LookupOrRename(*annotation.mutable_tensor_name(), false);
      for (auto& parameter : *annotation.mutable_quant_parameter_tensor_names())
        LookupOrRename(*parameter.mutable_value(), false);
    }
    rename_scopes.pop_back();
  }

 private:
  // Replace given name with a unique version of the name, and cache the
  // renaming-binding in current scope.
  void Rename(std::string& name) {
    auto new_name = MakeUnique(name);
    auto& current_scope = rename_scopes.back();
    current_scope[name] = new_name;
    name = new_name;
  }

  void LookupOrRename(std::string& name, bool is_new_def) {
    if (name.empty())
      return;
    // Definitions can shadow outer scopes; references search all enclosing scopes.
    const auto end_scope = is_new_def ? rename_scopes.size() - 1 : 0;
    for (auto i = rename_scopes.size(); i > end_scope; --i) {
      const auto& map = rename_scopes[i - 1];
      auto iter = map.find(name);
      if (iter != map.end()) {
        name = iter->second;
        return;
      }
    }
    if (is_new_def) {
      Rename(name);
    }
    // Otherwise, it is a reference to an outer-scope variable that should not be renamed.
  }

 public:
  // Renames variables in a FunctionProto for inlining a particular call-site. This does the following:
  // (i)  Rename all intermediate variables in the function to ensure that they are unique (wrt the main graph).
  // (ii) Rename inputs and outputs using names of actual parameters.
  static void
  Rename(const NodeProto& callnode, FunctionProto& callee, std::string unique_suffix, NameGenerator& generator) {
    InliningRenamer renamer(std::move(unique_suffix), generator);

    renamer.Bind<false>(*callee.mutable_input(), callnode.input());
    renamer.Bind<true>(*callee.mutable_output(), callnode.output());

    renamer.VisitFunction(callee);
    for (auto& v : *callee.mutable_value_info())
      renamer.LookupOrRename(*v.mutable_name(), false);
  }
};
// NOLINTEND(misc-use-internal-linkage)

namespace {

// Identify the set of all "input" variables used by a given node.
// This includes the variables listed as node.input, as well as
// implicit inputs referred to in any graph-valued-attribute of the node.
// In the case of variables referenced in sub-graphs, only non-local variables
// are treated as implicit inputs.

class ComputeInputs : private internal::Visitor {
 private:
  std::vector<std::unordered_set<std::string>> namescopes;

  bool InNestedScope() const {
    return !namescopes.empty();
  }

  std::unordered_set<std::string>& CurrentScope() {
    return namescopes.back();
  }

  bool IsLocalVar(const std::string& name) const {
    for (const auto& scope : namescopes) {
      if (scope.contains(name)) {
        return true;
      }
    }
    return false;
  }

  void VisitGraph(const GraphProto& graph) override {
    namescopes.emplace_back();
    for (const auto& x : graph.input())
      CurrentScope().insert(x.name());
    for (const auto& init : graph.initializer())
      CurrentScope().insert(init.name());
    for (const auto& n : graph.node())
      VisitNode(n);
    namescopes.pop_back();
  }

  bool ProcessNode(const NodeProto& node) override {
    for (const auto& var : node.input()) {
      if (!var.empty() && !IsLocalVar(var)) {
        result.push_back(var);
      }
    }
    if (InNestedScope()) {
      for (const auto& var : node.output()) {
        if (!var.empty()) {
          CurrentScope().insert(var);
        }
      }
    }
    return true; // process sub-graphs
  }

 public:
  std::vector<std::string> result;

  explicit ComputeInputs(const NodeProto& node) {
    result.reserve(node.input_size());
    ComputeInputs::VisitNode(node);
  }
};

std::vector<std::string> GetUsedVars(const NodeProto& node) {
  return ComputeInputs(node).result;
}

std::string GetFunctionIdentifier(const FunctionProto& function) {
  const std::string& overload = function.overload();
  if (overload.empty()) {
    return function.domain() + ":" + function.name();
  }
  return function.domain() + ":" + function.name() + ":" + overload;
}

std::string GetFunctionIdentifier(const NodeProto& node) {
  const std::string& overload = node.overload();
  if (overload.empty()) {
    return node.domain() + ":" + node.op_type();
  }
  return node.domain() + ":" + node.op_type() + ":" + overload;
}

template <class T>
std::unordered_map<std::string, int> GetOpsetImportsForInference(const T& proto) {
  std::unordered_map<std::string, int> opset_imports;
  for (const auto& opset_import : proto.opset_import()) {
    const int64_t version = opset_import.version();
    if (version < 0 || version > std::numeric_limits<int>::max()) {
      fail_shape_inference(
          "Opset import version ", version, " for domain '", opset_import.domain(), "' is out of supported range");
    }
    opset_imports[opset_import.domain()] = static_cast<int>(version);
  }
  return opset_imports;
}

bool HasDimParam(const TypeProto& type) {
  switch (type.value_case()) {
    case TypeProto::kTensorType:
      if (type.tensor_type().has_shape()) {
        for (const auto& dim : type.tensor_type().shape().dim()) {
          if (dim.has_dim_param()) {
            return true;
          }
        }
      }
      return false;
    case TypeProto::kSparseTensorType:
      if (type.sparse_tensor_type().has_shape()) {
        for (const auto& dim : type.sparse_tensor_type().shape().dim()) {
          if (dim.has_dim_param()) {
            return true;
          }
        }
      }
      return false;
    case TypeProto::kSequenceType:
      return HasDimParam(type.sequence_type().elem_type());
    case TypeProto::kOptionalType:
      return HasDimParam(type.optional_type().elem_type());
    case TypeProto::kMapType:
      return HasDimParam(type.map_type().value_type());
    default:
      return false;
  }
}

// Maintains incremental shape inference, O(1) value type lookup, and O(1)
// Constant node lookup over model.graph() as inlining appends finalized nodes,
// value_infos, and initializers in topological order.
class IncrementalModelState {
 public:
  explicit IncrementalModelState(ModelProto& model)
      : graph_(*model.mutable_graph()),
        opset_imports_(GetOpsetImportsForInference(model)),
        ir_version_(model.ir_version()),
        schema_registry_(OpSchemaRegistry::Instance()),
        model_local_functions_map_(BuildLocalFunctionsMap(model)),
        graph_inference_context_(
            value_types_by_name_,
            opset_imports_,
            &symbol_table_,
            model_local_functions_map_,
            schema_registry_,
            &generated_shape_data_by_name_,
            ir_version_) {
    symbol_table_.addFromGraph(graph_);
    for (auto& vi : *graph_.mutable_value_info()) {
      UpdateValueInfo(vi);
      value_info_types_.emplace(vi.name(), &vi.type());
    }
    synced_value_infos_ = graph_.value_info_size();

    for (auto& vi : *graph_.mutable_input()) {
      UpdateValueInfo(vi);
      input_types_.emplace(vi.name(), &vi.type());
    }
    for (auto& vi : *graph_.mutable_output()) {
      UpdateValueInfo(vi);
      output_types_.emplace(vi.name(), &vi.type());
    }
    Sync();
  }

  void Sync() {
    // Sync newly appended value_info entries (e.g. propagated from inlined callees).
    const int total_vis = graph_.value_info_size();
    if (synced_value_infos_ < total_vis) {
      GraphProto scratch_symbols;
      for (int i = synced_value_infos_; i < total_vis; ++i) {
        auto& vi = *graph_.mutable_value_info(i);
        if (vi.has_type() && HasDimParam(vi.type())) {
          *scratch_symbols.add_value_info() = vi;
        }
        UpdateValueInfo(vi);
        value_info_types_.emplace(vi.name(), &vi.type());
      }
      if (scratch_symbols.value_info_size() > 0) {
        symbol_table_.addFromGraph(scratch_symbols);
      }
      synced_value_infos_ = total_vis;
    }

    // Sync newly appended dense initializers (e.g. added by version conversion).
    const int total_inits = graph_.initializer_size();
    for (int i = synced_initializers_; i < total_inits; ++i) {
      const auto& tp = graph_.initializer(i);
      TypeProto initializer_type;
      auto* tensor_type = initializer_type.mutable_tensor_type();
      tensor_type->set_elem_type(tp.data_type());
      auto* shape = tensor_type->mutable_shape();
      for (int d = 0; d < tp.dims_size(); ++d) {
        shape->add_dim()->set_dim_value(tp.dims(d));
      }
      ProcessInitializer(tp.name(), tp, initializer_type, input_data_by_name_);
    }
    synced_initializers_ = total_inits;

    // Sync newly appended sparse initializers.
    const int total_sparse_inits = graph_.sparse_initializer_size();
    for (int i = synced_sparse_initializers_; i < total_sparse_inits; ++i) {
      const auto& tp = graph_.sparse_initializer(i);
      TypeProto initializer_type;
      auto* sparse_type = initializer_type.mutable_sparse_tensor_type();
      sparse_type->set_elem_type(tp.values().data_type());
      auto* shape = sparse_type->mutable_shape();
      for (int d = 0; d < tp.dims_size(); ++d) {
        shape->add_dim()->set_dim_value(tp.dims(d));
      }
      ProcessInitializer(tp.values().name(), tp, initializer_type, input_sparse_data_by_name_);
    }
    synced_sparse_initializers_ = total_sparse_inits;

    // Register any pre-existing symbols in newly appended subgraphs before
    // inferring nodes in this batch, matching InferShapes' graph traversal order.
    const int total_nodes = graph_.node_size();
    for (int i = synced_nodes_; i < total_nodes; ++i) {
      for (const auto& attr : graph_.node(i).attribute()) {
        if (attr.has_g()) {
          shape_inference::TraverseGraphsToAddExistingSymbols(attr.g(), symbol_table_);
        }
      }
    }

    // Infer shapes and track constants only for newly appended finalized nodes.
    for (int i = synced_nodes_; i < total_nodes; ++i) {
      auto& node = *graph_.mutable_node(i);
      if (IsOnnxDomain(node.domain()) && node.op_type() == "Constant" && !node.output().empty()) {
        constant_nodes_[node.output(0)] = &node;
      }
      ProcessNode(node);
    }
    synced_nodes_ = total_nodes;
    synced_value_infos_ = graph_.value_info_size();
  }

  const TypeProto& GetType(const std::string& var) const {
    if (auto it = value_info_types_.find(var); it != value_info_types_.end()) {
      return *it->second;
    }
    if (auto it = input_types_.find(var); it != input_types_.end()) {
      return *it->second;
    }
    if (auto it = output_types_.find(var); it != output_types_.end()) {
      return *it->second;
    }
    ONNX_ASSERTM(false, "Type unknown for ", var)
  }

  const NodeProto* FindConstantNode(const std::string& var) const {
    auto it = constant_nodes_.find(var);
    return it != constant_nodes_.end() ? it->second : nullptr;
  }

 private:
  static shape_inference::ModelLocalFunctionsMap BuildLocalFunctionsMap(const ModelProto& model) {
    shape_inference::ModelLocalFunctionsMap map;
    for (const auto& function_proto : model.functions()) {
      static_cast<void>(GetOpsetImportsForInference(function_proto));
      map.emplace(GetFunctionIdentifier(function_proto), &function_proto);
    }
    return map;
  }

  void UpdateValueInfo(ValueInfoProto& value_info) {
    if (value_info.has_type() && value_info.type().value_case() != TypeProto::ValueCase::VALUE_NOT_SET) {
      value_types_by_name_[value_info.name()] = value_info.mutable_type();
    } else {
      undefined_value_types_by_name_[value_info.name()] = value_info.mutable_type();
    }
  }

  void UpdateType(const std::string& name, TypeProto* inferred_type) {
    if (inferred_type->value_case() == TypeProto::ValueCase::VALUE_NOT_SET) {
      return;
    }
    shape_inference::MaterializeSymbolicShape(inferred_type, symbol_table_);

    auto iter = value_types_by_name_.find(name);
    if (iter != value_types_by_name_.end()) {
      shape_inference::mergeShapesAndTypes(*inferred_type, iter->second);
    } else {
      auto* p = graph_.add_value_info();
      p->set_name(name);
      *p->mutable_type() = *inferred_type;
      TypeProto* added_type = p->mutable_type();
      value_types_by_name_[name] = added_type;
      value_info_types_.emplace(name, added_type);
      auto undef_iter = undefined_value_types_by_name_.find(name);
      if (undef_iter != undefined_value_types_by_name_.end()) {
        *undef_iter->second = *inferred_type;
      }
    }
  }

  template <typename T>
  void AddTemporaryConstant(const std::string& name, const T& vec, bool scalar = false) {
    auto tensor = ToTensor(vec);
    if (!scalar) {
      tensor.add_dims(vec.size());
    }
    auto [it, _] = input_data_by_name_holder_.insert_or_assign(name, std::move(tensor));
    input_data_by_name_[name] = &it->second;
  }

  void ProcessConstant(const NodeProto& n) {
    if (IsOnnxDomain(n.domain()) && n.op_type() == "Constant" && n.output().size() == 1) {
      const std::string& output_name = n.output(0);
      for (const auto& attr : n.attribute()) {
        if (attr.name() == "value") {
          if (attr.type() == AttributeProto::TENSOR && attr.has_t()) {
            input_data_by_name_[output_name] = &attr.t();
          } else if (attr.type() == AttributeProto::SPARSE_TENSOR && attr.has_sparse_tensor()) {
            input_sparse_data_by_name_[output_name] = &attr.sparse_tensor();
          }
        } else {
          switch (attr.type()) {
            case AttributeProto::INTS: {
              std::vector<int64_t> ints{attr.ints().begin(), attr.ints().end()};
              AddTemporaryConstant(output_name, ints);
              break;
            }
            case AttributeProto::INT: {
              std::vector<int64_t> ints({attr.i()});
              AddTemporaryConstant(output_name, ints, true);
              break;
            }
            case AttributeProto::FLOATS: {
              std::vector<float> floats{attr.floats().begin(), attr.floats().end()};
              AddTemporaryConstant(output_name, floats);
              break;
            }
            case AttributeProto::FLOAT: {
              std::vector<float> floats({attr.f()});
              AddTemporaryConstant(output_name, floats, true);
              break;
            }
            default:
              break;
          }
        }
      }
    }
  }

  template <typename T>
  void ProcessInitializer(
      const std::string& name,
      const T& tensor_value,
      TypeProto& initializer_type,
      std::unordered_map<std::string, const T*>& map) {
    map[name] = &tensor_value;
    auto iter = value_types_by_name_.find(name);
    if (iter != value_types_by_name_.end()) {
      shape_inference::checkShapesAndTypes(initializer_type, *iter->second);
    } else if (ir_version_ >= 4) {
      initializer_type_list_.push_back(std::move(initializer_type));
      value_types_by_name_[name] = &initializer_type_list_.back();
    }
  }

  void ProcessNode(NodeProto& n) {
    auto dit = opset_imports_.find(n.domain());
    if (dit == opset_imports_.end()) {
      if (n.domain() == ONNX_DOMAIN) {
        dit = opset_imports_.find(AI_ONNX_DOMAIN);
      }
      if (dit == opset_imports_.end()) {
        fail_type_inference(
            "Cannot infer type and shape for node name ",
            n.name(),
            ". No opset import for domain ",
            n.domain(),
            " optype ",
            n.op_type());
      }
    }
    const auto* const schema = schema_registry_->GetSchema(n.op_type(), dit->second, n.domain());
    shape_inference::InferenceContextImpl ctx(
        n,
        value_types_by_name_,
        input_data_by_name_,
        input_sparse_data_by_name_,
        options_,
        &generated_shape_data_by_name_,
        &graph_inference_context_);

    ONNX_TRY {
      if (schema != nullptr) {
        if (schema->has_type_and_shape_inference_function()) {
          schema->GetTypeAndShapeInferenceFunction()(ctx);
        } else if (schema->HasFunction()) {
          shape_inference::DataValueMap callee_values;
          shape_inference::InferShapeForFunctionNode(
              *schema->GetFunction(),
              schema_registry_,
              ctx,
              options_,
              model_local_functions_map_,
              &symbol_table_,
              &callee_values);
        }
      } else if (!model_local_functions_map_.empty()) {
        auto iter = model_local_functions_map_.find(GetFunctionIdentifier(n));
        if (iter != model_local_functions_map_.end()) {
          shape_inference::DataValueMap callee_values;
          shape_inference::InferShapeForFunctionNode(
              *iter->second,
              schema_registry_,
              ctx,
              options_,
              model_local_functions_map_,
              &symbol_table_,
              &callee_values);
        } else {
          return;
        }
      } else {
        return;
      }
      for (int i = 0; i < n.output_size(); ++i) {
        if (!n.output(i).empty()) {
          UpdateType(n.output(i), ctx.getOutputType(i));
        }
      }
      ProcessConstant(n);
    }
    ONNX_CATCH(const ONNX_NAMESPACE::InferenceError&) {
      // options_.error_mode == 0 matches InferShapes(model) default behavior.
    }
    ONNX_CATCH(const std::runtime_error& err) {
      ONNX_HANDLE_EXCEPTION([&]() { fail_shape_inference(shape_inference::GetErrorWithNodeInfo(n, err)); });
    }
  }

  GraphProto& graph_;
  std::unordered_map<std::string, int> opset_imports_;
  int64_t ir_version_;
  const ISchemaRegistry* schema_registry_;
  ShapeInferenceOptions options_{};
  shape_inference::SymbolTableImpl symbol_table_;
  shape_inference::ModelLocalFunctionsMap model_local_functions_map_;
  shape_inference::DataValueMap generated_shape_data_by_name_;
  std::unordered_map<std::string, TypeProto*> value_types_by_name_;
  std::unordered_map<std::string, TypeProto*> undefined_value_types_by_name_;
  std::unordered_map<std::string, const TypeProto*> value_info_types_;
  std::unordered_map<std::string, const TypeProto*> input_types_;
  std::unordered_map<std::string, const TypeProto*> output_types_;
  std::unordered_map<std::string, const TensorProto*> input_data_by_name_;
  std::unordered_map<std::string, TensorProto> input_data_by_name_holder_;
  std::unordered_map<std::string, const SparseTensorProto*> input_sparse_data_by_name_;
  std::list<TypeProto> initializer_type_list_;
  std::unordered_map<std::string, const NodeProto*> constant_nodes_;
  shape_inference::GraphInferenceContext graph_inference_context_;
  int synced_value_infos_ = 0;
  int synced_initializers_ = 0;
  int synced_sparse_initializers_ = 0;
  int synced_nodes_ = 0;
};

void ConvertVersion(
    ModelProto& model,
    IncrementalModelState& model_state,
    const NodeProto& call_node,
    FunctionProto& function,
    int target_version) {
  model_state.Sync();

  ModelProto function_as_model;
  function_as_model.set_ir_version(model.ir_version());
  *function_as_model.mutable_opset_import() = function.opset_import();

  GraphProto& graph = *function_as_model.mutable_graph();
  // The graph's inputs are all the variables used in the call_node.
  auto used_vars = GetUsedVars(call_node);

  RepeatedNodeProto& function_nodes = *function.mutable_node();
  RepeatedNodeProto& nodes = *graph.mutable_node();
  nodes.Reserve(static_cast<int>(function_nodes.size() + used_vars.size()));

  auto* inputs = graph.mutable_input();
  for (const auto& var : used_vars) {
    auto* new_input = inputs->Add();
    new_input->set_name(var);
    *new_input->mutable_type() = model_state.GetType(var);
    // Create a copy of constants used by the call_node.
    // We do not handle initializers-as-constants for now.
    if (const NodeProto* const_node = model_state.FindConstantNode(var); const_node != nullptr) {
      *nodes.Add() = *const_node;
    }
  }

  // outputs: from call_node node outputs
  auto* outputs = graph.mutable_output();
  for (const auto& var : call_node.output()) {
    if (!var.empty()) {
      auto* new_output = outputs->Add();
      new_output->set_name(var);
      *new_output->mutable_type() = model_state.GetType(var);
    }
  }

  for (auto& function_node : function_nodes)
    *nodes.Add() = std::move(function_node);
  function_nodes.Clear();

  auto converted = ONNX_NAMESPACE::version_conversion::ConvertVersion(function_as_model, target_version);

  function_nodes.Swap(converted.mutable_graph()->mutable_node());

  // Append new initializers to main graph initializers
  for (const auto& added_initializer : converted.graph().initializer())
    *model.mutable_graph()->mutable_initializer()->Add() = added_initializer;
  for (const auto& added_initializer : converted.graph().sparse_initializer())
    *model.mutable_graph()->mutable_sparse_initializer()->Add() = added_initializer;
}

class HashFunctionIdSet : public FunctionIdSet {
 public:
  HashFunctionIdSet(FunctionIdVector&& function_ids, bool invert) : invert_(invert) {
    for (auto& id : function_ids) {
      function_ids_[std::move(id.first)].insert(std::move(id.second));
    }
  }

  bool Contains(const std::string& function_domain, const std::string& function_name) const override {
    bool found = false;
    if (auto it = function_ids_.find(function_domain); it != function_ids_.end()) {
      found = it->second.contains(function_name);
    }
    return invert_ ? !found : found;
  }

 private:
  std::unordered_map<std::string, std::unordered_set<std::string>> function_ids_;
  bool invert_;
};

constexpr int64_t kNoConversion = -1;
using FunctionMap = std::unordered_map<FunctionImplId, std::pair<const FunctionProto*, int64_t>>;

using NodeList = google::protobuf::RepeatedPtrField<NodeProto>;

void AddSchemaDefaultAttributes(NodeProto& node, const OpSchema& schema) {
  for (const auto& [name, attr] : schema.attributes()) {
    if (attr.default_value.type() == AttributeProto::UNDEFINED) {
      continue;
    }
    const auto& attributes = node.attribute();
    if (std::none_of(
            attributes.begin(), attributes.end(), [&](const AttributeProto& value) { return value.name() == name; })) {
      *node.add_attribute() = attr.default_value;
    }
  }
}

struct InlinerImpl {
  ModelProto& model;
  const FunctionIdSet& to_inline;
  const FunctionMap* function_map;
  const ISchemaRegistry* schema_registry = nullptr;
  NameGenerator name_generator;
  std::unordered_map<std::string, int64_t> domain_versions;
  std::unique_ptr<IncrementalModelState> model_state;
  int inline_count = 0;

  // Construct inliner for inlining call-sites inside main graph of a model.
  InlinerImpl(
      ModelProto& model_,
      const FunctionIdSet& to_inline_,
      const FunctionMap* function_map_,
      const ISchemaRegistry* schema_registry_)
      : model(model_),
        to_inline(to_inline_),
        function_map(function_map_),
        schema_registry(schema_registry_),
        name_generator(model_.graph()) {
    for (const auto& opset : model_.opset_import()) {
      domain_versions.emplace(opset.domain(), opset.version());
    }
  }

  ~InlinerImpl() = default;

  int64_t GetDomainVersion(const std::string& domain) const {
    auto it = domain_versions.find(domain);
    return it != domain_versions.end() ? it->second : 0;
  }

  IncrementalModelState& EnsureModelStateSynced() {
    if (model_state == nullptr) {
      model_state = std::make_unique<IncrementalModelState>(model);
    } else {
      model_state->Sync();
    }
    return *model_state;
  }

  bool GetCallee(NodeProto& node, FunctionProto& callee, int64_t& target_version) {
    const std::string& domain = node.domain();
    const std::string& function_name = node.op_type();
    if (!to_inline.Contains(domain, function_name)) {
      return false;
    }

    if (function_map != nullptr) {
      if (auto iter = this->function_map->find(GetCalleeId(node)); iter != this->function_map->end()) {
        const auto& [func_ptr, version] = iter->second;
        callee = *func_ptr;
        target_version = version;
        return true;
      }
    }
    if (schema_registry != nullptr) {
      const int domain_version = static_cast<int>(GetDomainVersion(domain));
      const auto* const op_schema = schema_registry->GetSchema(node.op_type(), domain_version, domain);

      if (op_schema == nullptr) {
        // If the schema is not found, we cannot inline the function.
        return false;
      }

      if (op_schema->HasFunction()) {
        const FunctionProto* function_ptr = op_schema->GetFunction(domain_version, false);
        if (function_ptr != nullptr) {
          callee = *function_ptr;
          AddSchemaDefaultAttributes(node, *op_schema);
          target_version = kNoConversion;
          return true;
        }
      }

      // Check if this node has a schema defined function proto.
      if (op_schema->HasContextDependentFunction()) {
        auto& state = EnsureModelStateSynced();
        std::vector<TypeProto> input_types;
        input_types.reserve(static_cast<size_t>(node.input_size()));
        for (const auto& input : node.input()) {
          if (input.empty()) {
            input_types.emplace_back();
          } else {
            input_types.emplace_back(state.GetType(input));
          }
        }
        ONNX_NAMESPACE::FunctionBodyBuildContextImpl function_body_ctx(node, input_types);
        target_version = kNoConversion;
        if (!op_schema->BuildContextDependentFunction(function_body_ctx, callee, domain_version)) {
          return false;
        }
        AddSchemaDefaultAttributes(node, *op_schema);
        return true;
      }
    }
    return false;
  }

  /** Shared utility function used for inlining into either a GraphProto or a FunctionProto.
   * @param nodes Mutable list of nodes (of function or graph)
   * @param value_infos Mutable list of value_infos (of function or graph)
   */
  void Process(NodeList& nodes, ValueInfoList& value_infos) {
    NodeList original_nodes;
    // Move all nodes into original_nodes
    original_nodes.Swap(&nodes);

    std::function<void(NodeProto & node)> append_node = [&](NodeProto& node) {
      FunctionProto callee;
      int64_t target_version = kNoConversion;
      if (GetCallee(node, callee, target_version)) {
        // Bind attribute parameters
        internal::AttributeBinder::BindAttributes(node, callee);

        // Rename variable names in callee
        InliningRenamer::Rename(node, callee, "__" + std::to_string(++this->inline_count), this->name_generator);
        if (target_version != kNoConversion) {
          ConvertVersion(model, EnsureModelStateSynced(), node, callee, static_cast<int>(target_version));
        }
        if (!callee.value_info().empty()) {
          std::unordered_set<std::string> actual_parameters;
          actual_parameters.reserve(static_cast<size_t>(node.input_size() + node.output_size()));
          for (const auto& x : node.input())
            actual_parameters.insert(x);
          for (const auto& x : node.output())
            actual_parameters.insert(x);
          // Append valueinfos of called function
          for (auto& callee_vi : *callee.mutable_value_info()) {
            if (!actual_parameters.contains(callee_vi.name())) {
              *value_infos.Add() = std::move(callee_vi);
            }
          }
        }
        // Append nodes of called function
        for (auto& callee_node : *callee.mutable_node())
          append_node(callee_node);
      } else {
        // Append node without inlining.
        for (auto& attr : *node.mutable_attribute()) {
          if (attr.has_g()) {
            ProcessGraph(*attr.mutable_g());
          }
          for (auto& g : *attr.mutable_graphs()) {
            ProcessGraph(g);
          }
        }

        *nodes.Add() = std::move(node);
      }
    };
    for (auto& node : original_nodes) {
      append_node(node);
    }
  }

  /** Utility function used for inlining into a GraphProto.
   * @param graph Mutable graph
   */
  void ProcessGraph(GraphProto& graph) {
    auto* nodes = graph.mutable_node();
    auto* value_infos = graph.mutable_value_info();
    Process(*nodes, *value_infos);
  }

  /** Utility function used for inlining into a FunctionProto.
   * @param function Mutable function
   */
  void ProcessFunction(FunctionProto& function) {
    auto* nodes = function.mutable_node();
    auto* value_infos = function.mutable_value_info();
    Process(*nodes, *value_infos);
  }

  // Erase every model-local function whose id appears in `inlined`.
  static void RemoveInlinedFunctions(ModelProto& model, const FunctionMap& inlined) {
    auto* local_functions = model.mutable_functions();
    int write = 0;
    const int count = local_functions->size();
    for (int read = 0; read < count; ++read) {
      if (!inlined.contains(GetFunctionImplId(local_functions->Get(read)))) {
        if (write != read) {
          local_functions->SwapElements(write, read);
        }
        ++write;
      }
    }
    if (write < count) {
      local_functions->DeleteSubrange(write, count - write);
    }
  }

  static void InlineLocalFunctions(ModelProto& model, bool convert_version) {
    checker::check_function_call_cycles(model);
    FunctionIdVector empty_set;
    HashFunctionIdSet all_functions(std::move(empty_set), true);
    OpsetMap model_imports(model);
    FunctionMap map;

    // For every function, we check if there is a mismatch between the opset versions
    // required for the function and the model. If there is no mismatch, we can inline
    // this function. If there is a mismatch only for the standard ONNX domain, we
    // can inline after version-conversion (if the version-conversion is successful).
    // Otherwise, we cannot inline, since currently version-conversion supports only
    // standard ONNX domain.

    for (const auto& function : model.functions()) {
      auto mismatches = model_imports.Mismatches(function);
      auto iter = mismatches.find(ONNX_DOMAIN);
      int64_t target_onnx_version = kNoConversion;
      if (convert_version && (iter != mismatches.end())) {
        target_onnx_version = iter->second;
        mismatches.erase(iter);
      }
      if (mismatches.empty()) {
        map[GetFunctionImplId(function)] = std::pair<const FunctionProto*, int64_t>(&function, target_onnx_version);
      }
    }

    InlinerImpl inliner(model, all_functions, &map, nullptr);
    inliner.ProcessGraph(*model.mutable_graph());

    // Remove the model-local functions we inlined. Functions with a mismatched opset
    // version are not in `map`, so they are left for other handling (eg. a version-adapter).
    RemoveInlinedFunctions(model, map);
  }

  static void
  InlineSelectedFunctions(ModelProto& model, const FunctionIdSet& to_inline, const ISchemaRegistry* schema_registry) {
    checker::check_function_call_cycles(model);
    OpsetMap model_imports(model);
    FunctionMap map;
    std::vector<FunctionProto*> non_inlined_functions;

    // If there is any mismatch between the opset versions required for any of the
    // functions and the model, the inliner will fail.

    for (auto& function : *model.mutable_functions()) {
      if (!model_imports.Add(function))
        ONNX_THROW("Model has functions with incompatible opset versions.");
      if (to_inline.Contains(function.domain(), function.name())) {
        map[GetFunctionImplId(function)] = std::pair<const FunctionProto*, int64_t>(&function, kNoConversion);
      } else {
        non_inlined_functions.push_back(&function);
      }
    }

    InlinerImpl inliner(model, to_inline, &map, schema_registry);
    inliner.ProcessGraph(*model.mutable_graph());

    for (auto* function_ptr : non_inlined_functions) {
      inliner.ProcessFunction(*function_ptr);
    }

    // Remove all inlined model-local functions.
    RemoveInlinedFunctions(model, map);
  }

  static void InlineSelectedLocalFunctions(ModelProto& model, const FunctionIdSet& to_inline) {
    InlineSelectedFunctions(model, to_inline, nullptr);
  }
};

} // namespace

// Public API implementation:

std::unique_ptr<FunctionIdSet> ONNX_NAMESPACE::inliner::FunctionIdSet::Create(
    FunctionIdVector&& function_ids,
    bool invert) {
  return std::make_unique<HashFunctionIdSet>(std::move(function_ids), invert);
}

void InlineLocalFunctions(ModelProto& model, bool convert_version) {
  InlinerImpl::InlineLocalFunctions(model, convert_version);
}

void InlineSelectedLocalFunctions(ModelProto& model, const FunctionIdSet& to_inline) {
  InlinerImpl::InlineSelectedLocalFunctions(model, to_inline);
}

void InlineSelectedFunctions(ModelProto& model, const FunctionIdSet& to_inline) {
  InlineSelectedLocalFunctions(model, to_inline);
}

void InlineSelectedFunctions(
    ModelProto& model,
    const FunctionIdSet& to_inline,
    const ISchemaRegistry* schema_registry) {
  if (schema_registry == nullptr) {
    schema_registry = OpSchemaRegistry::Instance();
  }
  InlinerImpl::InlineSelectedFunctions(model, to_inline, schema_registry);
}

// Implementation of the Renamer class using InliningRenamer directly
class Renamer::Impl {
 private:
  NameGenerator generator_;
  InliningRenamer renamer_;

 public:
  Impl(const std::string& prefix, const GraphProto& graph) : generator_(graph), renamer_("__" + prefix, generator_) {}

  Impl(const std::string& prefix, const FunctionProto& function)
      : generator_(function), renamer_("__" + prefix, generator_) {}

  InliningRenamer& GetRenamer() {
    return renamer_;
  }

  void BindName(const std::string& formal_name, const std::string& actual_name) {
    renamer_.BindFormalToActual(formal_name, actual_name);
  }

  void RenameNode(NodeProto& node) {
    renamer_.VisitNode(node);
  }
};

Renamer::Renamer(const std::string& prefix, const GraphProto& graph) : pImpl_(std::make_unique<Impl>(prefix, graph)) {}

Renamer::Renamer(const std::string& prefix, const FunctionProto& function)
    : pImpl_(std::make_unique<Impl>(prefix, function)) {}

Renamer::~Renamer() = default;

void Renamer::BindName(const std::string& formal_name, const std::string& actual_name) {
  pImpl_->BindName(formal_name, actual_name);
}

void Renamer::RenameNode(NodeProto& node) {
  pImpl_->RenameNode(node);
}

std::string Renamer::BindToUniqueName(const std::string& original_name) {
  return pImpl_->GetRenamer().BindToUniqueName(original_name);
}

} // namespace ONNX_NAMESPACE::inliner
