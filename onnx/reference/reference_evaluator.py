# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003 - keep run() annotations resolvable at runtime
from io import BytesIO
from typing import Any

import numpy as np

import onnx
import onnx.model_container
from onnx.onnx_pb import (
    FunctionProto,
    GraphProto,
    ModelProto,
    NodeProto,
    TensorProto,
    TypeProto,
)
from onnx.reference import op_run
from onnx.reference.shape_annotation_checker import (
    SymbolBindings,
    check_value_against_type,
)


def _called_functions(nodes: Sequence[NodeProto]) -> set[tuple[str, str]]:
    """Returns the (domain, op_type) of every node, including nodes in subgraphs."""
    called: set[tuple[str, str]] = set()
    stack = list(nodes)
    while stack:
        node = stack.pop()
        called.add((node.domain, node.op_type))
        for att in node.attribute:
            if att.HasField("g"):
                stack.extend(att.g.node)
            for g in att.graphs:
                stack.extend(g.node)
    return called


def _callees_first(
    functions: Sequence[ReferenceEvaluator | FunctionProto],
) -> list[ReferenceEvaluator | FunctionProto]:
    """Orders functions so that a function comes after the local functions it calls.

    The list of model-local functions is not required to be ordered, but a
    function can only be loaded once the functions it calls are known. The
    original order is kept whenever possible, and functions involved in a
    cycle (invalid) are appended in their original order.
    """

    def _key(f: ReferenceEvaluator | FunctionProto) -> tuple[str, str]:
        proto = f if isinstance(f, FunctionProto) else f.proto_
        return proto.domain, proto.name

    keys = {_key(f) for f in functions}
    pending = list(functions)
    ordered: list[ReferenceEvaluator | FunctionProto] = []
    loaded: set[tuple[str, str]] = set()
    while pending:
        remaining: list[ReferenceEvaluator | FunctionProto] = []
        for f in pending:
            if isinstance(f, FunctionProto):
                needed = (_called_functions(f.node) & keys) - {_key(f)}
                if not needed <= loaded:
                    remaining.append(f)
                    continue
            loaded.add(_key(f))
            ordered.append(f)
        if len(remaining) == len(pending):
            ordered.extend(remaining)
            break
        pending = remaining
    return ordered


class ReferenceEvaluator:
    r"""Computes the outputs of an ONNX proto (`ModelProto`, `FunctionProto`, `GraphProto`, `NodeProto`).

    This is a pure python implementation of ONNX specifications.
    Mismatches may remain between the official specifications and the implementation here.
    In the case of such a mismatch, the official spec overrides this implementation.

    Args:
        proto: :class:`onnx.ModelProto`, :class:`onnx.GraphProto`,
            :class:`onnx.FunctionProto`, :class:`onnx.NodeProto`,
            filename or bytes
        verbose: display intermediate results on the standard output
            during the execution
        opsets: if *proto* is an instance of *GraphProto*, opsets must
            be defined by a dictionary of
        functions: known onnx functions
        new_ops: this runtime can be used to test the implementations of
            new operators, *new_ops* is a list of classes derived from
            :class:`OpRun <onnx.reference.op_run.OpRun>`, every class
            must define the static attribute `domain`, there may be
            multiple implementations for the same operator, the first
            one in the list is used. Overrides also apply recursively
            inside schema-defined functions.
        check_shape_annotations: if True, every input and computed value is
            checked, as it becomes available, against its declared static
            shape annotation (see `docs/ShapeAnnotationSemantics.md
            <https://github.com/onnx/onnx/blob/main/docs/ShapeAnnotationSemantics.md>`_).
            A :class:`ShapeAnnotationError
            <onnx.reference.shape_annotation_checker.ShapeAnnotationError>`
            is raised on the first violation. This only supports today's
            single, global namespace of symbolic dimension names, and only
            validates tensor-typed values; it defaults to False, since it
            is a diagnostic capability and not part of default execution.

    The class maps every node to its associated implementation.
    When a subgraph of a function is met,
    it uses this class to execute the subgraph or the function.
    Next example shows how to run `ReferenceEvaluator` with an onnx model
    stored in file `model.onnx`.

    ::

        import numpy as np
        from onnx.reference import ReferenceEvaluator

        X = np.array(...)
        sess = ReferenceEvaluator("model.onnx")
        results = sess.run(None, {"X": X})
        print(results[0])  # display the first result

    Parameter *verbose* may be used to show intermediate results.

    ::

        import numpy as np
        from onnx.reference import ReferenceEvaluator

        X = np.array(...)
        sess = ReferenceEvaluator("model.onnx", verbose=1)
        results = sess.run(None, {"X": X})
        print(results[0])  # display the first result

    The class can use any implementation available in folder
    `ops <https://github.com/onnx/onnx/tree/main/onnx/reference/ops>`_.
    Adding an implementation requires two changes. The first one is
    the implementation itself. Any existing node can be used as a template.
    The second is one line in file `_op_list.py
    <https://github.com/onnx/onnx/tree/main/onnx/reference/ops/_op_list.py>`_
    to import the file and let the reference evaluator know it exists.

    This class can also be used to test an implementation of
    a custom operator. Let's assume this new operator
    is `InvAlpha` from domain `custom`. The implementation
    must take place in a class inheriting from
    :class:`OpRun <onnx.reference.op_run.OpRun>`.
    It must also define attribute `op_domain`.
    Here is an example which computes :math:`\\frac{1}{X + \\alpha}`.

    .. exec_code::

        from onnx.reference.op_run import OpRun

        class InvAlpha(OpRun):

            op_domain = "custom"

            def _run(self, x, alpha=None):
                # None must be the default value, it is automatically
                # replaced by class OpRun with either the default value
                # specified in the NodeProto or an attribute value defined
                # in a `FunctionProto`.
                return (1 / (x + alpha),)

    `alpha` is an attribute. It can be defined by the onnx node or
    be defined by the function using this node. It is safe to assume
    that attributes are known at the same time as the input.
    Class `ReferenceEvaluator` must know about this new implementation
    and this can be done by specified argument *new_ops*.

    ::

        sess = ReferenceEvaluator(onnx_model, new_ops=[InvAlpha])
        got = sess.run(None, {"X": x})[0]

    A specific node can be simply evaluated.

    .. exec_code::

        import numpy as np
        from onnx.reference.ops._op_list import Celu

        x = np.array([[0, 1], [-1, 2]], dtype=np.float32)
        y = Celu.eval(x, alpha=0.5)
        print(y)

    This can also be expressed as:

    .. exec_code::

        import numpy as np
        from onnx.reference.ops import load_op

        Celu = load_op("", "Celu")  # domain is ""
        x = np.array([[0, 1], [-1, 2]], dtype=np.float32)
        y = Celu.eval(x, alpha=0.5)
        print(y)

    It is possible to overwrite an existing operator.
    The class name must be the same. The domain does not have
    to be specified for the default domain. However, by default,
    class `OpRun` will load the most recent for this operator.
    It can be explicitly specified by adding static attribute
    `op_schema` of type :class:`OpSchema
    <onnx.onnx_cpp2py_export.defs.OpSchema>`.

    ::

        from onnx.reference.op_run.op_conv import Conv as _Conv

        class Conv(_Conv):

            op_schema = instance_of_OpSchema()

            def _run(self, ...):
                ...

        An operator may be different in a later opset. In that case,
        a new implementation needs to be registered. `Pad_11`, `Pad_18`.
        `Pad_11` is the implementation chose for opset in [11, 17].
        `Pad_18` is selected for any greater opset. Both classes must be
        imported into file `_op_list.py` to register their existence to the
        runtime.

        An operator may have a reference implementation such as `CastLike`
        and still be defined as a function. By default, the reference implementation
        is used. This behavior can be changed by adding a class to the list
        of overwritten operators. It must inherit from :class:`OpRunExpand`.

        ::

            from onnx.reference.op_run import OpRunExpand

            class CastLike(OpRunExpand):
                op_domain = ""

            ref = ReferenceEvaluator(model, new_ops=[CastLike])
            # ...

            This mechanism is used in unit test to check the function
            implementation a schema may define.
    """

    def __init__(
        self,
        proto: Any,
        opsets: dict[str, int] | None = None,
        functions: list[ReferenceEvaluator | FunctionProto] | None = None,
        verbose: int = 0,
        new_ops: list[type[op_run.OpRun]] | None = None,
        check_shape_annotations: bool = False,
    ) -> None:
        self.check_shape_annotations_ = check_shape_annotations
        self.output_types_ = None
        self.input_types_ = None

        if isinstance(proto, onnx.model_container.ModelContainer):
            self.container_: onnx.model_container.ModelContainer | None = proto
            proto = self.container_.model_proto
        else:
            self.container_ = None

        if isinstance(proto, str):
            with open(proto, "rb") as model_file:
                proto = onnx.load(model_file)
        elif isinstance(proto, bytes):
            proto = onnx.load(BytesIO(proto))
        self.proto_ = proto
        self.functions_: dict[tuple[str, str], ReferenceEvaluator] = {}
        self.attributes_: list[str] = []
        self.onnx_graph_: GraphProto | None
        self.all_types_: dict[str, TypeProto] | None
        if isinstance(proto, ModelProto):
            self.onnx_graph_ = proto.graph
            self.opsets_ = {d.domain: d.version for d in proto.opset_import}
            if opsets is not None:
                raise ValueError("opsets must be None if proto is ModelProto.")
            if functions is not None:
                raise ValueError("functions must be None if proto is ModelProto.")
            functions = proto.functions  # type: ignore[assignment]
        elif isinstance(proto, GraphProto):
            self.onnx_graph_ = proto
            if not isinstance(opsets, dict):
                raise TypeError("opsets must be a dictionary if proto is GraphProto.")
            self.opsets_ = opsets
        elif isinstance(proto, FunctionProto):
            self.onnx_graph_ = None
            self.opsets_ = {d.domain: d.version for d in proto.opset_import}
            if opsets is not None:
                raise ValueError("opsets must be None if proto is FunctionProto.")
            self.attributes_ = list(proto.attribute)
        elif isinstance(proto, NodeProto):
            self.onnx_graph_ = None
            self.opsets_ = {
                proto.domain: 1
                if proto.domain != ""
                else onnx.defs.onnx_opset_version()
            }
        else:
            raise TypeError(f"Unexpected type {type(proto)} for proto.")
        if self.onnx_graph_:
            self.input_names_ = [i.name for i in self.onnx_graph_.input]
            self.input_types_ = [i.type for i in self.onnx_graph_.input]
            self.output_names_ = [o.name for o in self.onnx_graph_.output]
            self.output_types_ = [i.type for i in self.onnx_graph_.output]
            self.inits_ = list(self.onnx_graph_.initializer) + list(
                self.onnx_graph_.sparse_initializer
            )
            self.nodes_ = self.onnx_graph_.node
            all_types = {i.name: i.type for i in self.onnx_graph_.input}
            if hasattr(self.proto_, "value_info"):
                for shape_type in self.proto_.value_info:
                    all_types[shape_type.name] = shape_type.type
            self.all_types_ = all_types
        else:
            self.input_names_ = list(proto.input)
            self.output_names_ = list(proto.output)
            self.inits_ = []
            if isinstance(proto, NodeProto):
                self.nodes_ = [proto]  # type: ignore[assignment]
            else:
                self.nodes_ = proto.node
        if functions is not None:
            for f in _callees_first(functions):
                if isinstance(f, FunctionProto):
                    self.functions_[f.domain, f.name] = self.__class__(
                        f, verbose=verbose, functions=list(self.functions_.values())
                    )
                elif isinstance(f, ReferenceEvaluator):
                    onx = f.proto_
                    self.functions_[onx.domain, onx.name] = f
                else:
                    raise TypeError(f"Unexpected type {type(f)!r} for a function.")
        self.verbose = verbose
        self.new_ops_: dict[tuple[str, str], type[op_run.OpRun]] = {}
        if new_ops is not None:
            for cl in new_ops:
                if not hasattr(cl, "op_domain"):
                    raise AttributeError(
                        f"Class {cl} must define attribute 'op_domain'."
                    )
                if not issubclass(cl, op_run.OpRun):
                    raise TypeError(f"Class {cl} must inherit from OpRun (in new_ops).")
                key = cl.op_domain, cl.__name__
                if key in self.new_ops_:
                    # Already an implementation, the first one is used.
                    continue
                self.new_ops_[key] = cl
        self._init()

    def retrieve_external_data(self, initializer: TensorProto) -> np.ndarray:
        """Returns a tensor saved as external."""
        info = onnx.external_data_helper.ExternalDataInfo(initializer)
        location = info.location
        if self.container_ and self.container_.is_in_memory_external_initializer(
            location
        ):
            # It comes from a large container.
            return self.container_[location]
        # Otherwise, the data is on disk.
        if self.container_ is not None:
            raise RuntimeError(
                "ReferenceEvaluator assumes a LargeContainer was loaded with its external tensor."
            )
        raise RuntimeError(
            "An instance of LargeContainer should be created before using ReferenceEvaluator."
        )

    def _log_arg(self, a: Any) -> Any:  # noqa: PLR0911
        if isinstance(a, (str, int, float)):
            return a
        if isinstance(a, np.ndarray):
            if self.verbose < 4:  # noqa: PLR2004
                if a.size == 0:
                    return f"{a.dtype}:{a.shape} (empty)"
                return f"{a.dtype}:{a.shape} in [{a.min()}, {a.max()}]"
            elements = a.ravel().tolist()
            if len(elements) > 5:  # noqa: PLR2004
                elements = elements[:5]
                return f"{a.dtype}:{a.shape}:{','.join(map(str, elements))}..."
            return f"{a.dtype}:{a.shape}:{elements}"
        if hasattr(a, "append"):
            return ", ".join(str(self._log_arg(item)) for item in a)
        return a

    def _log(self, level: int, pattern: str, *args: list[Any]) -> None:
        if level < self.verbose:
            new_args = [self._log_arg(a) for a in args]
            print(pattern % tuple(new_args))  # noqa: T201

    @property
    def input_names(self) -> list[str]:
        """Returns the input names."""
        return self.input_names_

    @property
    def input_types(self) -> list[TypeProto] | None:
        """Returns the input types if any specified."""
        return self.input_types_

    @property
    def output_names(self) -> list[str]:
        """Returns the output names."""
        return self.output_names_

    @property
    def output_types(self) -> list[TypeProto] | None:
        """Returns the output types."""
        return self.output_types_

    @property
    def opsets(self) -> dict[str, int]:
        """Returns the opsets."""
        return self.opsets_

    @property
    def has_linked_attribute(self) -> bool:
        """Checks if the graph has a linked attribute (= an attribute whose value is defined
        by a function attribute.
        """
        return any(node.has_linked_attribute for node in self.rt_nodes_)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({', '.join(self.input_names)}) -> {', '.join(self.output_names)}"

    def get_result_types(self, name: str, exc: bool = True) -> Any:
        if self.all_types_ is None:
            raise RuntimeError(
                f"Unable to return type for name {name!r}. Run shape_inference first."
            )
        if name not in self.all_types_:
            if exc:
                raise RuntimeError(
                    f"Unable to return type for name {name!r}, it was not found in {sorted(self.all_types_)}."
                )
            return None
        return self.all_types_[name]

    def _init(self) -> None:
        """Loads the implementation for every node in the graph."""
        self.rt_inits_ = {}
        self.rt_nodes_ = []
        for init in self.inits_:
            self.rt_inits_[init.name] = (
                self.retrieve_external_data(init)
                if onnx.external_data_helper.uses_external_data(init)
                else onnx.numpy_helper.to_array(init)
            )
        run_params = {
            "log": lambda pattern, *args: self._log(10, pattern, *args),
            "opsets": self.opsets,
            "verbose": self.verbose,
            "new_ops": self.new_ops_,
            "existing_functions": self.functions_.copy(),
            "evaluator_cls": self.__class__,
        }
        if self.onnx_graph_ is not None:
            all_types = {i.name: i.type for i in self.onnx_graph_.input}
            # Intermediate value annotations (`value_info`) live on the
            # graph itself (`graph.value_info`), not on the top-level
            # ModelProto, so look them up on `self.onnx_graph_`.
            for shape_type in self.onnx_graph_.value_info:
                all_types[shape_type.name] = shape_type.type
            for output in self.onnx_graph_.output:
                all_types[output.name] = output.type
            self.all_types_ = all_types
        elif isinstance(self.proto_, FunctionProto):
            # A FunctionProto's `input`/`output` are plain names with no
            # type of their own; any type/shape annotation for its
            # inputs, outputs, or intermediate values is instead recorded
            # in `value_info` (see the FunctionProto definition).
            self.all_types_ = {
                shape_type.name: shape_type.type
                for shape_type in self.proto_.value_info
            }
        else:
            self.all_types_ = None

        for node in self.nodes_:
            try:
                cl = self._load_impl(node)
            except op_run.RuntimeContextError:
                # Resolve context-dependent functions now if input types are known,
                # or defer construction until their inputs are available at runtime.
                if any(att.ref_attr_name for att in node.attribute):

                    def cl(*args, parent=self):
                        return op_run.OpFunctionContextDependant(*args, parent=parent)
                elif self.all_types_:
                    it = [self.get_result_types(i, exc=False) for i in node.input]
                    if None in it:
                        # One input does not exist. It must be done while executing the graph.
                        def cl(*args, parent=self):
                            return op_run.OpFunctionContextDependant(
                                *args, parent=parent
                            )
                    else:
                        cl = self._load_impl(node, it)
                else:

                    def cl(*args, parent=self):
                        return op_run.OpFunctionContextDependant(*args, parent=parent)

            try:
                inst = cl(node, run_params)
            except TypeError as e:
                raise TypeError(
                    f"Unable to instantiate class {cl!r} with "
                    f"run_params={run_params} and node={node}."
                ) from e
            self.rt_nodes_.append(inst)

    def _load_impl(  # noqa: PLR0911
        self, node: NodeProto, input_types: list[TypeProto] | None = None
    ) -> Any:
        """Loads the implementation for a specified runtime."""
        if node.domain not in self.opsets:
            raise RuntimeError(
                f"Domain {node.domain!r} (node type: {node.op_type!r}) "
                f"is not specified. Known opsets: {self.opsets!r}."
            )
        version = self.opsets[node.domain]
        key = node.domain, node.op_type
        expand = False
        if key in self.new_ops_:
            # This operator has a custom implementation.
            # This mechanism can be used to implement a custom onnx node
            # or to overwrite an existing one.
            cl = self.new_ops_[key]
            if not issubclass(cl, op_run.OpRunExpand):
                return cl
            # It must be replaced by its implementation defined in its schema.
            expand = True

        if node.domain == "":
            from onnx.reference.ops import load_op  # noqa: PLC0415

            def evaluator_cls(proto: FunctionProto) -> ReferenceEvaluator:
                return self.__class__(proto, new_ops=list(self.new_ops_.values()))

            try:
                return load_op(
                    node.domain,
                    node.op_type,
                    version,
                    expand=expand,
                    evaluator_cls=evaluator_cls,
                )
            except op_run.RuntimeContextError:
                if input_types is None:
                    raise
                return load_op(
                    node.domain,
                    node.op_type,
                    version,
                    node=node,
                    input_types=input_types,
                    expand=expand,
                    evaluator_cls=evaluator_cls,
                )

        if expand:
            raise NotImplementedError(
                f"Expanding an operator with its function definition "
                f"is only implemented for the main opset. Remove operator "
                f"{node.domain},{node.op_type} from the list of inlined operator."
            )
        if node.domain == "ai.onnx.preview":
            from onnx.reference.ops.aionnx_preview import (  # noqa: PLC0415
                load_op as load_op_pt,
            )

            return load_op_pt(node.domain, node.op_type, version)

        if node.domain == "ai.onnx.preview.training":
            from onnx.reference.ops.aionnx_preview_training import (  # noqa: PLC0415
                load_op as load_op_pt,
            )

            return load_op_pt(node.domain, node.op_type, version)

        if node.domain == "experimental":
            from onnx.reference.ops.experimental import (  # noqa: PLC0415
                load_op as load_op_exp,
            )

            return load_op_exp(node.domain, node.op_type, version)

        if node.domain == "ai.onnx.ml":
            from onnx.reference.ops.aionnxml import (  # noqa: PLC0415
                load_op as load_op_ml,
            )

            return load_op_ml(node.domain, node.op_type, version)

        # It has to be a function.
        if key in self.functions_:
            from onnx.reference.ops import load_op  # noqa: PLC0415

            impl = self.functions_[key]
            return load_op(
                node.domain,
                node.op_type,
                version,
                custom=impl,
                evaluator_cls=self.__class__,
            )
        raise NotImplementedError(
            f"Node type {node.op_type!r} from domain {node.domain!r} "
            f"is unknown, known functions: {sorted(self.functions_)}."
        )

    def run(
        self,
        output_names: Sequence[str] | None,
        feed_inputs: dict[str, Any],
        attributes: dict[str, Any] | None = None,
        intermediate: bool = False,
        check_shape_annotations: bool | None = None,
        _bindings: SymbolBindings | None = None,
    ) -> dict[str, Any] | list[Any]:
        """Executes the onnx model.

        Args:
            output_names: requested outputs by names, None for all
            feed_inputs: dictionary `{ input name: input value }`
            attributes: attributes value if the instance runs a
                FunctionProto
            intermediate: if True, the function returns all the results,
                final ones and intermediates one in a same dictionary,
                if False, only the final results are returned in a list
            check_shape_annotations: overrides, for this call only, the
                `check_shape_annotations` constructor argument; if None
                (the default), the constructor's setting is used
            _bindings: internal parameter used to propagate the active
                `SymbolBindings` instance into a nested evaluator run
                (subgraph body of If/Loop/Scan, or a function body), so
                that a symbolic dimension shared with the caller is
                checked against the same bindings (single global
                namespace, see docs/ShapeAnnotationSemantics.md). Not
                meant to be supplied directly by external callers.

        Returns:
            list of requested outputs if intermediate is False,
            named results in a dictionary otherwise
        """
        if output_names is None:
            output_names = self.output_names
        if isinstance(self.proto_, FunctionProto) and attributes is None:
            raise TypeError

        do_check_shapes = (
            self.check_shape_annotations_
            if check_shape_annotations is None
            else check_shape_annotations
        )
        # A fresh binding map is used for every top-level call to run: a
        # symbolic dimension name is existentially quantified once per
        # inference run (see docs/ShapeAnnotationSemantics.md). Nested
        # evaluator calls (subgraph/function bodies invoked while
        # executing this same top-level run) reuse the bindings passed
        # via `_bindings` instead, so that a symbolic dimension shared
        # across scopes is checked consistently.
        bindings: SymbolBindings | None
        if _bindings is not None:
            bindings = _bindings
        else:
            bindings = SymbolBindings() if do_check_shapes else None

        # step 1: inputs and initializers
        results = {"": None}  # optional input
        results.update(self.rt_inits_)  # type: ignore[arg-type]
        results.update(feed_inputs)
        for k, v in self.rt_inits_.items():
            self._log(2, " +C %s: %s", k, v)  # type: ignore[arg-type]
        for k, v in feed_inputs.items():
            self._log(2, " +I %s: %s", k, v)  # type: ignore[arg-type]

        if bindings is not None:
            # Check every annotated value already available at entry,
            # including initializer-only values and values captured from an
            # enclosing graph.
            if self.all_types_:
                for name, value in results.items():
                    if name in self.all_types_:
                        check_value_against_type(
                            self.all_types_[name], value, bindings, name
                        )

        # step 2: execute nodes
        for node in self.rt_nodes_:
            self._log(1, "%s(%s) -> %s", node.op_type, node.input, node.output)
            for i in node.input:
                if i not in results:
                    raise RuntimeError(
                        f"Unable to find input {i!r} in known results {sorted(results)}, "
                        f"self.rt_inits_ has {sorted(self.rt_inits_)}, "
                        f"feed_inputs has {sorted(feed_inputs)}."
                    )
            inputs = [results[i] for i in node.input]
            linked_attributes = {}
            if node.has_linked_attribute and attributes:
                linked_attributes["linked_attributes"] = attributes
            if node.need_context():
                outputs = node.run(
                    *inputs, context=results, bindings=bindings, **linked_attributes
                )
            elif bindings is not None and isinstance(node, op_run.OpFunction):
                # OpFunction does not need the outer-scope `context`, but
                # like If/Loop/Scan it invokes a nested evaluator (the
                # function body), so the active bindings must still be
                # forwarded to it. Most other node classes (including
                # optimized/vectorized ones) override `run()` with a
                # signature that does not accept `bindings`, so it must
                # not be passed to them.
                outputs = node.run(*inputs, bindings=bindings, **linked_attributes)
            else:
                outputs = node.run(*inputs, **linked_attributes)
            for name, value in zip(node.output, outputs, strict=False):
                if name == "":
                    # An omitted output: keep results[""] as None, which is what
                    # nodes with an omitted optional input read.
                    continue
                self._log(2, " + %s: %s", name, value)  # type: ignore[arg-type]
                results[name] = value
                if bindings is not None and self.all_types_:
                    check_value_against_type(
                        self.all_types_.get(name), value, bindings, name
                    )

        if bindings is not None:
            # See the comment above the input check: a FunctionProto's
            # outputs are plain names, so fall back to `all_types_`
            # (built from `value_info`) when there is no positional
            # `output_types_` list (i.e. `self.proto_` is a FunctionProto).
            output_types = (
                dict(zip(self.output_names_, self.output_types_, strict=False))
                if self.output_types_
                else self.all_types_
            )
            if output_types:
                for name in self.output_names_:
                    if name in results:
                        check_value_against_type(
                            output_types.get(name), results[name], bindings, name
                        )

        # return the results
        if intermediate:
            return results

        for name in output_names:
            if name not in results:
                raise RuntimeError(
                    f"Unable to find output name {name!r} in {sorted(results)}, proto is\n{self.proto_}"
                )
        return [results[name] for name in output_names]
