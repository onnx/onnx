# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
import runpy
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import onnx
from onnx import defs, helper

FUZZ_DIR = Path(__file__).resolve().parents[2] / "onnx" / "fuzz"


class _ScriptedFDP:
    """Returns scripted values first, then the minimum of each range."""

    def __init__(self, ints=(), bools=()):
        self._ints = list(ints)
        self._bools = list(bools)

    def ConsumeIntInRange(self, low: int, high: int) -> int:
        value = self._ints.pop(0) if self._ints else low
        assert low <= value <= high
        return value

    def ConsumeBool(self) -> bool:
        return self._bools.pop(0) if self._bools else False


def _identity_infer() -> Mock:
    return Mock(side_effect=lambda model, **_: model)


@pytest.fixture
def harness(monkeypatch):
    # The harness dispatch can be checked on platforms without Atheris wheels.
    atheris = SimpleNamespace(
        instrument_imports=contextlib.nullcontext, FuzzedDataProvider=Mock()
    )
    monkeypatch.setitem(sys.modules, "atheris", atheris)
    return runpy.run_path(str(FUZZ_DIR / "fuzz_shape_inference.py"))


def test_seed_models_reach_inference(harness, monkeypatch, tmp_path) -> None:
    generator = runpy.run_path(str(FUZZ_DIR / "make_seed_corpus.py"))
    archives = [
        tmp_path / f"{name}.zip" for name in ("vc", "parser", "checker", "shape")
    ]
    monkeypatch.setattr(sys, "argv", ["make_seed_corpus.py", *map(str, archives)])
    assert generator["main"]() == 0

    infer = Mock(wraps=onnx.shape_inference.infer_shapes)
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", infer)
    with zipfile.ZipFile(archives[-1]) as corpus:
        for name in corpus.namelist():
            harness["TestOneInput"](corpus.read(name))
    assert {call.args[0].graph.name for call in infer.call_args_list} == {
        "linear",
        "concat",
        "matmul",
        "reshape",
        "if_graph",
        "loop_graph",
    }
    harness["atheris"].FuzzedDataProvider.assert_not_called()


@pytest.mark.parametrize("version", range(8, 24))
def test_raw_model_last_byte(harness, monkeypatch, version: int) -> None:
    model = helper.make_model(
        helper.make_graph([], "raw", [], []),
        opset_imports=[helper.make_opsetid("", version)],
    )
    infer = _identity_infer()
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", infer)
    harness["TestOneInput"](model.SerializeToString())
    # The harness infers once more to check the result.
    assert infer.call_count == 2
    assert infer.call_args_list[0] == call(
        model,
        strict_mode=bool(version & 1),
        check_type=bool(version & 2),
        data_prop=bool(version & 8),
    )


@pytest.mark.parametrize("custom_producer", [False, True])
@pytest.mark.parametrize(
    ("domain", "name", "version"),
    [
        ("", "Relu", 13),
        ("", "RegexFullMatch", 20),
        ("ai.onnx.ml", "DictVectorizer", 1),
        ("ai.onnx.ml", "LabelEncoder", 1),
        ("ai.onnx.ml", "LabelEncoder", 2),
        ("ai.onnx.ml", "LabelEncoder", 4),
        ("ai.onnx.ml", "TreeEnsemble", 5),
    ],
)
def test_unknown_input_types_reach_inference(
    harness, monkeypatch, custom_producer: bool, domain: str, name: str, version: int
) -> None:
    index = next(
        (
            i
            for i, schema in enumerate(harness["_SCHEMAS"])
            if (schema.domain, schema.name, schema.since_version)
            == (domain, name, version)
        ),
        None,
    )
    if not defs.has(name, version, domain):
        pytest.skip("Schema is not registered in this build")
    assert index is not None, "Registered schema is missing from the generator"
    harness["atheris"].FuzzedDataProvider.return_value = _ScriptedFDP(
        ints=[index], bools=[True, custom_producer]
    )
    infer = _identity_infer()
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", infer)
    harness["TestOneInput"](b"\x00\x04")
    model = infer.call_args_list[0].args[0]
    target = model.graph.node[-1]
    assert (target.domain, target.op_type) == (domain, name)
    assert {op.domain: op.version for op in model.opset_import}[domain] == version
    if custom_producer:
        onnx.checker.check_model(model)
        assert list(model.graph.node[0].output) == list(target.input)
        assert not model.graph.value_info
    else:
        assert all(not value.HasField("type") for value in model.graph.input)


def _schema_index(harness, domain: str, name: str, version: int) -> int:
    return next(
        i
        for i, schema in enumerate(harness["_SCHEMAS"])
        if (schema.domain, schema.name, schema.since_version) == (domain, name, version)
    )


def test_input_kinds(harness, monkeypatch) -> None:
    # Reshape-14 has inputs (data, shape) and an optional allowzero attribute.
    index = _schema_index(harness, "", "Reshape", 14)
    typed, initializer = 1, 2
    harness["atheris"].FuzzedDataProvider.return_value = _ScriptedFDP(
        # schema, input count, data kind, data type kind (tensor), elem type,
        # rank, dim kinds/values, shape kind, initializer choice (0: small ints),
        # initializer length, values.
        ints=[index, 2, typed, 0, 0, 2, 0, 3, 1, initializer, 0, 2, 2, -1],
        # schema path, no custom producer, arbitrary data type, then INT64
        # initializer, no further nodes, allowzero.
        bools=[True, False, False, True, False, True],
    )
    infer = Mock(wraps=onnx.shape_inference.infer_shapes)
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", infer)
    harness["TestOneInput"](b"\x00\x04")
    model = infer.call_args_list[0].args[0]
    (data,) = model.graph.input
    assert data.name == "X0"
    dims = data.type.tensor_type.shape.dim
    assert dims[0].dim_value == 3
    assert dims[1].dim_param == "d1"
    (shape,) = model.graph.initializer
    assert shape.name == "X1"
    assert onnx.numpy_helper.to_array(shape).tolist() == [2, -1]
    assert [attr.name for attr in model.graph.node[0].attribute] == ["allowzero"]
    onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)


def test_omitted_optional_input(harness, monkeypatch) -> None:
    index = _schema_index(harness, "", "Clip", 13)
    harness["atheris"].FuzzedDataProvider.return_value = _ScriptedFDP(
        ints=[index, 2, 1, 0, 1, -1, 3], bools=[True, False]
    )
    infer = _identity_infer()
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", infer)
    harness["TestOneInput"](b"\x00\x04")
    node = infer.call_args_list[0].args[0].graph.node[0]
    assert list(node.input) == ["X0", ""]


@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("value", [-(2**63), 2**63 - 1])
def test_extreme_initializer_shape(harness, scalar, value) -> None:
    index = harness["_INT_EDGES"].index(value)
    tensor = harness["_make_initializer"](
        _ScriptedFDP(ints=[1, 1, index], bools=[True, scalar]), "start"
    )
    assert list(tensor.dims) == ([] if scalar else [1])
    assert onnx.numpy_helper.to_array(tensor).reshape(-1).tolist() == [value]


def test_range_with_extreme_scalar_initializers(harness) -> None:
    initializers = []
    for name, value in [("start", 2**63 - 1), ("limit", 2**63 - 1), ("delta", 1)]:
        index = harness["_INT_EDGES"].index(value)
        initializers.append(
            harness["_make_initializer"](
                _ScriptedFDP(ints=[1, 1, index], bools=[True, True]), name
            )
        )
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Range", ["start", "limit", "delta"], ["Y"])],
            "range",
            [],
            [helper.make_tensor_value_info("Y", onnx.TensorProto.INT64, [None])],
            initializer=initializers,
        ),
        opset_imports=[helper.make_opsetid("", 11)],
    )
    onnx.checker.check_model(model)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    assert inferred.graph.output[0].type.tensor_type.shape.dim[0].dim_value == 0


def _relu_model(output_type=None, version=16):
    output = (
        helper.make_empty_tensor_value_info("Y")
        if output_type is None
        else helper.make_tensor_value_info("Y", output_type, [1])
    )
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("Relu", ["X"], ["Y"])],
            "relu",
            [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1])],
            [output],
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )


def test_reinference_error_is_a_finding(harness, monkeypatch) -> None:
    model = _relu_model()
    inferred = onnx.shape_inference.infer_shapes(model)
    infer = Mock(side_effect=[inferred, RuntimeError("reinference failed")])
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", infer)
    with pytest.raises(AssertionError, match="rejected its own output"):
        harness["TestOneInput"](model.SerializeToString())


def test_reinference_type_change_is_a_finding(harness, monkeypatch) -> None:
    model = _relu_model()
    inferred = onnx.shape_inference.infer_shapes(model)
    again = _relu_model(onnx.TensorProto.INT64)
    infer = Mock(side_effect=[inferred, again])
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", infer)
    with pytest.raises(AssertionError, match="changed an inferred type"):
        harness["TestOneInput"](model.SerializeToString())


def test_output_bound_to_wrong_input_is_a_finding(harness, monkeypatch) -> None:
    # Where's condition is bool, but its output must take the data inputs' type.
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Where", ["C", "X", "X"], ["Y"])],
            "where",
            [
                helper.make_tensor_value_info("C", onnx.TensorProto.BOOL, [1]),
                helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1]),
            ],
            [helper.make_empty_tensor_value_info("Y")],
        ),
        opset_imports=[helper.make_opsetid("", 16)],
    )
    inferred = onnx.ModelProto.FromString(model.SerializeToString())
    inferred.graph.output[0].type.CopyFrom(
        helper.make_tensor_type_proto(onnx.TensorProto.BOOL, [1])
    )
    infer = Mock(return_value=inferred)
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", infer)
    with pytest.raises(AssertionError, match="violates the type constraint"):
        harness["TestOneInput"](model.SerializeToString())


def test_attribute_determined_output_type(harness) -> None:
    model = _relu_model()
    node = model.graph.node[0]
    node.op_type = "Cast"
    node.attribute.append(helper.make_attribute("to", onnx.TensorProto.INT64))
    inferred = onnx.shape_inference.infer_shapes(model)
    assert inferred.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.INT64
    harness["TestOneInput"](model.SerializeToString())


def test_unchanged_invalid_output_annotation(harness) -> None:
    model = _relu_model(onnx.TensorProto.INT64)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    assert inferred.graph.output[0] == model.graph.output[0]
    harness["TestOneInput"](model.SerializeToString())


@pytest.mark.parametrize("version", [2**32 + 16, -(2**32) + 16, 2**63 - 1, -(2**63)])
def test_opset_outside_schema_lookup_range(harness, version) -> None:
    model = _relu_model(version=version)
    # Check the oracle directly so a first-pass error cannot mask a lookup error.
    harness["_check_output_types"](model, model)
    harness["TestOneInput"](model.SerializeToString())


def _if_model():
    branch = helper.make_graph(
        [helper.make_node("Relu", ["X"], ["Y"])],
        "branch",
        [],
        [helper.make_empty_tensor_value_info("Y")],
    )
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "If", ["C"], ["Y"], then_branch=branch, else_branch=branch
                )
            ],
            "if",
            [
                helper.make_tensor_value_info("C", onnx.TensorProto.BOOL, []),
                helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1]),
            ],
            [helper.make_empty_tensor_value_info("Y")],
        ),
        opset_imports=[helper.make_opsetid("", 16)],
    )


def test_subgraph_reinference_type_change_is_a_finding(harness, monkeypatch) -> None:
    model = _if_model()
    inferred = onnx.shape_inference.infer_shapes(model)
    again = onnx.ModelProto.FromString(inferred.SerializeToString())
    output = again.graph.node[0].attribute[0].g.output[0]
    output.type.tensor_type.elem_type = onnx.TensorProto.INT64
    infer = Mock(side_effect=[inferred, again])
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", infer)
    with pytest.raises(AssertionError, match="changed an inferred type"):
        harness["TestOneInput"](model.SerializeToString())


def test_subgraph_output_type_uses_outer_scope(harness) -> None:
    model = _if_model()
    inferred = onnx.shape_inference.infer_shapes(model)
    harness["_check_output_types"](inferred, model)
    branch = inferred.graph.node[0].attribute[0].g
    branch.output[0].type.tensor_type.elem_type = onnx.TensorProto.INT64
    with pytest.raises(AssertionError, match="violates the type constraint"):
        harness["_check_output_types"](inferred, model)
    # A local input shadows the outer X binding.
    branch.input.append(helper.make_tensor_value_info("X", onnx.TensorProto.INT64, [1]))
    harness["_check_output_types"](inferred, model)
    branch.input[0].ClearField("type")
    harness["_check_output_types"](inferred, model)


def test_subgraph_unchanged_invalid_output_annotation(harness) -> None:
    model = _if_model()
    model.graph.node[0].attribute[0].g.output[0].type.CopyFrom(
        helper.make_tensor_type_proto(onnx.TensorProto.INT64, [1])
    )
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    harness["_check_output_types"](inferred, model)


@pytest.mark.parametrize("graph_list", [False, True])
def test_untyped_local_output_shadows_outer_type(harness, graph_list) -> None:
    branch = helper.make_graph(
        [helper.make_node("Relu", ["X"], ["Y"])],
        "branch",
        [],
        [helper.make_empty_tensor_value_info("Y")],
    )
    attrs = {"branches": [branch]} if graph_list else {"body": branch}
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Custom", [], [], domain="fuzz.custom", **attrs)],
            "outer",
            [
                helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("Y", onnx.TensorProto.INT64, [1]),
            ],
            [],
        ),
        opset_imports=[
            helper.make_opsetid("", 16),
            helper.make_opsetid("fuzz.custom", 1),
        ],
    )
    inferred = onnx.shape_inference.infer_shapes(model)
    harness["_check_output_types"](inferred, model)
    _, _, local_types = list(harness["_graph_types"](inferred.graph))[1]
    assert "Y" not in local_types
    assert local_types["X"].tensor_type.elem_type == onnx.TensorProto.FLOAT


def test_graph_list_snapshots_have_distinct_paths(harness) -> None:
    branches = [_relu_model(onnx.TensorProto.FLOAT).graph for _ in range(2)]
    graph = helper.make_graph(
        [helper.make_node("Custom", [], [], branches=branches)], "graphs", [], []
    )
    before = harness["_value_types"](graph)
    assert len(before) == 4
    output = graph.node[0].attribute[0].graphs[1].output[0]
    output.type.tensor_type.elem_type = onnx.TensorProto.INT64
    after = harness["_value_types"](graph)
    assert sum(before[key] != after[key] for key in before) == 1


@pytest.mark.parametrize("op", ["If", "Loop", "Scan"])
@pytest.mark.parametrize("opset", [7, 8, 9, 10, 11, 16, defs.onnx_opset_version()])
def test_generated_control_flow_reaches_body_inference(harness, op, opset) -> None:
    if not defs.has(op, opset):
        pytest.skip("Operator is unavailable at this opset")
    ops = [name for name in harness["_SUBGRAPH_OPS"] if defs.has(name, opset)]
    graph = harness["_build_branch"](
        _ScriptedFDP(ints=[ops.index(op), 0], bools=[True, False]),
        depth=0,
        max_depth=1,
        opset=opset,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    options = {"strict_mode": True, "check_type": True}
    inferred = onnx.shape_inference.infer_shapes(model, **options)
    onnx.checker.check_model(inferred)
    node = next(node for node in inferred.graph.node if node.op_type == op)
    body = node.attribute[0].g
    assert len(body.input) == (
        (3 if opset < 11 else 2) if op == "Loop" else (1 if op == "Scan" else 0)
    )
    assert len(body.output) == ((3 if opset < 11 else 2) if op == "Loop" else 1)
    # These shapes are absent before inference and can only come from visiting
    # the body's Constant and Identity nodes.
    output = body.output[-1].type.tensor_type
    assert output.elem_type == onnx.TensorProto.FLOAT
    assert [dim.dim_value for dim in output.shape.dim] == [1]
    harness["_check_inferred"](model, inferred, options)


@pytest.mark.parametrize("op", ["Loop", "Scan"])
def test_schema_body_matches_owner_arity(harness, op) -> None:
    schema = defs.get_schema(op, 16)
    # One carried state plus one scan output; two scan inputs for Scan.
    # Use typed inputs so successful inference must visit the body.
    input_types = (
        [
            (onnx.TensorProto.INT64, []),
            (onnx.TensorProto.BOOL, []),
            (onnx.TensorProto.FLOAT, [2]),
        ]
        if op == "Loop"
        else [
            (onnx.TensorProto.FLOAT, [2]),
            (onnx.TensorProto.FLOAT, [3, 2]),
            (onnx.TensorProto.FLOAT, [3, 2]),
        ]
    )
    schema_inputs = [
        helper.make_tensor_value_info(f"X{i}", dtype, shape)
        for i, (dtype, shape) in enumerate(input_types)
    ]
    body = harness["_make_graph_attribute"](_ScriptedFDP(bools=[True]), "body", 16)
    outputs = ["state", "scan"]
    attrs = {"body": body}
    if op == "Scan":
        attrs["num_scan_inputs"] = 2
    node = helper.make_node(
        op, [value.name for value in schema_inputs], outputs, **attrs
    )
    body = next(attr.g for attr in node.attribute if attr.name == "body")
    harness["_match_body_signature"](body, node, schema.since_version)
    model = helper.make_model(
        helper.make_graph(
            [node],
            "control_flow",
            schema_inputs,
            [
                helper.make_tensor_value_info(
                    name,
                    onnx.TensorProto.FLOAT,
                    [None] if name == "state" else [None, None],
                )
                for name in outputs
            ],
        ),
        opset_imports=[helper.make_opsetid("", 16)],
    )
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(inferred)
    assert inferred.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    if op == "Scan":
        assert inferred.graph.output[0].type.tensor_type.shape.dim[0].dim_value == 2
    assert [
        dim.dim_value for dim in inferred.graph.output[1].type.tensor_type.shape.dim
    ][1:] == [1]


@pytest.mark.parametrize("opset", [7, 8, 9, 10, 11, defs.onnx_opset_version()])
@pytest.mark.parametrize("outer", ["If", "Loop", "Scan"])
@pytest.mark.parametrize("inner", ["If", "Loop", "Scan"])
def test_nested_control_flow_is_idempotent(harness, opset, outer, inner) -> None:
    ops = [op for op in harness["_SUBGRAPH_OPS"] if defs.has(op, opset)]
    if outer not in ops or inner not in ops:
        pytest.skip("Operator is unavailable at this opset")
    if outer == "If":
        # Nest the same inner operator in both branches so their output ranks match.
        ints = (
            [ops.index(outer), ops.index(inner), 0, 0, ops.index(inner), 0, 0]
            if inner == "If"
            else [ops.index(outer), ops.index(inner), 0, ops.index(inner), 0]
        )
        bools = (
            [True, True, True] if inner == "If" else [True, True, False, True, False]
        )
    else:
        ints = [ops.index(outer), ops.index(inner)]
        bools = [True, True]
    graph = harness["_build_branch"](
        _ScriptedFDP(ints=ints, bools=bools),
        depth=0,
        max_depth=2,
        opset=opset,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    for data_prop in (False, True):
        options = {"strict_mode": True, "check_type": True, "data_prop": data_prop}
        inferred = onnx.shape_inference.infer_shapes(model, **options)
        onnx.checker.check_model(inferred)
        harness["_check_inferred"](model, inferred, options)


@pytest.mark.parametrize("opset", [7, 8, 9, 11, defs.onnx_opset_version()])
def test_reflected_unary_ops_preserve_shape(harness, opset) -> None:
    ops = harness["_unary_ops"](opset)
    assert {"Relu", "Identity"}.issubset(ops)
    assert all(defs.has(op, opset) for op in ops)


@pytest.mark.parametrize("op", ["Loop", "Scan"])
def test_schema_generator_reaches_body_inference(harness, monkeypatch, op) -> None:
    schema = defs.get_schema(op, 16)
    namespace = harness["_build_schema_model"].__globals__
    monkeypatch.setitem(namespace, "_SCHEMAS", (schema,))

    def typed_input(_fdp, _schema, index, name, _produced, graph_inputs, _initializers):
        dtype, shape = (
            (onnx.TensorProto.FLOAT, [3, 2])
            if op == "Scan"
            else (onnx.TensorProto.INT64 if index == 0 else onnx.TensorProto.BOOL, [])
        )
        graph_inputs.append(helper.make_tensor_value_info(name, dtype, shape))
        return name

    monkeypatch.setitem(namespace, "_schema_input", typed_input)
    model = harness["_build_schema_model"](
        _ScriptedFDP(
            ints=[0, 2, 0] if op == "Loop" else [0, 1, 0, 0, 1],
            bools=[False, False, True, False],
        )
    )
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    body = next(
        attr.g for attr in inferred.graph.node[0].attribute if attr.name == "body"
    )
    assert len(body.input) == (2 if op == "Loop" else 1)
    assert body.output[-1].type.tensor_type.shape.dim[0].dim_value == 1


def test_reinference_change_to_unused_body_input_is_a_finding(
    harness, monkeypatch
) -> None:
    graph = harness["_build_branch"](
        _ScriptedFDP(ints=[1, 0], bools=[True, False]), depth=0, max_depth=1, opset=16
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    again = onnx.ModelProto.FromString(inferred.SerializeToString())
    loop = next(node for node in again.graph.node if node.op_type == "Loop")
    body = next(attr.g for attr in loop.attribute if attr.name == "body")
    body.input[0].type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", Mock(return_value=again))
    with pytest.raises(AssertionError, match="changed an inferred type"):
        harness["_check_inferred"](model, inferred, {"strict_mode": True})


def test_non_utf8_op_type_and_domain_do_not_crash_oracle(harness) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Placeholder", ["X"], ["Y"], domain="custom")],
            "non_utf8",
            [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1])],
            [helper.make_empty_tensor_value_info("Y")],
        ),
        opset_imports=[helper.make_opsetid("custom", 1)],
    )
    raw = (
        model.SerializeToString()
        .replace(b"Placeholder", b"\xfflaceholder")
        .replace(b"custom", b"\xffustom")
    )
    try:
        parsed = onnx.load_model_from_string(raw)
    except UnicodeDecodeError:
        pytest.skip("Pure-Python protobuf rejects invalid UTF-8 during parsing")
    else:
        inferred = onnx.shape_inference.infer_shapes(parsed)
        harness["_check_inferred"](parsed, inferred, {})
