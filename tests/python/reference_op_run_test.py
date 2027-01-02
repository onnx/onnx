# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for the base classes of the reference operators."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from onnx import (
    AttributeProto,
    FunctionProto,
    SparseTensorProto,
    TensorProto,
    defs,
    helper,
)
from onnx.reference import ReferenceEvaluator, op_run
from onnx.reference.ops._op_list import Cast_19, Relu, TopK_11


class Probe(op_run.OpRun):
    """Custom operator that only loads its attributes."""

    op_domain = "test"

    def _run(self, x, **_: Any):
        return (x,)


class Not_Versioned(Probe):  # noqa: N801
    """Its suffix is not an operator version."""


def _run_params(**overrides: Any) -> dict[str, Any]:
    return {"opsets": {"": 21}, "new_ops": None, "log": lambda *_: None, **overrides}


def _probe(**attributes: Any) -> Probe:
    node = helper.make_node("Probe", ["x"], ["y"], domain="test", **attributes)
    return Probe(node, _run_params())


def _sparse_tensor() -> SparseTensorProto:
    return helper.make_sparse_tensor(
        helper.make_tensor("v", TensorProto.FLOAT, [2], [1.5, 2.5]),
        helper.make_tensor("i", TensorProto.INT64, [2], [1, 3]),
        [4],
    )


def _repeat_function() -> FunctionProto:
    node = helper.make_node("Concat", ["x", "x"], ["y"])
    node.attribute.append(
        helper.make_attribute_ref("axis", AttributeProto.INT, ref_attr_name="along")
    )
    return helper.make_function(
        "test", "Repeat", ["x"], ["y"], [node], [helper.make_opsetid("", 13)], ["along"]
    )


def test_sparse_tensor_attributes() -> None:
    op = _probe(one=_sparse_tensor(), many=[_sparse_tensor(), _sparse_tensor()])
    many = op.many  # type: ignore[attr-defined]
    assert len(many) == 2
    for sparse in (op.one, *many):  # type: ignore[attr-defined]
        assert sparse.shape == (4,)
        assert sparse.dtype == np.float32
        assert_array_equal(sparse.values, [1.5, 2.5])
        assert_array_equal(sparse.indices, [1, 3])


def test_list_attributes() -> None:
    types = [helper.make_tensor_type_proto(t, [1]) for t in (1, 7)]
    graphs = [helper.make_graph([], name, [], []) for name in ("a", "b")]
    tensors = [helper.make_tensor("t", TensorProto.INT64, [1], [i]) for i in (3, 4)]
    op: Any = _probe(
        type_proto=types[0], types=types, graphs=graphs, tensors=tensors, names=["é"]
    )
    assert op.type_proto.type_proto == types[0]
    assert [t.type_proto for t in op.types] == types
    assert [g.g.name for g in op.graphs] == ["a", "b"]
    assert [t.tolist() for t in op.tensors] == [[3], [4]]
    assert op.names == ["é"]


def test_onnx_type_requires_type_proto() -> None:
    with pytest.raises(TypeError, match=r"must be of type onnx\.TypeProto"):
        op_run.OnnxType(TensorProto.FLOAT)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("run_params", "error"),
    [
        ([], TypeError),
        ({"new_ops": None, "log": print}, RuntimeError),
        ({"opsets": {}, "log": print}, RuntimeError),
        ({"opsets": {}, "new_ops": None}, KeyError),
    ],
)
def test_invalid_run_params(run_params, error) -> None:
    with pytest.raises(error, match="run_params"):
        Probe(helper.make_node("Probe", ["x"], ["y"]), run_params)


def test_missing_required_attribute() -> None:
    with pytest.raises(RuntimeError, match="'to' is expected"):
        Cast_19.eval(np.ones(1, dtype=np.float32))


def test_implicit_inputs() -> None:
    graph = helper.make_graph(
        [
            helper.make_node("Add", ["a", "init"], ["b"]),
            helper.make_node("Mul", ["b", "outer"], ["c"]),
        ],
        "body",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("c", TensorProto.FLOAT, [1])],
        [helper.make_tensor("init", TensorProto.FLOAT, [1], [1.0])],
    )
    assert op_run.OpRun.implicit_inputs(graph) == ["outer"]
    with pytest.raises(TypeError, match="Unexpected type"):
        op_run.OpRun.implicit_inputs(helper.make_model(graph))  # type: ignore[arg-type]


def test_context_is_only_accepted_by_nodes_that_need_it() -> None:
    x = np.ones(1, dtype=np.float32)
    with pytest.raises(RuntimeError, match="does not need any context"):
        Cast_19.create(to=TensorProto.FLOAT).run(x, context={"y": x})

    branch = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["z"])],
        "branch",
        [],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "If", ["cond"], ["y"], then_branch=branch, else_branch=branch
                )
            ],
            "g",
            [
                helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
    )
    if_node = ReferenceEvaluator(model).rt_nodes_[0]
    with pytest.raises(RuntimeError, match="needs context"):
        if_node.run(np.array(True))
    assert_array_equal(if_node.run(np.array(True), context={"x": x})[0], x)


def test_linked_attributes() -> None:
    x = np.array([[1.0, 2.0]], dtype=np.float32)
    node = ReferenceEvaluator(_repeat_function()).rt_nodes_[0]
    for axis in (0, 1):
        y = node.run(x, x, linked_attributes={"along": axis})[0]
        assert_array_equal(y, np.concatenate([x, x], axis=axis))
    with pytest.raises(ValueError, match="None are given"):
        node.run(x, x)
    with pytest.raises(ValueError, match="has no linked attribute"):
        Cast_19.create(to=TensorProto.FLOAT).run(x, linked_attributes={"along": 0})


def test_function_node_checks_its_inputs() -> None:
    node = helper.make_node("Repeat", ["x"], ["y"], domain="test", along=0)
    model = helper.make_model(
        helper.make_graph(
            [node],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 2])],
        ),
        functions=[_repeat_function()],
        opset_imports=[helper.make_opsetid("", 13), helper.make_opsetid("test", 1)],
    )
    x = np.array([[1.0, 2.0]], dtype=np.float32)
    function_node = ReferenceEvaluator(model).rt_nodes_[0]
    assert isinstance(function_node, op_run.OpFunction)
    assert_array_equal(function_node.run(x)[0], [[1.0, 2.0], [1.0, 2.0]])
    with pytest.raises(RuntimeError, match="number of inputs 2"):
        function_node.run(x, x)
    with pytest.raises(RuntimeError, match="impl cannot be None"):
        op_run.OpFunction(node, _run_params())


def test_infer_name() -> None:
    latest = defs.onnx_opset_version()
    assert Relu.infer_name()[0] == "Relu"
    assert Cast_19.infer_name() == ("Cast", 19)
    assert Probe.infer_name() == ("Probe", latest)
    assert Not_Versioned.infer_name() == ("Not_Versioned", latest)


def test_make_node() -> None:
    node = TopK_11.make_node(axis=0)
    assert (len(node.input), len(node.output)) == (2, 2)
    node = Probe.make_node(n_inputs=3, n_outputs=1)
    assert list(node.input) == ["x0", "x1", "x2"]
    assert list(node.output) == ["y0"]


def test_eval_returns_all_outputs_and_logs(capsys) -> None:
    x = np.array([1.0, 3.0, 2.0], dtype=np.float32)
    values, indices = TopK_11.eval(x, np.array([2], dtype=np.int64), verbose=2)
    assert_array_equal(values, [3.0, 2.0])
    assert_array_equal(indices, [1, 2])
    out = capsys.readouterr().out
    assert "begin TopK_11.run(2 inputs)" in out
    assert "done TopK_11.run -> 2 outputs" in out


def test_expanded_operators_cannot_be_instantiated() -> None:
    with pytest.raises(RuntimeError, match="must not use this node"):
        op_run.OpRunExpand(helper.make_node("Op", [], []), _run_params())
