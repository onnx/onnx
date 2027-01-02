# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

if TYPE_CHECKING:
    from collections.abc import Sequence

STANDARD_TYPES = [TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.DOUBLE]
INPUTS = ["x", "scale", "bias", "mean", "var"]
TRAINING_OUTPUTS = ["y", "running_mean", "running_var"]
VALUES = {
    "x": np.arange(24).reshape(2, 3, 4) / 8 - 1,
    "scale": np.array([1.0, 1.5, 2.0]),
    "bias": np.array([0.0, 1.0, -1.0]),
    "mean": np.array([0.5, -0.5, 1.0]),
    "var": np.array([1.0, 2.0, 0.5]),
}


def _batch_norm(
    inputs: Sequence[str], outputs: Sequence[str], training_mode: int | None
) -> onnx.NodeProto:
    # Non-default epsilon and momentum show that the adapters keep both.
    node = helper.make_node(
        "BatchNormalization", inputs, outputs, epsilon=1e-2, momentum=0.75
    )
    if training_mode is not None:
        node.attribute.append(helper.make_attribute("training_mode", training_mode))
    return node


def _value_info(name: str, elem_type: int) -> onnx.ValueInfoProto:
    shape = VALUES[name].shape if name in VALUES else None
    if shape is None:
        shape = (3,) if "running" in name else (2, 3, 4)
    return helper.make_tensor_value_info(name, elem_type, shape)


def _model(
    nodes: Sequence[onnx.NodeProto],
    outputs: Sequence[onnx.ValueInfoProto],
    opset: int,
    types: dict[str, int],
    initializers: Sequence[onnx.TensorProto] = (),
) -> onnx.ModelProto:
    stored = {tensor.name for tensor in initializers}
    return helper.make_model(
        helper.make_graph(
            nodes,
            "batch_normalization",
            [_value_info(name, types[name]) for name in types if name not in stored],
            outputs,
            initializers,
        ),
        opset_imports=[helper.make_opsetid("", opset)],
        ir_version=8,
    )


def _single_node_model(
    opset: int,
    training_mode: int | None,
    elem_type: int = TensorProto.FLOAT,
    *,
    scale_type: int | None = None,
    stats_type: int | None = None,
    outputs: Sequence[str] | None = None,
    initializers: Sequence[onnx.TensorProto] = (),
) -> onnx.ModelProto:
    """Build a model whose x, (scale, bias) and (mean, var) types can differ."""
    scale_type = scale_type or elem_type
    stats_type = stats_type or elem_type
    if outputs is None:
        outputs = TRAINING_OUTPUTS if training_mode else ["y"]
    types = dict(
        zip(
            INPUTS,
            [elem_type, scale_type, scale_type, stats_type, stats_type],
            strict=True,
        )
    )
    return _model(
        [_batch_norm(INPUTS, outputs, training_mode)],
        [
            _value_info(name, stats_type if "running" in name else elem_type)
            for name in outputs
            if name
        ],
        opset,
        types,
        initializers,
    )


def _run(model: onnx.ModelProto) -> list[np.ndarray]:
    # An input that is not in VALUES has the shape of x, as in _value_info.
    feeds = {
        value.name: VALUES.get(value.name, VALUES["x"]).astype(
            helper.tensor_dtype_to_np_dtype(value.type.tensor_type.elem_type)
        )
        for value in model.graph.input
    }
    return ReferenceEvaluator(model, new_ops=[Hide]).run(None, feeds)


def _convert(model: onnx.ModelProto, target: int) -> onnx.ModelProto:
    """Convert the model; check the result and that it computes the same values."""
    onnx.checker.check_model(model, full_check=True)
    converted = onnx.version_converter.convert_version(model, target)
    onnx.checker.check_model(converted, full_check=True)
    assert converted.opset_import[0].version == target
    # No Cast, or any other node, may be added.
    assert [n.op_type for n in converted.graph.node] == [
        n.op_type for n in model.graph.node
    ]
    assert converted.graph.input == model.graph.input
    assert converted.graph.output == model.graph.output
    for got, expected in zip(_run(converted), _run(model), strict=True):
        assert got.dtype == expected.dtype
        assert_allclose(got.astype(np.float64), expected.astype(np.float64), rtol=0)
    return converted


def _attributes(node: onnx.NodeProto) -> dict[str, float]:
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _assert_opset_13_training_node(
    node: onnx.NodeProto,
    graph: onnx.GraphProto,
    elem_type: int,
    outputs: Sequence[str] = TRAINING_OUTPUTS,
) -> None:
    """Training is signaled by five outputs, the last two typed and unused."""
    assert _attributes(node) == pytest.approx({"epsilon": 1e-2, "momentum": 0.75})
    y, running_mean, running_var, saved_mean, saved_var = node.output
    assert [y, running_mean, running_var] == list(outputs)
    assert saved_mean
    assert saved_var
    assert saved_mean != saved_var
    value_info = {value.name: value.type.tensor_type for value in graph.value_info}
    for name in (saved_mean, saved_var):
        assert value_info[name].elem_type == elem_type
        assert [dim.dim_value for dim in value_info[name].shape.dim] == [3]


class TestBatchNormalizationDowngrade:
    @pytest.mark.parametrize("elem_type", [*STANDARD_TYPES, TensorProto.BFLOAT16])
    @pytest.mark.parametrize("training_mode", [None, 0, 1])
    def test_15_to_14_keeps_node(self, training_mode, elem_type) -> None:
        model = _single_node_model(15, training_mode, elem_type)
        converted = _convert(model, 14)
        assert converted.graph.node[0] == model.graph.node[0]

    @pytest.mark.parametrize("training_mode", [0, 1])
    def test_15_to_14_keeps_different_statistics_type(self, training_mode) -> None:
        model = _single_node_model(
            15, training_mode, TensorProto.FLOAT16, stats_type=TensorProto.FLOAT
        )
        converted = _convert(model, 14)
        assert converted.graph.node[0] == model.graph.node[0]

    @pytest.mark.parametrize("training_mode", [0, 1])
    @pytest.mark.parametrize(
        ("elem_type", "scale_type"),
        [
            (TensorProto.FLOAT16, TensorProto.FLOAT),
            (TensorProto.FLOAT, TensorProto.DOUBLE),
            (TensorProto.BFLOAT16, TensorProto.FLOAT),
        ],
    )
    def test_15_to_14_mixed_types_fails(
        self, elem_type, scale_type, training_mode
    ) -> None:
        model = _single_node_model(15, training_mode, elem_type, scale_type=scale_type)
        onnx.checker.check_model(model, full_check=True)
        with pytest.raises(RuntimeError, match="X, scale and B to have the same type"):
            onnx.version_converter.convert_version(model, 14)

    @pytest.mark.parametrize("elem_type", STANDARD_TYPES)
    @pytest.mark.parametrize("training_mode", [None, 0])
    @pytest.mark.parametrize("source", [14, 15])
    def test_to_13_inference(self, source, training_mode, elem_type) -> None:
        converted = _convert(_single_node_model(source, training_mode, elem_type), 13)
        node = converted.graph.node[0]
        assert list(node.output) == ["y"]
        assert _attributes(node) == pytest.approx({"epsilon": 1e-2, "momentum": 0.75})

    @pytest.mark.parametrize("elem_type", STANDARD_TYPES)
    @pytest.mark.parametrize("source", [14, 15])
    def test_to_13_training(self, source, elem_type) -> None:
        converted = _convert(_single_node_model(source, 1, elem_type), 13)
        _assert_opset_13_training_node(
            converted.graph.node[0], converted.graph, elem_type
        )

    @pytest.mark.parametrize("source", [14, 15])
    def test_to_13_training_saved_outputs_match_mean_and_var(self, source) -> None:
        model = _single_node_model(source, 1)
        for value, dim_param in zip(model.graph.input[3:], ["M", "V"], strict=True):
            value.type.tensor_type.shape.dim[0].dim_param = dim_param
        graph = _convert(model, 13).graph
        value_info = {value.name: value.type.tensor_type for value in graph.value_info}
        shapes = [
            [dim.dim_param for dim in value_info[name].shape.dim]
            for name in graph.node[0].output[3:]
        ]
        assert shapes == [["M"], ["V"]]

    @pytest.mark.parametrize("training_mode", [0, 1])
    def test_15_to_9(self, training_mode) -> None:
        converted = _convert(_single_node_model(15, training_mode), 9)
        node = converted.graph.node[0]
        if training_mode:
            _assert_opset_13_training_node(node, converted.graph, TensorProto.FLOAT)
        else:
            assert list(node.output) == ["y"]

    @pytest.mark.parametrize("training_mode", [0, 1])
    def test_14_to_13_bfloat16_fails(self, training_mode) -> None:
        model = _single_node_model(14, training_mode, TensorProto.BFLOAT16)
        onnx.checker.check_model(model, full_check=True)
        with pytest.raises(RuntimeError, match="does not support bfloat16"):
            onnx.version_converter.convert_version(model, 13)

    @pytest.mark.parametrize("training_mode", [0, 1])
    @pytest.mark.parametrize(
        ("elem_type", "stats_type"),
        [
            (TensorProto.FLOAT16, TensorProto.FLOAT),
            (TensorProto.FLOAT, TensorProto.DOUBLE),
        ],
    )
    def test_14_to_13_mixed_types_fails(
        self, elem_type, stats_type, training_mode
    ) -> None:
        model = _single_node_model(14, training_mode, elem_type, stats_type=stats_type)
        onnx.checker.check_model(model, full_check=True)
        with pytest.raises(RuntimeError, match="all inputs to have the same type"):
            onnx.version_converter.convert_version(model, 13)

    # These models are invalid at opset 14 as well, so the checker is not run on them.
    @pytest.mark.parametrize(
        ("training_mode", "outputs", "expected"),
        [
            (1, ["y"], "3 outputs in training mode, but found 1"),
            (0, TRAINING_OUTPUTS, "1 output in inference mode, but found 3"),
            (None, TRAINING_OUTPUTS, "1 output in inference mode, but found 3"),
            (0, ["y", "", ""], "1 output in inference mode, but found 3"),
        ],
    )
    def test_14_to_13_output_count_mismatch_fails(
        self, training_mode, outputs, expected
    ) -> None:
        model = _single_node_model(14, training_mode, outputs=outputs)
        with pytest.raises(RuntimeError, match=expected):
            onnx.version_converter.convert_version(model, 13)

    @pytest.mark.parametrize("outputs", [["y", "", "running_var"], ["y", "", ""]])
    def test_14_to_13_training_blank_optional_outputs(self, outputs) -> None:
        converted = _convert(_single_node_model(14, 1, outputs=outputs), 13)
        _assert_opset_13_training_node(
            converted.graph.node[0], converted.graph, TensorProto.FLOAT, outputs
        )

    def test_15_to_13_consecutive_training_nodes(self) -> None:
        second = ["z", "running_mean_2", "running_var_2"]
        model = _model(
            [
                _batch_norm(INPUTS, TRAINING_OUTPUTS, 1),
                _batch_norm(["y", "scale", "bias", *TRAINING_OUTPUTS[1:]], second, 1),
            ],
            [_value_info(name, TensorProto.FLOAT) for name in second],
            15,
            dict.fromkeys(INPUTS, TensorProto.FLOAT),
        )
        converted = _convert(model, 13)
        nodes = converted.graph.node
        for node, outputs in zip(nodes, [TRAINING_OUTPUTS, second], strict=True):
            _assert_opset_13_training_node(
                node, converted.graph, TensorProto.FLOAT, outputs
            )
        names = [*nodes[0].output, *nodes[1].output]
        assert len(set(names)) == len(names)

    @pytest.mark.parametrize("training_mode", [0, 1])
    def test_15_to_13_in_if_branch(self, training_mode) -> None:
        converted = _convert(_if_model(training_mode), 13)
        branch = helper.get_node_attr_value(converted.graph.node[-1], "then_branch")
        if training_mode:
            _assert_opset_13_training_node(branch.node[0], branch, TensorProto.FLOAT)
        else:
            assert list(branch.node[0].output) == ["y"]
            assert "training_mode" not in _attributes(branch.node[0])

    def test_14_to_13_generated_name_already_used(self) -> None:
        def model(other: str) -> onnx.ModelProto:
            return _model(
                [
                    helper.make_node("Neg", ["x"], [other]),
                    _batch_norm(INPUTS, TRAINING_OUTPUTS, 1),
                ],
                [
                    _value_info(name, TensorProto.FLOAT)
                    for name in [other, *TRAINING_OUTPUTS]
                ],
                14,
                dict.fromkeys(INPUTS, TensorProto.FLOAT),
            )

        # Convert once to learn the generated names, then use each of them.
        for taken in _convert(model("other"), 13).graph.node[1].output[3:]:
            converted = _convert(model(taken), 13)
            _assert_opset_13_training_node(
                converted.graph.node[1], converted.graph, TensorProto.FLOAT
            )
            assert taken not in converted.graph.node[1].output

    @pytest.mark.parametrize("depth", [1, 2])
    @pytest.mark.parametrize("other_kind", ["node_output", "initializer", "input"])
    def test_15_to_13_generated_name_already_used_in_enclosing_graph(
        self, other_kind, depth
    ) -> None:
        def generated_names(other: str) -> list[str]:
            graph = _convert(_if_model(1, other, other_kind, depth), 13).graph
            for _ in range(depth):
                graph = helper.get_node_attr_value(graph.node[-1], "then_branch")
            _assert_opset_13_training_node(graph.node[0], graph, TensorProto.FLOAT)
            return list(graph.node[0].output[3:])

        # A subgraph must not redefine a name of the graphs around it. Only the name
        # of the other tensor changes, so the converter generates the same names.
        for taken in generated_names("other"):
            assert taken not in generated_names(taken)

    @pytest.mark.parametrize(
        ("source", "target", "cast_inputs", "expected"),
        [
            (15, 14, ["scale", "bias"], "X, scale and B to have the same type"),
            (14, 13, ["mean", "var"], "all inputs to have the same type"),
            (15, 13, ["scale", "bias"], "X, scale and B to have the same type"),
            (15, 13, ["mean", "var"], "all inputs to have the same type"),
        ],
    )
    def test_mixed_types_from_cast_fails(
        self, source, target, cast_inputs, expected
    ) -> None:
        nodes = [
            helper.make_node("Cast", [name], [f"{name}_cast"], to=TensorProto.DOUBLE)
            for name in cast_inputs
        ]
        inputs = [f"{name}_cast" if name in cast_inputs else name for name in INPUTS]
        model = _model(
            [*nodes, _batch_norm(inputs, ["y"], 0)],
            [_value_info("y", TensorProto.FLOAT)],
            source,
            dict.fromkeys(INPUTS, TensorProto.FLOAT),
        )
        onnx.checker.check_model(model, full_check=True)
        assert not model.graph.value_info
        with pytest.raises(RuntimeError, match=expected):
            onnx.version_converter.convert_version(model, target)

    @pytest.mark.parametrize("training_mode", [0, 1])
    def test_15_to_13_initializers(self, training_mode) -> None:
        initializers = [
            numpy_helper.from_array(VALUES[name].astype(np.float32), name)
            for name in INPUTS[1:]
        ]
        model = _single_node_model(15, training_mode, initializers=initializers)
        converted = _convert(model, 13)
        assert converted.graph.initializer == model.graph.initializer
        node = converted.graph.node[0]
        if training_mode:
            _assert_opset_13_training_node(node, converted.graph, TensorProto.FLOAT)
        else:
            assert list(node.output) == ["y"]

    # A custom operator hides the types of its outputs from shape inference. Only
    # types that are known can be rejected.
    @pytest.mark.parametrize("training_mode", [0, 1])
    @pytest.mark.parametrize("hidden", [["x"], ["scale", "bias"], ["mean", "var"]])
    @pytest.mark.parametrize(
        ("source", "target", "training_outputs"),
        [(15, 14, 3), (14, 13, 5), (15, 13, 5)],
    )
    def test_unknown_type_converts(
        self, source, target, training_outputs, hidden, training_mode
    ) -> None:
        model = _hidden_type_model(source, training_mode, hidden)
        converted = _convert(model, target)
        outputs = converted.graph.node[1].output
        assert len(outputs) == (training_outputs if training_mode else 1)

    def test_14_to_13_unknown_type_does_not_hide_mismatch(self) -> None:
        model = _hidden_type_model(14, 0, ["x"], stats_type=TensorProto.DOUBLE)
        with pytest.raises(RuntimeError, match="all inputs to have the same type"):
            onnx.version_converter.convert_version(model, 13)


class Hide(OpRun):
    """Return the inputs. The operator has no schema, so its types are unknown."""

    op_domain = "custom"

    def _run(self, *args):
        return args


def _hidden_type_model(
    opset: int,
    training_mode: int,
    hidden: Sequence[str],
    stats_type: int = TensorProto.FLOAT,
) -> onnx.ModelProto:
    inputs = [f"{name}_hidden" if name in hidden else name for name in INPUTS]
    hidden_names = [name for name in inputs if name.endswith("_hidden")]
    outputs = TRAINING_OUTPUTS if training_mode else ["y"]
    final_outputs = [f"final_{name}" for name in outputs]
    types = dict.fromkeys(INPUTS, TensorProto.FLOAT)
    types["mean"] = types["var"] = stats_type
    model = _model(
        [
            helper.make_node("Hide", hidden, hidden_names, domain="custom"),
            _batch_norm(inputs, outputs, training_mode),
            helper.make_node("Hide", outputs, final_outputs, domain="custom"),
        ],
        [_value_info(name, TensorProto.FLOAT) for name in final_outputs],
        opset,
        types,
    )
    model.opset_import.append(helper.make_opsetid("custom", 1))
    return model


def _if_node(node: onnx.NodeProto) -> onnx.NodeProto:
    """Put the node in the then branch of an If node that returns its outputs."""
    outputs = [f"if_{name}" for name in node.output]
    then_branch = helper.make_graph(
        [node],
        "then_branch",
        [],
        [_value_info(name, TensorProto.FLOAT) for name in node.output],
    )
    # The values returned by this branch are not used: the condition is true.
    negated = [f"negated_{name}" for name in node.output]
    else_branch = helper.make_graph(
        [
            helper.make_node("Neg", [source], [name])
            for source, name in zip(["x", "mean", "var"], negated, strict=False)
        ],
        "else_branch",
        [],
        [_value_info(name, TensorProto.FLOAT) for name in negated],
    )
    return helper.make_node(
        "If", ["condition"], outputs, then_branch=then_branch, else_branch=else_branch
    )


def _if_model(
    training_mode: int,
    other: str = "other",
    other_kind: str = "node_output",
    depth: int = 1,
) -> onnx.ModelProto:
    """Put the node inside depth If nodes, with a tensor named other in the main graph."""
    node = _batch_norm(
        INPUTS, TRAINING_OUTPUTS if training_mode else ["y"], training_mode
    )
    for _ in range(depth):
        node = _if_node(node)
    nodes = [node]
    outputs = list(node.output)
    types = dict.fromkeys(INPUTS, TensorProto.FLOAT)
    initializers = [numpy_helper.from_array(np.array(True), "condition")]
    if other_kind == "node_output":
        nodes.insert(0, helper.make_node("Neg", ["x"], [other]))
        outputs.insert(0, other)
    elif other_kind == "initializer":
        value = VALUES["x"].astype(np.float32)
        initializers.append(numpy_helper.from_array(value, other))
    else:
        types[other] = TensorProto.FLOAT
    return _model(
        nodes,
        [_value_info(name, TensorProto.FLOAT) for name in outputs],
        15,
        types,
        initializers,
    )
