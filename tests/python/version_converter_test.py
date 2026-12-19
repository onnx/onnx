# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
import importlib.util
import os
import struct
import tempfile

import ml_dtypes
import numpy as np
import pytest

import onnx.version_converter
from onnx import (
    GraphProto,
    ModelProto,
    OperatorSetIdProto,
    TensorProto,
    checker,
    helper,
    shape_inference,
)
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

MOD_OPSET_27 = 27
MOD_OPSET_28 = 28
EINSUM_OPSET_27 = 27
EINSUM_OPSET_28 = 28

skip_if_no_onnxruntime = pytest.mark.skipif(
    importlib.util.find_spec("onnxruntime") is None, reason="onnxruntime not installed"
)

_UNARY_13 = "({T}[2, 3] x) => ({T}[2, 3] y) {{ y = {op}(x) }}"
_BINARY_13 = "({T}[2, 3] a, {T}[2, 3] b) => ({T}[2, 3] y) {{ y = {op}(a, b) }}"
_COMPARE_13 = "({T}[2, 3] a, {T}[2, 3] b) => (bool[2, 3] y) {{ y = {op}(a, b) }}"
# Single-node graphs for the operators whose opset-13 schema differs from
# opset 12 only by adding bfloat16. {T} is the element type, {op} the operator.
BFLOAT16_ONLY_13_GRAPHS = {
    "Abs": _UNARY_13,
    "Identity": _UNARY_13,
    "Relu": _UNARY_13,
    "Ceil": _UNARY_13,
    "Clip": _UNARY_13,
    "Dropout": _UNARY_13,
    "Exp": _UNARY_13,
    "Floor": _UNARY_13,
    "Log": _UNARY_13,
    "Neg": _UNARY_13,
    "Reciprocal": _UNARY_13,
    "Sigmoid": _UNARY_13,
    "Sign": _UNARY_13,
    "Sqrt": _UNARY_13,
    "Tanh": _UNARY_13,
    "Max": _BINARY_13,
    "Mean": _BINARY_13,
    "Min": _BINARY_13,
    "Sum": _BINARY_13,
    "Add": _BINARY_13,
    "Sub": _BINARY_13,
    "Mul": _BINARY_13,
    "Div": _BINARY_13,
    "Pow": "({T}[2, 3] a, float[2, 3] b) => ({T}[2, 3] y) {{ y = Pow(a, b) }}",
    "Equal": _COMPARE_13,
    "Greater": _COMPARE_13,
    "Less": _COMPARE_13,
    "ArgMax": "({T}[2, 3] x) => (int64[1, 3] y) {{ y = ArgMax<axis = 0>(x) }}",
    "ArgMin": "({T}[2, 3] x) => (int64[1, 3] y) {{ y = ArgMin<axis = 0>(x) }}",
    "Cast": "({T}[2, 3] x) => (float[2, 3] y) {{ y = Cast<to = 1>(x) }}",
    "Concat": "({T}[2, 3] a, {T}[2, 3] b) => ({T}[4, 3] y) {{ y = Concat<axis = 0>(a, b) }}",
    "DepthToSpace": "({T}[1, 4, 2, 2] x) => ({T}[1, 1, 4, 4] y) {{ y = DepthToSpace<blocksize = 2>(x) }}",
    "SpaceToDepth": "({T}[1, 1, 4, 4] x) => ({T}[1, 4, 2, 2] y) {{ y = SpaceToDepth<blocksize = 2>(x) }}",
    "Expand": "({T}[3, 1] x) => ({T}[3, 4] y) <int64[2] s = {{3, 4}}> {{ y = Expand(x, s) }}",
    "Flatten": "({T}[2, 3, 4] x) => ({T}[2, 12] y) {{ y = Flatten<axis = 1>(x) }}",
    "Gather": "({T}[3, 4] x, int64[2] i) => ({T}[2, 4] y) {{ y = Gather<axis = 0>(x, i) }}",
    "GatherElements": "({T}[3, 4] x, int64[3, 4] i) => ({T}[3, 4] y) {{ y = GatherElements<axis = 0>(x, i) }}",
    "GatherND": "({T}[3, 4] x, int64[2, 1] i) => ({T}[2, 4] y) {{ y = GatherND(x, i) }}",
    "Gemm": "({T}[2, 3] a, {T}[3, 4] b) => ({T}[2, 4] y) {{ y = Gemm(a, b) }}",
    "MatMul": "({T}[2, 3] a, {T}[3, 4] b) => ({T}[2, 4] y) {{ y = MatMul(a, b) }}",
    "IsNaN": "({T}[2, 3] x) => (bool[2, 3] y) {{ y = IsNaN(x) }}",
    "LRN": "({T}[1, 3, 2, 2] x) => ({T}[1, 3, 2, 2] y) {{ y = LRN<size = 3>(x) }}",
    "MeanVarianceNormalization": "({T}[1, 3, 2, 2] x) => ({T}[1, 3, 2, 2] y) {{ y = MeanVarianceNormalization(x) }}",
    "Mod": "({T}[2, 3] a, {T}[2, 3] b) => ({T}[2, 3] y) {{ y = Mod<fmod = 1>(a, b) }}",
    "NonZero": "({T}[2, 3] x) => (int64[2, N] y) {{ y = NonZero(x) }}",
    "ReduceMax": "({T}[2, 3] x) => ({T}[1, 3] y) {{ y = ReduceMax<axes = [0]>(x) }}",
    "ReduceMin": "({T}[2, 3] x) => ({T}[1, 3] y) {{ y = ReduceMin<axes = [0]>(x) }}",
    "ReduceProd": "({T}[2, 3] x) => ({T}[1, 3] y) {{ y = ReduceProd<axes = [0]>(x) }}",
    "ReduceL1": "({T}[2, 3] x) => ({T}[1, 3] y) {{ y = ReduceL1<axes = [0]>(x) }}",
    "ReduceL2": "({T}[2, 3] x) => ({T}[1, 3] y) {{ y = ReduceL2<axes = [0]>(x) }}",
    "ReduceLogSum": "({T}[2, 3] x) => ({T}[1, 3] y) {{ y = ReduceLogSum<axes = [0]>(x) }}",
    "ReduceLogSumExp": "({T}[2, 3] x) => ({T}[1, 3] y) {{ y = ReduceLogSumExp<axes = [0]>(x) }}",
    "ReduceMean": "({T}[2, 3] x) => ({T}[1, 3] y) {{ y = ReduceMean<axes = [0]>(x) }}",
    "ReduceSumSquare": "({T}[2, 3] x) => ({T}[1, 3] y) {{ y = ReduceSumSquare<axes = [0]>(x) }}",
    "Reshape": "({T}[2, 3] x) => ({T}[3, 2] y) <int64[2] s = {{3, 2}}> {{ y = Reshape(x, s) }}",
    "Shape": "({T}[2, 3] x) => (int64[2] y) {{ y = Shape(x) }}",
    "ScatterElements": "({T}[3, 3] d, int64[2, 3] i, {T}[2, 3] u) => ({T}[3, 3] y) {{ y = ScatterElements(d, i, u) }}",
    "ScatterND": "({T}[4, 5] d, int64[2, 1] i, {T}[2, 5] u) => ({T}[4, 5] y) {{ y = ScatterND(d, i, u) }}",
    "Size": "({T}[2, 3] x) => (int64 y) {{ y = Size(x) }}",
    "Slice": "({T}[3, 4] x) => ({T}[2, 4] y) <int64[1] s = {{0}}, int64[1] e = {{2}}> {{ y = Slice(x, s, e) }}",
    "SoftmaxCrossEntropyLoss": "({T}[2, 3] s, int64[2] l) => ({T} y) {{ y = SoftmaxCrossEntropyLoss(s, l) }}",
    "Tile": "({T}[2, 3] x) => ({T}[4, 6] y) <int64[2] r = {{2, 2}}> {{ y = Tile(x, r) }}",
    "Transpose": "({T}[2, 3] x) => ({T}[3, 2] y) {{ y = Transpose(x) }}",
}

# Downgrades from opset `from_opset` to `from_opset - 1` whose only schema change
# was a wider type constraint. Each entry maps (op, from_opset) to a single-node
# graph template, element types allowed at both opsets, and the element types
# new in `from_opset`, which the downgrade must reject.
_NEW_IN_ARITHMETIC_14 = ["uint8", "int8", "uint16", "int16"]
TYPE_WIDENING_DOWNGRADES = {
    ("Add", 14): (_BINARY_13, ["float", "int32"], _NEW_IN_ARITHMETIC_14),
    ("Sub", 14): (_BINARY_13, ["float", "int64"], _NEW_IN_ARITHMETIC_14),
    ("Div", 14): (_BINARY_13, ["double", "uint32"], _NEW_IN_ARITHMETIC_14),
    ("Relu", 14): (
        _UNARY_13,
        ["float", "bfloat16"],
        ["int8", "int16", "int32", "int64"],
    ),
    ("CumSum", 14): (
        "({T}[2, 3] x, int64 axis) => ({T}[2, 3] y) {{ y = CumSum(x, axis) }}",
        ["float", "int32"],
        ["float16", "bfloat16"],
    ),
    ("Erf", 13): (_UNARY_13, ["float", "float16"], ["bfloat16"]),
    ("GlobalMaxPool", 22): (
        "({T}[1, 3, 4, 4] x) => ({T}[1, 3, 1, 1] y) {{ y = GlobalMaxPool(x) }}",
        ["float", "double"],
        ["bfloat16"],
    ),
}


class TestVersionConverter:
    @pytest.mark.parametrize("initial_version,target_version", [(28, 29), (29, 28)])
    @pytest.mark.parametrize("outer_mvn", [False, True])
    def test_nested_capture_shadows_outer_type(
        self, initial_version, target_version, outer_mvn
    ) -> None:
        leaf = onnx.parser.parse_graph(
            """leaf () => (float[2] Z) {
                Z = MeanVarianceNormalization <axes = [0]> (X)
            }"""
        )
        if outer_mvn:
            leaf = helper.make_graph(
                [helper.make_node("Identity", ["X"], ["Z"])],
                "leaf",
                [],
                [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [2])],
            )
        body = helper.make_graph(
            [
                helper.make_node("Identity", ["keep_going"], ["next_condition"]),
                helper.make_node(
                    "If", ["keep_going"], ["next_X"], then_branch=leaf, else_branch=leaf
                ),
            ],
            "body",
            [
                helper.make_tensor_value_info("iteration", TensorProto.INT64, []),
                helper.make_tensor_value_info("keep_going", TensorProto.BOOL, []),
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [2]),
            ],
            [
                helper.make_tensor_value_info("next_condition", TensorProto.BOOL, []),
                helper.make_tensor_value_info("next_X", TensorProto.FLOAT, [2]),
            ],
        )
        outer_nodes = []
        if outer_mvn:
            outer_nodes.append(
                helper.make_node(
                    "MeanVarianceNormalization", ["outer_input"], ["X"], axes=[0]
                )
            )
        outer_nodes.append(
            helper.make_node(
                "Loop", ["trip_count", "cond", "initial"], ["Y"], body=body
            )
        )
        model = helper.make_model(
            helper.make_graph(
                outer_nodes,
                "outer",
                [
                    helper.make_tensor_value_info(
                        "outer_input" if outer_mvn else "X", TensorProto.DOUBLE, [3]
                    )
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
                initializer=[
                    onnx.numpy_helper.from_array(
                        np.array(1, dtype=np.int64), name="trip_count"
                    ),
                    onnx.numpy_helper.from_array(np.array(True), name="cond"),
                    onnx.numpy_helper.from_array(
                        np.array([1, 3], dtype=np.float32), name="initial"
                    ),
                ],
            ),
            opset_imports=[helper.make_opsetid("", initial_version)],
        )
        converted = onnx.version_converter.convert_version(model, target_version)
        checker.check_model(converted, full_check=True)
        converted_body = next(
            attr.g
            for node in converted.graph.node
            if node.op_type == "Loop"
            for attr in node.attribute
            if attr.name == "body"
        )
        output = ReferenceEvaluator(converted_body, opsets={"": target_version}).run(
            None,
            {
                "iteration": np.array(0, dtype=np.int64),
                "keep_going": np.array(True),
                "X": np.array([1, 3], dtype=np.float32),
            },
        )[1]
        assert output.dtype == np.float32
        np.testing.assert_allclose(output, [1, 3] if outer_mvn else [-1, 1])

    @pytest.mark.parametrize("initial_version,target_version", [(28, 29), (29, 28)])
    def test_sibling_branches_without_captures(
        self, initial_version, target_version
    ) -> None:
        branch = helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    [],
                    ["value"],
                    value=helper.make_tensor("v", TensorProto.FLOAT, [1], [1]),
                )
            ],
            "branch",
            [],
            [helper.make_tensor_value_info("value", TensorProto.FLOAT, [1])],
        )
        count = 64
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "If",
                        ["cond"],
                        [f"Y{i}"],
                        then_branch=branch,
                        else_branch=branch,
                    )
                    for i in range(count)
                ],
                "siblings",
                [helper.make_tensor_value_info("cond", TensorProto.BOOL, [])],
                [
                    helper.make_tensor_value_info(f"Y{i}", TensorProto.FLOAT, [1])
                    for i in range(count)
                ],
            ),
            opset_imports=[helper.make_opsetid("", initial_version)],
        )
        converted = onnx.version_converter.convert_version(model, target_version)
        checker.check_model(converted, full_check=True)
        outputs = ReferenceEvaluator(converted).run(None, {"cond": np.array(True)})
        assert len(outputs) == count
        for output in outputs:
            np.testing.assert_array_equal(output, np.array([1], dtype=np.float32))

    @pytest.mark.parametrize("initial_version,target_version", [(28, 29), (29, 28)])
    @pytest.mark.parametrize("sparse", [False, True])
    def test_nested_capture_local_initializer(
        self, initial_version, target_version, sparse
    ) -> None:
        leaf = onnx.parser.parse_graph(
            """leaf () => (float[2] Y) {
                Y = MeanVarianceNormalization <axes = [0]> (X)
            }"""
        )
        branch = helper.make_graph(
            [
                helper.make_node(
                    "If", ["cond"], ["Z"], then_branch=leaf, else_branch=leaf
                )
            ],
            "branch",
            [],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [2])],
        )
        values = np.array([1, 3], dtype=np.float32)
        if sparse:
            branch.sparse_initializer.append(
                helper.make_sparse_tensor(
                    onnx.numpy_helper.from_array(values, name="X"),
                    onnx.numpy_helper.from_array(np.array([0, 1], dtype=np.int64)),
                    [2],
                )
            )
        else:
            branch.initializer.append(onnx.numpy_helper.from_array(values, name="X"))
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "If", ["cond"], ["Y"], then_branch=branch, else_branch=branch
                    )
                ],
                "outer",
                [
                    helper.make_tensor_value_info("X", TensorProto.FLOAT, [2]),
                    helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
            ),
            opset_imports=[helper.make_opsetid("", initial_version)],
        )
        if sparse:
            with pytest.raises(
                onnx.version_converter.ConvertError,
                match="Sparse initializers are not supported",
            ):
                onnx.version_converter.convert_version(model, target_version)
            return
        converted = onnx.version_converter.convert_version(model, target_version)
        checker.check_model(converted, full_check=True)
        converted_branch = next(
            attr.g
            for attr in converted.graph.node[0].attribute
            if attr.name == "then_branch"
        )
        np.testing.assert_array_equal(
            onnx.numpy_helper.to_array(converted_branch.initializer[0]), values
        )
        output = ReferenceEvaluator(converted_branch, opsets={"": target_version}).run(
            None, {"cond": np.array(True)}
        )[0]
        assert output.dtype == np.float32
        np.testing.assert_allclose(output, [-1, 1])

    @pytest.mark.parametrize("ir_version", [None, 0, 1])
    def test_unparsable_graph_is_rejected(self, ir_version) -> None:
        model = helper.make_model(
            helper.make_graph([], "empty", [], []),
            opset_imports=[helper.make_opsetid("", 28)],
        )
        if ir_version is None:
            model.ClearField("ir_version")
        else:
            model.ir_version = ir_version
        with pytest.raises(RuntimeError, match="unable to parse input model"):
            onnx.version_converter.convert_version(model, 29)

    @pytest.mark.parametrize(
        ("initial_version", "target_version"), [(28, 29), (29, 28)]
    )
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("intermediate", [False, True])
    @pytest.mark.parametrize("initializer", [False, True])
    @pytest.mark.parametrize(
        ("tensor_type", "dtype"),
        [
            ("float", np.float32),
            ("float16", np.float16),
            ("bfloat16", ml_dtypes.bfloat16),
            ("double", np.float64),
        ],
    )
    def test_mvn_captured_input(
        self,
        initial_version,
        target_version,
        nested,
        intermediate,
        initializer,
        tensor_type,
        dtype,
    ) -> None:
        prefix = "A = Identity (X)" if intermediate else ""
        captured = "A" if intermediate else "X"
        branch = onnx.parser.parse_graph(
            f"""
            branch () => ({tensor_type}[2] Z) {{
                Z = MeanVarianceNormalization <axes = [0]> ({captured})
            }}
            """
        )
        if nested:
            branch = helper.make_graph(
                [
                    helper.make_node(
                        "If", ["cond"], ["Z"], then_branch=branch, else_branch=branch
                    )
                ],
                "nested",
                [],
                [
                    helper.make_tensor_value_info(
                        "Z", helper.np_dtype_to_tensor_dtype(np.dtype(dtype)), [2]
                    )
                ],
            )
        model = onnx.parser.parse_model(
            f"""
            <ir_version: 13, opset_import: ["" : {initial_version}]>
            mvn ({tensor_type}[2] X, bool cond) => ({tensor_type}[2] Y) {{
                {prefix}
                Y = If (cond)
            }}
            """
        )
        model.graph.node[-1].attribute.extend(
            [
                helper.make_attribute("then_branch", branch),
                helper.make_attribute("else_branch", branch),
            ]
        )
        x = np.array([1.0, 3.0], dtype=dtype)
        feeds = {"cond": np.array(True)}
        if initializer:
            del model.graph.input[0]
            model.graph.initializer.append(onnx.numpy_helper.from_array(x, name="X"))
        else:
            feeds["X"] = x
        checker.check_model(model)
        expected = ReferenceEvaluator(model).run(None, feeds)[0]
        converted = onnx.version_converter.convert_version(model, target_version)
        checker.check_model(converted, full_check=True)
        got = ReferenceEvaluator(converted).run(None, feeds)[0]
        assert got.dtype == dtype
        np.testing.assert_allclose(got.astype(np.float64), expected.astype(np.float64))

    @pytest.mark.parametrize(
        ("initial_version", "target_version"), [(28, 29), (29, 28)]
    )
    def test_mvn_unannotated_custom_input(
        self, initial_version, target_version
    ) -> None:
        model = onnx.parser.parse_model(
            f"""
            <ir_version: 13, opset_import: ["" : {initial_version}, "custom" : 1]>
            mvn (float[2] X) => (float[2] Y) {{
                A = custom.CustomIdentity (X)
                Y = MeanVarianceNormalization <axes = [0]> (A)
            }}
            """
        )

        class CustomIdentity(OpRun):
            op_domain = "custom"

            def _run(self, X):
                return (X,)

        checker.check_model(model)
        converted = onnx.version_converter.convert_version(model, target_version)
        checker.check_model(converted, full_check=True)
        feeds = {"X": np.array([1.0, 3.0], dtype=np.float32)}
        expected = ReferenceEvaluator(model, new_ops=[CustomIdentity]).run(None, feeds)[
            0
        ]
        got = ReferenceEvaluator(converted, new_ops=[CustomIdentity]).run(None, feeds)[
            0
        ]
        assert got.dtype == expected.dtype
        np.testing.assert_allclose(got, expected)

    def _converted(
        self,
        graph: GraphProto,
        initial_version: OperatorSetIdProto,
        target_version: int,
    ) -> ModelProto:
        orig_model = helper.make_model(
            graph, producer_name="onnx-test", opset_imports=[initial_version]
        )
        # print(type(orig_model))
        converted_model = onnx.version_converter.convert_version(
            orig_model, target_version
        )
        checker.check_model(converted_model)
        return converted_model

    # Test 1: Backwards Incompatible Conversion: Reshape: 8 -> 2
    def test_backwards_incompatible(self) -> None:
        def test() -> None:
            nodes = [
                helper.make_node("Add", ["W", "Z"], ["shape"]),
                helper.make_node("Reshape", ["X", "shape"], ["A"]),
                helper.make_node("Add", ["A", "W"], ["Y"]),
            ]
            graph = helper.make_graph(
                nodes,
                "test",
                [
                    helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,)),
                    helper.make_tensor_value_info("W", TensorProto.FLOAT, (1,)),
                    helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1,)),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
            )
            self._converted(graph, helper.make_operatorsetid("", 8), 2)

        with pytest.raises(RuntimeError):
            test()

    # Test 2: Backwards Compatible Conversion (No Adaptations): Add: 3 -> 2
    def test_backwards_compatible(self) -> None:
        nodes = [helper.make_node("Add", ["X1", "X2"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X1", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("X2", TensorProto.FLOAT, (5,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 3), 2)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Add"
        assert converted_model.opset_import[0].version == 2

    # Test 3: Non-Existent Op Conversion: Cos: 8 -> 6
    def test_non_existent_op(self) -> None:
        def test() -> None:
            nodes = [helper.make_node("Cos", ["X"], ["Y"])]
            graph = helper.make_graph(
                nodes,
                "test",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,))],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
            )
            self._converted(graph, helper.make_operatorsetid("", 8), 6)

        with pytest.raises(RuntimeError):
            test()

    def test_rejects_captured_node_without_output(self) -> None:
        nested_graph = helper.make_graph(
            [helper.make_node("Captured", ["X"], [], domain="custom")],
            "nested",
            [],
            [],
        )
        carrier = helper.make_node(
            "NestedCarrier",
            ["X"],
            [],
            domain="custom",
            payload=nested_graph,
        )
        graph = helper.make_graph(
            [helper.make_node("Flatten", ["X"], ["Y"]), carrier],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.INT32, (2, 2))],
            [helper.make_tensor_value_info("Y", TensorProto.INT32, (2, 2))],
        )
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_operatorsetid("", 9),
                helper.make_operatorsetid("custom", 1),
            ],
        )
        checker.check_model(model)

        with pytest.raises(
            onnx.version_converter.ConvertError,
            match="Captured node must have exactly one output",
        ):
            onnx.version_converter.convert_version(model, 8)

    # A graph output that nothing produces must raise (ConvertError), not crash.
    # Regression test for a SEGV in graphProtoToGraph when a top-level
    # graph output name was absent from the value map.
    def test_undefined_output(self) -> None:
        def test() -> None:
            nodes = [helper.make_node("Identity", ["X"], ["Y"])]
            # "Z" is listed as a graph output but nothing produces it.
            graph = helper.make_graph(
                nodes,
                "test",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1,))],
                [helper.make_tensor_value_info("Z", TensorProto.FLOAT, (1,))],
            )
            self._converted(graph, helper.make_operatorsetid("", 13), 14)

        with pytest.raises(onnx.version_converter.ConvertError):
            test()

    # A node input that nothing produces must raise, not crash.
    def test_undefined_input(self) -> None:
        def test() -> None:
            # "W" is consumed but is neither a graph input nor an initializer.
            nodes = [helper.make_node("Add", ["X", "W"], ["Y"])]
            graph = helper.make_graph(
                nodes,
                "test",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1,))],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1,))],
            )
            self._converted(graph, helper.make_operatorsetid("", 13), 14)

        with pytest.raises(onnx.version_converter.ConvertError):
            test()

    def test_extend_supported_types_rejects_missing_output(self) -> None:
        node = helper.make_node("Flatten", ["X"], [])
        graph = helper.make_graph(
            [node],
            "malformed_flatten",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3))],
            [],
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_operatorsetid("", 9)],
        )

        # convert_version runs shape inference before conversion, so Flatten's
        # own shape-inference function rejects the missing output first; the
        # adapter's ONNX_ASSERTM guard is defense-in-depth for callers that
        # reach ExtendSupportedTypes without going through shape inference.
        with pytest.raises((RuntimeError, shape_inference.InferenceError)):
            onnx.version_converter.convert_version(model, 8)

    # A nested (subgraph) output that resolves to a value captured from the
    # enclosing scope is handled via a dummy node, not a crash. Exercises the
    # captured-value path of graphProtoToGraph (nested=True).
    def test_nested_captured_output(self) -> None:
        # Each If branch has no nodes and an output ("X") defined only in the
        # enclosing graph, so the branch import hits the captured-value path.
        then_branch = helper.make_graph(
            [],
            "then",
            [],
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1,))],
        )
        else_branch = helper.make_graph(
            [],
            "else",
            [],
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1,))],
        )
        if_node = helper.make_node(
            "If", ["cond"], ["Y"], then_branch=then_branch, else_branch=else_branch
        )
        graph = helper.make_graph(
            [if_node],
            "test",
            [
                helper.make_tensor_value_info("cond", TensorProto.BOOL, (1,)),
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1,))],
        )
        orig_model = helper.make_model(
            graph,
            producer_name="onnx-test",
            opset_imports=[helper.make_operatorsetid("", 13)],
        )
        converted = onnx.version_converter.convert_version(orig_model, 14)
        assert [o.name for o in converted.graph.output] == ["Y"]

    # Test Add Adapter: 8 -> 5
    def test_add_8_5(self) -> None:
        nodes = [helper.make_node("Add", ["X1", "X2"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X1", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("X2", TensorProto.FLOAT, (1,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 8), 5)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Add"
        assert converted_model.opset_import[0].version == 5

    # Test Add Adapter: 5 -> 8
    def test_add_5_8(self) -> None:
        nodes = [helper.make_node("Add", ["X1", "X2"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X1", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("X2", TensorProto.FLOAT, (1,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 5), 8)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Add"
        assert converted_model.opset_import[0].version == 8

    # Test Add Adapter: 5 -> 8, requiring insertion of an Unsqueeze node
    def test_add_5_8_with_unsqueeze(self) -> None:
        nodes = [helper.make_node("Add", ["X1", "X2"], ["Y"], axis=0, broadcast=1)]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X1", TensorProto.FLOAT, (5, 2)),
                helper.make_tensor_value_info("X2", TensorProto.FLOAT, (5,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5, 2))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 5), 8)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Unsqueeze"
        assert converted_model.graph.node[1].op_type == "Add"
        assert converted_model.opset_import[0].version == 8

    # Test Mul Adapter: 8 -> 5
    def test_mul_8_5(self) -> None:
        nodes = [helper.make_node("Mul", ["X1", "X2"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X1", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("X2", TensorProto.FLOAT, (1,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 8), 5)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Mul"
        assert converted_model.opset_import[0].version == 5

    # Test Mul Adapter: 5 -> 8
    def test_mul_5_8(self) -> None:
        nodes = [helper.make_node("Mul", ["X1", "X2"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X1", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("X2", TensorProto.FLOAT, (1,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 5), 8)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Mul"
        assert converted_model.opset_import[0].version == 8

    @staticmethod
    def _type_widening_model(
        op_name: str, from_opset: int, elem_type: str
    ) -> ModelProto:
        graph = TYPE_WIDENING_DOWNGRADES[op_name, from_opset][0].format(
            T=elem_type, op=op_name
        )
        return onnx.parser.parse_model(
            f'<ir_version: 10, opset_import: ["" : {from_opset}]>\ng {graph}'
        )

    @pytest.mark.parametrize(
        ("op_name", "from_opset", "elem_type"),
        [
            (*key, elem_type)
            for key, entry in TYPE_WIDENING_DOWNGRADES.items()
            for elem_type in entry[1]
        ],
    )
    def test_type_widening_downgrade_success(
        self, op_name: str, from_opset: int, elem_type: str
    ) -> None:
        model = self._type_widening_model(op_name, from_opset, elem_type)
        converted = onnx.version_converter.convert_version(model, from_opset - 1)
        assert converted.opset_import[0].version == from_opset - 1
        assert [n.op_type for n in converted.graph.node] == [op_name]
        checker.check_model(converted, full_check=True)

    @pytest.mark.parametrize(
        ("op_name", "from_opset", "elem_type"),
        [
            (*key, elem_type)
            for key, entry in TYPE_WIDENING_DOWNGRADES.items()
            for elem_type in entry[2]
        ],
    )
    def test_type_widening_downgrade_new_type_fails(
        self, op_name: str, from_opset: int, elem_type: str
    ) -> None:
        model = self._type_widening_model(op_name, from_opset, elem_type)
        checker.check_model(model, full_check=True)
        with pytest.raises(
            RuntimeError,
            match=rf"operator '{op_name}' is unallowed for Opset Version {from_opset - 1}",
        ):
            onnx.version_converter.convert_version(model, from_opset - 1)

    # NegativeLogLikelihoodLoss 13 -> 12: the schemas differ only in documentation
    # formatting and in how the function body is expressed.
    @pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
    def test_negative_log_likelihood_loss_13_12(self, reduction: str) -> None:
        output = "float[2, 4]" if reduction == "none" else "float"
        model = onnx.parser.parse_model(f"""
            <ir_version: 7, opset_import: ["" : 13]>
            g (float[2, 3, 4] x, int64[2, 4] t, float[3] w) => ({output} y) {{
                y = NegativeLogLikelihoodLoss<reduction = "{reduction}", ignore_index = 1>(x, t, w)
            }}
        """)
        converted = onnx.version_converter.convert_version(model, 12)
        assert converted.opset_import[0].version == 12
        node = converted.graph.node[0]
        assert node.op_type == "NegativeLogLikelihoodLoss"
        assert {a.name: helper.get_attribute_value(a) for a in node.attribute} == {
            "reduction": reduction.encode(),
            "ignore_index": 1,
        }
        checker.check_model(converted, full_check=True)

    def test_mul_14_13_float(self) -> None:
        nodes = [helper.make_node("Mul", ["X1", "X2"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X1", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("X2", TensorProto.FLOAT, (5,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )

        converted_model = self._converted(graph, helper.make_operatorsetid("", 14), 13)

        assert converted_model.graph.node[0].op_type == "Mul"
        assert (
            converted_model.graph.output[0].type.tensor_type.elem_type
            == TensorProto.FLOAT
        )
        assert converted_model.opset_import[0].version == 13

    @pytest.mark.parametrize(
        "data_type",
        [
            TensorProto.UINT8,
            TensorProto.INT8,
            TensorProto.UINT16,
            TensorProto.INT16,
        ],
    )
    def test_mul_14_13_rejects_opset14_only_types(self, data_type: int) -> None:
        nodes = [helper.make_node("Mul", ["X1", "X2"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X1", data_type, (5,)),
                helper.make_tensor_value_info("X2", data_type, (5,)),
            ],
            [helper.make_tensor_value_info("Y", data_type, (5,))],
        )

        with pytest.raises(
            RuntimeError, match=r"operator 'Mul' is unallowed for Opset Version 13"
        ):
            self._converted(graph, helper.make_operatorsetid("", 14), 13)

    @staticmethod
    def _reshape_14_model(allowzero: int | None) -> ModelProto:
        attr = "" if allowzero is None else f"<allowzero = {allowzero}>"
        return onnx.parser.parse_model(f"""
            <ir_version: 8, opset_import: ["" : 14]>
            g (float[2, 3, 4] x) => (float[2, 12] y)
                <int64[2] s = {{2, -1}}>
            {{
                y = Reshape{attr}(x, s)
            }}
        """)

    # Reshape 14 -> 13: allowzero (new in 14) is removed when it has its default value
    @pytest.mark.parametrize("allowzero", [None, 0])
    def test_reshape_14_13(self, allowzero: int | None) -> None:
        converted = onnx.version_converter.convert_version(
            self._reshape_14_model(allowzero), 13
        )
        assert converted.opset_import[0].version == 13
        assert [n.op_type for n in converted.graph.node] == ["Reshape"]
        assert not converted.graph.node[0].attribute
        checker.check_model(converted, full_check=True)

    def test_reshape_14_13_allowzero_fails(self) -> None:
        with pytest.raises(RuntimeError, match="allowzero must have value 0"):
            onnx.version_converter.convert_version(self._reshape_14_model(1), 13)

    @pytest.mark.parametrize("allowzero", [None, 0])
    def test_reshape_14_12(self, allowzero: int | None) -> None:
        converted = onnx.version_converter.convert_version(
            self._reshape_14_model(allowzero), 12
        )
        assert converted.opset_import[0].version == 12
        assert [n.op_type for n in converted.graph.node] == ["Reshape"]
        assert not converted.graph.node[0].attribute
        checker.check_model(converted, full_check=True)

    # Test Gemm Adapter: 1 -> 8
    def test_gemm_up(self) -> None:
        nodes = [helper.make_node("Gemm", ["A", "B", "C"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info(
                    "A",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                ),
                helper.make_tensor_value_info(
                    "B",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                ),
                helper.make_tensor_value_info(
                    "C",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                ),
            ],
            [
                helper.make_tensor_value_info(
                    "Y",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                )
            ],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 1), 8)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Gemm"
        assert converted_model.opset_import[0].version == 8

    # Test Gemm Adapter: 8 -> 1
    def test_gemm_down(self) -> None:
        nodes = [helper.make_node("Gemm", ["A", "B", "C"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info(
                    "A",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                ),
                helper.make_tensor_value_info(
                    "B",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                ),
                helper.make_tensor_value_info(
                    "C",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                ),
            ],
            [
                helper.make_tensor_value_info(
                    "Y",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                )
            ],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 8), 1)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Gemm"
        assert converted_model.opset_import[0].version == 1

    def test_gemm_7_6_rejects_1d_input(self) -> None:
        # Regression test: heap-buffer-overflow when B has rank < 2 (advisory)
        def test() -> None:
            nodes = [helper.make_node("Gemm", ["A", "B", "C"], ["Y"])]
            graph = helper.make_graph(
                nodes,
                "test_gemm_7_6_rejects_1d_input",
                [
                    helper.make_tensor_value_info("A", TensorProto.FLOAT, (4, 3)),
                    helper.make_tensor_value_info("B", TensorProto.FLOAT, (28,)),
                    helper.make_tensor_value_info("C", TensorProto.FLOAT, (4,)),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)],
            )
            self._converted(graph, helper.make_operatorsetid("", 7), 6)

        with pytest.raises(RuntimeError):
            test()

    def test_gemm_6_7_rejects_1d_input(self) -> None:
        # Regression test: heap-buffer-overflow when B has rank < 2 (same pattern, upward)
        def test() -> None:
            nodes = [helper.make_node("Gemm", ["A", "B", "C"], ["Y"])]
            graph = helper.make_graph(
                nodes,
                "test_gemm_6_7_rejects_1d_input",
                [
                    helper.make_tensor_value_info("A", TensorProto.FLOAT, (4, 3)),
                    helper.make_tensor_value_info("B", TensorProto.FLOAT, (28,)),
                    helper.make_tensor_value_info("C", TensorProto.FLOAT, (4,)),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)],
            )
            self._converted(graph, helper.make_operatorsetid("", 6), 7)

        with pytest.raises(RuntimeError):
            test()

    def test_gemm_7_6_rejects_1d_A(self) -> None:
        # Exercises the A-rank guard (B is valid rank-2, A is rank-1).
        def test() -> None:
            nodes = [helper.make_node("Gemm", ["A", "B", "C"], ["Y"])]
            graph = helper.make_graph(
                nodes,
                "test_gemm_7_6_rejects_1d_A",
                [
                    helper.make_tensor_value_info("A", TensorProto.FLOAT, (12,)),
                    helper.make_tensor_value_info("B", TensorProto.FLOAT, (3, 4)),
                    helper.make_tensor_value_info("C", TensorProto.FLOAT, (4,)),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)],
            )
            self._converted(graph, helper.make_operatorsetid("", 7), 6)

        with pytest.raises(RuntimeError):
            test()

    def test_gemm_6_7_rejects_1d_A(self) -> None:
        # Exercises the A-rank guard (B is valid rank-2, A is rank-1).
        def test() -> None:
            nodes = [helper.make_node("Gemm", ["A", "B", "C"], ["Y"])]
            graph = helper.make_graph(
                nodes,
                "test_gemm_6_7_rejects_1d_A",
                [
                    helper.make_tensor_value_info("A", TensorProto.FLOAT, (12,)),
                    helper.make_tensor_value_info("B", TensorProto.FLOAT, (3, 4)),
                    helper.make_tensor_value_info("C", TensorProto.FLOAT, (4,)),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)],
            )
            self._converted(graph, helper.make_operatorsetid("", 6), 7)

        with pytest.raises(RuntimeError):
            test()

    # Test Relu Adapter: 5 -> 7
    def test_relu_5_7(self) -> None:
        nodes = [helper.make_node("Relu", ["X"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 5), 7)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Relu"
        assert converted_model.opset_import[0].version == 7

    # Test Relu Adapter: 7 -> 5
    def test_relu_7_5(self) -> None:
        nodes = [helper.make_node("Relu", ["X"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 7), 5)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Relu"
        assert converted_model.opset_import[0].version == 5

    # Test BatchNormalization Adapter: 8 -> 5
    def test_batch_normalization_8_5(self) -> None:
        nodes = [
            helper.make_node(
                "BatchNormalization", ["X", "scale", "B", "mean", "var"], ["Y"]
            )
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("scale", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("mean", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("var", TensorProto.FLOAT, (1,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 8), 5)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "BatchNormalization"
        assert converted_model.opset_import[0].version == 5

    # Test BatchNormalization Adapter: 5 -> 8
    def test_batch_normalization_5_8(self) -> None:
        nodes = [
            helper.make_node(
                "BatchNormalization", ["X", "scale", "B", "mean", "var"], ["Y"]
            )
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("scale", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("mean", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("var", TensorProto.FLOAT, (1,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 5), 8)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "BatchNormalization"
        assert converted_model.opset_import[0].version == 8

    # Test Concat Adapter: 3 -> 5
    def test_concat_3_5(self) -> None:
        nodes = [
            helper.make_node("Concat", ["X1", "X2", "X3", "X4", "X5"], ["Y"], axis=0)
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X1", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("X2", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("X3", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("X4", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("X5", TensorProto.FLOAT, (1,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 3), 5)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Concat"
        assert converted_model.opset_import[0].version == 5

    # Test Concat Adapter: 5 -> 3
    def test_concat_5_3(self) -> None:
        nodes = [
            helper.make_node("Concat", ["X1", "X2", "X3", "X4", "X5"], ["Y"], axis=0)
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("X1", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("X2", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("X3", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("X4", TensorProto.FLOAT, (1,)),
                helper.make_tensor_value_info("X5", TensorProto.FLOAT, (1,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 5), 3)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Concat"
        assert converted_model.opset_import[0].version == 3

    # Test Reshape Adapter: 6 -> 4
    def test_reshape_6_4(self) -> None:
        nodes = [
            helper.make_node(
                "Constant",
                [],
                ["shape"],
                value=helper.make_tensor("", TensorProto.INT64, [1], [5]),
            ),
            helper.make_node("Reshape", ["X", "shape"], ["Y"]),
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 6), 4)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Reshape"
        assert converted_model.opset_import[0].version == 4

    # Test Reshape Adapter: 4 -> 6
    def test_reshape_4_6(self) -> None:
        nodes = [helper.make_node("Reshape", ["X"], ["Y"], shape=[5])]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 4), 6)
        assert converted_model.graph.node[0].op_type == "Reshape"
        assert len(converted_model.graph.initializer) == 1
        assert converted_model.graph.initializer[0].data_type == TensorProto.INT64
        assert converted_model.opset_import[0].version == 6

    # Test Sum Adapter: 7 -> 8
    def test_sum_7_8(self) -> None:
        nodes = [
            helper.make_node(
                "Sum", ["data_0", "data_1", "data_2", "data_3", "data_4"], ["sum"]
            )
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("data_0", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_1", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_2", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_3", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_4", TensorProto.FLOAT, (5,)),
            ],
            [helper.make_tensor_value_info("sum", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 7), 8)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Sum"
        assert converted_model.opset_import[0].version == 8

    # Test Sum Adapter: 5 -> 8
    def test_sum_5_8(self) -> None:
        nodes = [
            helper.make_node(
                "Sum", ["data_0", "data_1", "data_2", "data_3", "data_4"], ["sum"]
            )
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("data_0", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_1", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_2", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_3", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_4", TensorProto.FLOAT, (5,)),
            ],
            [helper.make_tensor_value_info("sum", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 5), 8)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Sum"
        assert converted_model.opset_import[0].version == 8

    # Test Sum Adapter: 8 -> 5
    def test_sum_8_5(self) -> None:
        nodes = [
            helper.make_node(
                "Sum", ["data_0", "data_1", "data_2", "data_3", "data_4"], ["sum"]
            )
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info("data_0", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_1", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_2", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_3", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("data_4", TensorProto.FLOAT, (5,)),
            ],
            [helper.make_tensor_value_info("sum", TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 8), 5)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Sum"
        assert converted_model.opset_import[0].version == 5

    # Test AveragePool Adapter: 1 -> 8
    def test_averagepool_up(self) -> None:
        nodes = [helper.make_node("AveragePool", ["X"], ["Y"], kernel_shape=[1, 1])]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 5, 5, 5))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5, 5, 5, 5))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 1), 8)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "AveragePool"
        assert converted_model.opset_import[0].version == 8

    # Test AveragePool Adapter: 8 -> 1
    def test_averagepool_down(self) -> None:
        nodes = [helper.make_node("AveragePool", ["X"], ["Y"], kernel_shape=[1, 1])]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 5, 5, 5))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5, 5, 5, 5))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 8), 1)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "AveragePool"
        assert converted_model.opset_import[0].version == 1

    # Test Dropout Adapter: 1 -> 8
    def test_dropout_up(self) -> None:
        nodes = [helper.make_node("Dropout", ["data"], ["output"], is_test=1)]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info(
                    "data",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                )
            ],
            [
                helper.make_tensor_value_info(
                    "output",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                )
            ],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 1), 8)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Dropout"
        assert converted_model.opset_import[0].version == 8

    # Test Dropout Adapter: 8 -> 1
    def test_dropout_down(self) -> None:
        nodes = [helper.make_node("Dropout", ["data"], ["output"])]
        graph = helper.make_graph(
            nodes,
            "test",
            [
                helper.make_tensor_value_info(
                    "data",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                )
            ],
            [
                helper.make_tensor_value_info(
                    "output",
                    TensorProto.FLOAT,
                    (
                        5,
                        5,
                    ),
                )
            ],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 8), 1)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Dropout"
        assert converted_model.opset_import[0].version == 1

    # Test Max Adapter: 7 -> 8
    def test_max_7_8(self) -> None:
        from_opset = 7
        to_opset = 8
        data_type = TensorProto.FLOAT
        data_shape = (2, 3, 4)

        nodes = [onnx.helper.make_node("Max", inputs=["X"], outputs=["Y"])]

        graph = helper.make_graph(
            nodes,
            "test_max",
            [onnx.helper.make_tensor_value_info("X", data_type, data_shape)],
            [onnx.helper.make_tensor_value_info("Y", data_type, data_shape)],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "Max"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Min Adapter: 7 -> 8
    def test_min_7_8(self) -> None:
        from_opset = 7
        to_opset = 8
        data_type = TensorProto.FLOAT
        data_shape = (2, 3, 4)

        nodes = [onnx.helper.make_node("Min", inputs=["X"], outputs=["Y"])]

        graph = helper.make_graph(
            nodes,
            "test_min",
            [onnx.helper.make_tensor_value_info("X", data_type, data_shape)],
            [onnx.helper.make_tensor_value_info("Y", data_type, data_shape)],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "Min"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Mean Adapter: 7 -> 8
    def test_mean_7_8(self) -> None:
        from_opset = 7
        to_opset = 8
        data_type = TensorProto.FLOAT
        data_shape = (3,)

        nodes = [onnx.helper.make_node("Mean", inputs=["X"], outputs=["Y"])]

        graph = helper.make_graph(
            nodes,
            "test_mean",
            [onnx.helper.make_tensor_value_info("X", data_type, data_shape)],
            [onnx.helper.make_tensor_value_info("Y", data_type, data_shape)],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "Mean"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test MaxPool Adapter: 1 -> 8
    def test_maxpool_up(self) -> None:
        nodes = [helper.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[1, 1])]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 5, 5, 5))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5, 5, 5, 5))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 1), 8)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "MaxPool"
        assert converted_model.opset_import[0].version == 8

    # Test Upsample Adapter: 6 -> 7
    def test_upsample_6_7(self) -> None:
        from_opset = 6
        to_opset = 7
        data_type = TensorProto.FLOAT

        nodes = [
            onnx.helper.make_node(
                "Upsample",
                inputs=["X"],
                outputs=["Y"],
                mode="nearest",
                width_scale=3.0,
                height_scale=2.0,
            )
        ]

        graph = helper.make_graph(
            nodes,
            "test_upsample_6_7",
            [onnx.helper.make_tensor_value_info("X", data_type, [1, 1, 2, 2])],
            [onnx.helper.make_tensor_value_info("Y", data_type, [1, 1, 4, 6])],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert len(converted_model.graph.node) == 1
        assert converted_model.graph.node[0].op_type == "Upsample"
        attribute_names = [
            attr.name for attr in converted_model.graph.node[0].attribute
        ]
        assert "scales" in attribute_names
        assert "width_scale" not in attribute_names
        assert "height_scale" not in attribute_names
        assert converted_model.opset_import[0].version == to_opset

    # Test MaxPool Adapter: 8 -> 1
    def test_maxpool_down(self) -> None:
        nodes = [helper.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[1, 1])]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 5, 5, 5))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (5, 5, 5, 5))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 8), 1)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "MaxPool"
        assert converted_model.opset_import[0].version == 1

    # Test BatchNormalization Adapter: 8 -> 9
    def test_batch_normalization_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = TensorProto.FLOAT

        nodes = [
            helper.make_node(
                "BatchNormalization",
                inputs=["x", "s", "bias", "mean", "var"],
                outputs=["y"],
            )
        ]

        input_shape = (1, 2, 1, 3)
        x = helper.make_tensor_value_info("x", data_type, input_shape)
        scale = helper.make_tensor_value_info("s", data_type, [input_shape[1]])
        B = helper.make_tensor_value_info("bias", data_type, [input_shape[1]])
        mean = helper.make_tensor_value_info("mean", data_type, [input_shape[1]])
        var = helper.make_tensor_value_info("var", data_type, [input_shape[1]])
        y = helper.make_tensor_value_info("y", data_type, input_shape)

        graph = helper.make_graph(
            nodes, "test_batchnormalization_8_9", [x, scale, B, mean, var], [y]
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "BatchNormalization"
        assert converted_model.opset_import[0].version == to_opset

    # Test BatchNormalization Adapter: 9 -> 8
    def test_batchnormalization_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = TensorProto.FLOAT

        nodes = [
            onnx.helper.make_node(
                "BatchNormalization",
                inputs=["X", "scale", "B", "mean", "var"],
                outputs=["Y"],
            )
        ]

        input_shape = (2, 3, 4, 5)
        x = onnx.helper.make_tensor_value_info("X", data_type, input_shape)
        scale = onnx.helper.make_tensor_value_info("scale", data_type, [input_shape[1]])
        B = onnx.helper.make_tensor_value_info("B", data_type, [input_shape[1]])
        mean = onnx.helper.make_tensor_value_info("mean", data_type, [input_shape[1]])
        var = onnx.helper.make_tensor_value_info("var", data_type, [input_shape[1]])
        y = onnx.helper.make_tensor_value_info("Y", data_type, input_shape)

        graph = onnx.helper.make_graph(
            nodes, "test_batchnormalization", [x, scale, B, mean, var], [y]
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "BatchNormalization"
        assert converted_model.opset_import[0].version == to_opset

    # Test Constant Adapter: 8 -> 9
    def test_constant_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = TensorProto.FLOAT

        output_shape = [2, 3, 4]
        output_value = np.arange(24)

        nodes = [
            helper.make_node(
                "Constant",
                inputs=[],
                outputs=["Y"],
                value=helper.make_tensor("", data_type, output_shape, output_value),
            )
        ]

        graph = helper.make_graph(
            nodes,
            "test_constant",
            [],
            [onnx.helper.make_tensor_value_info("Y", data_type, output_shape)],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "Constant"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Constant Adapter: 9 -> 8
    def test_constant_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        output_shape = [2, 3, 4]

        float_graph = helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    inputs=[],
                    outputs=["Y"],
                    value=helper.make_tensor(
                        "",
                        TensorProto.FLOAT,
                        output_shape,
                        np.arange(24, dtype=np.float32),
                    ),
                )
            ],
            "test_constant",
            [],
            [onnx.helper.make_tensor_value_info("Y", TensorProto.FLOAT, output_shape)],
        )
        converted_model = self._converted(
            float_graph, helper.make_operatorsetid("", from_opset), to_opset
        )
        assert converted_model.graph.node[0].op_type == "Constant"
        assert (
            converted_model.graph.output[0].type.tensor_type.elem_type
            == TensorProto.FLOAT
        )
        assert converted_model.opset_import[0].version == to_opset

        uint64_graph = helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    inputs=[],
                    outputs=["Y"],
                    value=helper.make_tensor(
                        "", TensorProto.UINT64, output_shape, np.arange(24)
                    ),
                )
            ],
            "test_constant_uint64",
            [],
            [onnx.helper.make_tensor_value_info("Y", TensorProto.UINT64, output_shape)],
        )
        with pytest.raises(onnx.version_converter.ConvertError):
            self._converted(
                uint64_graph, helper.make_operatorsetid("", from_opset), to_opset
            )

    # Test Flatten Adapter: 8 -> 9
    def test_flatten_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = TensorProto.FLOAT

        nodes = [onnx.helper.make_node("Flatten", inputs=["X"], outputs=["Y"], axis=1)]

        graph = helper.make_graph(
            nodes,
            "test_flatten",
            [onnx.helper.make_tensor_value_info("X", data_type, [2, 3, 4])],
            [onnx.helper.make_tensor_value_info("Y", data_type, [2, 12])],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "Flatten"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Flatten Adapter: 9 -> 8
    def test_flatten_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = TensorProto.UINT64

        nodes = [onnx.helper.make_node("Flatten", inputs=["X"], outputs=["Y"], axis=1)]

        graph = helper.make_graph(
            nodes,
            "test_flatten",
            [onnx.helper.make_tensor_value_info("X", data_type, [2, 3, 4])],
            [onnx.helper.make_tensor_value_info("Y", data_type, [2, 12])],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[1].op_type == "Flatten"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test PRelu Adapter: 8 -> 9
    def test_prelu_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = TensorProto.FLOAT

        nodes = [onnx.helper.make_node("PRelu", inputs=["X", "Slope"], outputs=["Y"])]

        input_shape = [2, 3, 4]
        graph = helper.make_graph(
            nodes,
            "test_prelu",
            [
                onnx.helper.make_tensor_value_info("X", data_type, input_shape),
                onnx.helper.make_tensor_value_info("Slope", data_type, input_shape),
            ],
            [onnx.helper.make_tensor_value_info("Y", data_type, input_shape)],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "PRelu"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test PRelu Adapter: 9 -> 8
    def test_prelu_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = TensorProto.UINT64

        nodes = [onnx.helper.make_node("PRelu", inputs=["X", "Slope"], outputs=["Y"])]

        input_shape = [2, 3, 4]
        graph = helper.make_graph(
            nodes,
            "test_prelu",
            [
                onnx.helper.make_tensor_value_info("X", data_type, input_shape),
                onnx.helper.make_tensor_value_info("Slope", data_type, input_shape),
            ],
            [onnx.helper.make_tensor_value_info("Y", data_type, input_shape)],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[2].op_type == "PRelu"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Greater Adapter: 8 -> 9
    def test_greater_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = TensorProto.FLOAT

        nodes = [onnx.helper.make_node("Greater", inputs=["X1", "X2"], outputs=["Y"])]

        input_shape = [2, 3, 4]
        graph = helper.make_graph(
            nodes,
            "test_greater",
            [
                onnx.helper.make_tensor_value_info("X1", data_type, input_shape),
                onnx.helper.make_tensor_value_info("X2", data_type, input_shape),
            ],
            [onnx.helper.make_tensor_value_info("Y", TensorProto.BOOL, input_shape)],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "Greater"
        assert (
            converted_model.graph.output[0].type.tensor_type.elem_type
            == TensorProto.BOOL
        )
        assert converted_model.opset_import[0].version == to_opset

    # Test Greater Adapter: 9 -> 8
    def test_greater_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = TensorProto.UINT64

        nodes = [onnx.helper.make_node("Greater", inputs=["X1", "X2"], outputs=["Y"])]

        input_shape = [2, 3, 4]
        graph = helper.make_graph(
            nodes,
            "test_greater",
            [
                onnx.helper.make_tensor_value_info("X1", data_type, input_shape),
                onnx.helper.make_tensor_value_info("X2", data_type, input_shape),
            ],
            [onnx.helper.make_tensor_value_info("Y", TensorProto.BOOL, input_shape)],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[2].op_type == "Greater"
        assert (
            converted_model.graph.output[0].type.tensor_type.elem_type
            == TensorProto.BOOL
        )
        assert converted_model.opset_import[0].version == to_opset

    # Test Less Adapter: 8 -> 9
    def test_less_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = TensorProto.FLOAT

        nodes = [onnx.helper.make_node("Less", inputs=["X1", "X2"], outputs=["Y"])]

        input_shape = [2, 3, 4]
        graph = helper.make_graph(
            nodes,
            "test_less",
            [
                onnx.helper.make_tensor_value_info("X1", data_type, input_shape),
                onnx.helper.make_tensor_value_info("X2", data_type, input_shape),
            ],
            [onnx.helper.make_tensor_value_info("Y", TensorProto.BOOL, input_shape)],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "Less"
        assert (
            converted_model.graph.output[0].type.tensor_type.elem_type
            == TensorProto.BOOL
        )
        assert converted_model.opset_import[0].version == to_opset

    # Test Less Adapter: 9 -> 8
    def test_less_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = TensorProto.UINT64

        nodes = [onnx.helper.make_node("Less", inputs=["X1", "X2"], outputs=["Y"])]

        input_shape = [2, 3, 4]
        graph = helper.make_graph(
            nodes,
            "test_less",
            [
                onnx.helper.make_tensor_value_info("X1", data_type, input_shape),
                onnx.helper.make_tensor_value_info("X2", data_type, input_shape),
            ],
            [onnx.helper.make_tensor_value_info("Y", TensorProto.BOOL, input_shape)],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[2].op_type == "Less"
        assert (
            converted_model.graph.output[0].type.tensor_type.elem_type
            == TensorProto.BOOL
        )
        assert converted_model.opset_import[0].version == to_opset

    # Test MatMul Adapter: 8 -> 9
    def test_matmul_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = TensorProto.FLOAT

        nodes = [onnx.helper.make_node("MatMul", inputs=["X1", "X2"], outputs=["Y"])]

        graph = helper.make_graph(
            nodes,
            "test_matmul",
            [
                onnx.helper.make_tensor_value_info("X1", data_type, [3, 4]),
                onnx.helper.make_tensor_value_info("X2", data_type, [4, 3]),
            ],
            [onnx.helper.make_tensor_value_info("Y", data_type, [3, 3])],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "MatMul"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test MatMul Adapter: 9 -> 8
    def test_matmul_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = TensorProto.UINT64

        nodes = [onnx.helper.make_node("MatMul", inputs=["X1", "X2"], outputs=["Y"])]

        graph = helper.make_graph(
            nodes,
            "test_matmul",
            [
                onnx.helper.make_tensor_value_info("X1", data_type, [3, 4]),
                onnx.helper.make_tensor_value_info("X2", data_type, [4, 3]),
            ],
            [onnx.helper.make_tensor_value_info("Y", data_type, [3, 3])],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[2].op_type == "MatMul"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Gemm Adapter: 8 -> 9
    def test_gemm_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = TensorProto.FLOAT

        nodes = [
            onnx.helper.make_node("Gemm", inputs=["X1", "X2", "X3"], outputs=["Y"])
        ]

        graph = helper.make_graph(
            nodes,
            "test_gemm",
            [
                onnx.helper.make_tensor_value_info("X1", data_type, [3, 4]),
                onnx.helper.make_tensor_value_info("X2", data_type, [4, 3]),
                onnx.helper.make_tensor_value_info("X3", data_type, [3, 3]),
            ],
            [onnx.helper.make_tensor_value_info("Y", data_type, [3, 3])],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "Gemm"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Gemm Adapter: 9 -> 8
    def test_gemm_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = TensorProto.UINT64

        nodes = [
            onnx.helper.make_node("Gemm", inputs=["X1", "X2", "X3"], outputs=["Y"])
        ]

        graph = helper.make_graph(
            nodes,
            "test_gemm",
            [
                onnx.helper.make_tensor_value_info("X1", data_type, [3, 4]),
                onnx.helper.make_tensor_value_info("X2", data_type, [4, 3]),
                onnx.helper.make_tensor_value_info("X3", data_type, [3, 3]),
            ],
            [onnx.helper.make_tensor_value_info("Y", data_type, [3, 3])],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[3].op_type == "Gemm"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Upsample Adapter: 8 -> 9
    def test_upsample_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = TensorProto.FLOAT

        nodes = [
            onnx.helper.make_node(
                "Upsample",
                inputs=["X"],
                outputs=["Y"],
                mode="nearest",
                scales=[1.0, 1.0, 2.0, 3.0],
            )
        ]

        graph = helper.make_graph(
            nodes,
            "test_upsample_8_9",
            [onnx.helper.make_tensor_value_info("X", data_type, [1, 1, 2, 2])],
            [onnx.helper.make_tensor_value_info("Y", data_type, [1, 1, 4, 6])],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert len(converted_model.graph.node) == 2
        assert converted_model.graph.node[0].op_type == "Constant"
        assert converted_model.graph.node[1].op_type == "Upsample"
        assert len(converted_model.graph.node[1].attribute) == 1
        assert converted_model.graph.node[1].attribute[0].name == "mode"
        assert converted_model.opset_import[0].version == to_opset

    # Test Helper for Upsample Adapter: 9 -> 8
    def helper_upsample_with_initializer(
        self, raw_scale: bool = False, scale_name: str = "Scales"
    ) -> None:
        from_opset = 9
        to_opset = 8
        data_type = TensorProto.FLOAT

        nodes = [
            onnx.helper.make_node(
                "Upsample", inputs=["X", scale_name], outputs=["Y"], mode="nearest"
            )
        ]

        scale_value = [1.0, 1.0, 2.0, 3.0]
        scale_tensor = onnx.helper.make_tensor(
            scale_name,
            onnx.TensorProto.FLOAT,
            [4],
            bytes(struct.pack("4f", *scale_value)) if raw_scale else scale_value,
            raw_scale,
        )

        graph = helper.make_graph(
            nodes,
            "test_upsample",
            [
                onnx.helper.make_tensor_value_info("X", data_type, [1, 1, 2, 2]),
            ],
            [onnx.helper.make_tensor_value_info("Y", data_type, [1, 1, 4, 6])],
            [scale_tensor],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "Upsample"
        assert len(converted_model.graph.initializer) == 0
        assert len(converted_model.graph.node[0].attribute) == 2
        assert converted_model.graph.node[0].attribute[1].name == "scales"
        assert converted_model.opset_import[0].version == to_opset

    # Test Helper for Upsample Adapter: 9 -> 8
    def helper_upsample_with_constant(self, raw_scale: bool = False) -> None:
        from_opset = 9
        to_opset = 8
        data_type = TensorProto.FLOAT

        scale_value = [1.0, 1.0, 2.0, 3.0]
        scale_tensor = onnx.helper.make_tensor(
            "const_value",
            onnx.TensorProto.FLOAT,
            [4],
            bytes(struct.pack("4f", *scale_value)) if raw_scale else scale_value,
            raw_scale,
        )
        nodes = [
            onnx.helper.make_node(
                "Constant", inputs=[], outputs=["Constant_Output"], value=scale_tensor
            ),
            onnx.helper.make_node(
                "Upsample",
                inputs=["X", "Constant_Output"],
                outputs=["Y"],
                mode="nearest",
            ),
        ]

        graph = helper.make_graph(
            nodes,
            "test_upsample",
            [onnx.helper.make_tensor_value_info("X", data_type, [1, 1, 2, 2])],
            [onnx.helper.make_tensor_value_info("Y", data_type, [1, 1, 4, 6])],
            value_info=[
                onnx.helper.make_tensor_value_info("Constant_Output", data_type, [4])
            ],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert len(converted_model.graph.node) == 1
        assert converted_model.graph.node[0].op_type == "Upsample"
        assert len(converted_model.graph.node[0].attribute) == 2
        assert converted_model.graph.node[0].attribute[1].name == "scales"
        assert converted_model.opset_import[0].version == to_opset

    # Test Upsample Adapter: 9 -> 8
    def test_upsample_with_constant_node_9_8(self) -> None:
        self.helper_upsample_with_constant(raw_scale=False)

    # Test Upsample Adapter: 9 -> 8
    def test_upsample_with_initializer_9_8(self) -> None:
        self.helper_upsample_with_initializer(raw_scale=False)

    def test_upsample_with_long_initializer_name_9_8(self) -> None:
        self.helper_upsample_with_initializer(
            raw_scale=False, scale_name="scale_initializer_name_longer_than_sso"
        )

    # Test Upsample Adapter: 9 -> 8
    def test_upsample_with_raw_initializer_9_8(self) -> None:
        self.helper_upsample_with_initializer(raw_scale=True)

    # Test Upsample Adapter: 9 -> 8
    def test_upsample_with_raw_constant_node_9_8(self) -> None:
        self.helper_upsample_with_constant(raw_scale=True)

    # Test Scan Adapter: 8 -> 9
    def test_scan_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = TensorProto.FLOAT

        node1 = onnx.helper.make_node(
            "Add",
            inputs=["sum_in", "next"],
            outputs=["sum_out"],
        )
        node2 = onnx.helper.make_node(
            "Identity",
            inputs=["sum_out"],
            outputs=["scan_out"],
        )
        g = onnx.helper.make_graph(
            [node1, node2],
            "scan_body",
            [
                onnx.helper.make_tensor_value_info("sum_in", data_type, [2]),
                onnx.helper.make_tensor_value_info("next", data_type, [2]),
            ],
            [
                onnx.helper.make_tensor_value_info("sum_out", data_type, [2]),
                onnx.helper.make_tensor_value_info("scan_out", data_type, [2]),
            ],
        )

        no_sequence_lens = ""  # optional input, not supplied
        nodes = [
            onnx.helper.make_node(
                "Scan",
                inputs=[no_sequence_lens, "initial", "x"],
                outputs=["y", "z"],
                body=g,
                num_scan_inputs=1,
            )
        ]

        initial = onnx.helper.make_tensor_value_info("initial", data_type, [1, 2])
        x = onnx.helper.make_tensor_value_info("x", data_type, [1, 3, 2])
        y = onnx.helper.make_tensor_value_info("y", data_type, [1, 2])
        z = onnx.helper.make_tensor_value_info("z", data_type, [1, 3, 2])

        graph = onnx.helper.make_graph(nodes, "test_scan_8_9", [initial, x], [y, z])

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "Scan"
        assert converted_model.opset_import[0].version == to_opset

    # Test Cast Adapter: 8 -> 9
    def test_cast_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type_from = TensorProto.FLOAT
        data_type_to = TensorProto.UINT32

        nodes = [
            onnx.helper.make_node(
                "Cast", inputs=["X"], outputs=["Y"], to=TensorProto.UINT32
            )
        ]

        graph = helper.make_graph(
            nodes,
            "test_cast",
            [onnx.helper.make_tensor_value_info("X", data_type_from, [2, 3])],
            [onnx.helper.make_tensor_value_info("Y", data_type_to, [2, 3])],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "Cast"
        assert (
            converted_model.graph.output[0].type.tensor_type.elem_type == data_type_to
        )
        assert converted_model.opset_import[0].version == to_opset

    # Test Split Adapter: 13 -> 12
    def test_split_13_12(self) -> None:
        nodes = [
            helper.make_node(
                "Constant",
                [],
                ["split"],
                value=helper.make_tensor("", TensorProto.INT64, [2], [2, 3]),
            ),
            helper.make_node("Split", ["X", "split"], ["Y1", "Y2"]),
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,))],
            [
                helper.make_tensor_value_info("Y1", TensorProto.FLOAT, (2,)),
                helper.make_tensor_value_info("Y2", TensorProto.FLOAT, (3,)),
            ],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 13), 12)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Split"
        assert converted_model.opset_import[0].version == 12

    def test_split_with_optional_input(self) -> None:
        nodes = [helper.make_node("Split", ["X"], ["Y1", "Y2"], axis=1)]
        graph = helper.make_graph(
            nodes,
            "test_split_optional_input",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (6,))],
            [
                helper.make_tensor_value_info("Y1", TensorProto.FLOAT, (3,)),
                helper.make_tensor_value_info("Y2", TensorProto.FLOAT, (3,)),
            ],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 12), 18)

        assert converted_model.graph.node[0].op_type == "Split"
        assert converted_model.opset_import[0].version == 18

        assert len(converted_model.graph.node[0].output) == 2

    # Test Split Adapter: 12 -> 13
    def test_split_12_13(self) -> None:
        nodes = [helper.make_node("Split", ["X"], ["Y1", "Y2"], split=[2, 3])]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5,))],
            [
                helper.make_tensor_value_info("Y1", TensorProto.FLOAT, (2,)),
                helper.make_tensor_value_info("Y2", TensorProto.FLOAT, (3,)),
            ],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 12), 13)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Constant"
        assert converted_model.graph.node[1].op_type == "Split"
        assert converted_model.opset_import[0].version == 13

    # Test Split Adapter: 13 -> 12 with optional split input
    def test_split_13_12_optional_input(self) -> None:
        """Test Split 13->12 conversion with optional split input."""
        nodes = [helper.make_node("Split", ["X"], ["Y1", "Y2"], axis=0)]
        graph = helper.make_graph(
            nodes,
            "test_split_13_12_optional",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (10,))],
            [
                helper.make_tensor_value_info("Y1", TensorProto.FLOAT, (5,)),
                helper.make_tensor_value_info("Y2", TensorProto.FLOAT, (5,)),
            ],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 13), 12)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Split"
        assert converted_model.opset_import[0].version == 12

    # Test AxesInputToAttribute Adapter: 13 -> 12
    def test_axes_input_to_attr_13_12(self) -> None:
        nodes = [
            helper.make_node(
                "Constant",
                [],
                ["axes"],
                value=helper.make_tensor("", TensorProto.INT64, [1], [0]),
            ),
            helper.make_node("ReduceSum", ["X", "axes"], ["Y"]),
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 5))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 5))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 13), 12)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "ReduceSum"
        assert converted_model.opset_import[0].version == 12

    # Test AxesAttributeToInput Adapter: 12 -> 13
    def test_axes_attr_to_input_12_13(self) -> None:
        nodes = [helper.make_node("ReduceSum", ["X"], ["Y"], axes=[0])]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 5))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 5))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 12), 13)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Constant"
        assert converted_model.opset_import[0].version == 13

    # Test AxesInputToAttribute Adapter: 13 -> 11 with optional axes input
    def test_squeeze_13_11_optional_axes(self) -> None:
        """Test Squeeze 13->11 conversion with optional axes input."""
        nodes = [helper.make_node("Squeeze", ["X"], ["Y"])]
        graph = helper.make_graph(
            nodes,
            "test_squeeze_13_11_optional",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 10, 1))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (10,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 13), 11)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Squeeze"
        assert converted_model.opset_import[0].version == 11

    # Test Reshape Adapter: 4 -> 5 with optional axes input
    def test_reshape_4_5_optional_shape(self) -> None:
        """Test Reshape 4->5 conversion - shape in attribute should become input."""
        nodes = [helper.make_node("Reshape", ["X"], ["Y"], shape=[2, 5])]
        graph = helper.make_graph(
            nodes,
            "test_reshape_4_5",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (10,))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 5))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 4), 5)
        assert converted_model.graph.node[0].op_type == "Reshape"
        assert len(converted_model.graph.initializer) == 1
        assert converted_model.graph.initializer[0].data_type == TensorProto.INT64
        assert converted_model.opset_import[0].version == 5

    def test_reshape_4_5_ir3(self) -> None:
        """Test Reshape 4->5 conversion keeps legacy IR-3 models valid."""
        nodes = [helper.make_node("Reshape", ["X"], ["Y"], shape=[2, 5])]
        graph = helper.make_graph(
            nodes,
            "test_reshape_4_5_ir3",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (10,))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 5))],
        )
        model = helper.make_model(
            graph,
            ir_version=3,
            opset_imports=[helper.make_operatorsetid("", 4)],
        )
        checker.check_model(model, full_check=True)
        converted_model = onnx.version_converter.convert_version(model, 5)
        checker.check_model(converted_model, full_check=True)
        assert converted_model.ir_version == 3
        assert converted_model.opset_import[0].version == 5
        assert len(converted_model.graph.initializer) == 1
        init_name = converted_model.graph.initializer[0].name
        assert any(inp.name == init_name for inp in converted_model.graph.input)

    # Test Resize Adapter: 10 -> 11
    def test_resize_10_11_bounds_check(self) -> None:
        """Test Resize 10->11 conversion with proper bounds checking."""
        nodes = [
            helper.make_node(
                "Constant",
                [],
                ["scales"],
                value=helper.make_tensor(
                    "", TensorProto.FLOAT, [4], [1.0, 1.0, 2.0, 2.0]
                ),
            ),
            helper.make_node("Resize", ["X", "scales"], ["Y"], mode="nearest"),
        ]
        graph = helper.make_graph(
            nodes,
            "test_resize_10_11",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 2, 2))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 1, 4, 4))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 10), 11)
        assert converted_model.opset_import[0].version == 11

    # Test Resize Adapter: 10 -> 11
    def test_resize_10_11_preserves_opset10_semantics(self) -> None:
        """The conversion must pin the opset-11 defaults to opset-10 semantics."""
        for mode in ("nearest", "linear"):
            nodes = [
                helper.make_node(
                    "Constant",
                    [],
                    ["scales"],
                    value=helper.make_tensor(
                        "", TensorProto.FLOAT, [4], [1.0, 1.0, 2.0, 2.0]
                    ),
                ),
                helper.make_node("Resize", ["X", "scales"], ["Y"], mode=mode),
            ]
            graph = helper.make_graph(
                nodes,
                "test_resize_10_11",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 2, 2))],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 1, 4, 4))],
            )
            converted_model = self._converted(
                graph, helper.make_operatorsetid("", 10), 11
            )
            resize = next(
                n for n in converted_model.graph.node if n.op_type == "Resize"
            )
            attributes = {
                attr.name: helper.get_attribute_value(attr) for attr in resize.attribute
            }
            assert attributes["coordinate_transformation_mode"] == b"asymmetric"
            if mode == "nearest":
                assert attributes["nearest_mode"] == b"floor"

    @pytest.mark.parametrize("initial_version", [11, 12])
    @pytest.mark.parametrize("target_version", [13, 18])
    def test_resize_12_13_rejects_tf_half_pixel_for_nn(
        self, initial_version: int, target_version: int
    ) -> None:
        graph = helper.make_graph(
            [
                helper.make_node(
                    "Resize",
                    ["X", "roi", "scales"],
                    ["Y"],
                    coordinate_transformation_mode="tf_half_pixel_for_nn",
                )
            ],
            "test_resize_12_13",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 2, 2))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 1, 4, 4))],
            [
                helper.make_tensor("roi", TensorProto.FLOAT, [0], []),
                helper.make_tensor("scales", TensorProto.FLOAT, [4], [1, 1, 2, 2]),
            ],
        )
        with pytest.raises(RuntimeError, match="tf_half_pixel_for_nn"):
            self._converted(
                graph, helper.make_operatorsetid("", initial_version), target_version
            )

    @pytest.mark.parametrize("initial_version", [11, 12])
    @pytest.mark.parametrize("source", ["initializer", "constant", "input"])
    @pytest.mark.parametrize("mode", ["nearest", "linear"])
    def test_resize_12_13_omits_empty_scales(
        self, initial_version: int, source: str, mode: str
    ) -> None:
        empty = helper.make_tensor("empty", TensorProto.FLOAT, [0], [])
        nodes = []
        inputs = [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 2, 2))]
        initializers = [
            helper.make_tensor("sizes", TensorProto.INT64, [4], [1, 1, 4, 4])
        ]
        feeds = {"X": np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)}
        if source == "initializer":
            initializers.append(empty)
        elif source == "constant":
            nodes.append(helper.make_node("Constant", [], ["empty"], value=empty))
        else:
            inputs.append(
                helper.make_tensor_value_info("empty", TensorProto.FLOAT, (0,))
            )
            feeds["empty"] = np.array([], dtype=np.float32)
        # The empty tensor is shared with roi and must remain available there.
        nodes.append(
            helper.make_node(
                "Resize", ["X", "empty", "empty", "sizes"], ["Y"], mode=mode
            )
        )
        graph = helper.make_graph(
            nodes,
            "test_resize_12_13",
            inputs,
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 1, 4, 4))],
            initializers,
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_operatorsetid("", initial_version)]
        )
        checker.check_model(model, full_check=True)
        converted = onnx.version_converter.convert_version(model, 13)
        checker.check_model(converted, full_check=True)
        resize = next(n for n in converted.graph.node if n.op_type == "Resize")
        assert list(resize.input) == ["X", "empty", "", "sizes"]
        np.testing.assert_array_equal(
            ReferenceEvaluator(converted).run(None, feeds)[0],
            ReferenceEvaluator(model).run(None, feeds)[0],
        )

    @pytest.mark.parametrize("initial_version", [11, 12])
    @pytest.mark.parametrize(
        "coordinate_mode",
        [
            None,
            "half_pixel",
            "pytorch_half_pixel",
            "align_corners",
            "asymmetric",
            "tf_crop_and_resize",
        ],
    )
    @pytest.mark.parametrize("omit_sizes", [True, False])
    def test_resize_12_13_preserves_scales(
        self, initial_version: int, coordinate_mode: str | None, omit_sizes: bool
    ) -> None:
        attributes = (
            {"coordinate_transformation_mode": coordinate_mode}
            if coordinate_mode is not None
            else {}
        )
        resize_inputs = ["X", "roi", "scales"]
        if not omit_sizes:
            resize_inputs.append("")
        graph = helper.make_graph(
            [helper.make_node("Resize", resize_inputs, ["Y"], **attributes)],
            "test_resize_12_13",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 2, 2))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 1, 4, 4))],
            [
                helper.make_tensor(
                    "roi", TensorProto.FLOAT, [8], [0, 0, 0, 0, 1, 1, 1, 1]
                ),
                helper.make_tensor("scales", TensorProto.FLOAT, [4], [1, 1, 2, 2]),
            ],
        )
        converted = self._converted(
            graph, helper.make_operatorsetid("", initial_version), 13
        )
        checker.check_model(converted, full_check=True)
        resize = converted.graph.node[0]
        assert list(resize.input) == resize_inputs
        assert resize.attribute == graph.node[0].attribute
        model = helper.make_model(
            graph, opset_imports=[helper.make_operatorsetid("", initial_version)]
        )
        feeds = {"X": np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)}
        np.testing.assert_array_equal(
            ReferenceEvaluator(converted).run(None, feeds)[0],
            ReferenceEvaluator(model).run(None, feeds)[0],
        )

    @staticmethod
    def _resize_13_model(
        mode: str, use_sizes: bool
    ) -> tuple[ModelProto, dict[str, np.ndarray]]:
        inputs = ["X", "roi", "scales"] if not use_sizes else ["X", "roi", "", "sizes"]
        initializers = [
            helper.make_tensor("roi", TensorProto.FLOAT, [8], [0, 0, 0, 0, 1, 1, 1, 1]),
            helper.make_tensor("scales", TensorProto.FLOAT, [4], [1, 1, 2, 2])
            if not use_sizes
            else helper.make_tensor("sizes", TensorProto.INT64, [4], [1, 1, 4, 4]),
        ]
        graph = helper.make_graph(
            [helper.make_node("Resize", inputs, ["Y"], mode=mode)],
            "test_resize_13_12",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 2, 2))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 1, 4, 4))],
            initializers,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        feeds = {"X": np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)}
        return model, feeds

    @pytest.mark.parametrize("mode", ["nearest", "linear"])
    def test_resize_13_12_scales(self, mode: str) -> None:
        model, feeds = self._resize_13_model(mode, use_sizes=False)
        converted = self._converted(model.graph, helper.make_operatorsetid("", 13), 12)
        resize = next(n for n in converted.graph.node if n.op_type == "Resize")
        assert list(resize.input) == ["X", "roi", "scales"]
        np.testing.assert_array_equal(
            ReferenceEvaluator(converted).run(None, feeds)[0],
            ReferenceEvaluator(model).run(None, feeds)[0],
        )

    @pytest.mark.parametrize("mode", ["nearest", "linear"])
    def test_resize_13_12_sizes_inserts_empty_scales(self, mode: str) -> None:
        model, feeds = self._resize_13_model(mode, use_sizes=True)
        converted = self._converted(model.graph, helper.make_operatorsetid("", 13), 12)
        resize = next(n for n in converted.graph.node if n.op_type == "Resize")
        assert resize.input[0] == "X"
        assert resize.input[1] == "roi"
        assert resize.input[3] == "sizes"
        # The inserted scales input is an empty float tensor Constant.
        constant = next(
            n
            for n in converted.graph.node
            if n.op_type == "Constant" and n.output[0] == resize.input[2]
        )
        value = constant.attribute[0].t
        assert value.data_type == TensorProto.FLOAT
        assert list(value.dims) == [0]
        np.testing.assert_array_equal(
            ReferenceEvaluator(converted).run(None, feeds)[0],
            ReferenceEvaluator(model).run(None, feeds)[0],
        )

    def test_resize_13_12_rejects_bfloat16(self) -> None:
        graph = helper.make_graph(
            [helper.make_node("Resize", ["X", "roi", "scales"], ["Y"], mode="nearest")],
            "test_resize_13_12_bfloat16",
            [
                helper.make_tensor_value_info("X", TensorProto.BFLOAT16, (1, 1, 2, 2)),
                helper.make_tensor_value_info("scales", TensorProto.FLOAT, (4,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.BFLOAT16, (1, 1, 4, 4))],
            [
                helper.make_tensor(
                    "roi", TensorProto.FLOAT, [8], [0, 0, 0, 0, 1, 1, 1, 1]
                ),
                helper.make_tensor("scales", TensorProto.FLOAT, [4], [1, 1, 2, 2]),
            ],
        )
        with pytest.raises(RuntimeError, match="unallowed"):
            self._converted(graph, helper.make_operatorsetid("", 13), 12)

    def test_resize_13_12_rejects_scales_and_sizes(self) -> None:
        graph = helper.make_graph(
            [
                helper.make_node(
                    "Resize", ["X", "roi", "scales", "sizes"], ["Y"], mode="nearest"
                )
            ],
            "test_resize_13_12_both",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 1, 2, 2)),
                helper.make_tensor_value_info("scales", TensorProto.FLOAT, (4,)),
                helper.make_tensor_value_info("sizes", TensorProto.INT64, (4,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 1, 4, 4))],
            [
                helper.make_tensor(
                    "roi", TensorProto.FLOAT, [8], [0, 0, 0, 0, 1, 1, 1, 1]
                ),
                helper.make_tensor("scales", TensorProto.FLOAT, [4], [1, 1, 2, 2]),
                helper.make_tensor("sizes", TensorProto.INT64, [4], [1, 1, 4, 4]),
            ],
        )
        with pytest.raises(RuntimeError, match="exactly one of 'scales' and 'sizes'"):
            self._converted(graph, helper.make_operatorsetid("", 13), 12)

    # Test Scatter Adapter: 10 -> 11
    def test_scatter_10_11_bounds_check(self) -> None:
        """Test Scatter 10->11 conversion with proper bounds checking."""
        nodes = [
            helper.make_node("Scatter", ["data", "indices", "updates"], ["Y"], axis=0)
        ]
        graph = helper.make_graph(
            nodes,
            "test_scatter_10_11",
            [
                helper.make_tensor_value_info("data", TensorProto.FLOAT, (3,)),
                helper.make_tensor_value_info("indices", TensorProto.INT64, (2,)),
                helper.make_tensor_value_info("updates", TensorProto.FLOAT, (2,)),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (3,))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 10), 11)
        assert converted_model.graph.node[0].op_type == "ScatterElements"
        assert converted_model.opset_import[0].version == 11

    # Test Slice Adapter: 9 -> 10
    def test_slice_9_10(self) -> None:
        nodes = [
            helper.make_node(
                "Slice", ["X"], ["Y"], axes=[0, 1], starts=[0, 0], ends=[3, 10]
            )
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (20, 10, 5))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (3, 10, 5))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 9), 10)

        assert converted_model.graph.node[0].op_type == "Constant"
        assert converted_model.graph.node[1].op_type == "Constant"
        assert converted_model.graph.node[2].op_type == "Constant"
        assert converted_model.graph.node[3].op_type == "Slice"
        assert converted_model.opset_import[0].version == 10
        assert len(converted_model.graph.node[3].input) == 4
        assert len(converted_model.graph.node[3].attribute) == 0

    # Test RNN Adapter: 13 -> 14
    def test_rnn_13_14(self) -> None:
        from_opset = 13
        to_opset = 14
        data_type = TensorProto.FLOAT

        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            onnx.helper.make_node(
                "RNN",
                inputs=["X", "W", "R"],
                outputs=["", "Y_h"],
                hidden_size=hidden_size,
            )
        ]

        graph = helper.make_graph(
            nodes,
            "test_rnn",
            [
                onnx.helper.make_tensor_value_info(
                    "X", data_type, [seq_length, batch_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "W", data_type, [num_directions, hidden_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "R", data_type, [num_directions, hidden_size, hidden_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "B", data_type, [num_directions, 2 * hidden_size]
                ),
            ],
            [
                onnx.helper.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "RNN"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 2
        assert converted_model.graph.node[0].attribute[1].name == "layout"

    # Test GRU Adapter: 13 -> 14
    def test_gru_13_14(self) -> None:
        from_opset = 13
        to_opset = 14
        data_type = TensorProto.FLOAT

        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            onnx.helper.make_node(
                "GRU",
                inputs=["X", "W", "R"],
                outputs=["", "Y_h"],
                hidden_size=hidden_size,
            )
        ]

        graph = helper.make_graph(
            nodes,
            "test_gru",
            [
                onnx.helper.make_tensor_value_info(
                    "X", data_type, [seq_length, batch_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "W", data_type, [num_directions, 3 * hidden_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "R", data_type, [num_directions, 3 * hidden_size, hidden_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "B", data_type, [num_directions, 6 * hidden_size]
                ),
            ],
            [
                onnx.helper.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "GRU"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 2
        assert converted_model.graph.node[0].attribute[1].name == "layout"

    # Test LSTM Adapter: 13 -> 14
    def test_lstm_13_14(self) -> None:
        from_opset = 13
        to_opset = 14
        data_type = TensorProto.FLOAT

        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            onnx.helper.make_node(
                "LSTM",
                inputs=["X", "W", "R"],
                outputs=["", "Y_h"],
                hidden_size=hidden_size,
            )
        ]

        graph = helper.make_graph(
            nodes,
            "test_lstm",
            [
                onnx.helper.make_tensor_value_info(
                    "X", data_type, [seq_length, batch_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "W", data_type, [num_directions, 4 * hidden_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "R", data_type, [num_directions, 4 * hidden_size, hidden_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "B", data_type, [num_directions, 8 * hidden_size]
                ),
            ],
            [
                onnx.helper.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "LSTM"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 2
        assert converted_model.graph.node[0].attribute[1].name == "layout"

    # Test RNN Adapter: 14 -> 13
    def test_rnn_14_13(self) -> None:
        from_opset = 14
        to_opset = 13
        data_type = TensorProto.FLOAT

        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            onnx.helper.make_node(
                "RNN",
                inputs=["X", "W", "R"],
                outputs=["", "Y_h"],
                hidden_size=hidden_size,
                layout=0,
            )
        ]

        graph = helper.make_graph(
            nodes,
            "test_rnn",
            [
                onnx.helper.make_tensor_value_info(
                    "X", data_type, [seq_length, batch_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "W", data_type, [num_directions, hidden_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "R", data_type, [num_directions, hidden_size, hidden_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "B", data_type, [num_directions, 2 * hidden_size]
                ),
            ],
            [
                onnx.helper.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "RNN"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 1

    # Test GRU Adapter: 14 -> 13
    def test_gru_14_13(self) -> None:
        from_opset = 14
        to_opset = 13
        data_type = TensorProto.FLOAT

        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            onnx.helper.make_node(
                "GRU",
                inputs=["X", "W", "R"],
                outputs=["", "Y_h"],
                hidden_size=hidden_size,
                layout=0,
            )
        ]

        graph = helper.make_graph(
            nodes,
            "test_gru",
            [
                onnx.helper.make_tensor_value_info(
                    "X", data_type, [seq_length, batch_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "W", data_type, [num_directions, 3 * hidden_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "R", data_type, [num_directions, 3 * hidden_size, hidden_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "B", data_type, [num_directions, 6 * hidden_size]
                ),
            ],
            [
                onnx.helper.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "GRU"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 1

    # Test LSTM Adapter: 14 -> 13
    def test_lstm_14_13(self) -> None:
        from_opset = 14
        to_opset = 13
        data_type = TensorProto.FLOAT

        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            onnx.helper.make_node(
                "LSTM",
                inputs=["X", "W", "R"],
                outputs=["", "Y_h"],
                hidden_size=hidden_size,
                layout=0,
            )
        ]

        graph = helper.make_graph(
            nodes,
            "test_lstm",
            [
                onnx.helper.make_tensor_value_info(
                    "X", data_type, [seq_length, batch_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "W", data_type, [num_directions, 4 * hidden_size, input_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "R", data_type, [num_directions, 4 * hidden_size, hidden_size]
                ),
                onnx.helper.make_tensor_value_info(
                    "B", data_type, [num_directions, 8 * hidden_size]
                ),
            ],
            [
                onnx.helper.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )

        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted_model.graph.node[0].op_type == "LSTM"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 1

    # Test Pad Adapter: 10 -> 11
    def test_pad_10_11(self) -> None:
        pads = (0, 1, 2, 0, 2, 1)
        nodes = [helper.make_node("Pad", ["X"], ["Y"], pads=pads)]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 2, 2))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 5, 5))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 10), 11)

        # Assert equality of graph and converted_model
        assert converted_model.graph.node[1].op_type == "Pad"
        assert converted_model.opset_import[0].version == 11

    def test_pad_with_value_10_11(self) -> None:
        pads = (0, 1, 2, 0, 2, 1)
        nodes = [helper.make_node("Pad", ["X"], ["Y"], pads=pads, value=1.0)]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 2, 2))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 5, 5))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 10), 11)

        # Assert equality of graph and converted_model
        assert converted_model.graph.node[1].op_type == "Pad"
        assert converted_model.opset_import[0].version == 11

    # Test that subgraphs are converted
    def test_if_subgraph_10_11(self) -> None:
        from_opset = 10
        to_opset = 11
        data_type = TensorProto.FLOAT
        data_shape = [2]

        subg1_node = [
            onnx.helper.make_node(
                "Clip", inputs=["sub_in"], outputs=["sub_out"], min=2.0, max=3.0
            )
        ]
        subg1_input = [
            onnx.helper.make_tensor_value_info("sub_in", data_type, data_shape)
        ]
        subg1_output = [
            onnx.helper.make_tensor_value_info("sub_out", data_type, data_shape)
        ]
        subg1 = helper.make_graph(subg1_node, "then_g", subg1_input, subg1_output)

        subg2_node = [
            onnx.helper.make_node(
                "Clip", inputs=["sub_in"], outputs=["sub_out"], min=2.0, max=3.0
            )
        ]
        subg2_input = [
            onnx.helper.make_tensor_value_info("sub_in", data_type, data_shape)
        ]
        subg2_output = [
            onnx.helper.make_tensor_value_info("sub_out", data_type, data_shape)
        ]
        subg2 = helper.make_graph(subg2_node, "then_g", subg2_input, subg2_output)

        node = [
            onnx.helper.make_node(
                "If",
                inputs=["cond"],
                outputs=["out"],
                then_branch=subg1,
                else_branch=subg2,
            )
        ]
        input = [onnx.helper.make_tensor_value_info("cond", TensorProto.BOOL, [])]
        output = [onnx.helper.make_tensor_value_info("out", data_type, data_shape)]
        init = [helper.make_tensor("sub_in", data_type, data_shape, [4.0, 5.0])]
        graph = helper.make_graph(node, "test_subgraphs", input, output, init)

        converted = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )

        assert converted.graph.node[0].op_type == "If"
        assert converted.opset_import[0].version == to_opset
        assert converted.graph.node[0].attribute[0].g.node[2].op_type == "Clip"
        assert len(converted.graph.node[0].attribute[0].g.node[2].attribute) == 0
        assert converted.graph.node[0].attribute[1].g.node[2].op_type == "Clip"
        assert len(converted.graph.node[0].attribute[1].g.node[2].attribute) == 0

    # Use initializer as node inputs (instead of graph input)
    # to test whether IR (version_converter) can handle it
    def test_initializer_not_in_input_above_ir4(self):  # type: () -> None
        nodes = [
            helper.make_node(
                "BatchNormalization", ["X", "scale", "B", "mean", "var"], ["Y"]
            )
        ]

        scale_value = [0.55, 0.72]
        scale_tensor = onnx.helper.make_tensor(
            "scale", onnx.TensorProto.FLOAT, [2], scale_value
        )
        b_value = [0.60, 0.54]
        b_tensor = onnx.helper.make_tensor("B", onnx.TensorProto.FLOAT, [2], b_value)
        mean_value = [0.42, 0.65]
        mean_tensor = onnx.helper.make_tensor(
            "mean", onnx.TensorProto.FLOAT, [2], mean_value
        )
        var_value = [0.44, 0.89]
        var_tensor = onnx.helper.make_tensor(
            "var", onnx.TensorProto.FLOAT, [2], var_value
        )

        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 2, 2, 3))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 2, 2, 3))],
            [scale_tensor, b_tensor, mean_tensor, var_tensor],
        )

        converted_model = self._converted(graph, helper.make_operatorsetid("", 11), 12)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "BatchNormalization"
        assert converted_model.opset_import[0].version == 12

    def test_softmax_12_13(self) -> None:
        axis = 0
        nodes = [helper.make_node("Softmax", ["X"], ["Y"], axis=axis)]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 2, 3))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 2, 3))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 11), 13)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Shape"
        assert converted_model.graph.node[1].op_type == "Flatten"
        assert converted_model.graph.node[1].attribute[0].name == "axis"
        assert converted_model.graph.node[1].attribute[0].i == axis
        assert converted_model.graph.node[2].op_type == "Softmax"
        assert converted_model.graph.node[2].attribute[0].name == "axis"
        assert converted_model.graph.node[2].attribute[0].i == -1
        assert converted_model.graph.node[3].op_type == "Reshape"
        assert converted_model.opset_import[0].version == 13

    def test_softmax_13_12(self) -> None:
        axis = -1
        nodes = [helper.make_node("Softmax", ["X"], ["Y"], axis=axis)]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 2, 3))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 2, 3))],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 13), 12)
        # Assert equality of graph and converted_model
        assert converted_model.graph.node[0].op_type == "Softmax"
        assert converted_model.graph.node[0].attribute[0].name == "axis"
        assert converted_model.graph.node[0].attribute[0].i == 2
        assert converted_model.opset_import[0].version == 12

    @staticmethod
    def _axis_graph(
        op_type: str, axis: int, shape: tuple[int, ...] | None
    ) -> GraphProto:
        """Build a graph with one `op_type` node that reads `axis` from input X.

        With `shape=None`, X is produced by a Squeeze without axes on an input
        with symbolic dimensions, so the rank of X is unknown to the converter.
        """
        nodes = []
        inputs = []
        output_shape = shape
        if shape is None:
            output_shape = ("a", "b")
            nodes.append(helper.make_node("Squeeze", ["X0"], ["X"]))
            inputs.append(
                helper.make_tensor_value_info("X0", TensorProto.FLOAT, ("a", "b"))
            )
        else:
            inputs.append(helper.make_tensor_value_info("X", TensorProto.FLOAT, shape))
        if op_type == "Scatter":
            nodes.append(helper.make_node(op_type, ["X", "I", "U"], ["Y"], axis=axis))
            inputs += [
                helper.make_tensor_value_info("I", TensorProto.INT64, (1, 2)),
                helper.make_tensor_value_info("U", TensorProto.FLOAT, (1, 2)),
            ]
        else:
            nodes.append(helper.make_node(op_type, ["X"], ["Y"], axis=axis))
        return helper.make_graph(
            nodes,
            f"test_{op_type.lower()}_axis",
            inputs,
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, output_shape)],
        )

    _AXIS_ADAPTERS = (
        ("Softmax", 12, 13),
        ("LogSoftmax", 12, 13),
        ("Hardmax", 12, 13),
        ("Softmax", 13, 12),
        ("LogSoftmax", 13, 12),
        ("Scatter", 10, 11),
    )

    @pytest.mark.parametrize("op_type, from_opset, to_opset", _AXIS_ADAPTERS)
    @pytest.mark.parametrize("axis_kind", ["2**32+1", "-(2**32)+1", "rank", "-rank-1"])
    def test_axis_adapters_reject_out_of_range_axis(
        self, op_type: str, from_opset: int, to_opset: int, axis_kind: str
    ) -> None:
        shape = (2, 3) if op_type == "Scatter" else (1, 2, 3)
        rank = len(shape)
        axis = {
            # Both of these narrow to the valid axis 1 as a 32-bit int.
            "2**32+1": 2**32 + 1,
            "-(2**32)+1": -(2**32) + 1,
            "rank": rank,
            "-rank-1": -rank - 1,
        }[axis_kind]
        graph = self._axis_graph(op_type, axis, shape)
        with pytest.raises(RuntimeError, match="'axis' must be in"):
            self._converted(graph, helper.make_operatorsetid("", from_opset), to_opset)

    @pytest.mark.parametrize("op_type, from_opset, to_opset", _AXIS_ADAPTERS)
    @pytest.mark.parametrize("axis", [2**32 + 1, -(2**32) + 1, 2**31])
    def test_axis_adapters_reject_out_of_int_range_axis_with_unknown_rank(
        self, op_type: str, from_opset: int, to_opset: int, axis: int
    ) -> None:
        graph = self._axis_graph(op_type, axis, None)
        with pytest.raises(RuntimeError, match="'axis' is out of range"):
            self._converted(graph, helper.make_operatorsetid("", from_opset), to_opset)

    @pytest.mark.parametrize(
        "op_type, from_opset, to_opset, expected",
        [
            ("Softmax", 12, 13, [("Flatten", 1), ("Softmax", -1)]),
            ("LogSoftmax", 12, 13, [("Flatten", 1), ("LogSoftmax", -1)]),
            ("Hardmax", 12, 13, [("Flatten", 1), ("Hardmax", -1)]),
            ("Softmax", 13, 12, [("Softmax", 1)]),
            ("LogSoftmax", 13, 12, [("LogSoftmax", 1)]),
            ("Scatter", 10, 11, [("ScatterElements", 1)]),
        ],
    )
    def test_axis_adapters_keep_valid_axis_with_unknown_rank(
        self,
        op_type: str,
        from_opset: int,
        to_opset: int,
        expected: list[tuple[str, int]],
    ) -> None:
        graph = self._axis_graph(op_type, 1, None)
        converted = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )
        axes = [
            (n.op_type, a.i)
            for n in converted.graph.node
            for a in n.attribute
            if a.name == "axis"
        ]
        assert axes == expected

    @pytest.mark.parametrize("op_type", ["Softmax", "LogSoftmax", "Hardmax"])
    @pytest.mark.parametrize(
        "axis, flatten_axis",
        [(-3, 0), (-2, 1), (-1, None), (0, 0), (1, 1), (2, None)],
    )
    def test_softmax_12_13_valid_axis(
        self, op_type: str, axis: int, flatten_axis: int | None
    ) -> None:
        graph = self._axis_graph(op_type, axis, (1, 2, 3))
        converted = self._converted(graph, helper.make_operatorsetid("", 12), 13)
        ops = [n.op_type for n in converted.graph.node]
        if flatten_axis is None:
            assert ops == [op_type]
            assert converted.graph.node[0].attribute[0].i == -1
        else:
            assert ops == ["Shape", "Flatten", op_type, "Reshape"]
            assert converted.graph.node[1].attribute[0].i == flatten_axis
            assert converted.graph.node[2].attribute[0].i == -1

    @pytest.mark.parametrize("op_type", ["Softmax", "LogSoftmax"])
    @pytest.mark.parametrize(
        "axis, expected", [(-3, 0), (-2, 1), (-1, 2), (0, 0), (1, 1), (2, 2)]
    )
    def test_softmax_13_12_valid_axis(
        self, op_type: str, axis: int, expected: int
    ) -> None:
        graph = self._axis_graph(op_type, axis, (1, 2, 3))
        converted = self._converted(graph, helper.make_operatorsetid("", 13), 12)
        assert [n.op_type for n in converted.graph.node] == [op_type]
        assert converted.graph.node[0].attribute[0].i == expected

    @pytest.mark.parametrize("axis", [-2, -1, 0, 1])
    def test_scatter_10_11_valid_axis(self, axis: int) -> None:
        graph = self._axis_graph("Scatter", axis, (2, 3))
        converted = self._converted(graph, helper.make_operatorsetid("", 10), 11)
        assert [n.op_type for n in converted.graph.node] == ["ScatterElements"]
        assert converted.graph.node[0].attribute[0].i == axis

    @pytest.mark.parametrize(
        "op_type, from_opset, to_opset",
        [("ReduceSum", 13, 12), ("ReduceMean", 18, 17), ("ReduceMax", 18, 13)],
    )
    @pytest.mark.parametrize("has_axes", [True, False])
    def test_reduce_drops_noop_with_empty_axes(
        self, op_type: str, from_opset: int, to_opset: int, has_axes: bool
    ) -> None:
        nodes = [
            helper.make_node(
                op_type,
                ["X", "axes"] if has_axes else ["X"],
                ["Y"],
                keepdims=1,
                noop_with_empty_axes=0,
            )
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3, 4))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)],
            [helper.make_tensor("axes", TensorProto.INT64, [1], [1])]
            if has_axes
            else [],
        )
        converted_model = self._converted(
            graph, helper.make_operatorsetid("", from_opset), to_opset
        )
        node = converted_model.graph.node[0]
        assert [a.name for a in node.attribute] == (
            ["keepdims", "axes"] if has_axes else ["keepdims"]
        )

    @pytest.mark.parametrize("axes", [None, [], [1]])
    def test_reduce_with_noop_with_empty_axes(self, axes: list[int] | None) -> None:
        nodes = [
            helper.make_node(
                "ReduceMean",
                ["X", "axes"] if axes is not None else ["X"],
                ["Y"],
                noop_with_empty_axes=1,
            )
        ]
        graph = helper.make_graph(
            nodes,
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3, 4))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)],
            [helper.make_tensor("axes", TensorProto.INT64, [len(axes)], axes)]
            if axes is not None
            else [],
        )
        if not axes:
            with pytest.raises(RuntimeError, match="noop_with_empty_axes"):
                self._converted(graph, helper.make_operatorsetid("", 18), 17)
        else:
            converted_model = self._converted(
                graph, helper.make_operatorsetid("", 18), 17
            )
            node = converted_model.graph.node[0]
            assert [a.name for a in node.attribute] == ["axes"]
            assert list(node.attribute[0].ints) == axes

    @pytest.mark.parametrize(
        "op_type, attrs, from_opset, to_opset, output_type, output_shape",
        [
            (
                "Cast",
                {"to": TensorProto.FLOAT},
                9,
                8,
                TensorProto.FLOAT,
                (1,),
            ),
            (
                "Softmax",
                {"axis": 1},
                12,
                13,
                TensorProto.FLOAT,
                (1,),
            ),
            (
                "Upsample",
                {"mode": "nearest"},
                9,
                10,
                TensorProto.FLOAT,
                (1, 1, 2, 2),
            ),
        ],
    )
    def test_rejects_missing_required_inputs(
        self,
        op_type: str,
        attrs: dict[str, int | str],
        from_opset: int,
        to_opset: int,
        output_type: int,
        output_shape: tuple[int, ...],
    ) -> None:
        def test() -> None:
            nodes = [helper.make_node(op_type, [], ["Y"], **attrs)]
            graph = helper.make_graph(
                nodes,
                f"test_{op_type.lower()}_{from_opset}_{to_opset}_rejects_missing_input",
                [],
                [helper.make_tensor_value_info("Y", output_type, output_shape)],
            )
            self._converted(graph, helper.make_operatorsetid("", from_opset), to_opset)

        with pytest.raises((RuntimeError, shape_inference.InferenceError)):
            test()

    def test_softmax_13_12_rejects_malformed_flatten_input(self) -> None:
        def test() -> None:
            nodes = [
                helper.make_node("Flatten", [], ["F"], axis=1),
                helper.make_node("Softmax", ["F"], ["Y"], axis=0),
            ]
            graph = helper.make_graph(
                nodes,
                "test_softmax_13_12_rejects_malformed_flatten_input",
                [],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1,))],
            )
            self._converted(graph, helper.make_operatorsetid("", 13), 12)

        with pytest.raises((RuntimeError, shape_inference.InferenceError)):
            test()

    def test_softmax_13_12_rejects_reshape_without_output(self) -> None:
        graph = helper.make_graph(
            [
                helper.make_node("Softmax", ["X"], ["Y"], axis=-1),
                helper.make_node("Reshape", ["Y"], [], domain="local.test"),
            ],
            "test_softmax_13_12_rejects_reshape_without_output",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 2))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 2))],
        )
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_operatorsetid("", 13),
                helper.make_operatorsetid("local.test", 1),
            ],
        )
        checker.check_model(model)

        with pytest.raises(
            RuntimeError, match="Reshape node must have at least 1 output"
        ):
            onnx.version_converter.convert_version(model, 12)

    @staticmethod
    def _hardmax_model(axis: int | None, shape: tuple[int, ...]) -> ModelProto:
        attrs = {} if axis is None else {"axis": axis}
        graph = helper.make_graph(
            [helper.make_node("Hardmax", ["X"], ["Y"], **attrs)],
            "test_hardmax_13_12",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, shape)],
        )
        return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

    @pytest.mark.parametrize(
        "axis, expected", [(None, 2), (-1, 2), (0, 0), (1, 1), (2, 2)]
    )
    def test_hardmax_13_12(self, axis: int | None, expected: int) -> None:
        values = np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)
        model = self._hardmax_model(axis, (2, 3, 4))
        converted = self._converted(model.graph, helper.make_operatorsetid("", 13), 12)
        assert [n.op_type for n in converted.graph.node] == ["Hardmax"]
        assert converted.graph.node[0].attribute[0].i == expected
        np.testing.assert_array_equal(
            ReferenceEvaluator(converted).run(None, {"X": values})[0],
            ReferenceEvaluator(model).run(None, {"X": values})[0],
        )

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_hardmax_13_12_flatten_reshape_roundtrip(self, axis: int) -> None:
        values = np.arange(1, 121, dtype=np.float32).reshape(2, 3, 4, 5)
        graph = helper.make_graph(
            [helper.make_node("Hardmax", ["X"], ["Y"], axis=axis)],
            "test_hardmax_13_12_roundtrip",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3, 4, 5))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 3, 4, 5))],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
        upgraded = onnx.version_converter.convert_version(model, 13)
        assert [n.op_type for n in upgraded.graph.node] == [
            "Shape",
            "Flatten",
            "Hardmax",
            "Reshape",
        ]
        downgraded = onnx.version_converter.convert_version(upgraded, 12)
        checker.check_model(downgraded)
        assert [n.op_type for n in downgraded.graph.node] == ["Hardmax"]
        assert downgraded.graph.node[0].attribute[0].i == axis
        np.testing.assert_array_equal(
            ReferenceEvaluator(downgraded).run(None, {"X": values})[0],
            ReferenceEvaluator(model).run(None, {"X": values})[0],
        )

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_softmax_13_12_flatten_reshape_roundtrip(self, axis: int) -> None:
        values = np.arange(1, 121, dtype=np.float32).reshape(2, 3, 4, 5)
        graph = helper.make_graph(
            [helper.make_node("Softmax", ["X"], ["Y"], axis=axis)],
            "test_softmax_13_12_roundtrip",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3, 4, 5))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 3, 4, 5))],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
        upgraded = onnx.version_converter.convert_version(model, 13)
        assert [n.op_type for n in upgraded.graph.node] == [
            "Shape",
            "Flatten",
            "Softmax",
            "Reshape",
        ]
        downgraded = onnx.version_converter.convert_version(upgraded, 12)
        checker.check_model(downgraded)
        assert [n.op_type for n in downgraded.graph.node] == ["Softmax"]
        assert downgraded.graph.node[0].attribute[0].i == axis
        np.testing.assert_allclose(
            ReferenceEvaluator(downgraded).run(None, {"X": values})[0],
            ReferenceEvaluator(model).run(None, {"X": values})[0],
            rtol=1e-6,
            atol=1e-6,
        )

    def test_softmax_13_12_keeps_lone_flatten(self) -> None:
        values = np.arange(1, 121, dtype=np.float32).reshape(2, 3, 4, 5)
        graph = helper.make_graph(
            [
                helper.make_node("Flatten", ["X"], ["F"], axis=2),
                helper.make_node("Softmax", ["F"], ["Y"], axis=-1),
            ],
            "test_softmax_13_12_lone_flatten",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3, 4, 5))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (6, 20))],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        converted = self._converted(graph, helper.make_operatorsetid("", 13), 12)
        assert [n.op_type for n in converted.graph.node] == ["Flatten", "Softmax"]
        assert converted.graph.node[1].attribute[0].i == 1
        np.testing.assert_allclose(
            ReferenceEvaluator(converted).run(None, {"X": values})[0],
            ReferenceEvaluator(model).run(None, {"X": values})[0],
            rtol=1e-6,
            atol=1e-6,
        )

    @pytest.mark.parametrize(
        "x_shape, scale_shape, axis, block_size, output_dtype, zero_point_dtype, compatible",
        [
            pytest.param(
                (16, 3), (1,), None, None, None, TensorProto.INT8, True, id="per_tensor"
            ),
            pytest.param(
                (16, 3),
                (16,),
                1,
                None,
                None,
                TensorProto.INT8,
                True,
                id="per_axis_none_block_shape",
            ),
            pytest.param(
                (16, 3),
                (16,),
                1,
                0,
                None,
                TensorProto.INT8,
                True,
                id="per_axis_zero_block_shape",
            ),
            pytest.param(
                (16, 3),
                (1,),
                1,
                2,
                None,
                TensorProto.INT8,
                False,
                id="per_tensor_positive_block_shape",
            ),
            pytest.param(
                (16, 3),
                (16,),
                1,
                2,
                None,
                TensorProto.INT8,
                False,
                id="per_axis_positive_block_shape",
            ),
            pytest.param(
                (16, 3), (4, 3), 0, 4, None, TensorProto.INT8, False, id="blocked_2d"
            ),
            pytest.param(
                (4, 3, 32),
                (4, 3, 8),
                2,
                4,
                None,
                TensorProto.INT8,
                False,
                id="blocked_3d",
            ),
            pytest.param(
                (16, 3),
                (16,),
                1,
                None,
                TensorProto.FLOAT8E4M3FN,
                None,
                False,
                id="per_axis_output_dtype",
            ),
            pytest.param(
                (16, 3),
                (16,),
                1,
                None,
                None,
                TensorProto.UINT16,
                False,
                id="per_axis_unsupported_type",
            ),
        ],
    )
    def test_quantize_21_20(
        self,
        x_shape: tuple[int, ...],
        scale_shape: tuple[int, ...],
        axis: int,
        block_size: int,
        output_dtype: int | None,
        zero_point_dtype: int | None,
        compatible: bool,
    ) -> None:
        def test(
            input_shape, scale_shape, axis, block_size, output_dtype, zero_point_dtype
        ) -> None:
            nodes = [
                helper.make_node(
                    "QuantizeLinear",
                    ["X", "S"],
                    ["Y"],
                    axis=axis,
                    block_size=block_size,
                    output_dtype=output_dtype,
                )
            ]
            inputs = [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape),
                helper.make_tensor_value_info("S", TensorProto.FLOAT, scale_shape),
            ]
            if zero_point_dtype:
                inputs.append(
                    helper.make_tensor_value_info("ZP", zero_point_dtype, scale_shape)
                )
                nodes[0].input.append("ZP")
            output_type_ = output_dtype or zero_point_dtype
            graph = helper.make_graph(
                nodes,
                "test",
                inputs,
                [helper.make_tensor_value_info("Y", output_type_, input_shape)],
            )
            _ = self._converted(graph, helper.make_operatorsetid("", 21), 20)

        context_manager = (
            contextlib.nullcontext() if compatible else pytest.raises(RuntimeError)
        )
        with context_manager:
            test(x_shape, scale_shape, axis, block_size, output_dtype, zero_point_dtype)

    @staticmethod
    def _q_dq_13_model(
        op: str,
        axis: int | None,
        scale_shape: tuple[int, ...],
        scale_as_initializer: bool,
    ) -> tuple[ModelProto, dict[str, np.ndarray]]:
        x_type, zp_type, y_type = (
            (TensorProto.FLOAT, TensorProto.UINT8, TensorProto.UINT8)
            if op == "QuantizeLinear"
            else (TensorProto.INT8, TensorProto.INT8, TensorProto.FLOAT)
        )
        attrs = {} if axis is None else {"axis": axis}
        nodes = [helper.make_node(op, ["X", "S", "ZP"], ["Y"], **attrs)]
        inputs = [
            helper.make_tensor_value_info("X", x_type, (2, 3)),
            helper.make_tensor_value_info("S", TensorProto.FLOAT, scale_shape),
            helper.make_tensor_value_info("ZP", zp_type, scale_shape),
        ]
        initializers = []
        feeds: dict[str, np.ndarray] = {
            "X": np.arange(6, dtype=np.float32).reshape(2, 3)
            if op == "QuantizeLinear"
            else np.arange(6, dtype=np.int8).reshape(2, 3),
        }
        if scale_as_initializer:
            initializers = [
                helper.make_tensor(
                    "S",
                    TensorProto.FLOAT,
                    scale_shape,
                    [0.5] * max(1, int(np.prod(scale_shape))),
                ),
                helper.make_tensor(
                    "ZP", zp_type, scale_shape, [0] * max(1, int(np.prod(scale_shape)))
                ),
            ]
        else:
            feeds["S"] = np.full(scale_shape, 0.5, dtype=np.float32)
            feeds["ZP"] = np.zeros(
                scale_shape, dtype=np.int8 if zp_type == TensorProto.INT8 else np.uint8
            )
        graph = helper.make_graph(
            nodes,
            "test_q_dq_13_12",
            inputs,
            [helper.make_tensor_value_info("Y", y_type, (2, 3))],
            initializers,
        )
        return helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 13)]
        ), feeds

    @pytest.mark.parametrize("axis", [None, 1])
    @pytest.mark.parametrize("scale_as_initializer", [True, False])
    def test_quantize_13_12(self, axis: int | None, scale_as_initializer: bool) -> None:
        model, feeds = self._q_dq_13_model(
            "QuantizeLinear", axis, (), scale_as_initializer
        )
        converted = self._converted(model.graph, helper.make_operatorsetid("", 13), 12)
        node = converted.graph.node[0]
        assert node.op_type == "QuantizeLinear"
        assert not [a for a in node.attribute if a.name == "axis"]
        np.testing.assert_array_equal(
            ReferenceEvaluator(converted).run(None, feeds)[0],
            ReferenceEvaluator(model).run(None, feeds)[0],
        )

    # The reference evaluator has no DequantizeLinear implementation for
    # opset 12 or 13 (its implementations start at version 19), so compare
    # the downgraded model against the original with onnxruntime instead.
    @skip_if_no_onnxruntime
    @pytest.mark.parametrize("axis", [None, 1])
    @pytest.mark.parametrize("scale_as_initializer", [True, False])
    def test_dequantize_13_12(
        self, axis: int | None, scale_as_initializer: bool
    ) -> None:
        import onnxruntime as ort  # noqa: PLC0415

        model, feeds = self._q_dq_13_model(
            "DequantizeLinear", axis, (), scale_as_initializer
        )
        converted = self._converted(model.graph, helper.make_operatorsetid("", 13), 12)
        node = converted.graph.node[0]
        assert node.op_type == "DequantizeLinear"
        assert not [a for a in node.attribute if a.name == "axis"]
        expected = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        ).run(None, feeds)[0]
        actual = ort.InferenceSession(
            converted.SerializeToString(), providers=["CPUExecutionProvider"]
        ).run(None, feeds)[0]
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize("op", ["QuantizeLinear", "DequantizeLinear"])
    def test_quantize_dequantize_13_12_rejects_per_axis(self, op: str) -> None:
        model, _ = self._q_dq_13_model(op, 0, (2,), True)
        with pytest.raises(RuntimeError, match="Per-axis quantization"):
            self._converted(model.graph, helper.make_operatorsetid("", 13), 12)

    def test_quantize_13_12_rejects_unknown_rank_scale(self) -> None:
        graph = helper.make_graph(
            [helper.make_node("QuantizeLinear", ["X", "S", "ZP"], ["Y"])],
            "test_q_13_12_unknown_rank",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 3)),
                helper.make_tensor_value_info("S", TensorProto.FLOAT, None),
                helper.make_tensor_value_info("ZP", TensorProto.UINT8, None),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.UINT8, (2, 3))],
        )
        with pytest.raises(RuntimeError, match="Cannot determine whether the scale"):
            self._converted(graph, helper.make_operatorsetid("", 13), 12)

    @staticmethod
    def _group_normalization_model(
        shape: tuple[int | str, ...],
        dtype: int = TensorProto.FLOAT,
        stash_type: int | None = None,
        *,
        opset: int = 21,
    ) -> ModelProto:
        attributes = {"epsilon": 1e-4, "num_groups": 2}
        parameter_shape = [2] if opset == 20 else [4]
        if stash_type is not None:
            attributes["stash_type"] = stash_type
        graph = helper.make_graph(
            [
                helper.make_node(
                    "GroupNormalization",
                    ["X", "scale", "bias"],
                    ["Y"],
                    **attributes,
                )
            ],
            "group_normalization",
            [
                helper.make_tensor_value_info("X", dtype, shape),
                helper.make_tensor_value_info("scale", dtype, parameter_shape),
                helper.make_tensor_value_info("bias", dtype, parameter_shape),
            ],
            [helper.make_tensor_value_info("Y", dtype, shape)],
        )
        return helper.make_model(
            graph, opset_imports=[helper.make_operatorsetid("", opset)]
        )

    def test_group_normalization_20_21_preserves_per_group_affine(self) -> None:
        model = self._group_normalization_model((1, "C", 1), opset=20)
        converted = onnx.version_converter.convert_version(model, 21)
        checker.check_model(converted, full_check=True)

        # Each pair of channels has mean zero and variance one.
        x = np.array([[[-1], [1], [-1], [1]]], dtype=np.float32)
        scale = np.array([2, 3], dtype=np.float32)
        bias = np.array([1, 10], dtype=np.float32)
        actual = ReferenceEvaluator(converted).run(
            None, {"X": x, "scale": scale, "bias": bias}
        )[0]
        normalized = x / np.sqrt(np.float32(1 + 1e-4))
        expected = (
            normalized * scale.repeat(2)[None, :, None] + bias.repeat(2)[None, :, None]
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize(
        "shape,dtype,stash_type,rtol",
        [
            pytest.param((2, 4), TensorProto.FLOAT, None, 1e-5, id="rank_two"),
            pytest.param(
                (2, 4, 3, 2, 2),
                TensorProto.FLOAT,
                TensorProto.FLOAT,
                1e-5,
                id="rank_five",
            ),
            pytest.param(
                (2, 4, 3),
                TensorProto.DOUBLE,
                TensorProto.DOUBLE,
                1e-12,
                id="double_stash",
            ),
            pytest.param(
                (2, 4, 3),
                TensorProto.FLOAT16,
                TensorProto.FLOAT16,
                2e-3,
                id="float16_stash",
            ),
            pytest.param(
                (2, 4, 3),
                TensorProto.BFLOAT16,
                None,
                1e-2,
                id="bfloat16_input_float_stash",
            ),
        ],
    )
    def test_group_normalization_21_20_matches_reference(
        self,
        shape: tuple[int, ...],
        dtype: int,
        stash_type: int | None,
        rtol: float,
    ) -> None:
        model = self._group_normalization_model(shape, dtype, stash_type)
        converted = onnx.version_converter.convert_version(model, 20)
        checker.check_model(converted, full_check=True)

        np_dtype = helper.tensor_dtype_to_np_dtype(dtype)
        rng = np.random.default_rng(0)
        feeds = {
            "X": rng.normal(size=shape).astype(np_dtype),
            "scale": rng.normal(size=(4,)).astype(np_dtype),
            "bias": rng.normal(size=(4,)).astype(np_dtype),
        }
        expected = ReferenceEvaluator(model).run(None, feeds)[0]
        actual = ReferenceEvaluator(converted).run(None, feeds)[0]
        np.testing.assert_allclose(
            actual.astype(np.float64),
            expected.astype(np.float64),
            rtol=rtol,
            atol=rtol,
        )
        assert "GroupNormalization" not in {
            node.op_type for node in converted.graph.node
        }
        assert "InstanceNormalization" in {
            node.op_type for node in converted.graph.node
        }

    def test_group_normalization_21_20_supports_symbolic_dimensions(self) -> None:
        model = self._group_normalization_model(("N", 4, "H", "W"))
        converted = onnx.version_converter.convert_version(model, 20)
        checker.check_model(converted)
        assert "GroupNormalization" not in {
            node.op_type for node in converted.graph.node
        }

    def test_group_normalization_21_20_rejects_bfloat16_stash(self) -> None:
        model = self._group_normalization_model(
            (2, 4, 3), stash_type=TensorProto.BFLOAT16
        )
        with pytest.raises(
            RuntimeError,
            match=r"stash_type .* cannot be represented with InstanceNormalization",
        ):
            onnx.version_converter.convert_version(model, 20)

    @pytest.mark.parametrize(
        "y_shape, scale_shape, axis, block_size, compatible",
        [
            pytest.param((16, 3), (1,), None, None, True, id="per_tensor"),
            pytest.param((16, 3), (16,), 1, None, True, id="per_axis_none_block_shape"),
            pytest.param((16, 3), (16,), 1, 0, True, id="per_axis_zero_block_shape"),
            pytest.param(
                (16, 3), (1,), 1, 2, False, id="per_tensor_positive_block_shape"
            ),
            pytest.param(
                (16, 3), (16,), 1, 2, False, id="per_axis_positive_block_shape"
            ),
            pytest.param((16, 3), (4, 3), 0, 4, False, id="blocked_2d"),
            pytest.param((4, 3, 32), (4, 3, 8), 2, 4, False, id="blocked_3d"),
        ],
    )
    def test_dequantize_21_20(
        self,
        y_shape: tuple[int, ...],
        scale_shape: tuple[int, ...],
        axis: int,
        block_size: int,
        compatible: bool,
    ) -> None:
        def test(input_shape, scale_shape, axis, block_size) -> None:
            nodes = [
                helper.make_node(
                    "DequantizeLinear",
                    ["X", "S", "ZP"],
                    ["Y"],
                    axis=axis,
                    block_size=block_size,
                )
            ]
            graph = helper.make_graph(
                nodes,
                "test",
                [
                    helper.make_tensor_value_info("X", TensorProto.INT8, input_shape),
                    helper.make_tensor_value_info("S", TensorProto.FLOAT, scale_shape),
                    helper.make_tensor_value_info("ZP", TensorProto.INT8, scale_shape),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, input_shape)],
            )
            _ = self._converted(graph, helper.make_operatorsetid("", 21), 20)

        context_manager = (
            contextlib.nullcontext() if compatible else pytest.raises(RuntimeError)
        )
        with context_manager:
            test(y_shape, scale_shape, axis, block_size)

    def _quantize_linear_converted(self, dtype: int, src: int, dst: int) -> ModelProto:
        node = helper.make_node("QuantizeLinear", ["X", "S"], ["Y"], output_dtype=dtype)
        graph = helper.make_graph(
            [node],
            "quantize",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4]),
                helper.make_tensor_value_info("S", TensorProto.FLOAT, []),
            ],
            [helper.make_tensor_value_info("Y", dtype, [3, 4])],
        )
        return self._converted(graph, helper.make_operatorsetid("", src), dst)

    def test_quantize_linear_uint8_27_28_and_28_27(self) -> None:
        assert (
            self._quantize_linear_converted(TensorProto.UINT8, 27, 28)
            .opset_import[0]
            .version
            == 28
        )
        assert (
            self._quantize_linear_converted(TensorProto.UINT8, 28, 27)
            .opset_import[0]
            .version
            == 27
        )

    # QuantizeLinear 28 -> 27: FP6 types added in v28 must be rejected
    @pytest.mark.parametrize("dtype", [TensorProto.FLOAT6E2M3, TensorProto.FLOAT6E3M2])
    def test_quantize_linear_28_27_fp6_type_fails(self, dtype: int) -> None:
        with pytest.raises(RuntimeError):
            self._quantize_linear_converted(dtype, 28, 27)

    @pytest.mark.parametrize("dtype", [TensorProto.FLOAT6E2M3, TensorProto.FLOAT6E3M2])
    def test_quantize_linear_28_27_untyped_fp6_output_fails(self, dtype: int) -> None:
        graph = helper.make_graph(
            [
                helper.make_node(
                    "QuantizeLinear",
                    ["X", "S"],
                    ["Q"],
                    output_dtype=dtype,
                ),
                helper.make_node("DequantizeLinear", ["Q", "S"], ["Y"]),
            ],
            "qdq",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4]),
                helper.make_tensor_value_info("S", TensorProto.FLOAT, []),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4])],
        )
        with pytest.raises(RuntimeError):
            self._converted(graph, helper.make_operatorsetid("", 28), 27)

    def _cast_converted(self, dtype: int, src: int, dst: int) -> ModelProto:
        graph = helper.make_graph(
            [helper.make_node("Cast", ["X"], ["Y"], to=dtype)],
            "cast",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4])],
            [helper.make_tensor_value_info("Y", dtype, [3, 4])],
        )
        return self._converted(graph, helper.make_operatorsetid("", src), dst)

    def test_cast_float_27_28_and_28_27(self) -> None:
        assert (
            self._cast_converted(TensorProto.FLOAT, 27, 28).opset_import[0].version
            == 28
        )
        assert (
            self._cast_converted(TensorProto.FLOAT, 28, 27).opset_import[0].version
            == 27
        )

    @pytest.mark.parametrize("dtype", [TensorProto.FLOAT6E2M3, TensorProto.FLOAT6E3M2])
    def test_cast_28_27_fp6_type_fails(self, dtype: int) -> None:
        with pytest.raises(RuntimeError):
            self._cast_converted(dtype, 28, 27)

    def _dequantize_linear_converted(
        self, dtype: int, src: int, dst: int
    ) -> ModelProto:
        node = helper.make_node("DequantizeLinear", ["X", "S"], ["Y"])
        graph = helper.make_graph(
            [node],
            "dequantize",
            [
                helper.make_tensor_value_info("X", dtype, [3, 4]),
                helper.make_tensor_value_info("S", TensorProto.FLOAT, []),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4])],
        )
        return self._converted(graph, helper.make_operatorsetid("", src), dst)

    def test_dequantize_linear_uint8_27_28_and_28_27(self) -> None:
        assert (
            self._dequantize_linear_converted(TensorProto.UINT8, 27, 28)
            .opset_import[0]
            .version
            == 28
        )
        assert (
            self._dequantize_linear_converted(TensorProto.UINT8, 28, 27)
            .opset_import[0]
            .version
            == 27
        )

    # DequantizeLinear 28 -> 27: FP6 types added in v28 must be rejected
    @pytest.mark.parametrize("dtype", [TensorProto.FLOAT6E2M3, TensorProto.FLOAT6E3M2])
    def test_dequantize_linear_28_27_fp6_type_fails(self, dtype: int) -> None:
        with pytest.raises(RuntimeError):
            self._dequantize_linear_converted(dtype, 28, 27)

    def test_external_data_version_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a model with external data
            shape = (2, 3)
            random_data = np.random.rand(*shape).astype(np.float32)

            initializer_tensor = onnx.helper.make_tensor(
                name="initializer_tensor",
                data_type=onnx.TensorProto.FLOAT,
                dims=list(shape),
                vals=random_data,
                raw=True,
            )
            initializer_scalar = onnx.helper.make_tensor(
                name="initializer_scalar",
                data_type=onnx.TensorProto.FLOAT,
                dims=[],
                vals=[1.0],
            )

            add_node = onnx.helper.make_node(
                "Add",
                inputs=["initializer_tensor", "initializer_scalar"],
                outputs=["sum_output"],
            )

            graph_def = onnx.helper.make_graph(
                name="SimpleAddition",
                nodes=[add_node],
                inputs=[],
                outputs=[
                    onnx.helper.make_tensor_value_info(
                        "sum_output", onnx.TensorProto.FLOAT, list(shape)
                    )
                ],
                initializer=[initializer_tensor, initializer_scalar],
            )

            # Save model to file with external data
            model_filename = os.path.join(temp_dir, "test_simple_add.onnx")
            data_filename = "test_simple_add.onnx.data"  # Use relative path
            opset_imports = [onnx.helper.make_opsetid("", 20)]
            model_def = onnx.helper.make_model(graph_def, opset_imports=opset_imports)
            model_def.ir_version = 10
            onnx.save_model(
                model_def,
                model_filename,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=data_filename,
                size_threshold=0,
                convert_attribute=False,
            )

            # Load the model and verify external data
            converted_model = onnx.version_converter.convert_version(
                onnx.load(model_filename, load_external_data=False), 21
            )
            assert len(converted_model.graph.initializer) == 2

            # Verify the large tensor has external data
            tensors = {init.name: init for init in converted_model.graph.initializer}
            assert "initializer_tensor" in tensors
            large_tensor = tensors["initializer_tensor"]
            assert large_tensor.data_location == TensorProto.EXTERNAL
            assert len(large_tensor.external_data) == 3

            # Convert external_data to dictionary for order-independent checking
            external_data_dict = {ed.key: ed.value for ed in large_tensor.external_data}
            assert external_data_dict["location"] == data_filename
            assert external_data_dict["offset"] == "0"
            assert external_data_dict["length"] == "24"

    @staticmethod
    def _bfloat16_only_13_model(op_name: str, elem_type: str) -> ModelProto:
        graph = BFLOAT16_ONLY_13_GRAPHS[op_name].format(T=elem_type, op=op_name)
        return onnx.parser.parse_model(
            f'<ir_version: 8, opset_import: ["" : 13]>\ng {graph}'
        )

    # 13 -> 12: TypeRestriction rejects bfloat16, the only type these ops added in 13
    @pytest.mark.parametrize("op_name", sorted(BFLOAT16_ONLY_13_GRAPHS))
    def test_bfloat16_only_13_12_success(self, op_name: str) -> None:
        model = self._bfloat16_only_13_model(op_name, "float")
        converted = onnx.version_converter.convert_version(model, 12)
        assert converted.opset_import[0].version == 12
        assert [n.op_type for n in converted.graph.node] == [op_name]
        checker.check_model(converted, full_check=True)

    @pytest.mark.parametrize("op_name", sorted(BFLOAT16_ONLY_13_GRAPHS))
    def test_bfloat16_only_13_12_bfloat16_fails(self, op_name: str) -> None:
        model = self._bfloat16_only_13_model(op_name, "bfloat16")
        # Strict inference of the MeanVarianceNormalization-13 function body
        # fails for every input type, so only run the basic check for it.
        checker.check_model(model, full_check=op_name != "MeanVarianceNormalization")
        with pytest.raises(RuntimeError, match="unallowed for Opset Version 12"):
            onnx.version_converter.convert_version(model, 12)

    # Where 16 -> 15: TypeRestriction rejects bfloat16
    def test_where_16_15_success(self) -> None:
        nodes = [helper.make_node("Where", ["cond", "x", "y"], ["out"])]
        graph = helper.make_graph(
            nodes,
            "where",
            [
                helper.make_tensor_value_info("cond", TensorProto.BOOL, (2, 3)),
                helper.make_tensor_value_info("x", TensorProto.FLOAT, (2, 3)),
                helper.make_tensor_value_info("y", TensorProto.FLOAT, (2, 3)),
            ],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, (2, 3))],
        )
        converted = self._converted(graph, helper.make_operatorsetid("", 16), 15)
        assert converted.opset_import[0].version == 15

    def test_where_bfloat16_16_15_fails(self) -> None:
        def test() -> None:
            nodes = [helper.make_node("Where", ["cond", "x", "y"], ["out"])]
            graph = helper.make_graph(
                nodes,
                "where_bf16",
                [
                    helper.make_tensor_value_info("cond", TensorProto.BOOL, (2, 3)),
                    helper.make_tensor_value_info("x", TensorProto.BFLOAT16, (2, 3)),
                    helper.make_tensor_value_info("y", TensorProto.BFLOAT16, (2, 3)),
                ],
                [helper.make_tensor_value_info("out", TensorProto.BFLOAT16, (2, 3))],
            )
            self._converted(graph, helper.make_operatorsetid("", 16), 15)

        with pytest.raises(RuntimeError):
            test()

    def _make_scatter_graph(
        self,
        op_name: str,
        dtype: int = TensorProto.FLOAT,
        reduction: str | None = None,
    ) -> GraphProto:
        """Build a graph for ScatterElements or ScatterND with standard test shapes."""
        scatter_graph_config = {
            "ScatterElements": ((2, 3), (2, 3), (2, 3), {"axis": 0}),
            "ScatterND": ((4, 5), (2, 1), (2, 5), {}),
        }
        data_s, indices_s, updates_s, attrs = scatter_graph_config[op_name]
        attrs = dict(attrs)
        if reduction is not None:
            attrs["reduction"] = reduction
        nodes = [
            helper.make_node(op_name, ["data", "indices", "updates"], ["out"], **attrs)
        ]
        return helper.make_graph(
            nodes,
            op_name.lower(),
            [
                helper.make_tensor_value_info("data", dtype, data_s),
                helper.make_tensor_value_info("indices", TensorProto.INT64, indices_s),
                helper.make_tensor_value_info("updates", dtype, updates_s),
            ],
            [helper.make_tensor_value_info("out", dtype, data_s)],
        )

    # Scatter 16 -> 15: TypeRestriction (bfloat16) + RemoveAttribute (reduction)
    @pytest.mark.parametrize("op_name", ["ScatterElements", "ScatterND"])
    def test_scatter_16_15_success(self, op_name: str) -> None:
        graph = self._make_scatter_graph(op_name, TensorProto.FLOAT, "none")
        converted = self._converted(graph, helper.make_operatorsetid("", 16), 15)
        assert converted.opset_import[0].version == 15

    @pytest.mark.parametrize("op_name", ["ScatterElements", "ScatterND"])
    def test_scatter_16_15_bfloat16_fails(self, op_name: str) -> None:
        def test() -> None:
            graph = self._make_scatter_graph(op_name, TensorProto.BFLOAT16)
            self._converted(graph, helper.make_operatorsetid("", 16), 15)

        with pytest.raises(RuntimeError):
            test()

    # Opset 16 added reduction 'add' and 'mul'; 16 -> 15 only allows 'none'
    @pytest.mark.parametrize(
        "op_name, reduction",
        [
            ("ScatterElements", "add"),
            ("ScatterElements", "mul"),
            ("ScatterND", "add"),
            ("ScatterND", "mul"),
        ],
    )
    def test_scatter_16_15_reduction_add_mul_fails(
        self, op_name: str, reduction: str
    ) -> None:
        def test() -> None:
            graph = self._make_scatter_graph(op_name, TensorProto.FLOAT, reduction)
            self._converted(graph, helper.make_operatorsetid("", 16), 15)

        with pytest.raises(RuntimeError):
            test()

    # Scatter 18 -> 17: reject reduction "max" / "min"
    @pytest.mark.parametrize(
        "op_name, reduction",
        [
            ("ScatterElements", "max"),
            ("ScatterElements", "min"),
            ("ScatterND", "max"),
            ("ScatterND", "min"),
        ],
    )
    def test_scatter_18_17_reduction_max_min_fails(
        self, op_name: str, reduction: str
    ) -> None:
        def test() -> None:
            graph = self._make_scatter_graph(op_name, TensorProto.FLOAT, reduction)
            self._converted(graph, helper.make_operatorsetid("", 18), 17)

        with pytest.raises(RuntimeError):
            test()

    @pytest.mark.parametrize(
        "op_name, reduction",
        [
            ("ScatterElements", None),
            ("ScatterElements", "none"),
            ("ScatterElements", "add"),
            ("ScatterElements", "mul"),
            ("ScatterND", None),
            ("ScatterND", "none"),
            ("ScatterND", "add"),
            ("ScatterND", "mul"),
        ],
    )
    def test_scatter_18_17_allowed_reductions_success(
        self, op_name: str, reduction: str | None
    ) -> None:
        graph = self._make_scatter_graph(op_name, TensorProto.FLOAT, reduction)
        converted = self._converted(graph, helper.make_operatorsetid("", 18), 17)
        checker.check_model(converted)

    # raw_data INT64 initializers + dims/raw byte-length mismatch guard.

    def test_split_13_12_raw_data_initializer(self) -> None:
        split_init = helper.make_tensor(
            "split", TensorProto.INT64, [2], np.array([1, 3], dtype=np.int64), raw=True
        )
        graph = helper.make_graph(
            [helper.make_node("Split", ["X", "split"], ["Y0", "Y1"], axis=0)],
            "g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (4, 2))],
            [
                helper.make_tensor_value_info("Y0", TensorProto.FLOAT, (1, 2)),
                helper.make_tensor_value_info("Y1", TensorProto.FLOAT, (3, 2)),
            ],
            initializer=[split_init],
        )
        converted = self._converted(graph, helper.make_operatorsetid("", 13), 12)
        attr = next(a for a in converted.graph.node[0].attribute if a.name == "split")
        assert list(attr.ints) == [1, 3]

    def test_reshape_5_4_raw_data_initializer(self) -> None:
        shape_init = helper.make_tensor(
            "shape", TensorProto.INT64, [2], np.array([2, 5], dtype=np.int64), raw=True
        )
        graph = helper.make_graph(
            [helper.make_node("Reshape", ["X", "shape"], ["Y"])],
            "g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (10,))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (2, 5))],
            initializer=[shape_init],
        )
        converted = self._converted(graph, helper.make_operatorsetid("", 5), 4)
        reshape = next(n for n in converted.graph.node if n.op_type == "Reshape")
        attr = next(a for a in reshape.attribute if a.name == "shape")
        assert list(attr.ints) == [2, 5]

    def test_axes_input_to_attr_13_12_raw_data(self) -> None:
        axes_init = helper.make_tensor(
            "axes", TensorProto.INT64, [1], np.array([0], dtype=np.int64), raw=True
        )
        graph = helper.make_graph(
            [helper.make_node("ReduceSum", ["X", "axes"], ["Y"])],
            "g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (5, 5))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 5))],
            initializer=[axes_init],
        )
        converted = self._converted(graph, helper.make_operatorsetid("", 13), 12)
        attr = next(a for a in converted.graph.node[0].attribute if a.name == "axes")
        assert list(attr.ints) == [0]

    def test_dft_20_19_raw_data_axis(self) -> None:
        axis_init = helper.make_tensor(
            "axis", TensorProto.INT64, [], np.array([1], dtype=np.int64), raw=True
        )
        graph = helper.make_graph(
            [helper.make_node("DFT", ["X", "", "axis"], ["Y"])],
            "g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (1, 8, 2))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 8, 2))],
            initializer=[axis_init],
        )
        converted = self._converted(graph, helper.make_operatorsetid("", 20), 19)
        attr = next(a for a in converted.graph.node[0].attribute if a.name == "axis")
        assert attr.i == 1

    def test_split_13_12_raw_data_dims_mismatch_rejected(self) -> None:
        # dims=[2] vs 8-byte raw_data fed via a Constant node; old code OOB-read.
        split_value = TensorProto(
            data_type=TensorProto.INT64,
            dims=[2],
            raw_data=struct.pack("<q", 1),
        )
        graph = helper.make_graph(
            [
                helper.make_node("Constant", [], ["split"], value=split_value),
                helper.make_node("Split", ["X", "split"], ["Y0", "Y1"], axis=0),
            ],
            "g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (4, 2))],
            [
                helper.make_tensor_value_info("Y0", TensorProto.FLOAT, (1, 2)),
                helper.make_tensor_value_info("Y1", TensorProto.FLOAT, (3, 2)),
            ],
        )
        # Bypass checker to exercise the converter guard directly.
        model = helper.make_model(
            graph, opset_imports=[helper.make_operatorsetid("", 13)]
        )
        with pytest.raises(RuntimeError):
            onnx.version_converter.convert_version(model, 12)

    def test_split_13_12_raw_data_constant_node(self) -> None:
        split_value = helper.make_tensor(
            "", TensorProto.INT64, [2], np.array([1, 3], dtype=np.int64), raw=True
        )
        graph = helper.make_graph(
            [
                helper.make_node("Constant", [], ["split"], value=split_value),
                helper.make_node("Split", ["X", "split"], ["Y0", "Y1"], axis=0),
            ],
            "g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, (4, 2))],
            [
                helper.make_tensor_value_info("Y0", TensorProto.FLOAT, (1, 2)),
                helper.make_tensor_value_info("Y1", TensorProto.FLOAT, (3, 2)),
            ],
        )
        converted = self._converted(graph, helper.make_operatorsetid("", 13), 12)
        split = next(n for n in converted.graph.node if n.op_type == "Split")
        attr = next(a for a in split.attribute if a.name == "split")
        assert list(attr.ints) == [1, 3]

    # Range 26 -> 27: CompatibleAdapter (forward upgrade, no attribute changes)
    def test_range_26_27_float_success(self) -> None:
        nodes = [helper.make_node("Range", ["start", "limit", "delta"], ["output"])]
        graph = helper.make_graph(
            nodes,
            "range_26_27",
            [
                helper.make_tensor_value_info("start", TensorProto.FLOAT, []),
                helper.make_tensor_value_info("limit", TensorProto.FLOAT, []),
                helper.make_tensor_value_info("delta", TensorProto.FLOAT, []),
            ],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        )
        converted = self._converted(graph, helper.make_operatorsetid("", 26), 27)
        assert converted.opset_import[0].version == 27

    # Range 27 -> 26: stash_type attribute must be removed on downgrade
    def test_range_27_26_stash_type_removed(self) -> None:
        nodes = [
            helper.make_node(
                "Range", ["start", "limit", "delta"], ["output"], stash_type=1
            )
        ]
        graph = helper.make_graph(
            nodes,
            "range_27_26",
            [
                helper.make_tensor_value_info("start", TensorProto.FLOAT, []),
                helper.make_tensor_value_info("limit", TensorProto.FLOAT, []),
                helper.make_tensor_value_info("delta", TensorProto.FLOAT, []),
            ],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        )
        converted = self._converted(graph, helper.make_operatorsetid("", 27), 26)
        assert converted.opset_import[0].version == 26
        range_node = next(n for n in converted.graph.node if n.op_type == "Range")
        assert not any(a.name == "stash_type" for a in range_node.attribute)

    # Range 27 -> 26: float16 and bfloat16 inputs must be rejected
    @pytest.mark.parametrize(
        "dtype",
        [TensorProto.FLOAT16, TensorProto.BFLOAT16],
    )
    def test_range_27_26_low_precision_fails(self, dtype: int) -> None:
        def test() -> None:
            nodes = [helper.make_node("Range", ["start", "limit", "delta"], ["output"])]
            graph = helper.make_graph(
                nodes,
                "range_27_26_fp16",
                [
                    helper.make_tensor_value_info("start", dtype, []),
                    helper.make_tensor_value_info("limit", dtype, []),
                    helper.make_tensor_value_info("delta", dtype, []),
                ],
                [helper.make_tensor_value_info("output", dtype, None)],
            )
            self._converted(graph, helper.make_operatorsetid("", 27), 26)

        with pytest.raises(RuntimeError):
            test()

    def test_scan_8_9_rejects_no_inputs(self) -> None:
        # Scan in opset 8 must have at least 1 input; zero inputs is UB (inputs[0] OOB).
        def test() -> None:
            nodes = [
                helper.make_node(
                    "Scan",
                    inputs=[],
                    outputs=["y"],
                    body=helper.make_graph([], "body", [], []),
                )
            ]
            graph = helper.make_graph(
                nodes,
                "test_scan_no_inputs",
                [],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
            )
            model = helper.make_model(
                graph, opset_imports=[helper.make_operatorsetid("", 8)]
            )
            onnx.version_converter.convert_version(model, 9)

        with pytest.raises(RuntimeError):
            test()

    def test_scan_9_8_with_valid_node(self) -> None:
        data_type = TensorProto.FLOAT
        node1 = helper.make_node("Add", inputs=["sum_in", "next"], outputs=["sum_out"])
        node2 = helper.make_node("Identity", inputs=["sum_out"], outputs=["scan_out"])
        body = helper.make_graph(
            [node1, node2],
            "scan_body",
            [
                helper.make_tensor_value_info("sum_in", data_type, [2]),
                helper.make_tensor_value_info("next", data_type, [2]),
            ],
            [
                helper.make_tensor_value_info("sum_out", data_type, [2]),
                helper.make_tensor_value_info("scan_out", data_type, [2]),
            ],
        )
        nodes = [
            helper.make_node(
                "Scan",
                inputs=["initial", "x"],
                outputs=["y", "z"],
                body=body,
                num_scan_inputs=1,
            )
        ]
        graph = helper.make_graph(
            nodes,
            "test_scan_9_8",
            [
                helper.make_tensor_value_info("initial", data_type, [2]),
                helper.make_tensor_value_info("x", data_type, [3, 2]),
            ],
            [
                helper.make_tensor_value_info("y", data_type, [2]),
                helper.make_tensor_value_info("z", data_type, [3, 2]),
            ],
        )
        converted_model = self._converted(graph, helper.make_operatorsetid("", 9), 8)
        assert converted_model.graph.node[0].op_type == "Scan"
        assert converted_model.opset_import[0].version == 8

    def test_scan_8_9_preserves_unshaped_input(self) -> None:
        """Scan 8 -> 9 removes the batch axis from each input.

        An input whose shape is unknown must still be kept, and will be
        unedited (the shape is unknown with or without batch axis). Only the
        sequence_lens input should be removed.
        """
        data_type = TensorProto.FLOAT
        body = helper.make_graph(
            [
                helper.make_node("Add", ["sum_in", "next_in"], ["sum_out"]),
                helper.make_node("Identity", ["sum_out"], ["scan_out"]),
            ],
            "scan_body",
            [
                helper.make_tensor_value_info("sum_in", data_type, [2]),
                helper.make_tensor_value_info("next_in", data_type, [2]),
            ],
            [
                helper.make_tensor_value_info("sum_out", data_type, [2]),
                helper.make_tensor_value_info("scan_out", data_type, [2]),
            ],
        )
        # A custom op produces `x` with no inferable shape, so it reaches the
        # Scan 8 -> 9 with no shape.
        my_op = helper.make_node("MyOp", ["raw"], ["x"], domain="my.domain")
        scan = helper.make_node(
            "Scan", ["", "initial", "x"], ["y", "z"], body=body, num_scan_inputs=1
        )
        graph = helper.make_graph(
            [my_op, scan],
            "test_scan_8_9_unshaped_input",
            [
                helper.make_tensor_value_info("initial", data_type, [1, 2]),
                helper.make_tensor_value_info("raw", data_type, [1, 3, 2]),
            ],
            [
                helper.make_tensor_value_info("y", data_type, [1, 2]),
                helper.make_tensor_value_info("z", data_type, [1, 3, 2]),
            ],
        )
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_operatorsetid("", 8),
                helper.make_operatorsetid("my.domain", 1),
            ],
        )
        checker.check_model(model)

        converted = onnx.version_converter.convert_version(model, 9)
        checker.check_model(converted, full_check=True)

        scan_node = next(n for n in converted.graph.node if n.op_type == "Scan")
        # The empty sequence_lens is removed, but the unshaped scan input is kept.
        assert list(scan_node.input) == ["initial", "x"]

    def test_convert_version_ai_onnx_domain_spelling_preserves_custom_domain(
        self,
    ) -> None:
        # convert_graph's default-domain lookup must match "ai.onnx" (not just ""),
        # and must only increment that entry -- a custom-domain opset_import must
        # be left untouched.
        node = helper.make_node("Add", inputs=["X", "Y"], outputs=["Z"])
        graph = helper.make_graph(
            [node],
            "test_default_domain_ai_onnx_spelling",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1]),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_operatorsetid("ai.onnx", 9),
                helper.make_operatorsetid("custom.domain", 1),
            ],
        )
        converted_model = onnx.version_converter.convert_version(model, 8)
        checker.check_model(converted_model)

        opset_by_domain = {
            opset.domain: opset.version for opset in converted_model.opset_import
        }
        assert opset_by_domain["ai.onnx"] == 8
        assert opset_by_domain["custom.domain"] == 1

    def _resize_18_17_converted(
        self,
        *,
        initial_version: int = 18,
        coordinate_transformation_mode: str = "asymmetric",
        use_sizes: bool = True,
        antialias: int | None = None,
        keep_aspect_ratio_policy: str | None = None,
        axes: list[int] | None = None,
    ) -> ModelProto:
        attributes: dict[str, object] = {
            "mode": "nearest",
            "coordinate_transformation_mode": coordinate_transformation_mode,
            "nearest_mode": "floor",
        }

        if antialias is not None:
            attributes["antialias"] = antialias
        if keep_aspect_ratio_policy is not None:
            attributes["keep_aspect_ratio_policy"] = keep_aspect_ratio_policy
        if axes is not None:
            attributes["axes"] = axes

        parameter_shape = (len(axes),) if axes is not None else (4,)

        if use_sizes:
            resize_inputs = ["X", "", "", "resize_parameter"]
            parameter_type = TensorProto.INT64
        else:
            resize_inputs = ["X", "", "resize_parameter"]
            parameter_type = TensorProto.FLOAT

        node = helper.make_node(
            "Resize",
            resize_inputs,
            ["Y"],
            **attributes,
        )
        graph = helper.make_graph(
            [node],
            "test_resize_18_17",
            [
                helper.make_tensor_value_info(
                    "X",
                    TensorProto.FLOAT,
                    (1, 1, 2, 2),
                ),
                helper.make_tensor_value_info(
                    "resize_parameter",
                    parameter_type,
                    parameter_shape,
                ),
            ],
            [
                helper.make_tensor_value_info(
                    "Y",
                    TensorProto.FLOAT,
                    (None, None, None, None),
                )
            ],
        )

        return self._converted(
            graph,
            helper.make_operatorsetid("", initial_version),
            17,
        )

    @pytest.mark.parametrize("use_sizes", [False, True])
    def test_resize_18_17_converts_compatible_nodes(
        self,
        use_sizes: bool,
    ) -> None:
        converted = self._resize_18_17_converted(use_sizes=use_sizes)

        resize = converted.graph.node[0]
        expected_inputs = (
            ["X", "", "", "resize_parameter"]
            if use_sizes
            else ["X", "", "resize_parameter"]
        )

        assert converted.opset_import[0].version == 17
        assert resize.op_type == "Resize"
        assert list(resize.input) == expected_inputs

    def test_resize_18_17_removes_default_attributes(self) -> None:
        converted = self._resize_18_17_converted(
            antialias=0,
            keep_aspect_ratio_policy="stretch",
        )

        attributes = {
            attribute.name: helper.get_attribute_value(attribute)
            for attribute in converted.graph.node[0].attribute
        }

        assert "antialias" not in attributes
        assert "keep_aspect_ratio_policy" not in attributes
        assert attributes["mode"] == b"nearest"
        assert attributes["coordinate_transformation_mode"] == b"asymmetric"
        assert attributes["nearest_mode"] == b"floor"

    def test_resize_18_17_rejects_antialias(self) -> None:
        with pytest.raises(RuntimeError, match="antialias=1"):
            self._resize_18_17_converted(antialias=1)

    @pytest.mark.parametrize(
        "policy",
        ["not_larger", "not_smaller"],
    )
    def test_resize_18_17_rejects_aspect_ratio_policy(
        self,
        policy: str,
    ) -> None:
        with pytest.raises(
            RuntimeError,
            match="keep_aspect_ratio_policy",
        ):
            self._resize_18_17_converted(keep_aspect_ratio_policy=policy)

    def test_resize_18_17_rejects_axes(self) -> None:
        with pytest.raises(RuntimeError, match="axes"):
            self._resize_18_17_converted(axes=[2, 3])

    def test_resize_19_17_rejects_half_pixel_symmetric(self) -> None:
        with pytest.raises(RuntimeError, match="half_pixel_symmetric"):
            self._resize_18_17_converted(
                initial_version=19,
                coordinate_transformation_mode="half_pixel_symmetric",
            )

    def _celu_converted(self, dtype: int, src: int, dst: int) -> ModelProto:
        node = helper.make_node("Celu", ["X"], ["Y"], alpha=2.0)
        graph = helper.make_graph(
            [node],
            "celu",
            [helper.make_tensor_value_info("X", dtype, [3, 4])],
            [helper.make_tensor_value_info("Y", dtype, [3, 4])],
        )
        return self._converted(graph, helper.make_operatorsetid("", src), dst)

    def test_celu_float_27_28_and_28_27(self) -> None:
        assert (
            self._celu_converted(TensorProto.FLOAT, 27, 28).opset_import[0].version
            == 28
        )
        assert (
            self._celu_converted(TensorProto.FLOAT, 28, 27).opset_import[0].version
            == 27
        )

    # Celu 28 -> 27: types added in v28 must be rejected
    @pytest.mark.parametrize(
        "dtype",
        [TensorProto.FLOAT16, TensorProto.BFLOAT16, TensorProto.DOUBLE],
    )
    def test_celu_28_27_unsupported_type_fails(self, dtype: int) -> None:
        with pytest.raises(RuntimeError):
            self._celu_converted(dtype, 28, 27)

    def _bitshift_converted(self, dtype: int, src: int, dst: int) -> ModelProto:
        node = helper.make_node("BitShift", ["X", "Y"], ["Z"], direction="RIGHT")
        graph = helper.make_graph(
            [node],
            "bitshift",
            [
                helper.make_tensor_value_info("X", dtype, [3, 4]),
                helper.make_tensor_value_info("Y", dtype, [3, 4]),
            ],
            [helper.make_tensor_value_info("Z", dtype, [3, 4])],
        )
        return self._converted(graph, helper.make_operatorsetid("", src), dst)

    def test_bitshift_uint8_27_28_and_28_27(self) -> None:
        assert (
            self._bitshift_converted(TensorProto.UINT8, 27, 28).opset_import[0].version
            == 28
        )
        assert (
            self._bitshift_converted(TensorProto.UINT8, 28, 27).opset_import[0].version
            == 27
        )

    # BitShift 28 -> 27: the signed types added in v28 must be rejected
    @pytest.mark.parametrize(
        "dtype",
        [TensorProto.INT8, TensorProto.INT16, TensorProto.INT32, TensorProto.INT64],
    )
    def test_bitshift_28_27_unsupported_type_fails(self, dtype: int) -> None:
        with pytest.raises(RuntimeError):
            self._bitshift_converted(dtype, 28, 27)

    def _einsum_converted(self, dtype: int, src: int, dst: int) -> ModelProto:
        node = helper.make_node("Einsum", ["X", "Y"], ["Z"], equation="bij,bjk->bik")
        graph = helper.make_graph(
            [node],
            "einsum",
            [
                helper.make_tensor_value_info("X", dtype, [5, 2, 3]),
                helper.make_tensor_value_info("Y", dtype, [5, 3, 4]),
            ],
            [helper.make_tensor_value_info("Z", dtype, [5, 2, 4])],
        )
        return self._converted(graph, helper.make_operatorsetid("", src), dst)

    def test_einsum_float_27_28_and_28_27(self) -> None:
        assert (
            self._einsum_converted(TensorProto.FLOAT, EINSUM_OPSET_27, EINSUM_OPSET_28)
            .opset_import[0]
            .version
            == EINSUM_OPSET_28
        )
        assert (
            self._einsum_converted(TensorProto.FLOAT, EINSUM_OPSET_28, EINSUM_OPSET_27)
            .opset_import[0]
            .version
            == EINSUM_OPSET_27
        )

    # Einsum 28 -> 27: bfloat16 was added in v28, so it must be rejected
    def test_einsum_28_27_bfloat16_fails(self) -> None:
        with pytest.raises(RuntimeError):
            self._einsum_converted(
                TensorProto.BFLOAT16, EINSUM_OPSET_28, EINSUM_OPSET_27
            )

    def _mod_converted(self, dtype: int, fmod: int, src: int, dst: int) -> ModelProto:
        node = helper.make_node("Mod", ["A", "B"], ["C"], fmod=fmod)
        graph = helper.make_graph(
            [node],
            "mod",
            [
                helper.make_tensor_value_info("A", dtype, [2, 1]),
                helper.make_tensor_value_info("B", dtype, [3]),
            ],
            [helper.make_tensor_value_info("C", dtype, [2, 3])],
        )
        return self._converted(graph, helper.make_operatorsetid("", src), dst)

    def test_mod_27_28_and_28_27(self) -> None:
        assert (
            self._mod_converted(TensorProto.INT64, 0, MOD_OPSET_27, MOD_OPSET_28)
            .opset_import[0]
            .version
            == MOD_OPSET_28
        )
        assert (
            self._mod_converted(TensorProto.INT64, 0, MOD_OPSET_28, MOD_OPSET_27)
            .opset_import[0]
            .version
            == MOD_OPSET_27
        )

    @pytest.mark.parametrize(
        "dtype", [TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.DOUBLE]
    )
    def test_mod_float_fmod_0_28_27_fails(self, dtype: int) -> None:
        with pytest.raises(RuntimeError):
            self._mod_converted(dtype, 0, MOD_OPSET_28, MOD_OPSET_27)

    @pytest.mark.parametrize("saturate", [0, 1])
    def test_cast_and_castlike_19_18_strips_saturate(self, saturate: int) -> None:
        cast_graph = helper.make_graph(
            [
                helper.make_node(
                    "Cast", ["X"], ["Y"], to=TensorProto.FLOAT, saturate=saturate
                )
            ],
            "cast_19_18",
            [helper.make_tensor_value_info("X", TensorProto.INT64, [2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
        )
        converted = self._converted(cast_graph, helper.make_operatorsetid("", 19), 18)
        assert not any(
            attr.name == "saturate" for attr in converted.graph.node[0].attribute
        )

        castlike_graph = helper.make_graph(
            [helper.make_node("CastLike", ["X", "T"], ["Y"], saturate=saturate)],
            "castlike_19_18",
            [
                helper.make_tensor_value_info("X", TensorProto.INT64, [2]),
                helper.make_tensor_value_info("T", TensorProto.FLOAT, [2]),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
        )
        converted_like = self._converted(
            castlike_graph, helper.make_operatorsetid("", 19), 18
        )
        assert not any(
            attr.name == "saturate" for attr in converted_like.graph.node[0].attribute
        )

    def test_cast_19_18_rejects_float8_to_attr(self) -> None:
        graph = helper.make_graph(
            [
                helper.make_node(
                    "Cast", ["X"], ["Y"], to=TensorProto.FLOAT8E4M3FN, saturate=1
                )
            ],
            "cast_fp8",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT8E4M3FN, [2])],
        )
        with pytest.raises(RuntimeError):
            self._converted(graph, helper.make_operatorsetid("", 19), 18)

    def test_quantize_linear_19_18_strips_saturate(self) -> None:
        graph = helper.make_graph(
            [helper.make_node("QuantizeLinear", ["X", "S"], ["Y"], saturate=0)],
            "ql_19_18",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("S", TensorProto.FLOAT, []),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.UINT8, [2])],
        )
        converted = self._converted(graph, helper.make_operatorsetid("", 19), 18)
        assert not any(
            attr.name == "saturate" for attr in converted.graph.node[0].attribute
        )

    @pytest.mark.parametrize("dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
    def test_q_dq_19_18_rejects_float16_and_bfloat16(self, dtype: int) -> None:
        ql_graph = helper.make_graph(
            [helper.make_node("QuantizeLinear", ["X", "S"], ["Y"])],
            "ql_19_18_fail",
            [
                helper.make_tensor_value_info("X", dtype, [2]),
                helper.make_tensor_value_info("S", dtype, []),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.UINT8, [2])],
        )
        with pytest.raises(RuntimeError):
            self._converted(ql_graph, helper.make_operatorsetid("", 19), 18)

        dql_graph = helper.make_graph(
            [helper.make_node("DequantizeLinear", ["X", "S"], ["Y"])],
            "dql_19_18_fail",
            [
                helper.make_tensor_value_info("X", TensorProto.UINT8, [2]),
                helper.make_tensor_value_info("S", dtype, []),
            ],
            [helper.make_tensor_value_info("Y", dtype, [2])],
        )
        with pytest.raises(RuntimeError):
            self._converted(dql_graph, helper.make_operatorsetid("", 19), 18)

    def test_quantize_linear_18_19_rejects_int32_x_with_float_scale(self) -> None:
        graph = helper.make_graph(
            [helper.make_node("QuantizeLinear", ["X", "S"], ["Y"])],
            "ql_18_19_fail",
            [
                helper.make_tensor_value_info("X", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("S", TensorProto.FLOAT, []),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.UINT8, [2])],
        )
        with pytest.raises(RuntimeError):
            self._converted(graph, helper.make_operatorsetid("", 18), 19)

    def test_quantize_linear_19_18_rejects_int32_scale(self) -> None:
        graph = helper.make_graph(
            [helper.make_node("QuantizeLinear", ["X", "S"], ["Y"])],
            "ql_19_18_int32_scale_fail",
            [
                helper.make_tensor_value_info("X", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("S", TensorProto.INT32, []),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.UINT8, [2])],
        )
        with pytest.raises(RuntimeError):
            self._converted(graph, helper.make_operatorsetid("", 19), 18)
