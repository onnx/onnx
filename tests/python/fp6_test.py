# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import unittest

import ml_dtypes
import numpy as np

import onnx
import onnx.version_converter
from onnx import helper
from onnx.numpy_helper import to_array
from onnx.reference import ReferenceEvaluator


class TestFP6(unittest.TestCase):
    def test_pack_unpack_roundtrip_even(self):
        vals = np.array([0.0, 0.5, 1.0, 2.0], dtype=np.float32)
        tp = helper.make_tensor(
            "t",
            onnx.TensorProto.FLOAT6E2M3,
            [4],
            vals.astype(ml_dtypes.float6_e2m3fn),
            raw=True,
        )
        # 4 six-bit values pack exactly into 3 bytes.
        self.assertEqual(len(tp.raw_data), 3)
        back = to_array(tp)
        self.assertEqual(back.shape, (4,))
        # All 4 values are exactly representable in E2M3 (bias=1), so the
        # round-trip should be exact, not just shape-preserving.
        np.testing.assert_array_equal(back.astype(np.float32), vals)

    def test_pack_unpack_roundtrip_odd(self):
        vals = np.array([0.0, 0.5, 1.0], dtype=np.float32)
        tp = helper.make_tensor(
            "t",
            onnx.TensorProto.FLOAT6E3M2,
            [3],
            vals.astype(ml_dtypes.float6_e3m2fn),
            raw=True,
        )
        # 3 six-bit values need ceil(3*6/8) = 3 bytes (padded).
        self.assertEqual(len(tp.raw_data), math.ceil(3 * 6 / 8))
        back = to_array(tp)
        self.assertEqual(back.shape, (3,))
        # All 3 values are exactly representable in E3M2 (bias=3) too.
        np.testing.assert_array_equal(back.astype(np.float32), vals)

    def test_to_array_raises_on_truncated_raw_data(self):
        # 4 elements need ceil(4*6/8) = 3 packed bytes; give only 2.
        tp = helper.make_tensor(
            "t",
            onnx.TensorProto.FLOAT6E2M3,
            [4],
            np.zeros(4, dtype=ml_dtypes.float6_e2m3fn),
            raw=True,
        )
        tp.raw_data = tp.raw_data[:2]
        with self.assertRaises(ValueError):
            to_array(tp)

    def _cast_model(self, to_dtype: int) -> onnx.ModelProto:
        return helper.make_model(
            helper.make_graph(
                [helper.make_node("Cast", ["X"], ["Y"], to=to_dtype)],
                "g",
                [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [6])],
                [helper.make_tensor_value_info("Y", to_dtype, [6])],
            )
        )

    def test_cast_fp6_e2m3(self):
        m = self._cast_model(onnx.TensorProto.FLOAT6E2M3)
        onnx.checker.check_model(m)
        ref = ReferenceEvaluator(m)
        x = np.array([0.0, -0.0, 0.125, 0.2, 1.0, 1000.0], dtype=np.float32)
        (y,) = ref.run(None, {"X": x})
        self.assertEqual(y.shape, x.shape)
        # Expected values computed via ml_dtypes directly -- the same
        # authoritative cast Cast delegates to -- so this catches any
        # regression back to hand-rolled (and previously incorrect) bit math,
        # not just a shape-preserving no-op.
        expected = x.astype(ml_dtypes.float6_e2m3fn).astype(np.float32)
        np.testing.assert_array_equal(y.astype(np.float32), expected)
        # assert_array_equal treats 0.0 == -0.0, so it alone wouldn't catch a
        # regression that canonicalizes -0.0 to +0.0; check the sign bit too.
        np.testing.assert_array_equal(
            np.signbit(y.astype(np.float32)), np.signbit(expected)
        )

    def test_cast_fp6_e3m2(self):
        m = self._cast_model(onnx.TensorProto.FLOAT6E3M2)
        onnx.checker.check_model(m)
        ref = ReferenceEvaluator(m)
        x = np.array([0.0, -0.0, 0.0625, 0.5, 2.0, 1e6], dtype=np.float32)
        (y,) = ref.run(None, {"X": x})
        self.assertEqual(y.shape, x.shape)
        expected = x.astype(ml_dtypes.float6_e3m2fn).astype(np.float32)
        np.testing.assert_array_equal(y.astype(np.float32), expected)
        np.testing.assert_array_equal(
            np.signbit(y.astype(np.float32)), np.signbit(expected)
        )

    def _qdq_model(self, qdtype: int) -> onnx.ModelProto:
        g = helper.make_graph(
            [
                helper.make_node(
                    "QuantizeLinear", ["X", "S"], ["Q"], saturate=1, output_dtype=qdtype
                ),
                helper.make_node(
                    "DequantizeLinear",
                    ["Q", "S"],
                    ["Y"],
                    output_dtype=onnx.TensorProto.FLOAT,
                ),
            ],
            "g",
            [
                helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [6]),
                helper.make_tensor_value_info("S", onnx.TensorProto.FLOAT, []),
            ],
            [helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [6])],
        )
        return helper.make_model(g)

    def test_qdq_fp6_paths(self):
        x = np.array([0.0, -0.0, 0.125, 1.0, 8.0, 1000.0], dtype=np.float32)
        scale = np.array(1.0, dtype=np.float32)

        ref = ReferenceEvaluator(self._qdq_model(onnx.TensorProto.FLOAT6E2M3))
        (y,) = ref.run(None, {"X": x, "S": scale})
        self.assertEqual(y.shape, x.shape)
        expected_e2m3 = x.astype(ml_dtypes.float6_e2m3fn).astype(np.float32)
        np.testing.assert_array_equal(y, expected_e2m3)
        np.testing.assert_array_equal(np.signbit(y), np.signbit(expected_e2m3))

        ref2 = ReferenceEvaluator(self._qdq_model(onnx.TensorProto.FLOAT6E3M2))
        (y2,) = ref2.run(None, {"X": x, "S": scale})
        self.assertEqual(y2.shape, x.shape)
        expected_e3m2 = x.astype(ml_dtypes.float6_e3m2fn).astype(np.float32)
        np.testing.assert_array_equal(y2, expected_e3m2)
        np.testing.assert_array_equal(np.signbit(y2), np.signbit(expected_e3m2))

    def test_non_compute_ops_accept_fp6_from_opset_30(self):
        fp6 = {"tensor(float6e2m3)", "tensor(float6e3m2)"}
        for op in _FP6_NON_COMPUTE_OPS:
            with self.subTest(op=op):
                allowed_30 = {
                    t
                    for c in onnx.defs.get_schema(op, 30).type_constraints
                    for t in c.allowed_type_strs
                }
                allowed_29 = {
                    t
                    for c in onnx.defs.get_schema(op, 29).type_constraints
                    for t in c.allowed_type_strs
                }
                self.assertLessEqual(fp6, allowed_30)
                self.assertFalse(fp6 & allowed_29)

    def test_control_flow_optional_fp6_sequences(self):
        for elem_type in (onnx.TensorProto.FLOAT6E2M3, onnx.TensorProto.FLOAT6E3M2):
            seq_type = helper.make_sequence_type_proto(
                helper.make_tensor_type_proto(elem_type, [2])
            )
            opt_type = helper.make_optional_type_proto(seq_type)
            for op in ("If", "Loop"):
                with self.subTest(op=op, elem_type=elem_type):
                    opt_str = f"optional(seq(tensor({onnx.TensorProto.DataType.Name(elem_type).lower()})))"
                    allowed = {
                        c.type_param_str: set(c.allowed_type_strs)
                        for c in onnx.defs.get_schema(op, 30).type_constraints
                    }
                    self.assertIn(opt_str, allowed["V"])
                    old_allowed = {
                        c.type_param_str: set(c.allowed_type_strs)
                        for c in onnx.defs.get_schema(op, 29).type_constraints
                    }
                    self.assertNotIn(opt_str, old_allowed["V"])

                    if op == "If":
                        branch = helper.make_graph(
                            [helper.make_node("Optional", ["X"], ["out"])],
                            "branch",
                            [],
                            [helper.make_value_info("out", opt_type)],
                        )
                        nodes = [
                            helper.make_node(
                                "If",
                                ["cond"],
                                ["Y"],
                                then_branch=branch,
                                else_branch=branch,
                            )
                        ]
                    else:
                        body = helper.make_graph(
                            [
                                helper.make_node(
                                    "OptionalGetElement", ["carried"], ["seq"]
                                ),
                                helper.make_node("Optional", ["seq"], ["out"]),
                            ],
                            "body",
                            [
                                helper.make_tensor_value_info(
                                    "iter", onnx.TensorProto.INT64, []
                                ),
                                helper.make_tensor_value_info(
                                    "body_cond", onnx.TensorProto.BOOL, []
                                ),
                                helper.make_value_info("carried", opt_type),
                            ],
                            [
                                helper.make_tensor_value_info(
                                    "body_cond", onnx.TensorProto.BOOL, []
                                ),
                                helper.make_value_info("out", opt_type),
                            ],
                        )
                        nodes = [
                            helper.make_node("Optional", ["X"], ["initial"]),
                            helper.make_node(
                                "Loop",
                                ["trip_count", "cond", "initial"],
                                ["Y"],
                                body=body,
                            ),
                        ]
                    graph = helper.make_graph(
                        nodes,
                        "g",
                        [helper.make_value_info("X", seq_type)],
                        [helper.make_value_info("Y", opt_type)],
                        initializer=[
                            onnx.numpy_helper.from_array(np.array(True), "cond"),
                            onnx.numpy_helper.from_array(
                                np.array(1, dtype=np.int64), "trip_count"
                            ),
                        ],
                    )
                    model = helper.make_model(
                        graph,
                        opset_imports=[helper.make_opsetid("", 30)],
                        ir_version=14,
                    )
                    onnx.checker.check_model(model, full_check=True)

    def _fp6_model(
        self,
        elem_type: int,
        nodes: list[onnx.NodeProto],
        initializers: list[onnx.TensorProto],
        out_shape: list[int],
        opset: int = 30,
    ) -> onnx.ModelProto:
        graph = helper.make_graph(
            nodes,
            "g",
            [helper.make_tensor_value_info("X", elem_type, [2, 3])],
            [helper.make_tensor_value_info("Y", elem_type, out_shape)],
            initializer=initializers,
        )
        return helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=14
        )

    def test_data_movement_ops_on_fp6(self):
        for elem_type in (onnx.TensorProto.FLOAT6E2M3, onnx.TensorProto.FLOAT6E3M2):
            with self.subTest(elem_type=elem_type):
                np_dtype = helper.tensor_dtype_to_np_dtype(elem_type)
                x = np.array(
                    [[0.5, -1.0, 1.5], [2.0, -0.0, 0.75]], dtype=np.float32
                ).astype(np_dtype)
                axes = onnx.numpy_helper.from_array(np.array([0], np.int64), "axes")
                shape = onnx.numpy_helper.from_array(
                    np.array([3, 2], np.int64), "shape"
                )
                pads = onnx.numpy_helper.from_array(
                    np.array([0, 0, 0, 1], np.int64), "pads"
                )
                nodes = [
                    helper.make_node("Identity", ["X"], ["a"]),
                    helper.make_node("Unsqueeze", ["a", "axes"], ["b"]),
                    helper.make_node("Squeeze", ["b", "axes"], ["c"]),
                    helper.make_node("Transpose", ["c"], ["d"]),
                    helper.make_node("Flatten", ["d"], ["e"], axis=1),
                    helper.make_node("Reshape", ["e", "shape"], ["f"]),
                    helper.make_node("Pad", ["f", "pads"], ["Y"]),
                ]
                model = self._fp6_model(elem_type, nodes, [axes, shape, pads], [3, 3])
                onnx.checker.check_model(model, full_check=True)
                (y,) = ReferenceEvaluator(model).run(None, {"X": x})
                expected = np.pad(
                    x.T.reshape(3, 2).astype(np.float32), [(0, 0), (0, 1)]
                )
                self.assertEqual(y.dtype, np_dtype)
                np.testing.assert_array_equal(y.astype(np.float32), expected)

    def test_constant_castlike_and_if_on_fp6(self):
        elem_type = onnx.TensorProto.FLOAT6E2M3
        np_dtype = helper.tensor_dtype_to_np_dtype(elem_type)
        x_float = np.array([[1.0, 2.0, 3.0], [4.0, 6.0, 7.5]], dtype=np.float32)
        x = x_float.astype(np_dtype)
        then_branch = helper.make_graph(
            [
                helper.make_node(
                    "ConstantOfShape",
                    ["shape"],
                    ["ones"],
                    value=helper.make_tensor("v", elem_type, [1], [1.0]),
                ),
                helper.make_node("CastLike", ["x_float", "ones"], ["out"]),
            ],
            "then_branch",
            [],
            [helper.make_tensor_value_info("out", elem_type, [2, 3])],
        )
        else_branch = helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    [],
                    ["out"],
                    value=helper.make_tensor("z", elem_type, [2, 3], [0.0] * 6),
                )
            ],
            "else_branch",
            [],
            [helper.make_tensor_value_info("out", elem_type, [2, 3])],
        )
        initializers = [
            onnx.numpy_helper.from_array(np.array(True), "cond"),
            onnx.numpy_helper.from_array(np.array([2, 3], np.int64), "shape"),
            onnx.numpy_helper.from_array(x_float, "x_float"),
        ]
        nodes = [
            helper.make_node(
                "If",
                ["cond"],
                ["Y"],
                then_branch=then_branch,
                else_branch=else_branch,
            )
        ]
        model = self._fp6_model(elem_type, nodes, initializers, [2, 3])
        onnx.checker.check_model(model, full_check=True)
        (y,) = ReferenceEvaluator(model).run(None, {"X": x})
        self.assertEqual(y.dtype, np_dtype)
        np.testing.assert_array_equal(y.astype(np.float32), x_float)

    def test_fp6_non_compute_ops_rejected_before_opset_30(self):
        nodes = [helper.make_node("Identity", ["X"], ["Y"])]
        model = self._fp6_model(onnx.TensorProto.FLOAT6E3M2, nodes, [], [2, 3])
        onnx.checker.check_model(model, full_check=True)
        with self.assertRaises(RuntimeError):
            onnx.version_converter.convert_version(model, 29)
        old = self._fp6_model(onnx.TensorProto.FLOAT6E3M2, nodes, [], [2, 3], opset=29)
        with self.assertRaises(onnx.shape_inference.InferenceError):
            onnx.checker.check_model(old, full_check=True)


_FP6_NON_COMPUTE_OPS = (
    "BitCast",
    "CastLike",
    "Constant",
    "ConstantOfShape",
    "Flatten",
    "Identity",
    "If",
    "Loop",
    "Pad",
    "Reshape",
    "Scan",
    "Shape",
    "Size",
    "Squeeze",
    "Transpose",
    "Unsqueeze",
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
