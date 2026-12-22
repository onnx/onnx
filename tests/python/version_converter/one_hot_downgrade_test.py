# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import onnx
from onnx import helper
from onnx.reference import ReferenceEvaluator


class TestOneHotDowngrade:
    @staticmethod
    def _one_hot_model(
        indices: onnx.TensorProto | onnx.ValueInfoProto,
        *,
        as_initializer: bool = False,
        initializer_is_input: bool = False,
        axis: int | None = None,
        depth: int = 4,
    ) -> onnx.ModelProto:
        """OneHot-11 with the given indices: a graph input or a constant."""
        nodes = [
            helper.make_node(
                "Constant",
                [],
                ["depth"],
                value=helper.make_tensor("depth", onnx.TensorProto.INT64, [], [depth]),
            ),
            helper.make_node(
                "Constant",
                [],
                ["values"],
                value=helper.make_tensor("values", onnx.TensorProto.FLOAT, [2], [0, 1]),
            ),
        ]
        inputs, initializers = [], []
        if isinstance(indices, onnx.ValueInfoProto):
            inputs.append(indices)
        elif as_initializer:
            initializers.append(indices)
            if initializer_is_input:
                inputs.append(
                    helper.make_tensor_value_info(
                        indices.name, indices.data_type, list(indices.dims)
                    )
                )
        else:
            nodes.insert(
                0, helper.make_node("Constant", [], [indices.name], value=indices)
            )
        attrs = {} if axis is None else {"axis": axis}
        nodes.append(
            helper.make_node(
                "OneHot", [indices.name, "depth", "values"], ["y"], **attrs
            )
        )
        return helper.make_model(
            helper.make_graph(
                nodes,
                "one_hot",
                inputs,
                [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)],
                initializers,
            ),
            opset_imports=[helper.make_opsetid("", 11)],
        )

    @staticmethod
    def _one_hot_indices_seen_by_op(
        model: onnx.ModelProto, feeds: dict[str, np.ndarray]
    ) -> np.ndarray:
        """The indices tensor that the converted OneHot reads."""
        probe = onnx.ModelProto()
        probe.CopyFrom(model)
        one_hot = next(n for n in probe.graph.node if n.op_type == "OneHot")
        probe.graph.output.append(onnx.ValueInfoProto(name=one_hot.input[0]))
        return ReferenceEvaluator(probe).run([one_hot.input[0]], feeds)[0]

    def _assert_one_hot_downgrade_matches(
        self, model: onnx.ModelProto, feeds: dict[str, np.ndarray]
    ) -> onnx.ModelProto:
        converted = onnx.version_converter.convert_version(model, 10)
        onnx.checker.check_model(converted, full_check=True)
        assert_allclose(
            ReferenceEvaluator(converted).run(None, feeds)[0],
            ReferenceEvaluator(model).run(None, feeds)[0],
        )
        # The reference OneHot wraps negative indices at every opset, so check
        # separately that opset 10 never receives one.
        assert (self._one_hot_indices_seen_by_op(converted, feeds) >= 0).all()
        return converted

    @pytest.mark.parametrize(
        "dtype",
        [np.int8, np.int16, np.int32, np.int64, np.float16, np.float32, np.float64],
    )
    def test_one_hot_11_to_10_dynamic_indices(self, dtype) -> None:
        # -1 and -4 wrap to classes 3 and 0; -5 is below -depth and stays off.
        indices = np.array([0, -1, -4, -5, 3, 4], dtype=dtype)
        model = self._one_hot_model(
            helper.make_tensor_value_info(
                "indices", helper.np_dtype_to_tensor_dtype(indices.dtype), [6]
            )
        )
        self._assert_one_hot_downgrade_matches(model, {"indices": indices})

    def test_one_hot_11_to_10_initializer_graph_input_indices(self) -> None:
        # An initializer that is also a graph input can be overridden at run
        # time, so its value cannot be trusted.
        tensor = onnx.numpy_helper.from_array(np.array([1, 2], np.int64), "indices")
        model = self._one_hot_model(
            tensor, as_initializer=True, initializer_is_input=True
        )
        converted = self._assert_one_hot_downgrade_matches(
            model, {"indices": np.array([-1, 2], np.int64)}
        )
        assert "Where" in [n.op_type for n in converted.graph.node]

    @pytest.mark.parametrize("as_initializer", [False, True])
    @pytest.mark.parametrize("raw", [True, False])
    @pytest.mark.parametrize(
        "dtype",
        [np.int8, np.int16, np.int32, np.int64, np.float16, np.float32, np.float64],
    )
    def test_one_hot_11_to_10_constant_indices(
        self, dtype, raw: bool, as_initializer: bool
    ) -> None:
        for values, wrapped in (([0, 3, 1], False), ([1, -1, -5], True)):
            array = np.array(values, dtype=dtype)
            if raw:
                tensor = onnx.numpy_helper.from_array(array, "indices")
            else:
                tensor = helper.make_tensor(
                    "indices",
                    helper.np_dtype_to_tensor_dtype(array.dtype),
                    array.shape,
                    array.tolist(),
                )
            model = self._one_hot_model(tensor, as_initializer=as_initializer)
            converted = self._assert_one_hot_downgrade_matches(model, {})
            op_types = [n.op_type for n in converted.graph.node]
            assert ("Where" in op_types) == wrapped, op_types

    @pytest.mark.parametrize(
        "tensor",
        [
            helper.make_tensor("indices", onnx.TensorProto.FLOAT, [1], [np.nan]),
            helper.make_tensor("indices", onnx.TensorProto.FLOAT16, [1], [np.nan]),
            onnx.numpy_helper.from_array(np.array([np.nan], np.float16), "indices"),
            onnx.numpy_helper.from_array(-np.array([np.nan], np.float16), "indices"),
        ],
        ids=["float", "float16", "float16-raw", "float16-raw-negative"],
    )
    def test_one_hot_11_to_10_nan_indices_are_wrapped(self, tensor) -> None:
        # NaN is neither rejected nor treated as non-negative, in either precision.
        model = self._one_hot_model(tensor)
        converted = onnx.version_converter.convert_version(model, 10)
        onnx.checker.check_model(converted, full_check=True)
        assert "Where" in [n.op_type for n in converted.graph.node]

    @pytest.mark.parametrize("elem_type", ["UINT8", "INT64"])
    def test_one_hot_11_to_10_external_data_indices(self, elem_type: str) -> None:
        tensor = onnx.TensorProto(
            name="indices", data_type=getattr(onnx.TensorProto, elem_type), dims=[2]
        )
        tensor.data_location = onnx.TensorProto.EXTERNAL
        for key, value in (("location", "indices.bin"), ("offset", "0")):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, value
        model = self._one_hot_model(tensor, as_initializer=True)
        converted = onnx.version_converter.convert_version(model, 10)
        op_types = [n.op_type for n in converted.graph.node]
        # Unsigned indices need no check; signed external data is wrapped.
        assert ("Where" in op_types) == (elem_type == "INT64"), op_types

    def test_one_hot_11_to_10_unsigned_indices(self) -> None:
        model = self._one_hot_model(
            helper.make_tensor_value_info("indices", onnx.TensorProto.UINT8, [3])
        )
        converted = onnx.version_converter.convert_version(model, 10)
        onnx.checker.check_model(converted, full_check=True)
        assert [n.op_type for n in converted.graph.node] == [
            "Constant",
            "Constant",
            "OneHot",
        ]

    def test_one_hot_11_to_10_negative_axis(self) -> None:
        model = self._one_hot_model(
            helper.make_tensor_value_info("indices", onnx.TensorProto.INT64, [2, 3]),
            axis=-2,
        )
        converted = self._assert_one_hot_downgrade_matches(
            model, {"indices": np.array([[0, 1, -1], [3, 2, 0]], np.int64)}
        )
        one_hot = next(n for n in converted.graph.node if n.op_type == "OneHot")
        assert helper.get_attribute_value(one_hot.attribute[0]) == 1

    def test_one_hot_11_to_10_negative_axis_unknown_rank_fails(self) -> None:
        model = self._one_hot_model(
            helper.make_tensor_value_info("indices", onnx.TensorProto.UINT8, None),
            axis=-2,
        )
        with pytest.raises(RuntimeError, match="rank of the indices is known"):
            onnx.version_converter.convert_version(model, 10)
