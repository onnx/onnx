# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import inspect
import json
import math
import random
import warnings
from typing import Any
from unittest import mock

import ml_dtypes
import numpy as np
import pytest

from onnx import (
    AttributeProto,
    GraphProto,
    ModelProto,
    OptionalProto,
    SequenceProto,
    SparseTensorProto,
    TensorProto,
    TypeProto,
    checker,
    defs,
    helper,
    numpy_helper,
)
from onnx.numpy_helper import _pack_2bitx4 as _pack_2bit
from onnx.numpy_helper import _pack_4bitx2 as _pack_4bit
from onnx.numpy_helper import _pack_6bit


class TestHelperAttributeFunctions:
    def test_attr_float(self) -> None:
        # float
        attr = helper.make_attribute("float", 1.0)
        assert attr.name == "float"
        assert attr.f == 1.0
        checker.check_attribute(attr)
        # float with scientific
        attr = helper.make_attribute("float", 1e10)
        assert attr.name == "float"
        assert attr.f == 1e10
        checker.check_attribute(attr)

    def test_attr_int(self) -> None:
        # integer
        attr = helper.make_attribute("int", 3)
        assert attr.name == "int"
        assert attr.i == 3
        checker.check_attribute(attr)
        # long integer
        attr = helper.make_attribute("int", 5)
        assert attr.name == "int"
        assert attr.i == 5
        checker.check_attribute(attr)
        # octinteger
        attr = helper.make_attribute("int", 0o1701)
        assert attr.name == "int"
        assert attr.i == 0o1701
        checker.check_attribute(attr)
        # hexinteger
        attr = helper.make_attribute("int", 0x1701)
        assert attr.name == "int"
        assert attr.i == 0x1701
        checker.check_attribute(attr)

    def test_attr_doc_string(self) -> None:
        attr = helper.make_attribute("a", "value")
        assert attr.name == "a"
        assert attr.doc_string == ""
        attr = helper.make_attribute("a", "value", "doc")
        assert attr.name == "a"
        assert attr.doc_string == "doc"

    def test_make_attribute_ref(self) -> None:
        attr = helper.make_attribute_ref(
            "alpha", AttributeProto.FLOAT, ref_attr_name="parent_alpha"
        )
        assert attr.name == "alpha"
        assert attr.type == AttributeProto.FLOAT
        assert attr.ref_attr_name == "parent_alpha"
        # A reference attribute carries no data; it is resolved from the parent
        # function's attribute at instantiation time.
        with pytest.raises(ValueError):
            helper.get_attribute_value(attr)

    def test_make_attribute_ref_doc_string(self) -> None:
        attr = helper.make_attribute_ref(
            "alpha",
            AttributeProto.FLOAT,
            doc_string="doc",
            ref_attr_name="parent_alpha",
        )
        assert attr.ref_attr_name == "parent_alpha"
        assert attr.doc_string == "doc"

    def test_make_attribute_ref_doc_string_positional(self) -> None:
        attr = helper.make_attribute_ref("alpha", AttributeProto.FLOAT, "doc")
        assert attr.ref_attr_name == "alpha"
        assert attr.doc_string == "doc"

    def test_make_attribute_ref_requires_ref_attr_name(self) -> None:
        with pytest.raises(ValueError):
            helper.make_attribute_ref("alpha", AttributeProto.FLOAT, ref_attr_name="")

    def test_attr_string(self) -> None:
        # bytes
        attr = helper.make_attribute("str", b"test")
        assert attr.name == "str"
        assert attr.s == b"test"
        checker.check_attribute(attr)
        # unspecified
        attr = helper.make_attribute("str", "test")
        assert attr.name == "str"
        assert attr.s == b"test"
        checker.check_attribute(attr)
        # unicode
        attr = helper.make_attribute("str", "test")
        assert attr.name == "str"
        assert attr.s == b"test"
        checker.check_attribute(attr)
        # empty str
        attr = helper.make_attribute("str", "")
        assert attr.name == "str"
        assert helper.get_attribute_value(attr) == b""
        checker.check_attribute(attr)

    def test_attr_repeated_float(self) -> None:
        attr = helper.make_attribute("floats", [1.0, 2.0])
        assert attr.name == "floats"
        assert list(attr.floats) == [1.0, 2.0]
        checker.check_attribute(attr)

    def test_attr_repeated_int(self) -> None:
        attr = helper.make_attribute("ints", [1, 2])
        assert attr.name == "ints"
        assert list(attr.ints) == [1, 2]
        checker.check_attribute(attr)

    # Recent protobuf 6.x releases warn about bools in int fields, protobuf>=7 rejects them
    @pytest.mark.filterwarnings("error::DeprecationWarning")
    def test_attr_repeated_bool(self) -> None:
        attr = helper.make_attribute("bools", [True, False, True])
        assert attr.name == "bools"
        assert attr.type == AttributeProto.INTS
        assert list(attr.ints) == [1, 0, 1]
        checker.check_attribute(attr)

    @pytest.mark.filterwarnings("error::DeprecationWarning")
    def test_attr_repeated_mixed_bools_and_ints(self) -> None:
        attr = helper.make_attribute("mixed", [True, 2, False])
        assert attr.type == AttributeProto.INTS
        assert list(attr.ints) == [1, 2, 0]
        checker.check_attribute(attr)

    def test_attr_repeated_mixed_floats_and_ints(self) -> None:
        attr = helper.make_attribute("mixed", [1, 2, 3.0, 4.5])
        assert attr.name == "mixed"
        assert list(attr.floats) == [1.0, 2.0, 3.0, 4.5]
        checker.check_attribute(attr)

    def test_attr_repeated_str(self) -> None:
        attr = helper.make_attribute("strings", ["str1", "str2"])
        assert attr.name == "strings"
        assert list(attr.strings) == [b"str1", b"str2"]
        checker.check_attribute(attr)

    def test_attr_repeated_tensor_proto(self) -> None:
        tensors = [
            helper.make_tensor(
                name="a", data_type=TensorProto.FLOAT, dims=(1,), vals=np.ones(1)
            ),
            helper.make_tensor(
                name="b", data_type=TensorProto.FLOAT, dims=(1,), vals=np.ones(1)
            ),
        ]
        attr = helper.make_attribute("tensors", tensors)
        assert attr.name == "tensors"
        assert list(attr.tensors) == tensors
        checker.check_attribute(attr)

    @staticmethod
    def _make_sparse_tensor() -> SparseTensorProto:
        values_tensor = helper.make_tensor(
            name="sparse_values",
            data_type=TensorProto.FLOAT,
            dims=[3],
            vals=np.array(
                [1.764052391052246, 0.40015721321105957, 0.978738009929657],
                dtype=np.float32,
            ),
            raw=False,
        )
        indices_tensor = helper.make_tensor(
            name="indices",
            data_type=TensorProto.INT64,
            dims=[3],
            vals=np.array([2, 3, 5], dtype=np.int64),
            raw=False,
        )
        return helper.make_sparse_tensor(values_tensor, indices_tensor, [3, 3])

    def test_attr_sparse_tensor_proto(self) -> None:
        sparse_tensor = self._make_sparse_tensor()
        attr = helper.make_attribute("sparse_attr", sparse_tensor)
        assert attr.name == "sparse_attr"
        checker.check_sparse_tensor(helper.get_attribute_value(attr))
        checker.check_attribute(attr)

    def test_attr_sparse_tensor_repeated_protos(self) -> None:
        sparse_tensor = self._make_sparse_tensor()
        attr = helper.make_attribute("sparse_attrs", [sparse_tensor, sparse_tensor])
        assert attr.name == "sparse_attrs"
        checker.check_attribute(attr)
        for s in helper.get_attribute_value(attr):
            checker.check_sparse_tensor(s)

    def test_printable_attribute_sparse_tensor(self) -> None:
        sparse_tensor = self._make_sparse_tensor()

        attr = helper.make_attribute("st", sparse_tensor)
        assert "<Sparse Tensor>" in helper.printable_attribute(attr)

        attr = helper.make_attribute("sts", [sparse_tensor, sparse_tensor])
        assert "[<Sparse Tensor>, ...]" in helper.printable_attribute(attr)

    def test_attr_repeated_graph_proto(self) -> None:
        graphs = [GraphProto(), GraphProto()]
        graphs[0].name = "a"
        graphs[1].name = "b"
        attr = helper.make_attribute("graphs", graphs)
        assert attr.name == "graphs"
        assert list(attr.graphs) == graphs
        checker.check_attribute(attr)

    def test_attr_type_proto(self) -> None:
        # type_proto
        type_proto = TypeProto()
        attr = helper.make_attribute("type_proto", type_proto)
        assert attr.name == "type_proto"
        assert attr.tp == type_proto
        assert attr.type == AttributeProto.TYPE_PROTO
        # type_protos
        types = [TypeProto(), TypeProto()]
        attr = helper.make_attribute("type_protos", types)

        assert attr.name == "type_protos"
        assert list(attr.type_protos) == types
        assert attr.type == AttributeProto.TYPE_PROTOS

    def test_attr_empty_list(self) -> None:
        attr = helper.make_attribute("empty", [], attr_type=AttributeProto.STRINGS)
        assert attr.type == AttributeProto.STRINGS
        assert len(attr.strings) == 0
        with pytest.raises(ValueError):
            helper.make_attribute("empty", [])

    def test_attr_mismatch(self) -> None:
        with pytest.raises(TypeError, match="Inferred attribute type 'FLOAT'"):
            helper.make_attribute("test", 6.4, attr_type=AttributeProto.STRING)

    def test_is_attr_legal(self) -> None:
        # no name, no field
        attr = AttributeProto()
        with pytest.raises(checker.ValidationError):
            checker.check_attribute(attr)
        # name, but no field
        attr = AttributeProto()
        attr.name = "test"
        with pytest.raises(checker.ValidationError):
            checker.check_attribute(attr)
        # name, with two fields
        attr = AttributeProto()
        attr.name = "test"
        attr.f = 1.0
        attr.i = 2
        with pytest.raises(checker.ValidationError):
            checker.check_attribute(attr)

    def test_is_attr_legal_verbose(self) -> None:
        def _set(
            attr: AttributeProto,
            type_: AttributeProto.AttributeType,
            var: str,
            value: Any,
        ) -> None:
            setattr(attr, var, value)
            attr.type = type_

        def _extend(
            attr: AttributeProto,
            type_: AttributeProto.AttributeType,
            var: list[Any],
            value: Any,
        ) -> None:
            var.extend(value)
            attr.type = type_

        SET_ATTR = [
            (lambda attr: _set(attr, AttributeProto.FLOAT, "f", 1.0)),
            (lambda attr: _set(attr, AttributeProto.INT, "i", 1)),
            (lambda attr: _set(attr, AttributeProto.STRING, "s", b"str")),
            (
                lambda attr: _extend(
                    attr, AttributeProto.FLOATS, attr.floats, [1.0, 2.0]
                )
            ),
            (lambda attr: _extend(attr, AttributeProto.INTS, attr.ints, [1, 2])),
            (
                lambda attr: _extend(
                    attr, AttributeProto.STRINGS, attr.strings, [b"a", b"b"]
                )
            ),
        ]
        # Randomly set one field, and the result should be legal.
        for _i in range(100):
            attr = AttributeProto()
            attr.name = "test"
            random.choice(SET_ATTR)(attr)
            checker.check_attribute(attr)
        # Randomly set two fields, and then ensure helper function catches it.
        for _i in range(100):
            attr = AttributeProto()
            attr.name = "test"
            for func in random.sample(SET_ATTR, 2):
                func(attr)
            with pytest.raises(checker.ValidationError):
                checker.check_attribute(attr)


class TestHelperNodeFunctions:
    def test_node_no_arg(self) -> None:
        assert defs.has("Relu")
        node_def = helper.make_node("Relu", ["X"], ["Y"], name="test")
        assert node_def.op_type == "Relu"
        assert node_def.name == "test"
        assert list(node_def.input) == ["X"]
        assert list(node_def.output) == ["Y"]

    def test_attr_doc_string(self) -> None:
        node_def = helper.make_node("Relu", ["X"], ["Y"], name="test", doc_string="doc")
        assert node_def.doc_string == "doc"

    def test_node_with_arg(self) -> None:
        assert defs.has("Relu")
        # Note: Relu actually does not need an arg, but let's
        # test it.
        node_def = helper.make_node("Relu", ["X"], ["Y"], arg_value=1)
        assert node_def.op_type == "Relu"
        assert list(node_def.input) == ["X"]
        assert list(node_def.output) == ["Y"]
        assert len(node_def.attribute) == 1
        assert node_def.attribute[0] == helper.make_attribute("arg_value", 1)

    def test_node_domain(self) -> None:
        node_def = helper.make_node(
            "Relu", ["X"], ["Y"], name="test", doc_string="doc", domain="test.domain"
        )
        assert node_def.domain == "test.domain"

    def test_graph(self) -> None:
        node_def1 = helper.make_node("Relu", ["X"], ["Y"])
        node_def2 = helper.make_node("Add", ["X", "Y"], ["Z"])
        value_info = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])]
        graph = helper.make_graph(
            [node_def1, node_def2],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1, 2])],
            doc_string=None,
            value_info=value_info,
        )
        assert graph.name == "test"
        assert len(graph.node) == 2
        assert graph.node[0] == node_def1
        assert graph.node[1] == node_def2
        assert graph.doc_string == ""
        assert graph.value_info[0] == value_info[0]

    def test_graph_copies_initializers_individually(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        graph = mock.MagicMock(spec=GraphProto())
        monkeypatch.setattr(helper, "GraphProto", lambda: graph)
        tensor = helper.make_tensor("weight", TensorProto.FLOAT, [1], [1.0])

        result = helper.make_graph([], "test", [], [], initializer=[tensor])

        assert result is graph
        graph.initializer.extend.assert_not_called()
        graph.initializer.add.return_value.CopyFrom.assert_called_once_with(tensor)

    def test_graph_docstring(self) -> None:
        graph = helper.make_graph([], "my graph", [], [], None, "my docs")
        assert graph.name == "my graph"
        assert graph.doc_string == "my docs"

    def test_model(self) -> None:
        node_def = helper.make_node("Relu", ["X"], ["Y"])
        graph_def = helper.make_graph(
            [node_def],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        )
        with pytest.raises(AttributeError):
            helper.make_model(graph_def, xxx=1)
        model_def = helper.make_model(graph_def, producer_name="test")
        assert model_def.producer_name == "test"

    def test_model_docstring(self) -> None:
        graph = helper.make_graph([], "my graph", [], [])
        model_def = helper.make_model(graph, doc_string="test")
        # models may have their own documentation, but don't have a name
        # their name is the domain-qualified name of the underlying graph.
        assert not hasattr(model_def, "name")
        assert model_def.doc_string == "test"

    def test_model_metadata_props(self) -> None:
        graph = helper.make_graph([], "my graph", [], [])
        model_def = helper.make_model(graph, doc_string="test")
        helper.set_model_props(
            model_def, {"Title": "my graph", "Keywords": "test;graph"}
        )
        checker.check_model(model_def)
        helper.set_model_props(
            model_def, {"Title": "my graph", "Keywords": "test;graph"}
        )
        checker.check_model(model_def)  # helper replaces, so no dupe

        dupe = model_def.metadata_props.add()
        dupe.key = "Title"
        dupe.value = "Other"
        with pytest.raises(checker.ValidationError):
            checker.check_model(model_def)

    def test_model_irversion(self) -> None:
        def mk_model(opset_versions: list[tuple[str, int]]) -> ModelProto:
            graph = helper.make_graph([], "my graph", [], [])
            return helper.make_model_gen_version(
                graph,
                opset_imports=[helper.make_opsetid(*pair) for pair in opset_versions],
            )

        def test(opset_versions: list[tuple[str, int]], ir_version: int) -> None:
            model = mk_model(opset_versions)
            assert model.ir_version == ir_version

        # opset version 9 requires minimum ir_version 4
        test([("", 9)], 4)
        test([("", 10)], 5)
        test([("", 11)], 6)
        test([("", 12)], 7)
        test([("", 13)], 7)
        test([("", 14)], 7)
        test([("", 15)], 8)
        test([("", 16)], 8)
        test([("", 17)], 8)
        test([("", 18)], 8)
        test([("", 19)], 9)
        test([("", 20)], 9)
        test([("", 21)], 10)
        test([("", 22)], 10)
        test([("", 23)], 11)
        test([("", 24)], 12)
        test([("", 25)], 13)
        test([("", 26)], 13)
        test([("", 27)], 13)
        test([("", 28)], 14)
        test([("", 29)], 14)
        # standard opset can be referred to using empty-string or "ai.onnx"
        test([("ai.onnx", 9)], 4)
        test([("ai.onnx.ml", 2)], 6)
        test([("ai.onnx.ml", 3)], 8)
        test([("ai.onnx.ml", 4)], 9)
        test([("ai.onnx.ml", 5)], 10)
        test([("ai.onnx.training", 1)], 7)
        # helper should pick *max* IR version required from all opsets specified.
        test([("", 10), ("ai.onnx.ml", 2)], 6)
        with pytest.raises(ValueError):
            mk_model([("", 100)])

    @pytest.mark.parametrize("kwargs", [{}, {"opset_imports": None}])
    def test_make_model_gen_version_default_opset(self, kwargs) -> None:
        # IR versions before 4 require every initializer to be a graph input
        graph = helper.make_graph(
            [helper.make_node("Identity", ["w"], ["y"])],
            "graph",
            [],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
            initializer=[helper.make_tensor("w", TensorProto.FLOAT, [1], [1.0])],
        )
        model = helper.make_model_gen_version(graph, **kwargs)
        assert model == helper.make_model(graph)
        checker.check_model(model)


class TestHelperTensorFunctions:
    def test_make_string_tensor(self) -> None:
        string_list = [s.encode("utf-8") for s in ["Amy", "Billy", "Cindy", "David"]]
        tensor = helper.make_tensor(
            name="test",
            data_type=TensorProto.STRING,
            dims=(2, 2),
            vals=string_list,
            raw=False,
        )
        assert string_list == list(tensor.string_data)

    @pytest.mark.parametrize(
        ("dims", "vals", "expected"),
        [
            ((), [b"\xffa\x00"], [b"\xffa\x00"]),
            ((), b"\xffa\x00", [b"\xffa\x00"]),
            ((), np.array(b"\xffa\x00", dtype=object), [b"\xffa\x00"]),
            ((), "\u00e9\x00", [b"\xc3\xa9\x00"]),
            (
                (4,),
                [b"", b"\x00", b"\xffa\x00", b"a\x00b\x00\x00"],
                [b"", b"\x00", b"\xffa\x00", b"a\x00b\x00\x00"],
            ),
            (
                (2, 2),
                [[b"\x00", b"\xffa\x00"], [b"a\x00b\x00", b""]],
                [b"\x00", b"\xffa\x00", b"a\x00b\x00", b""],
            ),
            (
                (2, 2),
                np.array([[b"\x00", b"\xffa\x00"], [b"a\x00b\x00", b""]], dtype=object),
                [b"\x00", b"\xffa\x00", b"a\x00b\x00", b""],
            ),
            (
                (3,),
                ["\u00e9\x00", "\u4e2d", ""],
                [b"\xc3\xa9\x00", b"\xe4\xb8\xad", b""],
            ),
            (
                (2,),
                [b"\xffa\x00", "\u00e9\x00"],
                [b"\xffa\x00", b"\xc3\xa9\x00"],
            ),
            (
                (2,),
                np.array(["\u00e9\x00", "\u4e2d"], dtype=object),
                [b"\xc3\xa9\x00", b"\xe4\xb8\xad"],
            ),
            (
                (2,),
                np.array(["\u00e9", "\u4e2d"]),
                [b"\xc3\xa9", b"\xe4\xb8\xad"],
            ),
            ((2,), np.array([b"abc", b"d"], dtype="S3"), [b"abc", b"d"]),
            ((), [b""], [b""]),
            ((0,), [], []),
            ((2, 0), np.empty((2, 0), dtype=object), []),
        ],
    )
    def test_make_string_tensor_preserves_values(self, dims, vals, expected) -> None:
        tensor = helper.make_tensor("test", TensorProto.STRING, dims, vals)

        assert list(tensor.string_data) == expected
        assert list(tensor.dims) == list(dims)
        checker.check_tensor(tensor)
        restored = TensorProto.FromString(tensor.SerializeToString())
        assert list(restored.string_data) == expected

    def test_make_bfloat16_tensor(self) -> None:
        # numpy doesn't support bf16, so we have to compute the correct result manually
        np_array = np.array(
            [
                [1.0, 2.0],
                [3.0, 4.0],
                [0.099853515625, 0.099365234375],
                [0.0998535081744, 0.1],
                [np.nan, np.inf],
            ],
            dtype=np.float32,
        )

        tensor = helper.make_tensor(
            name="test",
            data_type=TensorProto.BFLOAT16,
            dims=np_array.shape,
            vals=np_array,
        )
        assert tensor.name == "test"
        np.testing.assert_equal(
            numpy_helper.to_array(tensor).view(np.uint16),
            np_array.astype(ml_dtypes.bfloat16).view(np.uint16),
        )

    def test_make_float8e4m3fn_tensor(self) -> None:
        y = helper.make_tensor(
            "zero_point", TensorProto.FLOAT8E4M3FN, [5], [0, 0.5, 1, 50000, 10.1]
        )
        ynp = numpy_helper.to_array(y)
        expected = np.array([0, 0.5, 1, 448, 10], dtype=ml_dtypes.float8_e4m3fn)
        np.testing.assert_equal(ynp.view(np.uint8), expected.view(np.uint8))

    def test_make_float8e4m3fnuz_tensor(self) -> None:
        y = helper.make_tensor(
            "zero_point",
            TensorProto.FLOAT8E4M3FNUZ,
            [7],
            [0, 0.5, 1, 50000, 10.1, -0.00001, 0.00001],
        )
        ynp = numpy_helper.to_array(y)
        expected = np.array([0, 0.5, 1, 240, 10, 0, 0], dtype=ml_dtypes.float8_e4m3fnuz)
        np.testing.assert_equal(ynp.view(np.uint8), expected.view(np.uint8))

    def test_make_float8e5m2_tensor(self) -> None:
        y = helper.make_tensor(
            "zero_point", TensorProto.FLOAT8E5M2, [5], [0, 0.5, 1, 50000, 96]
        )
        ynp = numpy_helper.to_array(y)
        expected = np.array([0, 0.5, 1, 49152, 96], dtype=ml_dtypes.float8_e5m2)
        np.testing.assert_equal(ynp.view(np.uint8), expected.view(np.uint8))

    def test_make_float8e5m2fnuz_tensor(self) -> None:
        y = helper.make_tensor(
            "zero_point",
            TensorProto.FLOAT8E5M2FNUZ,
            [7],
            [0, 0.5, 1, 50000, 96, -0.0000001, 0.0000001],
        )
        ynp = numpy_helper.to_array(y)
        expected = np.array(
            [0, 0.5, 1, 49152, 96, 0, 0], dtype=ml_dtypes.float8_e5m2fnuz
        )
        np.testing.assert_equal(ynp.view(np.uint8), expected.view(np.uint8))

    def test_make_bfloat16_tensor_raw(self) -> None:
        array = np.array(
            [
                [1.0, 2.0],
                [3.0, 4.0],
                [0.099853515625, 0.099365234375],
                [0.0998535081744, 0.1],
                [np.nan, np.inf],
            ],
            dtype=ml_dtypes.bfloat16,
        ).view(np.uint16)

        tensor = helper.make_tensor(
            name="test",
            data_type=TensorProto.BFLOAT16,
            dims=array.shape,
            vals=numpy_helper.tobytes_little_endian(array),
            raw=True,
        )
        np.testing.assert_allclose(numpy_helper.to_array(tensor).view(np.uint16), array)

    def test_make_float8e4m3fn_tensor_raw(self) -> None:
        expected = np.array([0, 0.5, 1, 448, 10], dtype=ml_dtypes.float8_e4m3fn)
        packed_values = expected.tobytes()
        y = helper.make_tensor(
            name="test",
            data_type=TensorProto.FLOAT8E4M3FN,
            dims=list(expected.shape),
            vals=packed_values,
            raw=True,
        )
        ynp = numpy_helper.to_array(y)
        np.testing.assert_equal(ynp.view(np.uint8), expected.view(np.uint8))

    def test_make_float8e4m3fnuz_tensor_raw(self) -> None:
        expected = np.array([0, 0.5, 1, 240, 10], dtype=np.float32)
        f8 = expected.astype(ml_dtypes.float8_e4m3fnuz)
        packed_values = f8.tobytes()
        y = helper.make_tensor(
            name="test",
            data_type=TensorProto.FLOAT8E4M3FNUZ,
            dims=list(expected.shape),
            vals=packed_values,
            raw=True,
        )
        ynp = numpy_helper.to_array(y)
        np.testing.assert_equal(
            ynp.view(np.uint8),
            expected.astype(ml_dtypes.float8_e4m3fnuz).view(np.uint8),
        )

    def test_make_float8e5m2_tensor_raw(self) -> None:
        expected = np.array([0, 0.5, 1, 49152, 10], dtype=ml_dtypes.float8_e5m2)
        packed_values = expected.tobytes()
        y = helper.make_tensor(
            name="test",
            data_type=TensorProto.FLOAT8E5M2,
            dims=list(expected.shape),
            vals=packed_values,
            raw=True,
        )
        ynp = numpy_helper.to_array(y)
        np.testing.assert_equal(ynp.view(np.uint8), expected.view(np.uint8))

    def test_make_float8e5m2fnuz_tensor_raw(self) -> None:
        expected = np.array([0, 0.5, 1, 49152, 10], dtype=ml_dtypes.float8_e5m2fnuz)
        packed_values = expected.tobytes()
        y = helper.make_tensor(
            name="test",
            data_type=TensorProto.FLOAT8E5M2FNUZ,
            dims=list(expected.shape),
            vals=packed_values,
            raw=True,
        )
        ynp = numpy_helper.to_array(y)
        np.testing.assert_equal(ynp.view(np.uint8), expected.view(np.uint8))

    def test_make_float8e8m0_tensor(self) -> None:
        y = helper.make_tensor(
            "scale",
            TensorProto.FLOAT8E8M0,
            [7],
            [0, 0.124, 1.0, 1.5, 2.0, 2.1, np.finfo(np.float32).max],
        )
        ynp = numpy_helper.to_array(y)
        expected = np.array([0, 124, 127, 128, 128, 129, 254], dtype=np.uint8)
        np.testing.assert_equal(ynp.view(np.uint8), expected)

    def test_make_float8e8m0_tensor_raw(self) -> None:
        e8m0_raw = np.array([120, 124, 127, 128, 129, 140], dtype=np.uint8)
        packed_values = e8m0_raw.tobytes()
        y = helper.make_tensor(
            name="test",
            data_type=TensorProto.FLOAT8E8M0,
            dims=list(e8m0_raw.shape),
            vals=packed_values,
            raw=True,
        )
        ynp = numpy_helper.to_array(y)
        expected = np.array(
            [0.0078125, 0.125, 1.0, 2.0, 4.0, 8192], dtype=ml_dtypes.float8_e8m0fnu
        )
        np.testing.assert_equal(
            ynp.view(np.uint8),
            expected.view(np.uint8),
        )

    @pytest.mark.parametrize("dtype", (TensorProto.UINT4, TensorProto.INT4))
    @pytest.mark.parametrize("dims", ((5, 4, 6), (4, 6, 5), (3, 3), (1,), (2**10,)))
    def test_make_4bit_tensor(self, dtype, dims) -> None:
        type_range = {
            TensorProto.UINT4: (0, 15),
            TensorProto.INT4: (-8, 7),
        }
        data = np.random.randint(
            type_range[dtype][0], high=type_range[dtype][1] + 1, size=dims
        )
        y = helper.make_tensor("y", dtype, data.shape, data)

        # Check the expected size of int32_data in bytes
        expected_data_size = math.ceil(np.prod(data.shape) / 2.0)
        actual_data_size = len(bytes(y.int32_data))
        np.testing.assert_equal(actual_data_size, expected_data_size)

        # Check the expected data values.
        ynp = numpy_helper.to_array(y)
        np.testing.assert_equal(ynp, data)

    @pytest.mark.parametrize(
        "dims",
        ((5, 4, 6), (4, 6, 5), (3, 3), (1,), (2**10,)),
    )
    def test_4bit_tensor_size(self, dims) -> None:
        # A bug caused negative int4 values to inflate tensor size.
        # So, test negative values here.
        num_elems = np.prod(dims)
        data = np.array([-4] * num_elems, dtype=np.int8).reshape(dims)
        y = helper.make_tensor("y", TensorProto.INT4, data.shape, data)

        # Check the expected size of int32_data in bytes
        expected_data_size = math.ceil(num_elems / 2.0)
        actual_data_size = len(bytes(y.int32_data))
        np.testing.assert_equal(actual_data_size, expected_data_size)

    @pytest.mark.parametrize("dtype", (TensorProto.UINT4, TensorProto.INT4))
    @pytest.mark.parametrize("dims", ((5, 4, 6), (4, 6, 5), (3, 3), (1,)))
    def test_make_4bit_raw_tensor(self, dtype, dims) -> None:
        data = np.random.randint(0, high=16, size=dims, dtype=np.uint8)
        packed_data = _pack_4bit(data)

        y = helper.make_tensor(
            "packed_int4", dtype, dims, packed_data.tobytes(), raw=True
        )
        ynp = numpy_helper.to_array(y)
        np.testing.assert_equal(ynp.view(np.uint8), data)

    def test_make_float4e2m1_raw_tensor(self) -> None:
        data = np.array([0, 0.5, 1, 240, 10, -2], dtype=ml_dtypes.float4_e2m1fn)
        expected = data.view(np.uint8)
        packed_data = _pack_4bit(expected)
        y = helper.make_tensor(
            "packed_fp4e2m1",
            TensorProto.FLOAT4E2M1,
            data.shape,
            packed_data.tobytes(),
            raw=True,
        )
        ynp = numpy_helper.to_array(y)
        np.testing.assert_equal(ynp.view(np.uint8), expected)

    @pytest.mark.parametrize("dtype", (TensorProto.UINT2, TensorProto.INT2))
    @pytest.mark.parametrize("dims", ((5, 4, 6), (4, 6, 5), (3, 3), (1,), (2**10,)))
    def test_make_2bit_tensor(self, dtype, dims) -> None:
        type_range = {
            TensorProto.UINT2: (0, 3),
            TensorProto.INT2: (-2, 1),
        }
        data = np.random.randint(
            type_range[dtype][0], high=type_range[dtype][1] + 1, size=dims
        )
        y = helper.make_tensor("y", dtype, data.shape, data)

        # Check the expected size of int32_data in bytes
        expected_data_size = math.ceil(np.prod(data.shape) / 4.0)
        actual_data_size = len(bytes(y.int32_data))
        np.testing.assert_equal(actual_data_size, expected_data_size)

        # Check the expected data values.
        ynp = numpy_helper.to_array(y)
        np.testing.assert_equal(ynp, data)

    @pytest.mark.parametrize(
        "dims",
        ((5, 4, 6), (4, 6, 5), (3, 3), (1,), (2**10,)),
    )
    def test_2bit_tensor_size(self, dims) -> None:
        # A bug caused negative int2 values to inflate tensor size.
        # So, test negative values here.
        num_elems = np.prod(dims)
        data = np.array([-2] * num_elems, dtype=np.int8).reshape(dims)
        y = helper.make_tensor("y", TensorProto.INT2, data.shape, data)

        # Check the expected size of int32_data in bytes
        expected_data_size = math.ceil(num_elems / 4.0)
        actual_data_size = len(bytes(y.int32_data))
        np.testing.assert_equal(actual_data_size, expected_data_size)

    @pytest.mark.parametrize("dtype", (TensorProto.UINT2, TensorProto.INT2))
    @pytest.mark.parametrize("dims", ((5, 4, 6), (4, 6, 5), (3, 3), (1,)))
    def test_make_2bit_raw_tensor(self, dtype, dims) -> None:
        data = np.random.randint(0, high=4, size=dims, dtype=np.uint8)
        packed_data = _pack_2bit(data)

        y = helper.make_tensor(
            "packed_int2", dtype, dims, packed_data.tobytes(), raw=True
        )
        ynp = numpy_helper.to_array(y)
        np.testing.assert_equal(ynp.view(np.uint8), data)

    def test_make_float4e2m1_tensor(self) -> None:
        y = helper.make_tensor(
            "zero_point",
            TensorProto.FLOAT4E2M1,
            [7],
            [0, 0.5, 1, 50000, -0.6, -100, -5],
        )
        ynp = numpy_helper.to_array(y)
        expected = np.array(
            [0, 0.5, 1, 6, -0.5, -6, -4], dtype=ml_dtypes.float4_e2m1fn
        ).view(np.uint8)
        np.testing.assert_equal(ynp.view(np.uint8), expected)

    def test_make_sparse_tensor(self) -> None:
        values = [1.1, 2.2, 3.3, 4.4, 5.5]
        values_tensor = helper.make_tensor(
            name="test", data_type=TensorProto.FLOAT, dims=(5,), vals=values
        )
        indices = [1, 3, 5, 7, 9]
        indices_tensor = helper.make_tensor(
            name="test_indices", data_type=TensorProto.INT64, dims=(5,), vals=indices
        )
        dense_shape = [10]
        sparse = helper.make_sparse_tensor(values_tensor, indices_tensor, dense_shape)
        assert sparse.values == values_tensor
        assert sparse.indices == indices_tensor
        assert sparse.dims == dense_shape

    def test_make_tensor_value_info(self) -> None:
        vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, (2, 4))
        checker.check_value_info(vi)

        # scalar value
        vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ())
        checker.check_value_info(vi)

    def test_make_sparse_tensor_value_info(self) -> None:
        vi = helper.make_sparse_tensor_value_info("X", TensorProto.FLOAT, (2, 3))
        checker.check_value_info(vi)

        # scalar value
        vi = helper.make_sparse_tensor_value_info("Y", TensorProto.FLOAT, ())
        checker.check_value_info(vi)

    def test_make_tensor_mismatched_dims_raises_error(self) -> None:
        with pytest.raises(
            ValueError, match=r"Number of values (.*) does not match tensor dimensions"
        ):
            helper.make_tensor(
                name="mismatch_test",
                data_type=TensorProto.FLOAT,
                dims=(2, 2),  # Expects 4 elements
                vals=[1.0, 2.0, 3.0],  # Only 3 elements provided
                raw=False,
            )

    def test_make_tensor_too_many_values_raises_error(self) -> None:
        with pytest.raises(ValueError):
            helper.make_tensor(
                name="too_many_test",
                data_type=TensorProto.FLOAT,
                dims=(2,),
                vals=[1.0, 2.0, 3.0],
                raw=False,
            )

    def test_make_tensor_scalar_dims(self) -> None:
        tensor = helper.make_tensor(
            name="scalar_test",
            data_type=TensorProto.FLOAT,
            dims=(),
            vals=[42.0],
            raw=False,
        )
        assert tensor.dims == []
        assert tensor.float_data == [42.0]

    def test_make_tensor_zero_dims(self) -> None:
        tensor = helper.make_tensor(
            name="zero_dim_test",
            data_type=TensorProto.FLOAT,
            dims=(0,),
            vals=[],
            raw=False,
        )
        assert tensor.dims == [0]
        assert len(tensor.float_data) == 0

    def test_make_tensor_mismatched_dims_int4(self) -> None:
        with pytest.raises(ValueError):
            helper.make_tensor(
                name="mismatch_int4",
                data_type=TensorProto.INT4,
                dims=(2,),
                vals=[1],  # Expects 2
                raw=False,
            )

    def test_make_tensor_mismatched_dims_complex(self) -> None:
        with pytest.raises(ValueError):
            helper.make_tensor(
                name="mismatch_complex",
                data_type=TensorProto.COMPLEX64,
                dims=(2,),
                vals=[1.0 + 2.0j],  # Expects 2
                raw=False,
            )


class TestHelperOptionalAndSequenceFunctions:
    def test_make_optional(self) -> None:
        values = [1.1, 2.2, 3.3, 4.4, 5.5]
        values_tensor = helper.make_tensor(
            name="test", data_type=TensorProto.FLOAT, dims=(5,), vals=values
        )
        optional = helper.make_optional(
            name="test", elem_type=OptionalProto.TENSOR, value=values_tensor
        )
        assert optional.name == "test"
        assert optional.elem_type == OptionalProto.TENSOR
        assert optional.tensor_value == values_tensor

        # Test Sequence
        values_sequence = helper.make_sequence(
            name="test",
            elem_type=SequenceProto.TENSOR,
            values=[values_tensor, values_tensor],
        )
        optional = helper.make_optional(
            name="test", elem_type=OptionalProto.SEQUENCE, value=values_sequence
        )
        assert optional.name == "test"
        assert optional.elem_type == OptionalProto.SEQUENCE
        assert optional.sequence_value == values_sequence

        # Test None
        optional_none = helper.make_optional(
            name="test", elem_type=OptionalProto.UNDEFINED, value=None
        )
        assert optional_none.name == "test"
        assert optional_none.elem_type == OptionalProto.UNDEFINED
        assert not optional_none.HasField("tensor_value")

    def test_make_map_string_keys(self) -> None:
        values = helper.make_sequence(
            "values",
            SequenceProto.TENSOR,
            [helper.make_tensor("v", TensorProto.INT64, [], [i]) for i in range(2)],
        )
        # str keys are UTF-8 encoded, bytes keys are stored unchanged
        map_proto = helper.make_map("test", TensorProto.STRING, ["é", b"b"], values)
        assert list(map_proto.string_keys) == ["é".encode(), b"b"]

    def test_make_optional_value_info(self) -> None:
        tensor_type_proto = helper.make_tensor_type_proto(elem_type=2, shape=[5])
        tensor_val_into = helper.make_value_info(
            name="test", type_proto=tensor_type_proto
        )
        optional_type_proto = helper.make_optional_type_proto(tensor_type_proto)
        optional_val_info = helper.make_value_info(
            name="test", type_proto=optional_type_proto
        )

        assert optional_val_info.name == "test"
        assert optional_val_info.type.optional_type
        assert optional_val_info.type.optional_type.elem_type == tensor_val_into.type

        # Test Sequence
        sequence_type_proto = helper.make_sequence_type_proto(tensor_type_proto)
        optional_type_proto = helper.make_optional_type_proto(sequence_type_proto)
        optional_val_info = helper.make_value_info(
            name="test", type_proto=optional_type_proto
        )

        assert optional_val_info.name == "test"
        assert optional_val_info.type.optional_type
        sequence_value_info = helper.make_value_info(
            name="test", type_proto=tensor_type_proto
        )
        assert (
            optional_val_info.type.optional_type.elem_type.sequence_type.elem_type
            == sequence_value_info.type
        )

    def test_make_sequence_value_info(self) -> None:
        tensor_type_proto = helper.make_tensor_type_proto(elem_type=2, shape=None)
        sequence_type_proto = helper.make_sequence_type_proto(tensor_type_proto)
        sequence_val_info = helper.make_value_info(
            name="test", type_proto=sequence_type_proto
        )
        sequence_val_info_prim = helper.make_tensor_sequence_value_info(
            name="test", elem_type=2, shape=None
        )

        assert sequence_val_info == sequence_val_info_prim


class TestHelperContainerFunctions:
    @staticmethod
    def _values() -> dict[str, Any]:
        tensor = helper.make_tensor("t", TensorProto.INT64, [1], [1])
        sparse = helper.make_sparse_tensor(tensor, tensor, [3])
        sequence = helper.make_sequence("s", SequenceProto.TENSOR, [tensor])
        return {
            "TENSOR": tensor,
            "SPARSE_TENSOR": sparse,
            "SEQUENCE": sequence,
            "MAP": helper.make_map("m", TensorProto.INT64, [7], sequence),
            "OPTIONAL": helper.make_optional("o", OptionalProto.TENSOR, tensor),
        }

    @pytest.mark.parametrize(
        ("kind", "field"),
        [
            ("TENSOR", "tensor_value"),
            ("SPARSE_TENSOR", "sparse_tensor_value"),
            ("SEQUENCE", "sequence_value"),
            ("MAP", "map_value"),
            ("OPTIONAL", "optional_value"),
        ],
    )
    def test_make_sequence_and_optional(self, kind: str, field: str) -> None:
        value = self._values()[kind]

        sequence = helper.make_sequence(
            "seq", getattr(SequenceProto, kind), [value, value]
        )
        assert sequence.elem_type == getattr(SequenceProto, kind)
        assert list(getattr(sequence, f"{field}s")) == [value, value]

        optional = helper.make_optional("opt", getattr(OptionalProto, kind), value)
        assert optional.elem_type == getattr(OptionalProto, kind)
        assert getattr(optional, field) == value

    def test_make_sequence_without_type(self) -> None:
        sequence = helper.make_sequence("seq", SequenceProto.UNDEFINED, [])
        assert sequence.name == "seq"
        assert sequence.elem_type == SequenceProto.UNDEFINED

    def test_unsupported_element_type(self) -> None:
        with pytest.raises(TypeError, match="input sequence is not supported"):
            helper.make_sequence("seq", 99, [])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="input optional is not supported"):
            helper.make_optional("opt", 99, None)  # type: ignore[arg-type]

    def test_make_map_integer_keys(self) -> None:
        map_proto = self._values()["MAP"]
        assert map_proto.key_type == TensorProto.INT64
        assert list(map_proto.keys) == [7]
        assert not map_proto.string_keys


class TestHelperValueInfoFunctions:
    @pytest.mark.parametrize(
        ("make", "field"),
        [
            (helper.make_tensor_value_info, "tensor_type"),
            (helper.make_sparse_tensor_value_info, "sparse_tensor_type"),
        ],
    )
    def test_shape_and_denotation(self, make, field) -> None:
        info = make(
            "x",
            TensorProto.FLOAT,
            [2, "N", None],
            doc_string="doc",
            shape_denotation=["DATA_BATCH", "DATA_CHANNEL", ""],
        )
        assert info.doc_string == "doc"
        dims = getattr(info.type, field).shape.dim
        assert [d.WhichOneof("value") for d in dims] == ["dim_value", "dim_param", None]
        assert (dims[0].dim_value, dims[1].dim_param) == (2, "N")
        assert [d.denotation for d in dims] == ["DATA_BATCH", "DATA_CHANNEL", ""]

    @pytest.mark.parametrize(
        "make", [helper.make_tensor_type_proto, helper.make_sparse_tensor_type_proto]
    )
    def test_invalid_shape(self, make) -> None:
        with pytest.raises(ValueError, match="Invalid shape_denotation"):
            make(TensorProto.FLOAT, [1, 2], ["DATA_BATCH"])
        with pytest.raises(ValueError, match="Invalid item in shape"):
            make(TensorProto.FLOAT, [1.5])

    def test_doc_strings(self) -> None:
        type_proto = helper.make_map_type_proto(
            TensorProto.INT64, helper.make_tensor_type_proto(TensorProto.FLOAT, [])
        )
        info = helper.make_value_info("m", type_proto, doc_string="map")
        assert info.doc_string == "map"
        assert info.type.map_type.key_type == TensorProto.INT64
        info = helper.make_tensor_sequence_value_info(
            "s", TensorProto.FLOAT, None, doc_string="sequence"
        )
        assert info.doc_string == "sequence"


class TestGetAttributeValue:
    @pytest.mark.parametrize(
        "value",
        [
            1.5,
            2,
            b"s",
            [1.5, 2.5],
            [1, 2],
            [b"a", b"b"],
            helper.make_tensor("t", TensorProto.FLOAT, [1], [1.0]),
            [helper.make_tensor("t", TensorProto.FLOAT, [1], [1.0])],
            helper.make_graph([], "g", [], []),
            [helper.make_graph([], "g", [], [])],
            helper.make_tensor_type_proto(TensorProto.FLOAT, [1]),
            [helper.make_tensor_type_proto(TensorProto.FLOAT, [1])],
            SparseTensorProto(dims=[3]),
            [SparseTensorProto(dims=[3])],
        ],
        ids=lambda v: (
            f"list-{type(v[0]).__name__}" if isinstance(v, list) else type(v).__name__
        ),
    )
    def test_round_trip(self, value: Any) -> None:
        node = helper.make_node("Op", [], [], a=value)
        assert helper.get_node_attr_value(node, "a") == value

    def test_undefined_attribute(self) -> None:
        assert helper.get_attribute_value(AttributeProto(name="a")) is None

    def test_reference_attribute(self) -> None:
        attr = helper.make_attribute_ref("a", AttributeProto.INT)
        with pytest.raises(ValueError, match="reference attribute"):
            helper.get_attribute_value(attr)

    def test_node_attribute_lookup_errors(self) -> None:
        node = helper.make_node("Op", [], [], a=1)
        with pytest.raises(ValueError, match="no attribute with name b"):
            helper.get_node_attr_value(node, "b")
        node.attribute.append(helper.make_attribute("a", 2))
        with pytest.raises(ValueError, match="multiple attributes with name a"):
            helper.get_node_attr_value(node, "a")

    def test_make_attribute_rejects_unsupported_values(self) -> None:
        with pytest.raises(ValueError, match="Could not infer the attribute type"):
            helper.make_attribute("a", [1, "b"])
        with pytest.raises(TypeError, match="not an accepted attribute value"):
            helper.make_attribute("a", object())


class TestPrintableFunctions:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (1.5, "1.5"),
            (3, "3"),
            ("text", "'text'"),
            ("x" * 70, repr("x" * 64 + "...<+len=6>")),
            ([1.5, 2.0], "[1.5, 2]"),
            ([1, 2], "[1, 2]"),
            (["a", "b"], "['a', 'b']"),
            (helper.make_tensor("t", TensorProto.FLOAT, [1], [2.5]), "<Tensor>"),
            (
                helper.make_tensor("t", TensorProto.FLOAT, [], [2.5]),
                "<Scalar Tensor [2.5]>",
            ),
            (
                [helper.make_tensor("t", TensorProto.FLOAT, [], [2.5])],
                "[<Tensor>, ...]",
            ),
        ],
    )
    def test_attribute(self, value: Any, expected: str) -> None:
        attr = helper.make_attribute("a", value)
        assert helper.printable_attribute(attr) == f"a = {expected}"
        assert helper.printable_attribute(attr, subgraphs=True) == (
            f"a = {expected}",
            [],
        )

    def test_attribute_without_value(self) -> None:
        assert helper.printable_attribute(AttributeProto(name="a")) == "a = <Unknown>"

    def test_graph_attributes(self) -> None:
        graphs = [helper.make_graph([], name, [], []) for name in ("g1", "g2")]
        attr = helper.make_attribute("a", graphs[0])
        assert helper.printable_attribute(attr, subgraphs=True) == (
            "a = <graph g1>",
            [graphs[0]],
        )
        attr = helper.make_attribute("a", graphs)
        assert helper.printable_attribute(attr, subgraphs=True) == (
            "a = [ <graph g1>, <graph g2> ]",
            graphs,
        )

    def test_type_attributes(self) -> None:
        types = [helper.make_tensor_type_proto(t, None) for t in (1, 7)]
        attr = helper.make_attribute("a", types[0])
        assert helper.printable_attribute(attr) == f"a = <Type Proto {types[0]}>"
        attr = helper.make_attribute("a", types)
        assert helper.printable_attribute(attr) == (
            f"a = [ <Type Proto {types[0]}>, <Type Proto {types[1]}> ]"
        )

    @pytest.mark.parametrize(
        ("type_proto", "expected"),
        [
            (helper.make_tensor_type_proto(1, [2, "N", None]), "FLOAT, 2xNx?"),
            (helper.make_tensor_type_proto(1, None), "FLOAT"),
            (TypeProto(), ""),
            (
                helper.make_sequence_type_proto(helper.make_tensor_type_proto(1, None)),
                "Unknown type sequence_type",
            ),
        ],
    )
    def test_type(self, type_proto: TypeProto, expected: str) -> None:
        assert helper.printable_type(type_proto) == expected

    def test_node(self) -> None:
        node = helper.make_node("Op", ["x", "y"], ["z"], b=1, a=2.5)
        expected = "%z = Op[a = 2.5, b = 1](%x, %y)"
        assert helper.printable_node(node) == expected
        assert helper.printable_node(node, "  ", subgraphs=True) == (
            f"  {expected}",
            [],
        )
        assert helper.printable_node(helper.make_node("Op", ["x"], [])) == "Op(%x)"


class TestHelperModelFunctions:
    def test_find_min_ir_version_for_unknown_opset(self) -> None:
        opsets = [helper.make_opsetid("custom", 1)]
        with pytest.raises(ValueError, match="Unsupported opset-version"):
            helper.find_min_ir_version_for(opsets)
        assert helper.find_min_ir_version_for(opsets, ignore_unknown=True) == 3
        assert helper.find_min_ir_version_for([]) == 3

    def test_make_function_optional_fields(self) -> None:
        opsets = [helper.make_opsetid("", 18)]
        function = helper.make_function(
            "test", "f", [], [], [], opsets, doc_string="doc", overload="v2"
        )
        assert function.doc_string == "doc"
        assert function.overload == "v2"
        model = helper.make_model(
            helper.make_graph([], "g", [], []), functions=[function]
        )
        assert list(model.functions) == [function]

    def test_make_training_info(self) -> None:
        algorithm = helper.make_graph([], "algorithm", [], [])
        info = helper.make_training_info(algorithm, [("w", "w_new")], None, None)
        assert info.algorithm == algorithm
        assert [(b.key, b.value) for b in info.update_binding] == [("w", "w_new")]
        assert not info.HasField("initialization")
        assert not info.initialization_binding

        initialization = helper.make_graph([], "initialization", [], [])
        info = helper.make_training_info(
            algorithm, [], initialization, [("w", "w_init")]
        )
        assert info.initialization == initialization
        assert [(b.key, b.value) for b in info.initialization_binding] == [
            ("w", "w_init")
        ]

    def test_make_tensor_rejects_invalid_raw_data(self) -> None:
        with pytest.raises(TypeError, match="raw_data to store string"):
            helper.make_tensor("t", TensorProto.STRING, [1], b"a", raw=True)
        with pytest.raises(TypeError, match=r"must be bytes or numpy\.ndarray"):
            helper.make_tensor("t", TensorProto.FLOAT, [1], [1.0], raw=True)
        with pytest.raises(ValueError, match="Expected 8 bytes, but got 4 bytes"):
            helper.make_tensor("t", TensorProto.FLOAT, [2], bytes(4), raw=True)


class TestPrintableGraph:
    @pytest.mark.filterwarnings("ignore:Deprecated since 1.19:DeprecationWarning")
    def test_subgraphs_are_printed_after_the_graph(self) -> None:
        body = helper.make_graph(
            [helper.make_node("Constant", [], ["c"], value_float=1.0)],
            "body",
            [],
            [helper.make_tensor_value_info("c", TensorProto.FLOAT, [])],
        )
        node = helper.make_node("If", ["cond"], [], then_branch=body)
        graph = helper.make_graph([node], "main", [], [])
        assert helper.printable_graph(graph).splitlines() == [
            "graph main {",
            "  If[then_branch = <graph body>](%cond)",
            "  return",
            "}",
            "",
            "graph body {",
            "  %c = Constant[value_float = 1]()",
            "  return %c",
            "}",
        ]

    def test_deprecation_warning_and_metadata(self) -> None:
        graph = helper.make_graph([], "empty", [], [])
        original = helper.printable_graph.__wrapped__
        with warnings.catch_warnings(record=True, action="always") as caught:
            result = helper.printable_graph(graph)
        assert result == original(graph)
        assert len(caught) == 1
        assert caught[0].category is DeprecationWarning
        assert caught[0].filename == __file__
        assert str(caught[0].message) == helper.printable_graph.__deprecated__
        assert helper.printable_graph.__name__ == original.__name__
        assert helper.printable_graph.__doc__ == original.__doc__
        assert inspect.signature(helper.printable_graph) == inspect.signature(original)

    def test_initializer_with_matching_graph_input(self) -> None:
        add = helper.make_node("Add", ["X", "Y_Initializer"], ["Z"])
        value_info = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])]

        graph = helper.make_graph(
            [add],
            "test",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("Y_Initializer", TensorProto.FLOAT, [1]),
            ],  # inputs
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1])],  # outputs
            [
                helper.make_tensor("Y_Initializer", TensorProto.FLOAT, [1], [1])
            ],  # initializers
            doc_string=None,
            value_info=value_info,
        )

        graph_str = helper.printable_graph(graph)
        assert (
            """) optional inputs with matching initializers (
  %Y_Initializer[FLOAT, 1]"""
            in graph_str
        ), graph_str

    def test_initializer_no_matching_graph_input(self) -> None:
        add = helper.make_node("Add", ["X", "Y_Initializer"], ["Z"])
        value_info = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])]

        graph = helper.make_graph(
            [add],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])],  # inputs
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1])],  # outputs
            [
                helper.make_tensor("Y_Initializer", TensorProto.FLOAT, [1], [1])
            ],  # initializers
            doc_string=None,
            value_info=value_info,
        )

        graph_str = helper.printable_graph(graph)
        assert (
            """) initializers (
  %Y_Initializer[FLOAT, 1]"""
            in graph_str
        ), graph_str

    def test_unknown_dimensions(self) -> None:
        graph = helper.make_graph(
            [helper.make_node("Add", ["X", "Y_Initializer"], ["Z"])],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None])],  # inputs
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [None])],  # outputs
            [
                helper.make_tensor("Y_Initializer", TensorProto.FLOAT, [1], [1])
            ],  # initializers
            doc_string=None,
        )
        model = helper.make_model(graph)
        checker.check_model(model)

        graph_str = helper.printable_graph(graph)
        assert "X[FLOAT, ?]" in graph_str


@pytest.mark.parametrize(
    "tensor_dtype",
    [t for t in helper.get_all_tensor_dtypes() if t != TensorProto.STRING],
    ids=helper.tensor_dtype_to_string,
)
def test_make_tensor_vals(tensor_dtype: int) -> None:
    np_type = helper.tensor_dtype_to_np_dtype(tensor_dtype)
    if tensor_dtype in {
        TensorProto.UINT8,
        TensorProto.UINT16,
        TensorProto.UINT32,
        TensorProto.UINT64,
    }:
        # Avoid "RuntimeWarning: invalid value encountered in cast" when using
        # astype() for negative floats.
        np_array = numpy_helper.create_random_int((2, 3), np_type)
    else:
        np_array = np.random.randn(2, 3)
    np_array = np_array.astype(np_type)
    tensor = helper.make_tensor(
        name="test", data_type=tensor_dtype, dims=np_array.shape, vals=np_array
    )
    roundtrip_array = numpy_helper.to_array(tensor)
    if tensor_dtype in {
        TensorProto.FLOAT8E5M2FNUZ,
        TensorProto.FLOAT8E5M2,
        TensorProto.FLOAT8E4M3FNUZ,
        TensorProto.FLOAT8E4M3FN,
        TensorProto.BFLOAT16,
        TensorProto.FLOAT8E8M0,
    }:
        # There is a bug in ml_dtypes that causes equality checks to fail for these dtypes
        # See https://github.com/jax-ml/ml_dtypes/issues/301
        assert roundtrip_array.shape == np_array.shape
        assert roundtrip_array.dtype == np_array.dtype
        assert roundtrip_array.tobytes() == np_array.tobytes()
    else:
        np.testing.assert_equal(np_array, roundtrip_array)


@pytest.mark.parametrize(
    "tensor_dtype",
    [t for t in helper.get_all_tensor_dtypes() if t != TensorProto.STRING],
    ids=helper.tensor_dtype_to_string,
)
@pytest.mark.parametrize(
    "vals_as_bytes",
    [True, False],
    ids=["vals_as_bytes", "vals_as_nparray"],
)
def test_make_tensor_raw(tensor_dtype: int, vals_as_bytes: bool) -> None:
    np_type = helper.tensor_dtype_to_np_dtype(tensor_dtype)
    if tensor_dtype in {
        TensorProto.UINT8,
        TensorProto.UINT16,
        TensorProto.UINT32,
        TensorProto.UINT64,
    }:
        # Avoid "RuntimeWarning: invalid value encountered in cast" when using
        # astype() for negative floats.
        np_array = numpy_helper.create_random_int((2, 3), np_type)
    else:
        np_array = np.random.randn(2, 3)
    np_array = np_array.astype(np_type)

    if vals_as_bytes:
        np_array_intermediate = np_array

        if tensor_dtype in {
            TensorProto.FLOAT4E2M1,
            TensorProto.INT4,
            TensorProto.UINT4,
        }:
            np_array_intermediate = _pack_4bit(np_array)
        if tensor_dtype in {
            TensorProto.INT2,
            TensorProto.UINT2,
        }:
            np_array_intermediate = _pack_2bit(np_array)
        if tensor_dtype in {
            TensorProto.FLOAT6E2M3,
            TensorProto.FLOAT6E3M2,
        }:
            np_array_intermediate = _pack_6bit(np_array.view(np.uint8))

        vals = numpy_helper.tobytes_little_endian(np_array_intermediate)
    else:
        vals = np_array

    tensor = helper.make_tensor(
        name="test",
        data_type=tensor_dtype,
        dims=np_array.shape,
        vals=vals,
        raw=True,
    )
    roundtrip_array = numpy_helper.to_array(tensor)
    if tensor_dtype in {
        TensorProto.FLOAT8E5M2FNUZ,
        TensorProto.FLOAT8E5M2,
        TensorProto.FLOAT8E4M3FNUZ,
        TensorProto.FLOAT8E4M3FN,
        TensorProto.BFLOAT16,
        TensorProto.FLOAT8E8M0,
    }:
        # There is a bug in ml_dtypes that causes equality checks to fail for these dtypes
        # See https://github.com/jax-ml/ml_dtypes/issues/301
        assert roundtrip_array.shape == np_array.shape
        assert roundtrip_array.dtype == np_array.dtype
        assert roundtrip_array.tobytes() == np_array.tobytes()
    else:
        np.testing.assert_equal(np_array, roundtrip_array)


class TestHelperMappingFunctions:
    def test_tensor_dtype_to_np_dtype_bfloat16(self) -> None:
        assert (
            helper.tensor_dtype_to_np_dtype(TensorProto.BFLOAT16) == ml_dtypes.bfloat16
        )

    def test_tensor_dtype_to_storage_tensor_dtype_bfloat16(self) -> None:
        assert (
            helper.tensor_dtype_to_storage_tensor_dtype(TensorProto.BFLOAT16)
            == TensorProto.INT32
        )

    def test_np_dtype_to_tensor_dtype_strings_and_unsupported(self) -> None:
        assert helper.np_dtype_to_tensor_dtype(np.dtype("U3")) == TensorProto.STRING
        with pytest.raises(ValueError, match="Unable to convert type"):
            helper.np_dtype_to_tensor_dtype(np.dtype("datetime64[s]"))

    def test_tensor_dtype_to_field_bfloat16(self) -> None:
        assert helper.tensor_dtype_to_field(TensorProto.BFLOAT16) == "int32_data"


class TestAttrTypeToStr:
    @pytest.mark.parametrize(
        "attr_type, expected_str",
        [
            (AttributeProto.AttributeType.FLOAT, "FLOAT"),
            (AttributeProto.AttributeType.INT, "INT"),
            (AttributeProto.AttributeType.STRING, "STRING"),
            (AttributeProto.AttributeType.TENSOR, "TENSOR"),
            (AttributeProto.AttributeType.GRAPH, "GRAPH"),
            (AttributeProto.AttributeType.SPARSE_TENSOR, "SPARSE_TENSOR"),
            (AttributeProto.AttributeType.TYPE_PROTO, "TYPE_PROTO"),
            (AttributeProto.AttributeType.FLOATS, "FLOATS"),
            (AttributeProto.AttributeType.INTS, "INTS"),
            (AttributeProto.AttributeType.STRINGS, "STRINGS"),
            (AttributeProto.AttributeType.TENSORS, "TENSORS"),
            (AttributeProto.AttributeType.GRAPHS, "GRAPHS"),
            (AttributeProto.AttributeType.SPARSE_TENSORS, "SPARSE_TENSORS"),
            (AttributeProto.AttributeType.TYPE_PROTOS, "TYPE_PROTOS"),
        ],
    )
    def test_attr_type_to_str(self, attr_type, expected_str):
        result = helper._attr_type_to_str(attr_type)
        assert result == expected_str

    def test_attr_type_to_str_undefined(self):
        result = helper._attr_type_to_str(9999)
        assert result == "UNDEFINED"


class TestStripDocString:
    def test_strip_doc_string_clears_nested_doc_strings(self) -> None:
        node = helper.make_node("Relu", ["x"], ["y"], doc_string="node doc")
        graph = helper.make_graph([node], "g", [], [], doc_string="graph doc")
        model = helper.make_model(graph, doc_string="model doc")
        helper.strip_doc_string(model)
        assert model.doc_string == ""
        assert model.graph.doc_string == ""
        assert model.graph.node[0].doc_string == ""

    def test_strip_doc_string_rejects_non_message(self) -> None:
        with pytest.raises(TypeError):
            helper.strip_doc_string("not a proto")  # type: ignore[arg-type]


def _lineage_model() -> ModelProto:
    graph = helper.make_graph([], "g", [], [])
    return helper.make_model(graph, producer_name="exporter", producer_version="1")


def _lineage_values(model: ModelProto) -> list[str]:
    return [p.value for p in model.metadata_props if p.key == "onnx.lineage"]


class TestLineage:
    def test_get_model_lineage_without_lineage(self) -> None:
        assert helper.get_model_lineage(_lineage_model()) == []

    def test_append_creates_and_extends_lineage(self) -> None:
        model = _lineage_model()
        helper.set_model_props(model, {"model_author": "someone"})
        helper.append_model_lineage(model, "exporter", "1.0", "export")
        helper.append_model_lineage(
            model,
            "quantizer",
            "2.0",
            "quantize",
            details={"bits": 4},
            timestamp="2026-01-02T03:04:05Z",
            input_sha256="ab" * 32,
        )
        assert helper.get_model_lineage(model) == [
            {"tool": "exporter", "version": "1.0", "action": "export"},
            {
                "tool": "quantizer",
                "version": "2.0",
                "action": "quantize",
                "timestamp": "2026-01-02T03:04:05Z",
                "details": {"bits": 4},
                "input_sha256": "ab" * 32,
            },
        ]
        assert len(_lineage_values(model)) == 1
        assert model.metadata_props[0].key == "model_author"
        assert model.producer_name == "quantizer"
        assert model.producer_version == "2.0"
        checker.check_model(model)

    def test_append_keeps_producer_when_requested(self) -> None:
        model = _lineage_model()
        helper.append_model_lineage(
            model, "packager", "3", "package", set_producer=False
        )
        assert model.producer_name == "exporter"
        assert model.producer_version == "1"

    def test_append_preserves_entries_from_other_tools(self) -> None:
        model = _lineage_model()
        earlier = [{"tool": "t", "version": "1", "action": "export", "extra": [1]}]
        model.metadata_props.add(key="onnx.lineage", value=json.dumps(earlier))
        helper.append_model_lineage(model, "u", "2", "optimize")
        assert helper.get_model_lineage(model) == [
            *earlier,
            {"tool": "u", "version": "2", "action": "optimize"},
        ]

    def test_append_preserves_existing_json_text(self) -> None:
        model = _lineage_model()
        earlier = (
            '[ {"tool":"t","version":"1","action":"export",'
            '"details":{"precise":9007199254740993.0,"huge":1e400}} ]\n'
        )
        model.metadata_props.add(key="onnx.lineage", value=earlier)
        helper.append_model_lineage(model, "u", "2", "optimize")
        expected = (
            earlier[: earlier.rfind("]")]
            + ',{"tool":"u","version":"2","action":"optimize"}'
            + earlier[earlier.rfind("]") :]
        )
        assert _lineage_values(model) == [expected]

    def test_append_rejects_non_string_details_keys(self) -> None:
        model = _lineage_model()
        with pytest.raises(TypeError, match="JSON object keys must be strings"):
            helper.append_model_lineage(
                model,
                "t",
                "1",
                "export",
                details={"inner": {1: "one", "1": "two"}},
            )
        assert _lineage_values(model) == []

    def test_append_rejects_invalid_unicode_atomically(self) -> None:
        model = _lineage_model()
        with pytest.raises(ValueError, match="valid UTF-8"):
            helper.append_model_lineage(model, "t", "\ud800", "export")
        assert _lineage_values(model) == []
        assert model.producer_name == "exporter"
        assert model.producer_version == "1"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"tool": ""},
            {"version": ""},
            {"action": ""},
            {"details": ["not", "an", "object"]},
            {"details": {"scale": math.nan}},
            {"timestamp": 1},
            {"input_sha256": "AB" * 32},
            {"input_sha256": "ab" * 31},
        ],
    )
    def test_append_rejects_invalid_entry(self, kwargs: dict[str, Any]) -> None:
        model = _lineage_model()
        arguments: dict[str, Any] = {"tool": "t", "version": "1", "action": "export"}
        arguments.update(kwargs)
        with pytest.raises(ValueError, match=r"lineage|JSON|Out of range"):
            helper.append_model_lineage(model, **arguments)
        assert _lineage_values(model) == []
        assert model.producer_name == "exporter"

    def test_append_rejects_details_not_serializable(self) -> None:
        model = _lineage_model()
        with pytest.raises(TypeError):
            helper.append_model_lineage(
                model, "t", "1", "export", details={"x": object()}
            )
        assert _lineage_values(model) == []

    @pytest.mark.parametrize(
        "value",
        [
            "not json",
            '{"tool": "t", "version": "1", "action": "export"}',
            "[1]",
            '[{"tool": "t", "version": "1"}]',
            '[{"tool": "t", "version": "1", "action": "export", "details": NaN}]',
            "[" * 100_000 + "]" * 100_000,
        ],
        ids=[
            "not_json",
            "object_not_array",
            "entry_not_object",
            "action_missing",
            "nan",
            "deeply_nested",
        ],
    )
    def test_get_model_lineage_rejects_invalid_value(self, value: str) -> None:
        model = _lineage_model()
        model.metadata_props.add(key="onnx.lineage", value=value)
        with pytest.raises(ValueError):
            helper.get_model_lineage(model)
        with pytest.raises(ValueError):
            helper.append_model_lineage(model, "t", "1", "export")

    def test_append_rejects_duplicate_key(self) -> None:
        model = ModelProto()
        for _ in range(2):
            model.metadata_props.add(key=helper._lineage.LINEAGE_KEY, value="[]")
        with pytest.raises(ValueError, match="occurs more than once"):
            helper.append_model_lineage(model, "tool", "1.0", "convert")

    def test_get_model_lineage_rejects_duplicate_key(self) -> None:
        model = _lineage_model()
        model.metadata_props.add(key="onnx.lineage", value="[]")
        model.metadata_props.add(key="onnx.lineage", value="[]")
        with pytest.raises(ValueError, match="more than once"):
            helper.get_model_lineage(model)
