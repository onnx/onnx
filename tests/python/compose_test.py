# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from onnx import (
    FunctionProto,
    GraphProto,
    ModelProto,
    NodeProto,
    SparseTensorProto,
    TensorProto,
    ValueInfoProto,
    checker,
    compose,
    helper,
    parser,
    shape_inference,
    version_converter,
)
from onnx.reference import ReferenceEvaluator

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def _load_model(m_def: str) -> ModelProto:
    """Parses a model from a string representation, including checking the model for correctness"""
    m = parser.parse_model(m_def)
    checker.check_model(m)
    return m


def _prefixed(prefix: str, s: str) -> str:
    """Prefixes a string (if not empty)"""
    return prefix + s if len(s) > 0 else s


def _get_shape(value_info: ValueInfoProto) -> list[int]:
    """Returns a list of integers representing the shape of the provided ValueInfoProto"""
    return [
        value_info.type.tensor_type.shape.dim[d].dim_value
        for d in range(len(value_info.type.tensor_type.shape.dim))
    ]


def _make_sparse_tensor(name: str) -> SparseTensorProto:
    dense_shape = [3, 3]
    linear_indices = [2, 3, 5]
    sparse_values = [1.7, 0.4, 0.9]
    values_tensor = helper.make_tensor(
        name=name + "_values",
        data_type=TensorProto.FLOAT,
        dims=[len(sparse_values)],
        vals=np.array(sparse_values).astype(np.float32),
        raw=False,
    )

    indices_tensor = helper.make_tensor(
        name=name + "_idx",
        data_type=TensorProto.INT64,
        dims=[len(linear_indices)],
        vals=np.array(linear_indices).astype(np.int64),
        raw=False,
    )
    return helper.make_sparse_tensor(values_tensor, indices_tensor, dense_shape)


M1_DEF = """
    <
        ir_version: 7,
        opset_import: [ "": 10, "com.microsoft": 1]
    >
    agraph (float[N, M] A0, float[N, M] A1, float[N, M] _A) => (float[N, M] B00, float[N, M] B10, float[N, M] B20)
    {
        B00 = Add(A0, A1)
        B10 = Sub(A0, A1)
        B20 = Mul(A0, A1)
    }
    """

M2_DEF = """
    <
        ir_version: 7,
        opset_import: [ "": 10, "com.microsoft": 1]
    >
    agraph (float[N, M] B01, float[N, M] B11, float[N, M] B21) => (float[N, M] D0)
    {
        C0 = Add(B01, B11)
        C1 = Sub(B11, B21)
        D0 = Mul(C0, C1)
    }
    """


class TestComposeFunctions:
    def _test_merge_models(
        self,
        m1def: str,
        m2def: str,
        io_map: list[tuple[str, str]],
        check_expectations: Callable[[GraphProto, GraphProto, GraphProto], None],
        inputs: list[str] | None = None,
        outputs: list[str] | None = None,
        prefix1: str | None = None,
        prefix2: str | None = None,
    ) -> None:
        m1, m2 = _load_model(m1def), _load_model(m2def)
        g3 = compose.merge_graphs(
            m1.graph,
            m2.graph,
            io_map=io_map,
            inputs=inputs,
            outputs=outputs,
            prefix1=prefix1,
            prefix2=prefix2,
        )
        checker.check_graph(g3)
        check_expectations(m1.graph, m2.graph, g3)
        m3 = compose.merge_models(
            m1,
            m2,
            io_map=io_map,
            inputs=inputs,
            outputs=outputs,
            prefix1=prefix1,
            prefix2=prefix2,
        )
        checker.check_model(m3)
        check_expectations(m1.graph, m2.graph, m3.graph)

    def test_case_connect_all_no_name_collision(self) -> None:
        """Tests a simple scenario where two models without overlapping names are merged by
        connecting all the outputs in the first models to all the inputs in the second model
        """

        def check_expectations(g1: GraphProto, g2: GraphProto, g3: GraphProto) -> None:
            assert g3.input == g1.input
            assert g3.output == g2.output
            assert [item.op_type for item in g3.node] == [
                "Add",
                "Sub",
                "Mul",
                "Add",
                "Sub",
                "Mul",
            ]

        io_map = [("B00", "B01"), ("B10", "B11"), ("B20", "B21")]
        self._test_merge_models(M1_DEF, M2_DEF, io_map, check_expectations)

    def test_case_connect_same_output_twice(self) -> None:
        """Tests a scenario where we merge two models by connecting a single output in the first model
        to all the inputs in the second
        """

        def check_expectations(g1: GraphProto, g2: GraphProto, g3: GraphProto) -> None:
            del g2  # Unused
            assert g3.input == g1.input
            assert [elem.name for elem in g3.output] == ["B10", "B20", "D0"]
            assert [item.op_type for item in g3.node] == [
                "Add",
                "Sub",
                "Mul",
                "Add",
                "Sub",
                "Mul",
            ]

        io_map = [("B00", "B01"), ("B00", "B11"), ("B00", "B21")]
        self._test_merge_models(M1_DEF, M2_DEF, io_map, check_expectations)

    def test_case_connect_same_output_drop_outputs(self) -> None:
        """Tests a scenario where we merge two models by connecting a single output in the first model
        to all the inputs in the second, while dropping the rest of the outputs in the first model
        """

        def check_expectations(g1: GraphProto, g2: GraphProto, g3: GraphProto) -> None:
            del g2  # Unused
            assert g3.input == g1.input
            assert [elem.name for elem in g3.output] == ["D0"]
            assert [item.op_type for item in g3.node] == ["Add", "Add", "Sub", "Mul"]

        io_map = [("B00", "B01"), ("B00", "B11"), ("B00", "B21")]
        outputs = ["D0"]
        self._test_merge_models(
            M1_DEF, M2_DEF, io_map, check_expectations, outputs=outputs
        )

    def test_case_connect_same_input_output_name(self) -> None:
        """Tests a scenario where we merge two models, where the inputs/outputs connected
        are named exactly the same
        """
        m1_def = """
            <
                ir_version: 7,
                opset_import: [ "": 10]
            >
            agraph (float[N, M] A) => (float[N, M] B)
            {
                B = Add(A, A)
            }
            """
        m2_def = """
            <
                ir_version: 7,
                opset_import: [ "": 10]
            >
            agraph (float[N, M] B) => (float[N, M] C)
            {
                C = Add(B, B)
            }
            """
        io_map = [("B", "B")]

        def check_expectations(g1: GraphProto, g2: GraphProto, g3: GraphProto) -> None:
            del g1, g2  # Unused

            assert [elem.name for elem in g3.input] == ["A"]
            assert [elem.name for elem in g3.output] == ["C"]

        self._test_merge_models(m1_def, m2_def, io_map, check_expectations)

    def test_case_drop_inputs_outputs(self) -> None:
        """Tests a scenario where we merge two models, not including some of the inputs/outputs"""
        m1_def = """
            <
                ir_version: 7,
                opset_import: [ "": 10]
            >
            agraph (float[N] A0, float[N] B0) => (float[N] A1, float[N] B1)
            {
                A1 = Add(A0, A0)
                B1 = Sub(B0, B0)
            }
            """
        m2_def = """
            <
                ir_version: 7,
                opset_import: [ "": 10]
            >
            agraph (float[N] A2, float[N] B2) => (float[N] A3, float[N] B3)
            {
                A3 = Add(A2, A2)
                B3 = Sub(B2, B2)
            }
            """
        io_map = [("A1", "B2")]

        def check_expectations(g1: GraphProto, g2: GraphProto, g3: GraphProto) -> None:
            del g1, g2  # Unused

            assert [elem.name for elem in g3.input] == ["A0"]
            assert [elem.name for elem in g3.output] == ["B3"]
            assert [elem.op_type for elem in g3.node] == ["Add", "Sub"]

        inputs = ["A0"]
        outputs = ["B3"]
        self._test_merge_models(
            m1_def, m2_def, io_map, check_expectations, inputs=inputs, outputs=outputs
        )

    def test_case_name_collision_prefix(self) -> None:
        """Tests a scenario where we merge two models that have name collisions, but they
        are avoided by prefixing the models model.
        """
        m1_def = """
            <
                ir_version: 7,
                opset_import: [ "": 10]
            >
            agraph (float[N] A, float[N] B) => (float[N] C)
            {
                C = Add(A, B)
            }
            """
        io_map = [("C", "A")]

        def check_expectations(g1: GraphProto, g2: GraphProto, g3: GraphProto) -> None:
            del g1, g2  # Unused

            assert [elem.name for elem in g3.input] == ["m1/A", "m1/B", "m2/B"]
            assert [elem.name for elem in g3.output] == ["m2/C"]
            assert [elem.op_type for elem in g3.node] == ["Add", "Add"]

        self._test_merge_models(
            m1_def, m1_def, io_map, check_expectations, prefix1="m1/", prefix2="m2/"
        )

    def test_case_connect_partially_no_name_collision(self) -> None:
        """Tests a scenario where two models without overlapping names are merged by
        connecting some outputs from the first model to some inputs in the second.
        The remaining inputs/outputs should be present in the combined model
        """

        def check_expectations(g1: GraphProto, g2: GraphProto, g4: GraphProto) -> None:
            del g1, g2  # Unused

            # B20 <-> B21 not connected. They should still be present
            # in the inputs and outputs of the combined graph
            assert [elem.name for elem in g4.input] == ["A0", "A1", "_A", "B21"]
            assert [elem.name for elem in g4.output] == ["B20", "D0"]

        io_map = [("B00", "B01"), ("B10", "B11")]
        self._test_merge_models(M1_DEF, M2_DEF, io_map, check_expectations)

    def test_merge_models_with_metadata_props(self) -> None:
        m1 = _load_model(M1_DEF)
        helper.set_model_props(m1, {"p1": "v1", "p2": "v2"})

        m2 = _load_model(M2_DEF)
        helper.set_model_props(m2, {"p3": "v3", "p4": "v4"})

        io_map = [("B00", "B01")]
        m3 = compose.merge_models(m1, m2, io_map=io_map)
        assert len(m3.metadata_props) == 4

        # Overlap, but same value
        helper.set_model_props(m2, {"p1": "v1", "p4": "v4"})
        m3 = compose.merge_models(m1, m2, io_map=io_map)
        assert len(m3.metadata_props) == 3

        # Same keys but not same value. Error
        helper.set_model_props(m2, {"p1": "v5", "p4": "v4"})
        with pytest.raises(ValueError):
            compose.merge_models(m1, m2, io_map=io_map)

    def test_error_wrong_input_output_name(self) -> None:
        """Tests that providing a non existing output/input name in the io_map argument produces an error."""
        m1, m2 = _load_model(M1_DEF), _load_model(M2_DEF)

        with pytest.raises(ValueError):
            compose.merge_models(
                m1,
                m2,
                io_map=[("wrong_outname", "B01"), ("B10", "B11"), ("B20", "B21")],
            )

        # Wrong output name
        with pytest.raises(ValueError):
            compose.merge_models(
                m1,
                m2,
                io_map=[("B00", "wrong_input"), ("B10", "B11"), ("B20", "B21")],
            )

    def test_error_ir_version_mismatch(self) -> None:
        m1 = _load_model(
            """
    <
        ir_version: 7,
        opset_import: [ "": 13]
    >
    agraph (float[N, M] X0) => (float[N, M] Y0)
    {
        Y0 = Add(X0, X0)
    }
    """
        )

        m2 = _load_model(
            """
    <
        ir_version: 6,
        opset_import: [ "": 13]
    >
    agraph (float[N, M] X1) => (float[N, M] Y1)
    {
        Y1 = Add(X1, X1)
    }
    """
        )
        # Wrong IR version name
        with pytest.raises(ValueError):
            compose.merge_models(m1, m2, io_map=[("Y0", "X1")])

    def test_error_opset_import_mismatch(self) -> None:
        """Tests that providing models with different operator set imported produces an error."""
        m1, m2 = _load_model(M1_DEF), _load_model(M2_DEF)
        m1 = helper.make_model(
            m1.graph, producer_name="test", opset_imports=[helper.make_opsetid("", 10)]
        )
        m2 = helper.make_model(
            m2.graph, producer_name="test", opset_imports=[helper.make_opsetid("", 15)]
        )

        io_map = [("B00", "B01"), ("B10", "B11"), ("B20", "B21")]
        with pytest.raises(ValueError):
            compose.merge_models(m1, m2, io_map)

        # Converting to the same Operator set version, should work
        m1 = version_converter.convert_version(m1, 15)
        m3 = compose.merge_models(m1, m2, io_map=io_map)
        checker.check_model(m3)

    def test_merge_models_opset_import_no_duplicates(self) -> None:
        """Tests that a domain imported by both models is imported once by the merged model."""
        m1, m2 = _load_model(M1_DEF), _load_model(M2_DEF)
        m2.opset_import.add(domain="custom", version=1)

        io_map = [("B00", "B01"), ("B10", "B11"), ("B20", "B21")]
        m3 = compose.merge_models(m1, m2, io_map=io_map)
        assert [(opset.domain, opset.version) for opset in m3.opset_import] == [
            ("", 10),
            ("com.microsoft", 1),
            ("custom", 1),
        ]

    def test_add_prefix_to_inputs_outputs(self) -> None:
        """Tests prefixing inputs and outputs nodes."""
        input_graph = """
            <
                ir_version: 6,
                opset_import: [ "": 13]
            >
            agraph (float[N, 128] X, float[128, 10] W, float[10] B) => (float[N, 10] C)
            {
                T = MatMul(X, W)
                S = Add(T, B)
                C = Softmax(S)
            }
            """
        input_model = _load_model(input_graph)
        prefix = "pre_"
        prefixed_model = compose.add_prefix(
            model=input_model,
            prefix=prefix,
            rename_inputs=True,
            rename_outputs=True,
            rename_edges=True,
        )

        checker.check_graph(prefixed_model.graph)

        for i in prefixed_model.graph.input:
            assert i.name.startswith(prefix)
        for o in prefixed_model.graph.output:
            assert o.name.startswith(prefix)

    def test_add_prefix_wo_inputs_outputs(self) -> None:
        """Tests prefixing input and output nodes, when renaming of inputs/outputs is deactivated."""
        input_graph = """
            <
                ir_version: 6,
                opset_import: [ "": 13]
            >
            agraph (float[2,2] A) => (float[2,2] B)
            {
            B = Identity(A)
            }
            """
        input_model = _load_model(input_graph)
        prefix = "pre_"
        prefixed_model = compose.add_prefix(
            model=input_model,
            prefix=prefix,
            rename_inputs=False,
            rename_outputs=False,
            rename_edges=True,
        )

        checker.check_graph(prefixed_model.graph)
        assert input_model.graph.input == prefixed_model.graph.input
        assert input_model.graph.output == prefixed_model.graph.output

    def test_add_prefix_with_loose_inputs_outputs(self) -> None:
        """Tests prefixing of graphs with loose inputs."""
        input_graph = """
            <
                ir_version: 7,
                opset_import: [ "" : 13 ]
            >
            agraph (bool b, float[128] X, float[128] Y, bool unused_input) => (float[128] Z)
            {
            Z = If (b) <
                then_branch = g1 () => (float[128] z_then) { z_then = Add(X, X) },
                else_branch = g2 () => (float[128] z_else) { z_else = Sub(Y, Y) }
                >
            }
            """
        input_model = _load_model(input_graph)
        prefix = "pre_"
        prefixed_model = compose.add_prefix(
            model=input_model,
            prefix=prefix,
            rename_inputs=True,
            rename_outputs=True,
            rename_edges=True,
        )
        checker.check_graph(prefixed_model.graph)

        # Check if all inputs are prefixed even if input is not connected to node. e.g., 'unused_input'.
        for i in prefixed_model.graph.input:
            assert i.name.startswith(prefix)

        for graph_output in prefixed_model.graph.output:
            assert graph_output.name.startswith(prefix)

    def _test_add_prefix(
        self,
        rename_nodes: bool = False,
        rename_edges: bool = False,
        rename_inputs: bool = False,
        rename_outputs: bool = False,
        rename_initializers: bool = False,
        rename_value_infos: bool = False,
        inplace: bool = False,
    ) -> None:
        m1 = _load_model(M1_DEF)

        prefix = "pre/"

        if inplace:
            m2 = ModelProto()
            m2.CopyFrom(m1)
            compose.add_prefix(
                m2,
                prefix,
                rename_nodes=rename_nodes,
                rename_edges=rename_edges,
                rename_inputs=rename_inputs,
                rename_outputs=rename_outputs,
                rename_initializers=rename_initializers,
                rename_value_infos=rename_value_infos,
                inplace=True,
            )
        else:
            m2 = compose.add_prefix(
                m1,
                prefix,
                rename_nodes=rename_nodes,
                rename_edges=rename_edges,
                rename_inputs=rename_inputs,
                rename_outputs=rename_outputs,
                rename_initializers=rename_initializers,
                rename_value_infos=rename_value_infos,
            )
        g_in = m1.graph
        g_out = m2.graph

        if (
            rename_edges
            or rename_inputs
            or rename_outputs
            or rename_initializers
            or rename_value_infos
        ):
            name_mapping = {}

            # Rename inputs/outputs/edges. Propagate name changes from and to edges
            if rename_edges:
                for n in g_in.node:
                    for e in n.input:
                        name_mapping[e] = _prefixed(prefix, e)
                    for e in n.output:
                        name_mapping[e] = _prefixed(prefix, e)
            if rename_inputs:
                for elem in g_in.input:
                    name_mapping[elem.name] = _prefixed(prefix, elem.name)
            if rename_outputs:
                for elem in g_in.output:
                    name_mapping[elem.name] = _prefixed(prefix, elem.name)

            if rename_initializers:
                for init in g_in.initializer:
                    name_mapping[init.name] = _prefixed(prefix, init.name)
                for sparse_init in g_in.sparse_initializer:
                    name_mapping[sparse_init.values.name] = _prefixed(
                        prefix, sparse_init.values.name
                    )
                    name_mapping[sparse_init.indices.name] = _prefixed(
                        prefix, sparse_init.indices.name
                    )

            if rename_value_infos:
                for value_info in g_in.output:
                    name_mapping[value_info.name] = _prefixed(prefix, value_info.name)

            for n1, n0 in zip(g_out.node, g_in.node, strict=True):
                for e1, e0 in zip(n1.input, n0.input, strict=True):
                    assert name_mapping.get(e0, e0) == e1
                for e1, e0 in zip(n1.output, n0.output, strict=True):
                    assert name_mapping.get(e0, e0) == e1
            for i1, i0 in zip(g_out.input, g_in.input, strict=True):
                assert name_mapping.get(i0.name, i0.name) == i1.name
            for o1, o0 in zip(g_out.output, g_in.output, strict=True):
                assert name_mapping.get(o0.name, o0.name) == o1.name

            for init1, init0 in zip(g_out.initializer, g_in.initializer, strict=True):
                assert name_mapping.get(init0.name, init0.name) == init1.name

            for sparse_init1, sparse_init0 in zip(
                g_out.sparse_initializer, g_in.sparse_initializer, strict=True
            ):
                assert (
                    name_mapping.get(sparse_init0.values.name, sparse_init0.values.name)
                    == sparse_init1.values.name
                )
                assert (
                    name_mapping.get(
                        sparse_init0.indices.name, sparse_init0.indices.name
                    )
                    == sparse_init1.indices.name
                )

            for vi1, vi0 in zip(g_out.value_info, g_in.value_info, strict=True):
                assert name_mapping.get(vi0.name, vi0.name) == vi1.name

            if rename_nodes:
                for n1, n0 in zip(g_out.node, g_in.node, strict=True):
                    assert _prefixed(prefix, n0.name) == n1.name

    def test_add_prefix_nodes(self) -> None:
        """Tests renaming nodes only"""
        self._test_add_prefix(rename_nodes=True)

    def test_add_prefix_edges(self) -> None:
        """Tests prefixing nodes edges. This will also rename inputs/outputs, since the names are shared"""
        self._test_add_prefix(
            rename_edges=True, rename_inputs=True, rename_outputs=True
        )

    def test_add_prefix_inputs(self) -> None:
        """Tests prefixing graph inputs only. Relevant node edges should be renamed as well"""
        self._test_add_prefix(rename_inputs=True)

    def test_add_prefix_outputs(self) -> None:
        """Tests prefixing graph outputs only. Relevant node edges should be renamed as well"""
        self._test_add_prefix(rename_outputs=True)

    def test_add_prefix_attribute_subgraph(self) -> None:
        """Tests prefixing attribute's subgraph. Relevant subgraph should be renamed as well"""
        C = helper.make_tensor_value_info("C", TensorProto.BOOL, [1])
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 1])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 1])
        Z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [None, 1])
        Out = helper.make_tensor_value_info("Out", TensorProto.FLOAT, [None, 1])

        XY = helper.make_node("Mul", inputs=["X", "Y"], outputs=["XY"])
        add = helper.make_node("Add", inputs=["XY", "Z"], outputs=["Out"])
        sub = helper.make_node("Sub", inputs=["XY", "Z"], outputs=["Out"])

        cond = helper.make_node(
            "If",
            inputs=["C"],
            outputs=["Out"],
            then_branch=helper.make_graph(
                nodes=[add], name="then", inputs=[], outputs=[Out]
            ),
            else_branch=helper.make_graph(
                nodes=[sub], name="else", inputs=[], outputs=[Out]
            ),
        )
        graph = helper.make_graph(
            nodes=[XY, cond], name="graph", inputs=[C, X, Y, Z], outputs=[Out]
        )
        prefix = "prefix."
        prefixed_graph = compose.add_prefix_graph(graph, prefix)
        checker.check_graph(prefixed_graph)
        for n1, n0 in zip(prefixed_graph.node, graph.node, strict=True):
            assert _prefixed(prefix, n0.name) == n1.name
            for attribute1, attribute0 in zip(n1.attribute, n0.attribute, strict=True):
                if attribute1.g:
                    for subgraph_n1, subgraph_n0 in zip(
                        attribute1.g.node, attribute0.g.node, strict=True
                    ):
                        for input_n1, input_n0 in zip(
                            subgraph_n1.input, subgraph_n0.input, strict=True
                        ):
                            assert _prefixed(prefix, input_n0) == input_n1
                        for output_n1, output_n0 in zip(
                            subgraph_n1.output, subgraph_n0.output, strict=True
                        ):
                            assert _prefixed(prefix, output_n0) == output_n1

    def test_add_prefix_attribute_multiple_subgraphs(self) -> None:
        """Tests prefixing attribute's repeated graphs field."""
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])
        Out = helper.make_tensor_value_info("Out", TensorProto.FLOAT, [1])

        g1 = helper.make_graph(
            [helper.make_node("Identity", ["X"], ["Out"], name="id1")],
            "g1",
            [X],
            [Out],
        )
        g2 = helper.make_graph(
            [helper.make_node("Identity", ["X"], ["Out"], name="id2")],
            "g2",
            [X],
            [Out],
        )
        node = helper.make_node(
            "CustomOp",
            ["X"],
            ["Out"],
            name="custom",
            bodies=[g1, g2],
        )
        graph = helper.make_graph([node], "graph", [X], [Out])

        prefix = "pfx."
        prefixed = compose.add_prefix_graph(graph, prefix)
        assert prefixed.node[0].name == _prefixed(prefix, "custom")

        # Verify both subgraphs in the repeated graphs field are prefixed
        pfx_graphs = prefixed.node[0].attribute[0].graphs
        assert len(pfx_graphs) == 2
        for name in ("id1", "id2"):
            assert any(
                n.name == _prefixed(prefix, name) for g in pfx_graphs for n in g.node
            )

    def test_add_prefix_subgraph_rename_nodes_false(self) -> None:
        """rename_nodes=False keeps node names while still prefixing If/Loop/Scan bodies."""
        if_model = _load_model(
            """
            <ir_version: 9, opset_import: ["" : 18]>
            main (bool C, float[2] X) => (float[2] Y) {
                Y = If (C) <
                    then_branch = t () => (float[2] T) { T = Neg (X) },
                    else_branch = e () => (float[2] E) { E = Identity (X) }
                >
            }
            """
        )
        if_model.graph.node[0].name = "if_node"
        if_model.graph.node[0].attribute[0].g.node[0].name = "then_neg"
        if_model.graph.node[0].attribute[1].g.node[0].name = "else_id"
        checker.check_model(if_model, full_check=True)

        prefixed_if = compose.add_prefix(if_model, "p_", rename_nodes=False)
        checker.check_model(prefixed_if, full_check=True)
        assert prefixed_if.graph.node[0].name == "if_node"
        assert [i.name for i in prefixed_if.graph.input] == ["p_C", "p_X"]
        then_b = helper.get_node_attr_value(prefixed_if.graph.node[0], "then_branch")
        else_b = helper.get_node_attr_value(prefixed_if.graph.node[0], "else_branch")
        assert then_b.node[0].name == "then_neg"
        assert list(then_b.node[0].input) == ["p_X"]
        assert else_b.node[0].name == "else_id"
        assert list(else_b.node[0].input) == ["p_X"]
        x = np.array([1.0, -2.0], dtype=np.float32)
        for cond in (True, False):
            c = np.bool_(cond)
            (orig_y,) = ReferenceEvaluator(if_model).run(None, {"C": c, "X": x})
            (pfx_y,) = ReferenceEvaluator(prefixed_if).run(None, {"p_C": c, "p_X": x})
            np.testing.assert_array_equal(pfx_y, orig_y)

        # Loop body reading an outer input and an outer intermediate edge
        loop_body = helper.make_graph(
            [
                helper.make_node("Add", ["v_in", "H"], ["v_out"], name="body_add"),
                helper.make_node("Identity", ["cond_in"], ["cond_out"], name="body_c"),
            ],
            "loop_body",
            [
                helper.make_tensor_value_info("iter", TensorProto.INT64, []),
                helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
                helper.make_tensor_value_info("v_in", TensorProto.FLOAT, [2]),
            ],
            [
                helper.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
                helper.make_tensor_value_info("v_out", TensorProto.FLOAT, [2]),
            ],
        )
        loop_model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Identity", ["X"], ["H"], name="outer_id"),
                    helper.make_node(
                        "Loop",
                        ["M", "cond", "X"],
                        ["Y"],
                        name="loop_node",
                        body=loop_body,
                    ),
                ],
                "loop_main",
                [
                    helper.make_tensor_value_info("M", TensorProto.INT64, []),
                    helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("X", TensorProto.FLOAT, [2]),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )
        checker.check_model(loop_model, full_check=True)

        prefixed_loop = compose.add_prefix(loop_model, "p_", rename_nodes=False)
        checker.check_model(prefixed_loop, full_check=True)
        assert [n.name for n in prefixed_loop.graph.node] == ["outer_id", "loop_node"]
        prefixed_loop_body = helper.get_node_attr_value(
            prefixed_loop.graph.node[1], "body"
        )
        assert [n.name for n in prefixed_loop_body.node] == ["body_add", "body_c"]
        assert list(prefixed_loop_body.node[0].input) == ["p_v_in", "p_H"]
        (orig_ly,) = ReferenceEvaluator(loop_model).run(
            None, {"M": np.int64(2), "cond": np.bool_(True), "X": x}
        )
        (pfx_ly,) = ReferenceEvaluator(prefixed_loop).run(
            None, {"p_M": np.int64(2), "p_cond": np.bool_(True), "p_X": x}
        )
        np.testing.assert_array_equal(pfx_ly, orig_ly)

        # Scan body reading an outer input
        scan_body = helper.make_graph(
            [helper.make_node("Add", ["elem", "B"], ["out"], name="scan_add")],
            "scan_body",
            [helper.make_tensor_value_info("elem", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, [2])],
        )
        scan_model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "Scan",
                        ["X"],
                        ["Y"],
                        name="scan_node",
                        body=scan_body,
                        num_scan_inputs=1,
                    )
                ],
                "scan_main",
                [
                    helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 2]),
                    helper.make_tensor_value_info("B", TensorProto.FLOAT, [2]),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 2])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )
        checker.check_model(scan_model, full_check=True)

        prefixed_scan = compose.add_prefix(scan_model, "p_", rename_nodes=False)
        checker.check_model(prefixed_scan, full_check=True)
        assert prefixed_scan.graph.node[0].name == "scan_node"
        prefixed_scan_body = helper.get_node_attr_value(
            prefixed_scan.graph.node[0], "body"
        )
        assert prefixed_scan_body.node[0].name == "scan_add"
        assert list(prefixed_scan_body.node[0].input) == ["p_elem", "p_B"]
        xs = np.arange(6, dtype=np.float32).reshape(3, 2)
        b = np.array([10.0, -5.0], dtype=np.float32)
        (orig_sy,) = ReferenceEvaluator(scan_model).run(None, {"X": xs, "B": b})
        (pfx_sy,) = ReferenceEvaluator(prefixed_scan).run(None, {"p_X": xs, "p_B": b})
        np.testing.assert_array_equal(pfx_sy, orig_sy)

    def test_add_prefix_multiple_subgraphs_rename_nodes_false(self) -> None:
        """rename_nodes=False keeps node names in repeated graphs attributes."""
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])
        Out = helper.make_tensor_value_info("Out", TensorProto.FLOAT, [1])
        g1 = helper.make_graph(
            [helper.make_node("Identity", ["X"], ["Out"], name="id1")],
            "g1",
            [X],
            [Out],
        )
        g2 = helper.make_graph(
            [helper.make_node("Identity", ["X"], ["Out"], name="id2")],
            "g2",
            [X],
            [Out],
        )
        graph = helper.make_graph(
            [
                helper.make_node(
                    "CustomOp", ["X"], ["Out"], name="custom", bodies=[g1, g2]
                )
            ],
            "graph",
            [X],
            [Out],
        )

        prefixed = compose.add_prefix_graph(graph, "pfx.", rename_nodes=False)
        assert prefixed.node[0].name == "custom"
        pfx_graphs = prefixed.node[0].attribute[0].graphs
        assert [g.node[0].name for g in pfx_graphs] == ["id1", "id2"]
        for g in pfx_graphs:
            assert [i.name for i in g.input] == ["pfx.X"]
            assert [o.name for o in g.output] == ["pfx.Out"]
            assert list(g.node[0].input) == ["pfx.X"]
            assert list(g.node[0].output) == ["pfx.Out"]

    def test_add_prefix_nested_subgraphs_rename_nodes_false(self) -> None:
        """rename_nodes=False recurses cleanly into nested subgraphs."""
        inner_then = helper.make_graph(
            [helper.make_node("Neg", ["X"], ["IT"], name="leaf_neg")],
            "inner_then",
            [],
            [helper.make_tensor_value_info("IT", TensorProto.FLOAT, [2])],
        )
        inner_else = helper.make_graph(
            [helper.make_node("Identity", ["X"], ["IE"], name="leaf_id")],
            "inner_else",
            [],
            [helper.make_tensor_value_info("IE", TensorProto.FLOAT, [2])],
        )
        outer_then = helper.make_graph(
            [
                helper.make_node(
                    "If",
                    ["C2"],
                    ["OT"],
                    name="inner_if",
                    then_branch=inner_then,
                    else_branch=inner_else,
                )
            ],
            "outer_then",
            [],
            [helper.make_tensor_value_info("OT", TensorProto.FLOAT, [2])],
        )
        outer_else = helper.make_graph(
            [helper.make_node("Identity", ["X"], ["OE"], name="outer_else_id")],
            "outer_else",
            [],
            [helper.make_tensor_value_info("OE", TensorProto.FLOAT, [2])],
        )
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "If",
                        ["C1"],
                        ["Y"],
                        name="outer_if",
                        then_branch=outer_then,
                        else_branch=outer_else,
                    )
                ],
                "main",
                [
                    helper.make_tensor_value_info("C1", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("C2", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("X", TensorProto.FLOAT, [2]),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )
        checker.check_model(model, full_check=True)

        prefixed = compose.add_prefix(model, "p_", rename_nodes=False)
        checker.check_model(prefixed, full_check=True)
        outer_if = prefixed.graph.node[0]
        assert outer_if.name == "outer_if"
        p_outer_then = helper.get_node_attr_value(outer_if, "then_branch")
        p_outer_else = helper.get_node_attr_value(outer_if, "else_branch")
        assert p_outer_else.node[0].name == "outer_else_id"
        inner_if = p_outer_then.node[0]
        assert inner_if.name == "inner_if"
        assert list(inner_if.input) == ["p_C2"]
        p_inner_then = helper.get_node_attr_value(inner_if, "then_branch")
        p_inner_else = helper.get_node_attr_value(inner_if, "else_branch")
        assert p_inner_then.node[0].name == "leaf_neg"
        assert list(p_inner_then.node[0].input) == ["p_X"]
        assert p_inner_else.node[0].name == "leaf_id"
        assert list(p_inner_else.node[0].input) == ["p_X"]

        x = np.array([3.0, -4.0], dtype=np.float32)
        for c1, c2 in ((True, True), (True, False), (False, True)):
            (orig_y,) = ReferenceEvaluator(model).run(
                None, {"C1": np.bool_(c1), "C2": np.bool_(c2), "X": x}
            )
            (pfx_y,) = ReferenceEvaluator(prefixed).run(
                None, {"p_C1": np.bool_(c1), "p_C2": np.bool_(c2), "p_X": x}
            )
            np.testing.assert_array_equal(pfx_y, orig_y)

    @staticmethod
    def _make_if_model(
        then_nodes: Sequence[NodeProto],
        else_nodes: Sequence[NodeProto],
        *,
        then_inits: Sequence[TensorProto] = (),
        then_sparse_inits: Sequence[SparseTensorProto] = (),
        else_inits: Sequence[TensorProto] = (),
        then_vi: Sequence[ValueInfoProto] = (),
        extra_outer_nodes: Sequence[NodeProto] = (),
        outer_output: str = "Y",
        if_name: str = "",
    ) -> ModelProto:
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "If",
                        ["C"],
                        ["Y"],
                        name=if_name,
                        then_branch=helper.make_graph(
                            list(then_nodes),
                            "t",
                            [],
                            [
                                helper.make_tensor_value_info(
                                    "T", TensorProto.FLOAT, [2]
                                )
                            ],
                            initializer=list(then_inits),
                            sparse_initializer=list(then_sparse_inits),
                            value_info=list(then_vi),
                        ),
                        else_branch=helper.make_graph(
                            list(else_nodes),
                            "e",
                            [],
                            [
                                helper.make_tensor_value_info(
                                    "E", TensorProto.FLOAT, [2]
                                )
                            ],
                            initializer=list(else_inits),
                        ),
                    ),
                    *extra_outer_nodes,
                ],
                "main",
                [
                    helper.make_tensor_value_info("C", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("X", TensorProto.FLOAT, [2]),
                ],
                [helper.make_tensor_value_info(outer_output, TensorProto.FLOAT, [2])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )
        checker.check_model(model, full_check=True)
        return model

    def test_add_prefix_propagates_flags_to_subgraphs(self) -> None:
        """Each rename_* flag applies to subgraphs the same way as to the outer graph."""
        # rename_initializers=False (dense + sparse initializers in branch)
        dense_w = helper.make_tensor("W", TensorProto.FLOAT, [2], [1.0, 2.0])
        sparse_s = _make_sparse_tensor("S")
        init_model = self._make_if_model(
            [helper.make_node("Add", ["X", "W"], ["T"])],
            [helper.make_node("Identity", ["X"], ["E"])],
            then_inits=[dense_w],
            then_sparse_inits=[sparse_s],
        )
        no_init = compose.add_prefix(init_model, "p_", rename_initializers=False)
        checker.check_model(no_init, full_check=True)
        no_init_then = helper.get_node_attr_value(no_init.graph.node[0], "then_branch")
        assert [i.name for i in no_init_then.initializer] == ["W"]
        assert no_init_then.sparse_initializer[0].values.name == "S_values"
        assert no_init_then.sparse_initializer[0].indices.name == "S_idx"
        assert list(no_init_then.node[0].input) == ["p_X", "W"]

        # rename_inputs=False (Loop body keeps local input names, reads prefixed outer edge)
        loop_body = helper.make_graph(
            [
                helper.make_node("Add", ["v_in", "H"], ["v_out"]),
                helper.make_node("Identity", ["cond_in"], ["cond_out"]),
            ],
            "loop_body",
            [
                helper.make_tensor_value_info("iter", TensorProto.INT64, []),
                helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
                helper.make_tensor_value_info("v_in", TensorProto.FLOAT, [2]),
            ],
            [
                helper.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
                helper.make_tensor_value_info("v_out", TensorProto.FLOAT, [2]),
            ],
        )
        loop_model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Identity", ["X"], ["H"]),
                    helper.make_node("Loop", ["M", "cond", "X"], ["Y"], body=loop_body),
                ],
                "main",
                [
                    helper.make_tensor_value_info("M", TensorProto.INT64, []),
                    helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("X", TensorProto.FLOAT, [2]),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )
        no_in = compose.add_prefix(loop_model, "p_", rename_inputs=False)
        checker.check_model(no_in, full_check=True)
        no_in_body = helper.get_node_attr_value(no_in.graph.node[1], "body")
        assert [i.name for i in no_in_body.input] == ["iter", "cond_in", "v_in"]
        assert list(no_in_body.node[0].input) == ["v_in", "p_H"]

        # rename_outputs=False, rename_edges=False, rename_value_infos=False, and all False
        mid_model = self._make_if_model(
            [
                helper.make_node("Neg", ["X"], ["mid"], name="neg"),
                helper.make_node("Add", ["mid", "mid"], ["T"], name="add"),
            ],
            [helper.make_node("Identity", ["X"], ["E"], name="id")],
            then_vi=[helper.make_tensor_value_info("mid", TensorProto.FLOAT, [2])],
            if_name="if_node",
        )

        no_out = compose.add_prefix(mid_model, "p_", rename_outputs=False)
        checker.check_model(no_out, full_check=True)
        assert [o.name for o in no_out.graph.output] == ["Y"]
        assert [
            o.name
            for o in helper.get_node_attr_value(
                no_out.graph.node[0], "then_branch"
            ).output
        ] == ["T"]
        assert [
            o.name
            for o in helper.get_node_attr_value(
                no_out.graph.node[0], "else_branch"
            ).output
        ] == ["E"]

        no_edge = compose.add_prefix(mid_model, "p_", rename_edges=False)
        checker.check_model(no_edge, full_check=True)
        no_edge_then = helper.get_node_attr_value(no_edge.graph.node[0], "then_branch")
        assert list(no_edge_then.node[0].input) == ["p_X"]
        assert list(no_edge_then.node[0].output) == ["mid"]
        assert [vi.name for vi in no_edge_then.value_info] == ["mid"]
        assert list(no_edge_then.node[1].output) == ["p_T"]

        no_vi = compose.add_prefix(
            mid_model, "p_", rename_edges=False, rename_value_infos=False
        )
        checker.check_model(no_vi, full_check=True)
        no_vi_then = helper.get_node_attr_value(no_vi.graph.node[0], "then_branch")
        assert list(no_vi_then.node[0].output) == ["mid"]
        assert [vi.name for vi in no_vi_then.value_info] == ["mid"]

        unchanged = compose.add_prefix(
            mid_model,
            "p_",
            rename_nodes=False,
            rename_edges=False,
            rename_inputs=False,
            rename_outputs=False,
            rename_initializers=False,
            rename_value_infos=False,
            rename_functions=False,
        )
        assert unchanged == mid_model

    def test_add_prefix_subgraph_name_map_isolation(self) -> None:
        """Subgraph-local names must not leak to outer/sibling graphs or be renamed by unrelated outer entries."""
        # Case 1: Subgraph intermediate edge named Y (same as outer output Y)
        edge_out_model = self._make_if_model(
            [
                helper.make_node("Neg", ["X"], ["Y"]),
                helper.make_node("Identity", ["Y"], ["T"]),
            ],
            [helper.make_node("Identity", ["X"], ["E"])],
        )
        prefixed_out = compose.add_prefix(
            edge_out_model, "p_", rename_outputs=False, rename_edges=True
        )
        checker.check_model(prefixed_out, full_check=True)
        assert [o.name for o in prefixed_out.graph.output] == ["Y"]
        assert list(prefixed_out.graph.node[0].output) == ["Y"]
        then_out = helper.get_node_attr_value(prefixed_out.graph.node[0], "then_branch")
        assert list(then_out.node[0].output) == ["p_Y"]

        # Case 2: Subgraph node.output Y vs outer output Y under rename_edges=False, rename_outputs=True
        prefixed_edge_off = compose.add_prefix(
            edge_out_model, "p_", rename_edges=False, rename_outputs=True
        )
        checker.check_model(prefixed_edge_off, full_check=True)
        assert [o.name for o in prefixed_edge_off.graph.output] == ["p_Y"]
        then_edge_off = helper.get_node_attr_value(
            prefixed_edge_off.graph.node[0], "then_branch"
        )
        assert [o.name for o in then_edge_off.output] == ["p_T"]
        assert list(then_edge_off.node[0].output) == ["Y"]

        # Case 3: Sibling then_branch intermediate edge W vs else_branch local initializer W
        w_init = helper.make_tensor("W", TensorProto.FLOAT, [2], [1.0, 2.0])
        sibling_model = self._make_if_model(
            [
                helper.make_node("Neg", ["X"], ["W"]),
                helper.make_node("Identity", ["W"], ["T"]),
            ],
            [helper.make_node("Add", ["X", "W"], ["E"])],
            else_inits=[w_init],
        )
        prefixed_sib = compose.add_prefix(
            sibling_model, "p_", rename_initializers=False, rename_edges=True
        )
        checker.check_model(prefixed_sib, full_check=True)
        sib_then = helper.get_node_attr_value(prefixed_sib.graph.node[0], "then_branch")
        sib_else = helper.get_node_attr_value(prefixed_sib.graph.node[0], "else_branch")
        assert list(sib_then.node[0].output) == ["p_W"]
        assert [i.name for i in sib_else.initializer] == ["W"]
        assert list(sib_else.node[0].input) == ["p_X", "W"]

        # Case 4: Outer post-If intermediate edge W vs then_branch local initializer W
        post_model = self._make_if_model(
            [helper.make_node("Add", ["X", "W"], ["T"])],
            [helper.make_node("Identity", ["X"], ["E"])],
            then_inits=[w_init],
            extra_outer_nodes=[
                helper.make_node("Identity", ["Y"], ["W"]),
                helper.make_node("Neg", ["W"], ["Z"]),
            ],
            outer_output="Z",
        )
        prefixed_post = compose.add_prefix(
            post_model, "p_", rename_initializers=False, rename_edges=True
        )
        checker.check_model(prefixed_post, full_check=True)
        post_then = helper.get_node_attr_value(
            prefixed_post.graph.node[0], "then_branch"
        )
        assert list(prefixed_post.graph.node[1].output) == ["p_W"]
        assert [i.name for i in post_then.initializer] == ["W"]
        assert list(post_then.node[0].input) == ["p_X", "W"]

        # Case 5: Subgraph input v_in vs outer post-Loop edge v_in under rename_inputs=False
        loop_body = helper.make_graph(
            [
                helper.make_node("Identity", ["v_in"], ["v_out"]),
                helper.make_node("Identity", ["cond_in"], ["cond_out"]),
            ],
            "loop_body",
            [
                helper.make_tensor_value_info("iter", TensorProto.INT64, []),
                helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
                helper.make_tensor_value_info("v_in", TensorProto.FLOAT, [2]),
            ],
            [
                helper.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
                helper.make_tensor_value_info("v_out", TensorProto.FLOAT, [2]),
            ],
        )
        loop_post_model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Loop", ["M", "cond", "X"], ["Y"], body=loop_body),
                    helper.make_node("Identity", ["Y"], ["v_in"]),
                    helper.make_node("Neg", ["v_in"], ["Z"]),
                ],
                "main",
                [
                    helper.make_tensor_value_info("M", TensorProto.INT64, []),
                    helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("X", TensorProto.FLOAT, [2]),
                ],
                [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [2])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )
        checker.check_model(loop_post_model, full_check=True)
        prefixed_loop = compose.add_prefix(
            loop_post_model, "p_", rename_inputs=False, rename_edges=True
        )
        checker.check_model(prefixed_loop, full_check=True)
        assert list(prefixed_loop.graph.node[1].output) == ["p_v_in"]
        loop_iso_body = helper.get_node_attr_value(prefixed_loop.graph.node[0], "body")
        assert [i.name for i in loop_iso_body.input] == ["iter", "cond_in", "v_in"]
        assert list(loop_iso_body.node[0].input) == ["v_in"]

        # Case 6: Subgraph sparse_initializer vs outer post-If edge S_values under rename_initializers=False
        sparse_s = _make_sparse_tensor("S")
        sparse_post_model = self._make_if_model(
            [helper.make_node("Identity", ["X"], ["T"])],
            [helper.make_node("Identity", ["X"], ["E"])],
            then_sparse_inits=[sparse_s],
            extra_outer_nodes=[
                helper.make_node("Identity", ["Y"], ["S_values"]),
                helper.make_node("Neg", ["S_values"], ["Z"]),
            ],
            outer_output="Z",
        )
        prefixed_sparse = compose.add_prefix(
            sparse_post_model, "p_", rename_initializers=False, rename_edges=True
        )
        checker.check_model(prefixed_sparse, full_check=True)
        assert list(prefixed_sparse.graph.node[1].output) == ["p_S_values"]
        sparse_then = helper.get_node_attr_value(
            prefixed_sparse.graph.node[0], "then_branch"
        )
        assert sparse_then.sparse_initializer[0].values.name == "S_values"
        assert sparse_then.sparse_initializer[0].indices.name == "S_idx"

    def test_add_prefix_sparse_indices_do_not_shadow_outer_value_in_nested_if(
        self,
    ) -> None:
        """Unused sparse_initializer.indices.name must not hide outer value mappings."""
        sparse_values = helper.make_tensor("unused_vals", TensorProto.FLOAT, [1], [1.0])
        sparse_indices = helper.make_tensor("p_X", TensorProto.INT64, [1], [0])
        unused_sparse = helper.make_sparse_tensor(sparse_values, sparse_indices, [2])

        inner_if = helper.make_node(
            "If",
            ["C2"],
            ["inner_out"],
            then_branch=helper.make_graph(
                [helper.make_node("Identity", ["p_X"], ["inner_t"])],
                "inner_then",
                [],
                [helper.make_tensor_value_info("inner_t", TensorProto.FLOAT, [])],
            ),
            else_branch=helper.make_graph(
                [
                    helper.make_node(
                        "Constant",
                        [],
                        ["inner_e"],
                        value=helper.make_tensor("c_e", TensorProto.FLOAT, [], [9.0]),
                    )
                ],
                "inner_else",
                [],
                [helper.make_tensor_value_info("inner_e", TensorProto.FLOAT, [])],
            ),
        )
        outer_if = helper.make_node(
            "If",
            ["C1"],
            ["Y"],
            then_branch=helper.make_graph(
                [inner_if],
                "outer_then",
                [],
                [helper.make_tensor_value_info("inner_out", TensorProto.FLOAT, [])],
                sparse_initializer=[unused_sparse],
            ),
            else_branch=helper.make_graph(
                [
                    helper.make_node(
                        "Constant",
                        [],
                        ["outer_e"],
                        value=helper.make_tensor("c_oe", TensorProto.FLOAT, [], [5.0]),
                    )
                ],
                "outer_else",
                [],
                [helper.make_tensor_value_info("outer_e", TensorProto.FLOAT, [])],
            ),
        )
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "Constant",
                        [],
                        ["p_X"],
                        value=helper.make_tensor("c_px", TensorProto.FLOAT, [], [7.0]),
                    ),
                    outer_if,
                ],
                "main",
                [
                    helper.make_tensor_value_info("C1", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("C2", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("X", TensorProto.FLOAT, []),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )
        checker.check_model(model, full_check=True)

        def _eval_without_unused_sparse(
            m: ModelProto, feeds: dict[str, np.ndarray]
        ) -> np.ndarray:
            # Strip the unused sparse_initializer before invoking ReferenceEvaluator,
            # which passes SparseTensorProto to uses_external_data().
            copy = ModelProto()
            copy.CopyFrom(m)
            del helper.get_node_attr_value(
                copy.graph.node[1], "then_branch"
            ).sparse_initializer[:]
            return ReferenceEvaluator(copy).run(None, feeds)[0]

        orig_out = _eval_without_unused_sparse(
            model,
            {
                "C1": np.array(True),
                "C2": np.array(True),
                "X": np.array(2.0, dtype=np.float32),
            },
        )
        assert float(orig_out) == 7.0

        prefixed = compose.add_prefix(model, "p_")
        checker.check_model(prefixed, full_check=True)
        outer_then = helper.get_node_attr_value(prefixed.graph.node[1], "then_branch")
        inner_then = helper.get_node_attr_value(outer_then.node[0], "then_branch")
        assert outer_then.sparse_initializer[0].values.name == "p_unused_vals"
        assert outer_then.sparse_initializer[0].indices.name == "p_p_X"
        assert list(inner_then.node[0].input) == ["p_p_X"]
        prefixed_out = _eval_without_unused_sparse(
            prefixed,
            {
                "p_C1": np.array(True),
                "p_C2": np.array(True),
                "p_X": np.array(2.0, dtype=np.float32),
            },
        )
        assert float(prefixed_out) == 7.0

        prefixed_keep_init = compose.add_prefix(model, "p_", rename_initializers=False)
        checker.check_model(prefixed_keep_init, full_check=True)
        keep_then = helper.get_node_attr_value(
            prefixed_keep_init.graph.node[1], "then_branch"
        )
        keep_inner_then = helper.get_node_attr_value(keep_then.node[0], "then_branch")
        assert keep_then.sparse_initializer[0].values.name == "unused_vals"
        assert keep_then.sparse_initializer[0].indices.name == "p_X"
        assert list(keep_inner_then.node[0].input) == ["p_p_X"]
        keep_out = _eval_without_unused_sparse(
            prefixed_keep_init,
            {
                "p_C1": np.array(True),
                "p_C2": np.array(True),
                "p_X": np.array(2.0, dtype=np.float32),
            },
        )
        assert float(keep_out) == 7.0

        # Absent optional indices submessage must stay unset after prefixing.
        no_idx_model = ModelProto()
        no_idx_model.CopyFrom(model)
        no_idx_then = helper.get_node_attr_value(
            no_idx_model.graph.node[1], "then_branch"
        )
        no_idx_then.sparse_initializer[0].ClearField("indices")
        prefixed_no_idx = compose.add_prefix(no_idx_model, "p_")
        prefixed_no_idx_then = helper.get_node_attr_value(
            prefixed_no_idx.graph.node[1], "then_branch"
        )
        assert prefixed_no_idx_then.sparse_initializer[0].values.name == "p_unused_vals"
        assert not prefixed_no_idx_then.sparse_initializer[0].HasField("indices")

    def test_add_prefix_rename_edges_false_with_value_info_in_if_loop(self) -> None:
        """value_info renaming must not rewrite node outputs when rename_edges=False."""

        def _build_inferred_model(const_name: str) -> ModelProto:
            loop_body = helper.make_graph(
                [
                    helper.make_node("Add", ["v_in", "v_in"], ["v_out"]),
                    helper.make_node("Less", ["iter_num", const_name], ["cond_out"]),
                ],
                "loop_body",
                [
                    helper.make_tensor_value_info("iter_num", TensorProto.INT64, []),
                    helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("v_in", TensorProto.FLOAT, []),
                ],
                [
                    helper.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("v_out", TensorProto.FLOAT, []),
                ],
            )
            then_branch = helper.make_graph(
                [
                    helper.make_node(
                        "Constant",
                        [],
                        [const_name],
                        value=helper.make_tensor("c_limit", TensorProto.INT64, [], [2]),
                    ),
                    helper.make_node(
                        "Constant",
                        [],
                        ["max_trips"],
                        value=helper.make_tensor("c_mt", TensorProto.INT64, [], [10]),
                    ),
                    helper.make_node(
                        "Constant",
                        [],
                        ["init_cond"],
                        value=helper.make_tensor("c_ic", TensorProto.BOOL, [], [True]),
                    ),
                    helper.make_node(
                        "Loop",
                        ["max_trips", "init_cond", "X"],
                        ["then_out"],
                        body=loop_body,
                    ),
                ],
                "then_branch",
                [],
                [helper.make_tensor_value_info("then_out", TensorProto.FLOAT, [])],
            )
            else_branch = helper.make_graph(
                [helper.make_node("Identity", ["X"], ["else_out"])],
                "else_branch",
                [],
                [helper.make_tensor_value_info("else_out", TensorProto.FLOAT, [])],
            )
            model = helper.make_model(
                helper.make_graph(
                    [
                        helper.make_node(
                            "If",
                            ["C"],
                            ["Y"],
                            then_branch=then_branch,
                            else_branch=else_branch,
                        )
                    ],
                    "main",
                    [
                        helper.make_tensor_value_info("C", TensorProto.BOOL, []),
                        helper.make_tensor_value_info("X", TensorProto.FLOAT, []),
                        helper.make_tensor_value_info("N", TensorProto.INT64, []),
                    ],
                    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [])],
                ),
                opset_imports=[helper.make_opsetid("", 18)],
                ir_version=9,
            )
            inferred = shape_inference.infer_shapes(model)
            checker.check_model(inferred, full_check=True)
            return inferred

        def _get_then_and_less(m: ModelProto) -> tuple[GraphProto, NodeProto]:
            then_g = helper.get_node_attr_value(m.graph.node[0], "then_branch")
            loop_body_g = helper.get_node_attr_value(then_g.node[3], "body")
            return then_g, loop_body_g.node[1]

        colliding = _build_inferred_model("p_N")
        then_colliding_inferred, _ = _get_then_and_less(colliding)
        assert "p_N" in [vi.name for vi in then_colliding_inferred.value_info]
        for n_val in (2, 1, 0):
            orig = ReferenceEvaluator(colliding).run(
                None,
                {
                    "C": np.array(True),
                    "X": np.array(2.0, dtype=np.float32),
                    "N": np.array(n_val, dtype=np.int64),
                },
            )[0]
            assert float(orig) == 16.0

        # Colliding N / p_N with rename_edges=False must not split producer & consumer via value_info;
        # it fails loudly with an SSA ValidationError just like non-shape-inferred graphs.
        prefixed_colliding = compose.add_prefix(colliding, "p_", rename_edges=False)
        then_g, less_node = _get_then_and_less(prefixed_colliding)
        assert list(then_g.node[0].output) == ["p_N"]
        assert list(less_node.input) == ["p_iter_num", "p_N"]
        assert [vi.name for vi in then_g.value_info] == [
            "p_N",
            "max_trips",
            "init_cond",
        ]
        with pytest.raises(checker.ValidationError, match="SSA"):
            checker.check_model(prefixed_colliding, full_check=True)

        # Colliding N / p_N with default rename_edges=True keeps producer & consumer in sync.
        prefixed_default = compose.add_prefix(colliding, "p_")
        checker.check_model(prefixed_default, full_check=True)
        then_def, less_def = _get_then_and_less(prefixed_default)
        assert list(then_def.node[0].output) == ["p_p_N"]
        assert list(less_def.input) == ["p_iter_num", "p_p_N"]
        assert [vi.name for vi in then_def.value_info] == [
            "p_p_N",
            "p_max_trips",
            "p_init_cond",
        ]
        for n_val in (2, 1, 0):
            got = ReferenceEvaluator(prefixed_default).run(
                None,
                {
                    "p_C": np.array(True),
                    "p_X": np.array(2.0, dtype=np.float32),
                    "p_N": np.array(n_val, dtype=np.int64),
                },
            )[0]
            assert float(got) == 16.0

        # Non-colliding N / limit with rename_edges=False preserves unrenamed edges and semantics.
        non_colliding = _build_inferred_model("limit")
        then_nc_inferred, _ = _get_then_and_less(non_colliding)
        assert "limit" in [vi.name for vi in then_nc_inferred.value_info]
        prefixed_non_colliding = compose.add_prefix(
            non_colliding, "p_", rename_edges=False
        )
        checker.check_model(prefixed_non_colliding, full_check=True)
        then_nc, less_nc = _get_then_and_less(prefixed_non_colliding)
        assert list(then_nc.node[0].output) == ["limit"]
        assert list(less_nc.input) == ["p_iter_num", "limit"]
        assert [vi.name for vi in then_nc.value_info] == [
            "limit",
            "max_trips",
            "init_cond",
        ]
        for n_val in (2, 1, 0):
            got = ReferenceEvaluator(prefixed_non_colliding).run(
                None,
                {
                    "p_C": np.array(True),
                    "p_X": np.array(2.0, dtype=np.float32),
                    "p_N": np.array(n_val, dtype=np.int64),
                },
            )[0]
            assert float(got) == 16.0

    def test_add_prefix_value_info_does_not_hijack_unrenamed_input(self) -> None:
        """Unrenamed local value_info must not be prefixed onto an unrelated input."""
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "Constant",
                        [],
                        ["foo"],
                        value=helper.make_tensor("c_foo", TensorProto.INT64, [], [3]),
                    ),
                    helper.make_node("Identity", ["p_foo"], ["out_f"]),
                    helper.make_node("Identity", ["foo"], ["out_i"]),
                ],
                "main",
                [helper.make_tensor_value_info("p_foo", TensorProto.FLOAT, [4])],
                [
                    helper.make_tensor_value_info("out_f", TensorProto.FLOAT, [4]),
                    helper.make_tensor_value_info("out_i", TensorProto.INT64, []),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )
        inferred = shape_inference.infer_shapes(model)
        assert [vi.name for vi in inferred.graph.value_info] == ["foo"]
        checker.check_model(inferred, full_check=True)

        prefixed = compose.add_prefix(
            inferred, "p_", rename_inputs=False, rename_edges=False
        )
        checker.check_model(prefixed, full_check=True)
        assert [i.name for i in prefixed.graph.input] == ["p_foo"]
        assert list(prefixed.graph.node[0].output) == ["foo"]
        assert [vi.name for vi in prefixed.graph.value_info] == ["foo"]
        evaluator = ReferenceEvaluator(prefixed)
        assert evaluator.all_types_["p_foo"].tensor_type.elem_type == TensorProto.FLOAT
        out_f, out_i = evaluator.run(None, {"p_foo": np.arange(4, dtype=np.float32)})
        np.testing.assert_array_equal(out_f, np.arange(4, dtype=np.float32))
        assert int(out_i) == 3

    def test_add_prefix_all(self) -> None:
        """Tests prefixing all names in the graph"""
        self._test_add_prefix(True, True, True, True, True, True)

    def test_add_prefix_inplace(self) -> None:
        """Tests prefixing inplace"""
        self._test_add_prefix(inplace=True)

    def test_expand_out_dim(self) -> None:
        """Tests expanding output dimensions. The resulting graph should have the same output names,
        but with one more dimension at the specified index.
        """
        m1 = _load_model(M1_DEF)

        def _check_model(m1: ModelProto, m2: ModelProto, dim_idx: int) -> None:
            for out_g2, out_g1 in zip(m2.graph.output, m1.graph.output, strict=True):
                assert out_g2.name == out_g1.name
                assert (
                    out_g2.type.tensor_type.elem_type
                    == out_g1.type.tensor_type.elem_type
                )
                expected_out_shape = _get_shape(out_g1)
                expected_out_shape.insert(
                    dim_idx if dim_idx >= 0 else len(expected_out_shape) + dim_idx + 1,
                    1,
                )
                assert _get_shape(out_g2) == expected_out_shape

        for dim_idx in [0, 2, -1, -3]:
            m2 = compose.expand_out_dim(m1, dim_idx)
            _check_model(m1, m2, dim_idx)

        # Test inplace
        m2 = ModelProto()
        m2.CopyFrom(m1)
        dim_idx = 0
        compose.expand_out_dim(m2, dim_idx, inplace=True)
        _check_model(m1, m2, dim_idx)

    def test_expand_out_dim_negative_index(self) -> None:
        """A negative dim_idx follows Unsqueeze semantics, so -1 appends a trailing dimension."""
        m1 = _load_model(
            """
            <ir_version: 8, opset_import: [ "": 13]>
            agraph (float[2, 3] X) => (float[2, 3] Y)
            {
                Y = Identity(X)
            }
            """
        )
        x = np.zeros((2, 3), dtype=np.float32)
        for dim_idx, expected_shape in [
            (0, [1, 2, 3]),
            (1, [2, 1, 3]),
            (2, [2, 3, 1]),
            (-1, [2, 3, 1]),
            (-2, [2, 1, 3]),
            (-3, [1, 2, 3]),
        ]:
            m2 = compose.expand_out_dim(m1, dim_idx)
            checker.check_model(m2, full_check=True)
            assert _get_shape(m2.graph.output[0]) == expected_shape
            (y,) = ReferenceEvaluator(m2).run(None, {"X": x})
            assert list(y.shape) == expected_shape

    def _test_overlapping_names(
        self,
        inputs0: Sequence[str] = ("i0", "i1"),
        inputs1: Sequence[str] = ("i2", "i3"),
        outputs0: Sequence[str] = ("o0", "o1"),
        outputs1: Sequence[str] = ("o2", "o3"),
        value_info0: Sequence[str] = ("v0", "v1"),
        value_info1: Sequence[str] = ("v2", "v3"),
        initializer0: Sequence[str] = ("init0", "init1"),
        initializer1: Sequence[str] = ("init2", "init3"),
        sparse_initializer0: Sequence[str] = ("sparse_init0", "sparse_init1"),
        sparse_initializer1: Sequence[str] = ("sparse_init2", "sparse_init3"),
    ) -> None:
        n0 = [
            helper.make_node("Identity", inputs=[inputs0[i]], outputs=[outputs0[i]])
            for i in range(len(inputs0))
        ]
        i0 = [
            helper.make_tensor_value_info(inputs0[i], TensorProto.FLOAT, [])
            for i in range(len(inputs0))
        ]
        o0 = [
            helper.make_tensor_value_info(outputs0[i], TensorProto.FLOAT, [])
            for i in range(len(outputs0))
        ]
        vi0 = [
            helper.make_tensor_value_info(value_info0[i], TensorProto.FLOAT, [])
            for i in range(len(value_info0))
        ]
        init0 = [
            helper.make_tensor(
                name=initializer0[i], data_type=TensorProto.INT64, dims=(), vals=[1]
            )
            for i in range(len(initializer0))
        ]

        sparse_init0 = [
            _make_sparse_tensor(sparse_initializer0[i])
            for i in range(len(sparse_initializer0))
        ]

        n1 = [
            helper.make_node("Identity", inputs=[inputs1[i]], outputs=[outputs1[i]])
            for i in range(len(inputs1))
        ]
        i1 = [
            helper.make_tensor_value_info(inputs1[i], TensorProto.FLOAT, [])
            for i in range(len(inputs1))
        ]
        o1 = [
            helper.make_tensor_value_info(outputs1[i], TensorProto.FLOAT, [])
            for i in range(len(outputs1))
        ]
        vi1 = [
            helper.make_tensor_value_info(value_info1[i], TensorProto.FLOAT, [])
            for i in range(len(value_info1))
        ]
        init1 = [
            helper.make_tensor(
                name=initializer1[i], data_type=TensorProto.INT64, dims=(), vals=[1]
            )
            for i in range(len(initializer1))
        ]
        sparse_init1 = [
            _make_sparse_tensor(sparse_initializer1[i])
            for i in range(len(sparse_initializer1))
        ]

        ops = [helper.make_opsetid("", 10)]
        m0 = helper.make_model(
            helper.make_graph(
                nodes=n0,
                name="g0",
                inputs=i0,
                outputs=o0,
                value_info=vi0,
                initializer=init0,
                sparse_initializer=sparse_init0,
            ),
            producer_name="test",
            opset_imports=ops,
        )
        m1 = helper.make_model(
            helper.make_graph(
                nodes=n1,
                name="g1",
                inputs=i1,
                outputs=o1,
                value_info=vi1,
                initializer=init1,
                sparse_initializer=sparse_init1,
            ),
            producer_name="test",
            opset_imports=ops,
        )

        overlap = compose.check_overlapping_names(m0.graph, m1.graph)
        i = 0

        overlapping_inputs = list(set(inputs0) & set(inputs1))
        overlapping_outputs = list(set(outputs0) & set(outputs1))
        overlapping_edges = list(set(overlapping_inputs + overlapping_outputs))
        if overlapping_edges:
            assert overlap[i] == ("edge", overlapping_edges)
            i += 1

        overlapping_vis = list(set(value_info0) & set(value_info1))
        if overlapping_vis:
            assert overlap[i] == ("value_info", overlapping_vis)
            i += 1

        overlapping_init = list(set(initializer0) & set(initializer1))
        if overlapping_init:
            assert overlap[i] == ("initializer", overlapping_init)
            i += 1

        overlapping_sparse_init = list(
            set(sparse_initializer0) & set(sparse_initializer1)
        )
        if overlapping_sparse_init:
            expected_overlap = []
            for overlapping_name in overlapping_sparse_init:
                expected_overlap.append(overlapping_name + "_values")
                expected_overlap.append(overlapping_name + "_idx")
            assert overlap[i] == ("sparse_initializer", expected_overlap)
            i += 1

        m0_new = compose.add_prefix(m0, prefix="g0/")
        overlap = compose.check_overlapping_names(m0_new.graph, m1.graph)
        assert len(overlap) == 0

    def test_overlapping_input_names(self) -> None:
        """Tests error checking when the name of the inputs overlaps"""
        self._test_overlapping_names(inputs0=["i0", "i1"], inputs1=["i1", "i2"])

    @pytest.mark.parametrize("io_map", [[], [("y", "z")]], ids=["empty", "connected"])
    def test_merge_graphs_with_overlapping_unused_inputs(
        self, io_map: list[tuple[str, str]]
    ) -> None:
        g1 = parser.parse_graph(
            "g1 (float[1] x, float[1] unused) => (float[1] y) { y = Identity(x) }"
        )
        g2 = parser.parse_graph(
            "g2 (float[1] z, float[1] unused) => (float[1] w) { w = Identity(z) }"
        )
        with pytest.raises(ValueError, match="Found repeated edge names: unused"):
            compose.merge_graphs(g1, g2, io_map=io_map)

    def test_overlapping_output_names(self) -> None:
        """Tests error checking when the name of the output overlaps"""
        self._test_overlapping_names(outputs0=["o0", "o1"], outputs1=["o1", "o2"])

    def test_overlapping_value_info_names(self) -> None:
        """Tests error checking when the name of value_info entries overlaps"""
        self._test_overlapping_names(
            value_info0=["vi0", "vi1"], value_info1=["vi1", "vi2"]
        )

    def test_overlapping_initializer_names(self) -> None:
        """Tests error checking when the name of initializer entries overlaps"""
        self._test_overlapping_names(
            initializer0=["init0", "init1"], initializer1=["init1", "init2"]
        )

    def test_overlapping_sparse_initializer_names(self) -> None:
        """Tests error checking when the name of sparse_initializer entries overlaps"""
        self._test_overlapping_names(
            sparse_initializer0=["sparse_init0", "sparse_init1"],
            sparse_initializer1=["sparse_init1", "sparse_init2"],
        )

    def test_overlapping_function_names(self) -> None:
        """Tests error checking when the name of local function entries overlaps"""
        ops = [helper.make_opsetid("", 10), helper.make_opsetid("local", 10)]

        def _make_function(
            domain: str,
            fname: str,
            inputs: list[str],
            outputs: list[str],
            nodes: list[NodeProto],
        ) -> FunctionProto:
            f = FunctionProto()
            f.domain = domain
            f.name = fname
            f.input.extend(inputs)
            f.output.extend(outputs)
            f.node.extend(nodes)
            f.opset_import.extend(ops)
            return f

        ops = [helper.make_opsetid("", 10), helper.make_opsetid("local", 10)]

        g = GraphProto()
        g.input.extend(
            [
                helper.make_tensor_value_info("x0", TensorProto.FLOAT, []),
                helper.make_tensor_value_info("x1", TensorProto.FLOAT, []),
            ]
        )
        g.output.extend(
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT, []),
            ]
        )
        g.node.extend(
            [helper.make_node("f1", domain="local", inputs=["x0", "x1"], outputs=["y"])]
        )

        g1 = GraphProto()
        g1.CopyFrom(g)
        g1.name = "g1"
        m1 = helper.make_model(g1, producer_name="test", opset_imports=ops)
        m1.functions.extend(
            [
                _make_function(
                    "local",
                    "f1",
                    ["x0", "x1"],
                    ["y"],
                    [helper.make_node("Add", inputs=["x0", "x1"], outputs=["y"])],
                )
            ]
        )
        checker.check_model(m1)

        g2 = GraphProto()
        g2.CopyFrom(g)
        g2.name = "g2"
        m2 = helper.make_model(g2, producer_name="test", opset_imports=ops)
        m2.functions.extend(
            [
                _make_function(
                    "local",
                    "f1",
                    ["x0", "x1"],
                    ["y"],
                    [helper.make_node("Mul", inputs=["x0", "x1"], outputs=["y"])],
                )
            ]
        )
        checker.check_model(m2)

        m = compose.merge_models(
            m1, m2, io_map=[("y", "x0"), ("y", "x1")], prefix1="m1/", prefix2="m2/"
        )
        checker.check_model(m)

        nodes = [n.op_type for n in m.graph.node]
        assert nodes == ["m1/f1", "m2/f1"]

        functions = [f.name for f in m.functions]
        assert functions == ["m1/f1", "m2/f1"]

        g3 = GraphProto()
        g3.CopyFrom(g)
        g3.name = "g3"
        g3.node[0].op_type = "f2"
        m3 = helper.make_model(g3, producer_name="test", opset_imports=ops)
        m3.functions.extend(
            [
                _make_function(
                    "local",
                    "f1",
                    ["x0", "x1"],
                    ["y"],
                    [
                        helper.make_node("Add", inputs=["x0", "x1"], outputs=["y0"]),
                        helper.make_node("Mul", inputs=["x0", "x1"], outputs=["y1"]),
                        helper.make_node("Add", inputs=["y0", "y1"], outputs=["y"]),
                    ],
                ),
                _make_function(
                    "local",
                    "f2",
                    ["x0", "x1"],
                    ["y"],
                    [
                        helper.make_node(
                            "f1", domain="local", inputs=["x0", "x1"], outputs=["y0"]
                        ),
                        helper.make_node("Mul", inputs=["x0", "x1"], outputs=["y1"]),
                        helper.make_node("Add", inputs=["y0", "y1"], outputs=["y"]),
                    ],
                ),
            ]
        )
        checker.check_model(m3)

        m = compose.merge_models(
            m1, m3, io_map=[("y", "x0"), ("y", "x1")], prefix1="m1/", prefix2="m3/"
        )
        checker.check_model(m)

        nodes = [n.op_type for n in m.graph.node]
        assert nodes == ["m1/f1", "m3/f2"]

        functions = [f.name for f in m.functions]
        assert functions == ["m1/f1", "m3/f1", "m3/f2"]

        assert [n.op_type for n in m.functions[0].node] == ["Add"]
        assert [n.op_type for n in m.functions[1].node] == ["Add", "Mul", "Add"]
        assert [n.op_type for n in m.functions[2].node] == ["m3/f1", "Mul", "Add"]

    def test_merge_drop_unnecessary_initializers_and_value_info(self) -> None:
        """Tests automatic removal of initializers when merging graphs"""
        ops = [helper.make_opsetid("", 10)]

        g = GraphProto()
        g.input.extend([helper.make_tensor_value_info("x", TensorProto.FLOAT, [])])
        g.output.extend([helper.make_tensor_value_info("y", TensorProto.FLOAT, [])])
        g.node.extend([helper.make_node("Identity", inputs=["x"], outputs=["y"])])

        g1 = GraphProto()
        g1.CopyFrom(g)
        g1.name = "g1"
        m1 = helper.make_model(g1, producer_name="test", opset_imports=ops)
        checker.check_model(m1)

        g2 = GraphProto()
        g2.CopyFrom(g)
        g2.name = "g2"
        g2.initializer.extend(
            [
                helper.make_tensor(
                    name="x", data_type=TensorProto.FLOAT, dims=(), vals=[0]
                )
            ]
        )
        m2 = helper.make_model(g2, producer_name="test", opset_imports=ops)
        checker.check_model(m2)

        g3 = GraphProto()
        g3.CopyFrom(g)
        g3.name = "g3"
        g3.sparse_initializer.extend([_make_sparse_tensor("x")])
        m3 = helper.make_model(g3, producer_name="test", opset_imports=ops)
        checker.check_model(m3)

        g4 = GraphProto()
        g4.CopyFrom(g)
        g4.name = "g3"
        g4.value_info.extend(
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [])]
        )
        m4 = helper.make_model(g4, producer_name="test", opset_imports=ops)
        checker.check_model(m4)

        # Initializer 'x' from m1 is removed, because there is no longer an input with that name
        out_m1 = compose.merge_models(m1, m2, prefix1="m1/", io_map=[("y", "x")])
        assert len(out_m1.graph.initializer) == 0

        # Sparse initializer 'x' from m1 is removed, because there is no longer an input with that name
        out_m2 = compose.merge_models(m1, m3, prefix1="m1/", io_map=[("y", "x")])
        assert len(out_m2.graph.initializer) == 0

        # Value info 'x' from m1 is removed, because there is no longer an input with that name
        out_m3 = compose.merge_models(m1, m4, prefix1="m1/", io_map=[("y", "x")])
        value_info_names = {vi.name for vi in out_m3.graph.value_info}
        assert "x" not in value_info_names
        assert {"m1/y"} == value_info_names

    def test_merge_preserves_mapped_output_value_info(self) -> None:
        """Mapped outputs should keep their type info as value_info in merged graph."""
        m1_def = """
            <
                ir_version: 7,
                opset_import: [ "": 10]
            >
            g1 (float[N, 32] X) => (float[N, 32] Y)
            {
                Y = Identity(X)
            }
            """
        m2_def = """
            <
                ir_version: 7,
                opset_import: [ "": 10]
            >
            g2 (float[N, 32] X) => (float[N, 32] Z)
            {
                Z = Relu(X)
            }
            """
        m1 = _load_model(m1_def)
        m2 = _load_model(m2_def)
        merged = compose.merge_models(m1, m2, io_map=[("Y", "X")])
        output_names = {o.name for o in merged.graph.output}
        value_info_by_name = {vi.name: vi for vi in merged.graph.value_info}

        assert "Y" not in output_names
        assert "Y" in value_info_by_name
        assert (
            m1.graph.output[0].SerializeToString()
            == value_info_by_name["Y"].SerializeToString()
        )
