# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import io
import os
import shutil
import tarfile
import tempfile

import numpy as np
import pytest

import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


class TestUtilityFunctions:
    def test_extract_model(self) -> None:
        def create_tensor(name):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2])

        A0 = create_tensor("A0")
        A1 = create_tensor("A1")
        B0 = create_tensor("B0")
        B1 = create_tensor("B1")
        B2 = create_tensor("B2")
        C0 = create_tensor("C0")
        C1 = create_tensor("C1")
        D0 = create_tensor("D0")
        L0_0 = helper.make_node("Add", ["A0", "A1"], ["B0"])
        L0_1 = helper.make_node("Sub", ["A0", "A1"], ["B1"])
        L0_2 = helper.make_node("Mul", ["A0", "A1"], ["B2"])
        L1_0 = helper.make_node("Add", ["B0", "B1"], ["C0"])
        L1_1 = helper.make_node("Sub", ["B1", "B2"], ["C1"])
        L2_0 = helper.make_node("Mul", ["C0", "C1"], ["D0"])

        g0 = helper.make_graph(
            [L0_0, L0_1, L0_2, L1_0, L1_1, L2_0], "test", [A0, A1], [D0]
        )
        m0 = helper.make_model(g0, producer_name="test")
        tdir = tempfile.mkdtemp()
        p0 = os.path.join(tdir, "original.onnx")
        onnx.save(m0, p0)

        p1 = os.path.join(tdir, "extracted.onnx")
        input_names = ["B0", "B1", "B2"]
        output_names = ["C0", "C1"]
        onnx.utils.extract_model(p0, p1, input_names, output_names)

        m1 = onnx.load(p1)
        assert m1.producer_name == "onnx.utils.extract_model"
        assert m1.ir_version == m0.ir_version
        assert m1.opset_import == m0.opset_import
        assert len(m1.graph.node) == 2
        assert len(m1.graph.input) == 3
        assert len(m1.graph.output) == 2
        assert m1.graph.input[0] == B0
        assert m1.graph.input[1] == B1
        assert m1.graph.input[2] == B2
        assert m1.graph.output[0] == C0
        assert m1.graph.output[1] == C1
        shutil.rmtree(tdir, ignore_errors=True)

    def test_extract_model_with_only_initializer_output(self) -> None:
        output = helper.make_tensor_value_info("constant", TensorProto.FLOAT, [2])
        constant = helper.make_tensor("constant", TensorProto.FLOAT, [2], [1.0, 2.0])
        unused = helper.make_tensor("unused", TensorProto.FLOAT, [2], [3.0, 4.0])
        model = helper.make_model(
            helper.make_graph([], "constant_output", [], [output], [constant, unused])
        )
        onnx.checker.check_model(model, full_check=True)
        original = model.SerializeToString()
        expected = ReferenceEvaluator(model).run(None, {})
        np.testing.assert_array_equal(expected[0], np.array([1.0, 2.0], np.float32))

        extracted = onnx.utils.Extractor(model).extract_model([], ["constant"])

        assert [tensor.name for tensor in extracted.graph.initializer] == ["constant"]
        assert [value.name for value in extracted.graph.output] == ["constant"]
        assert not extracted.graph.input
        assert not extracted.graph.node
        onnx.checker.check_model(extracted, full_check=True)
        np.testing.assert_array_equal(
            ReferenceEvaluator(extracted).run(None, {})[0], expected[0]
        )
        assert model.SerializeToString() == original

    @pytest.mark.parametrize("infer_shapes", [False, True])
    @pytest.mark.parametrize(
        "output_names", [["constant", "y", "x"], ["y", "constant"], ["y"]]
    )
    def test_extract_model_with_initializer_and_node_outputs(
        self, infer_shapes: bool, output_names: list[str]
    ) -> None:
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])
        output = helper.make_tensor_value_info("constant", TensorProto.FLOAT, [2])
        bias = helper.make_tensor("bias", TensorProto.FLOAT, [2], [1.0, 2.0])
        constant = helper.make_tensor("constant", TensorProto.FLOAT, [2], [3.0, 4.0])
        unused = helper.make_tensor("unused", TensorProto.FLOAT, [2], [5.0, 6.0])
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("Add", ["x", "bias"], ["y"])],
                "mixed_outputs",
                [x],
                [y, output, x],
                [bias, constant, unused],
            )
        )
        onnx.checker.check_model(model, full_check=True)
        original = model.SerializeToString()
        feeds = {"x": np.array([-2.0, 3.0], np.float32)}
        expected = {
            "y": np.array([-1.0, 5.0], np.float32),
            "constant": np.array([3.0, 4.0], np.float32),
            "x": feeds["x"],
        }
        for name, value in zip(
            output_names,
            ReferenceEvaluator(model).run(output_names, feeds),
            strict=True,
        ):
            np.testing.assert_array_equal(value, expected[name])

        with tempfile.TemporaryDirectory() as tdir:
            source = os.path.join(tdir, "original.onnx")
            destination = os.path.join(tdir, "extracted.onnx")
            onnx.save(model, source)
            onnx.utils.extract_model(
                source, destination, ["x"], output_names, infer_shapes=infer_shapes
            )
            extracted = onnx.load(destination)
            assert onnx.load(source).SerializeToString() == original

        expected_initializers = ["bias"]
        if "constant" in output_names:
            expected_initializers.append("constant")
        assert [
            tensor.name for tensor in extracted.graph.initializer
        ] == expected_initializers
        assert [value.name for value in extracted.graph.input] == ["x"]
        assert [value.name for value in extracted.graph.output] == output_names
        assert len(extracted.graph.node) == 1
        assert extracted.graph.node[0] == model.graph.node[0]
        onnx.checker.check_model(extracted, full_check=True)
        for name, value in zip(
            output_names,
            ReferenceEvaluator(extracted).run(None, feeds),
            strict=True,
        ):
            np.testing.assert_array_equal(value, expected[name])
        assert model.SerializeToString() == original

    @pytest.mark.parametrize(
        "large_input", [False, True], ids=["small_input", "large_input"]
    )
    @pytest.mark.parametrize("plant_decoy", [False, True], ids=["no_decoy", "decoy"])
    def test_extract_model_loads_external_data_from_input_directory(
        self, tmp_path, monkeypatch, large_input: bool, plant_decoy: bool
    ) -> None:
        input_dir = tmp_path / "input"
        output_dir = tmp_path / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        input_path = input_dir / "model.onnx"
        output_path = output_dir / "model.onnx"
        expected = np.array([2.0, 3.0], dtype=np.float32)
        graph = helper.make_graph(
            [helper.make_node("Add", ["X", "W"], ["Y"])],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
            [numpy_helper.from_array(expected, "W")],
        )
        onnx.save_model(
            helper.make_model(graph),
            input_path,
            save_as_external_data=True,
            location="weights.bin",
            size_threshold=0,
        )
        if plant_decoy:
            # A file with the same name next to the output must not be read.
            (output_dir / "weights.bin").write_bytes(
                np.array([99.0, 99.0], dtype=np.float32).tobytes()
            )

        if large_input:
            # Take the infer_shapes_path branch used for inputs larger than 2GB.
            original_getsize = os.path.getsize

            def oversized_input(path):
                if os.fspath(path) == os.fspath(input_path):
                    return onnx.checker.MAXIMUM_PROTOBUF + 1
                return original_getsize(path)

            monkeypatch.setattr(os.path, "getsize", oversized_input)

        onnx.utils.extract_model(input_path, output_path, ["X"], ["Y"])

        extracted = onnx.load(output_path)
        np.testing.assert_array_equal(
            numpy_helper.to_array(extracted.graph.initializer[0]), expected
        )

    @staticmethod
    def _save_model_with_sidecar(input_path) -> None:
        graph = helper.make_graph(
            [helper.make_node("Add", ["X", "W"], ["Y"])],
            "test",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
            [numpy_helper.from_array(np.array([2.0, 3.0], dtype=np.float32), "W")],
        )
        onnx.save_model(
            helper.make_model(graph),
            input_path,
            save_as_external_data=True,
            location="weights.bin",
            size_threshold=0,
        )

    @staticmethod
    def _pretend_input_is_oversized(monkeypatch, input_path) -> None:
        # Take the infer_shapes_path branch used for inputs larger than 2GB.
        original_getsize = os.path.getsize

        def oversized_input(path):
            if os.fspath(path) == os.fspath(input_path):
                return onnx.checker.MAXIMUM_PROTOBUF + 1
            return original_getsize(path)

        monkeypatch.setattr(os.path, "getsize", oversized_input)

    @staticmethod
    def _snapshot(directory) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}

    @pytest.mark.parametrize(
        "large_input", [False, True], ids=["small_input", "large_input"]
    )
    def test_extract_model_leaves_only_the_output(
        self, tmp_path, monkeypatch, large_input: bool
    ) -> None:
        input_dir = tmp_path / "input"
        output_dir = tmp_path / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        input_path = input_dir / "model.onnx"
        output_path = output_dir / "extracted.onnx"
        self._save_model_with_sidecar(input_path)
        input_files = self._snapshot(input_dir)
        if large_input:
            self._pretend_input_is_oversized(monkeypatch, input_path)

        onnx.utils.extract_model(input_path, output_path, ["X"], ["Y"])

        # No intermediate inferred model is left behind next to the output.
        assert [p.name for p in output_dir.iterdir()] == ["extracted.onnx"]
        assert self._snapshot(input_dir) == input_files
        extracted = onnx.load(output_path)
        np.testing.assert_array_equal(
            numpy_helper.to_array(extracted.graph.initializer[0]),
            np.array([2.0, 3.0], dtype=np.float32),
        )

    @pytest.mark.parametrize(
        "large_input", [False, True], ids=["small_input", "large_input"]
    )
    @pytest.mark.parametrize(
        "output_exists", [False, True], ids=["new_output", "existing_output"]
    )
    def test_extract_model_failure_leaves_output_path_untouched(
        self, tmp_path, monkeypatch, large_input: bool, output_exists: bool
    ) -> None:
        input_dir = tmp_path / "input"
        output_dir = tmp_path / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        input_path = input_dir / "model.onnx"
        output_path = output_dir / "extracted.onnx"
        self._save_model_with_sidecar(input_path)
        if output_exists:
            output_path.write_bytes(b"previous output")
        input_files = self._snapshot(input_dir)
        output_files = self._snapshot(output_dir)
        if large_input:
            self._pretend_input_is_oversized(monkeypatch, input_path)

        with pytest.raises(ValueError, match="not found"):
            onnx.utils.extract_model(input_path, output_path, ["X"], ["missing"])

        # Neither a partial model at output_path nor a temporary file is left.
        assert self._snapshot(output_dir) == output_files
        assert self._snapshot(input_dir) == input_files

    @pytest.mark.parametrize(
        "large_input", [False, True], ids=["small_input", "large_input"]
    )
    @pytest.mark.parametrize("spelling", ["same", "dotdot", "symlink"])
    def test_extract_model_rejects_output_path_equal_to_input_path(
        self, tmp_path, monkeypatch, large_input: bool, spelling: str
    ) -> None:
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        input_path = input_dir / "model.onnx"
        self._save_model_with_sidecar(input_path)
        if spelling == "same":
            output_path = input_path
        elif spelling == "dotdot":
            output_path = input_dir / ".." / "input" / "model.onnx"
        else:
            output_path = tmp_path / "link.onnx"
            try:
                output_path.symlink_to(input_path)
            except (NotImplementedError, OSError):
                pytest.skip("symlinks are not supported here")
        input_files = self._snapshot(input_dir)
        if large_input:
            self._pretend_input_is_oversized(monkeypatch, input_path)

        with pytest.raises(ValueError, match="shall not refer to the input model"):
            onnx.utils.extract_model(input_path, output_path, ["X"], ["Y"])

        # The input model and its sidecar are untouched.
        assert self._snapshot(input_dir) == input_files

    def test_tar_members_filter_rejects_sibling_prefix_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tdir:
            base = os.path.join(tdir, "model")
            os.mkdir(base)
            tar_path = os.path.join(tdir, "payload.tar")

            with tarfile.open(tar_path, "w") as tar:
                payload = b"outside extraction root"
                info = tarfile.TarInfo("../model_evil/pwned.txt")
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))

            with tarfile.open(tar_path) as tar:  # noqa: SIM117
                with pytest.raises(RuntimeError, match="directory traversal"):
                    onnx.utils._tar_members_filter(tar, base)
