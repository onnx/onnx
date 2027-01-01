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


class TestUtilityFunctions:
    @pytest.mark.skipif(
        os.name == "nt", reason="POSIX directory descriptors are required"
    )
    @pytest.mark.parametrize("large_input", [False, True])
    def test_extract_model_reads_model_from_pinned_directory(
        self, tmp_path, monkeypatch, large_input: bool
    ) -> None:
        model_dir = tmp_path / "model_dir"
        outside = tmp_path / "outside"
        moved = tmp_path / "moved_model_dir"
        model_dir.mkdir()
        outside.mkdir()
        input_path = model_dir / "model.onnx"
        output_path = tmp_path / "extracted.onnx"
        self._save_model_with_sidecar(input_path)
        (outside / "weights.bin").write_bytes(
            np.array([99.0, 99.0], dtype=np.float32).tobytes()
        )
        if large_input:
            self._pretend_input_is_oversized(monkeypatch)

        original_open = os.open
        pinned_outside = False

        def swap_during_pin(path, flags, *args, **kwargs):
            nonlocal pinned_outside
            if os.fspath(path) != os.fspath(model_dir) or pinned_outside:
                return original_open(path, flags, *args, **kwargs)
            model_dir.rename(moved)
            model_dir.symlink_to(outside, target_is_directory=True)
            try:
                fd = original_open(path, flags, *args, **kwargs)
            finally:
                model_dir.unlink()
                moved.rename(model_dir)
            pinned_outside = True
            return fd

        monkeypatch.setattr(os, "open", swap_during_pin)
        with pytest.raises(OSError):
            onnx.utils.extract_model(
                input_path, output_path, ["X"], ["Y"], check_model=False
            )
        assert pinned_outside
        assert not output_path.exists()

    @pytest.mark.skipif(
        os.name == "nt", reason="POSIX directory descriptors are required"
    )
    @pytest.mark.parametrize(
        "large_input,force_copy_fallback",
        [(False, False), (True, False), (True, True)],
    )
    def test_extract_model_uses_pinned_directory_after_swap(
        self, tmp_path, monkeypatch, large_input: bool, force_copy_fallback: bool
    ) -> None:
        model_dir = tmp_path / "model_dir"
        outside = tmp_path / "outside"
        model_dir.mkdir()
        outside.mkdir()
        input_path = model_dir / "model.onnx"
        output_path = tmp_path / "extracted.onnx"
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
        (outside / "weights.bin").write_bytes(
            np.array([99.0, 99.0], dtype=np.float32).tobytes()
        )
        inference_inputs: list[str] = []
        if large_input:
            inference_inputs = self._pretend_input_is_oversized(monkeypatch)

        if force_copy_fallback:
            original_exists = os.path.exists

            def no_descriptor_path(path):
                if os.fspath(path).startswith(("/proc/self/fd/", "/dev/fd/")):
                    return False
                return original_exists(path)

            monkeypatch.setattr(os.path, "exists", no_descriptor_path)

        original_load = onnx.load_external_data_for_model
        swapped = False

        def swap_before_external_read(model, base_dir, _base_dir_fd=None):
            nonlocal swapped
            model_dir.rename(tmp_path / "moved_model_dir")
            model_dir.symlink_to(outside, target_is_directory=True)
            swapped = True
            return original_load(model, base_dir, _base_dir_fd=_base_dir_fd)

        monkeypatch.setattr(
            onnx, "load_external_data_for_model", swap_before_external_read
        )
        onnx.utils.extract_model(
            input_path, output_path, ["X"], ["Y"], check_model=False
        )
        assert len(inference_inputs) == int(large_input)
        if large_input:
            copied = os.path.basename(inference_inputs[0]).startswith(
                ".extract_model_input_"
            )
            assert copied or not force_copy_fallback
        assert swapped
        extracted = onnx.load(output_path)
        np.testing.assert_array_equal(
            numpy_helper.to_array(extracted.graph.initializer[0]), expected
        )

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

        inference_inputs: list[str] = []
        if large_input:
            inference_inputs = self._pretend_input_is_oversized(monkeypatch)

        onnx.utils.extract_model(input_path, output_path, ["X"], ["Y"])
        assert len(inference_inputs) == int(large_input)

        extracted = onnx.load(output_path)
        np.testing.assert_array_equal(
            numpy_helper.to_array(extracted.graph.initializer[0]), expected
        )

    @pytest.mark.skipif(os.name == "nt", reason="Needs directory descriptors")
    @pytest.mark.parametrize("infer_shapes", [False, True])
    def test_extract_model_rejects_directory_replaced_during_check(
        self, tmp_path, monkeypatch, infer_shapes: bool
    ) -> None:
        for name in ("v1", "v2"):
            (tmp_path / name).mkdir()
            self._save_model_with_sidecar(tmp_path / name / "model.onnx")
        link = tmp_path / "current"
        link.symlink_to("v1")
        check_model = onnx.checker.check_model

        def switch_and_check(model, *args, **kwargs):
            link.unlink()
            link.symlink_to("v2")
            check_model(model, *args, **kwargs)

        monkeypatch.setattr(onnx.checker, "check_model", switch_and_check)
        output_path = tmp_path / "extracted.onnx"
        with pytest.raises(ValueError, match="was replaced during extraction"):
            onnx.utils.extract_model(
                link / "model.onnx",
                output_path,
                ["X"],
                ["Y"],
                infer_shapes=infer_shapes,
            )
        assert not output_path.exists()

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
    def _pretend_input_is_oversized(monkeypatch) -> list[str]:
        """Take the branch for inputs larger than 2GB. Returns the inference inputs."""
        monkeypatch.setattr(
            onnx.utils,
            "_get_input_size",
            lambda *_: onnx.checker.MAXIMUM_PROTOBUF + 1,
        )
        inputs: list[str] = []
        infer_shapes_path = onnx.shape_inference.infer_shapes_path

        def record_input(model_path, *args, **kwargs):
            inputs.append(os.fspath(model_path))
            return infer_shapes_path(model_path, *args, **kwargs)

        monkeypatch.setattr(onnx.shape_inference, "infer_shapes_path", record_input)
        return inputs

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
        inference_inputs: list[str] = []
        if large_input:
            inference_inputs = self._pretend_input_is_oversized(monkeypatch)

        onnx.utils.extract_model(input_path, output_path, ["X"], ["Y"])
        assert len(inference_inputs) == int(large_input)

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
        inference_inputs: list[str] = []
        if large_input:
            inference_inputs = self._pretend_input_is_oversized(monkeypatch)

        with pytest.raises(ValueError, match="not found"):
            onnx.utils.extract_model(input_path, output_path, ["X"], ["missing"])
        assert len(inference_inputs) == int(large_input)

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
            self._pretend_input_is_oversized(monkeypatch)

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
