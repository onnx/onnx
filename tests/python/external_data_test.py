# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import gc
import hashlib
import io
import os
import pathlib
import shutil
import subprocess
import sys
import uuid
import warnings
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import onnx
from onnx import (
    ModelProto,
    NodeProto,
    TensorProto,
    checker,
    external_data_helper,
    helper,
    model_container,
    parser,
    shape_inference,
)
from onnx.bin import checker as checker_cli
from onnx.external_data_helper import (
    _ALLOWED_EXTERNAL_DATA_KEYS,
    _MAX_EXTERNAL_DATA_PADDING,
    ExternalDataInfo,
    convert_model_from_external_data,
    convert_model_to_external_data,
    load_external_data_for_model,
    load_external_data_for_tensor,
    remove_external_data_field,
    save_external_data,
    set_external_data,
    write_external_data_tensors,
)
from onnx.numpy_helper import from_array, to_array

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class TestLoadExternalDataBase:
    """Base class for testing external data related behaviors.

    Subclasses should be parameterized with a serialization format.
    """

    serialization_format: str = "protobuf"

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path: Path):
        self.temp_dir = str(tmp_path)
        self.initializer_value = np.arange(6).reshape(3, 2).astype(np.float32) + 512
        self.attribute_value = np.arange(6).reshape(2, 3).astype(np.float32) + 256
        self.model_filename = self.create_test_model()

    def get_temp_model_filename(self) -> str:
        return os.path.join(self.temp_dir, str(uuid.uuid4()) + ".onnx")

    def create_external_data_tensor(
        self, value: list[Any], tensor_name: str, location: str = ""
    ) -> TensorProto:
        tensor = from_array(np.array(value))
        tensor.name = tensor_name
        tensor_filename = location or f"{tensor_name}.bin"
        set_external_data(tensor, location=tensor_filename)

        with open(os.path.join(self.temp_dir, tensor_filename), "wb") as data_file:
            data_file.write(tensor.raw_data)
        tensor.ClearField("raw_data")
        tensor.data_location = onnx.TensorProto.EXTERNAL
        return tensor

    def create_test_model(self, location: str = "") -> str:
        constant_node = onnx.helper.make_node(
            "Constant",
            inputs=[],
            outputs=["values"],
            value=self.create_external_data_tensor(
                self.attribute_value,
                "attribute_value",
            ),
        )

        initializers = [
            self.create_external_data_tensor(
                self.initializer_value,
                "input_value",
                location,
            )
        ]
        inputs = [
            helper.make_tensor_value_info(
                "input_value", onnx.TensorProto.FLOAT, self.initializer_value.shape
            )
        ]

        graph = helper.make_graph(
            [constant_node],
            "test_graph",
            inputs=inputs,
            outputs=[],
            initializer=initializers,
        )
        model = helper.make_model(graph)

        model_filename = os.path.join(self.temp_dir, "model.onnx")
        onnx.save_model(model, model_filename, self.serialization_format)

        return model_filename

    def test_check_model(self) -> None:
        if self.serialization_format != "protobuf":
            pytest.skip(
                "check_model supports protobuf only as binary when provided as a path"
            )
        checker.check_model(self.model_filename)


class TestLoadExternalData(TestLoadExternalDataBase):
    @pytest.fixture(scope="class", params=["protobuf", "textproto"], autouse=True)
    def override_serialization_format(self, request):
        # Override the class' `serialization_format`.
        # This is not idiomatic pytest code which would structure all
        # these dependencies as explicit fixtures rather than setting
        # state on `self`. The code is as it is because it was
        # inherited from an earlier unittest/parameterized setup.
        self.serialization_format = request.param

    def test_load_external_data(self) -> None:
        model = onnx.load_model(self.model_filename, self.serialization_format)
        initializer_tensor = model.graph.initializer[0]
        np.testing.assert_allclose(to_array(initializer_tensor), self.initializer_value)

        attribute_tensor = model.graph.node[0].attribute[0].t
        np.testing.assert_allclose(to_array(attribute_tensor), self.attribute_value)

    def test_load_external_data_for_model(self) -> None:
        model = onnx.load_model(
            self.model_filename, self.serialization_format, load_external_data=False
        )
        load_external_data_for_model(model, self.temp_dir)
        initializer_tensor = model.graph.initializer[0]
        np.testing.assert_allclose(to_array(initializer_tensor), self.initializer_value)

        attribute_tensor = model.graph.node[0].attribute[0].t
        np.testing.assert_allclose(to_array(attribute_tensor), self.attribute_value)

    def test_load_external_data_for_model_reuses_directory_authority(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """All tensors in one model load must use the same pinned base directory."""
        original_context = external_data_helper._ExternalDataContext
        constructed_contexts = []

        class CountingContext:
            def __init__(self, base_dir: str) -> None:
                self._context = original_context(base_dir)
                constructed_contexts.append(self)

            def open(self, location: str, tensor_name: str, read_only: bool) -> int:
                return self._context.open(location, tensor_name, read_only)

        monkeypatch.setattr(
            external_data_helper, "_ExternalDataContext", CountingContext
        )
        model = onnx.load_model(
            self.model_filename, self.serialization_format, load_external_data=False
        )

        load_external_data_for_model(model, self.temp_dir)

        assert len(constructed_contexts) == 1

    @pytest.mark.parametrize("replace_before_open", [True, False])
    def test_load_model_pins_main_model_and_external_data_to_same_directory(
        self, monkeypatch: pytest.MonkeyPatch, replace_before_open: bool
    ) -> None:
        """Replacing a pinned directory must not redirect the model or sidecars."""
        if os.name == "nt" and not replace_before_open:
            pytest.skip("Windows may deny renaming a directory with an open child file")
        original_context = onnx._ExternalDataContext
        base_path = pathlib.Path(self.temp_dir)
        original_path = base_path.with_name(f"{base_path.name}-original")
        replaced = False

        class ReplacingContext:
            def __init__(self, base_dir: str) -> None:
                self._context = original_context(base_dir)

            def open_model_file(self, location: str) -> int:
                nonlocal replaced
                fd = None
                try:
                    if not replace_before_open:
                        fd = self._context.open_model_file(location)
                    base_path.rename(original_path)
                    replaced = True
                    base_path.mkdir()
                    (base_path / "input_value.bin").write_bytes(
                        bytes(self_initializer_nbytes)
                    )
                    (base_path / "attribute_value.bin").write_bytes(
                        bytes(self_attribute_nbytes)
                    )
                    if fd is None:
                        fd = self._context.open_model_file(location)
                except BaseException:
                    if fd is not None:
                        os.close(fd)
                    raise
                else:
                    return fd

            def open(self, location: str, tensor_name: str, read_only: bool) -> int:
                return self._context.open(location, tensor_name, read_only)

        self_initializer_nbytes = self.initializer_value.nbytes
        self_attribute_nbytes = self.attribute_value.nbytes
        monkeypatch.setattr(onnx, "_ExternalDataContext", ReplacingContext)
        try:
            model = onnx.load_model(self.model_filename, self.serialization_format)
        finally:
            if replaced:
                shutil.rmtree(base_path)
                original_path.rename(base_path)

        np.testing.assert_allclose(
            to_array(model.graph.initializer[0]), self.initializer_value
        )
        np.testing.assert_allclose(
            to_array(model.graph.node[0].attribute[0].t), self.attribute_value
        )

    def test_save_external_data(self) -> None:
        model = onnx.load_model(self.model_filename, self.serialization_format)

        temp_dir = os.path.join(self.temp_dir, "save_copy")
        os.mkdir(temp_dir)
        new_model_filename = os.path.join(temp_dir, "model.onnx")
        onnx.save_model(model, new_model_filename, self.serialization_format)

        new_model = onnx.load_model(new_model_filename, self.serialization_format)
        initializer_tensor = new_model.graph.initializer[0]
        np.testing.assert_allclose(to_array(initializer_tensor), self.initializer_value)

        attribute_tensor = new_model.graph.node[0].attribute[0].t
        np.testing.assert_allclose(to_array(attribute_tensor), self.attribute_value)

    def test_named_model_file_object_rejects_replaced_parent(self) -> None:
        """A named file handle must not load sidecars from a replacement directory."""
        replacement_path = pathlib.Path(self.temp_dir) / "replacement"
        replacement_path.mkdir()
        replacement_model = replacement_path / "model.onnx"
        shutil.copyfile(self.model_filename, replacement_model)
        (replacement_path / "input_value.bin").write_bytes(
            bytes(self.initializer_value.nbytes)
        )
        (replacement_path / "attribute_value.bin").write_bytes(
            bytes(self.attribute_value.nbytes)
        )

        class StaleNamedFile:
            def __init__(self, model_file) -> None:
                self._model_file = model_file
                self.name = str(replacement_model)

            def read(self):
                return self._model_file.read()

            def fileno(self) -> int:
                return self._model_file.fileno()

        with (
            open(self.model_filename, "rb") as model_file,
            pytest.raises(ValueError, match="does not belong"),
        ):
            onnx.load_model(StaleNamedFile(model_file), self.serialization_format)

    def test_named_model_file_object_loads_external_data(self) -> None:
        """A named file handle and its verified parent still support sidecars."""
        with open(self.model_filename, "rb") as model_file:
            model = onnx.load_model(model_file, self.serialization_format)
        np.testing.assert_allclose(
            to_array(model.graph.initializer[0]), self.initializer_value
        )


class TestLoadExternalDataSingleFile(TestLoadExternalDataBase):
    @pytest.fixture(scope="class", params=["protobuf", "textproto"], autouse=True)
    def override_serialization_format(self, request):
        # Override the class' `serialization_format`.
        # This is not idiomatic pytest code which would structure all
        # these dependencies as explicit fixtures rather than setting
        # state on `self`. The code is as it is because it was
        # inherited from an earlier unittest/parameterized setup.
        self.serialization_format = request.param

    def create_external_data_tensors(
        self, tensors_data: list[tuple[list[Any], Any]]
    ) -> list[TensorProto]:
        tensor_filename = "tensors.bin"
        tensors = []

        with open(os.path.join(self.temp_dir, tensor_filename), "ab") as data_file:
            for value, tensor_name in tensors_data:
                tensor = from_array(np.array(value))
                offset = data_file.tell()
                if offset % 4096 != 0:
                    data_file.write(b"\0" * (4096 - offset % 4096))
                    offset = offset + 4096 - offset % 4096

                data_file.write(tensor.raw_data)
                set_external_data(
                    tensor,
                    location=tensor_filename,
                    offset=offset,
                    length=data_file.tell() - offset,
                )
                tensor.name = tensor_name
                tensor.ClearField("raw_data")
                tensor.data_location = onnx.TensorProto.EXTERNAL
                tensors.append(tensor)

        return tensors

    def test_load_external_single_file_data(self) -> None:
        model = onnx.load_model(self.model_filename, self.serialization_format)

        initializer_tensor = model.graph.initializer[0]
        np.testing.assert_allclose(to_array(initializer_tensor), self.initializer_value)

        attribute_tensor = model.graph.node[0].attribute[0].t
        np.testing.assert_allclose(to_array(attribute_tensor), self.attribute_value)

    def test_save_external_single_file_data(self) -> None:
        model = onnx.load_model(self.model_filename, self.serialization_format)

        temp_dir = os.path.join(self.temp_dir, "save_copy")
        os.mkdir(temp_dir)
        new_model_filename = os.path.join(temp_dir, "model.onnx")
        onnx.save_model(model, new_model_filename, self.serialization_format)

        new_model = onnx.load_model(new_model_filename, self.serialization_format)
        initializer_tensor = new_model.graph.initializer[0]
        np.testing.assert_allclose(to_array(initializer_tensor), self.initializer_value)

        attribute_tensor = new_model.graph.node[0].attribute[0].t
        np.testing.assert_allclose(to_array(attribute_tensor), self.attribute_value)

    @pytest.mark.parametrize("use_absolute_path", (True, False))
    def test_save_external_invalid_single_file_data_and_check(
        self, use_absolute_path: bool
    ) -> None:
        model = onnx.load_model(self.model_filename, self.serialization_format)

        model_dir = os.path.join(self.temp_dir, "save_copy")
        os.mkdir(model_dir)

        traversal_external_data_dir = os.path.join(
            self.temp_dir, "invalid_external_data"
        )
        os.mkdir(traversal_external_data_dir)

        if use_absolute_path:
            traversal_external_data_location = os.path.join(
                traversal_external_data_dir, "tensors.bin"
            )
        else:
            traversal_external_data_location = "../invalid_external_data/tensors.bin"

        external_data_dir = os.path.join(self.temp_dir, "external_data")
        os.mkdir(external_data_dir)
        new_model_filepath = os.path.join(model_dir, "model.onnx")

        def convert_model_to_external_data_no_check(model: ModelProto, location: str):
            for tensor in model.graph.initializer:
                if tensor.HasField("raw_data"):
                    set_external_data(tensor, location)

        convert_model_to_external_data_no_check(
            model,
            location=traversal_external_data_location,
        )

        with pytest.raises(onnx.checker.ValidationError):
            onnx.save_model(model, new_model_filepath, self.serialization_format)


@pytest.mark.parametrize("serialization_format", ["protobuf", "textproto"])
class TestSaveAllTensorsAsExternalData:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path, serialization_format: str):
        self.serialization_format = serialization_format
        self.temp_dir: str = str(tmp_path)
        self.initializer_value = np.arange(6).reshape(3, 2).astype(np.float32) + 512
        self.attribute_value = np.arange(6).reshape(2, 3).astype(np.float32) + 256
        self.model = self.create_test_model_proto()

    def get_temp_model_filename(self):
        return os.path.join(self.temp_dir, str(uuid.uuid4()) + ".onnx")

    def create_data_tensors(
        self, tensors_data: list[tuple[list[Any], Any]]
    ) -> list[TensorProto]:
        tensors = []
        for value, tensor_name in tensors_data:
            tensor = from_array(np.array(value))
            tensor.name = tensor_name
            tensors.append(tensor)

        return tensors

    def create_test_model_proto(self) -> ModelProto:
        tensors = self.create_data_tensors(
            [
                (self.attribute_value, "attribute_value"),
                (self.initializer_value, "input_value"),
            ]
        )

        constant_node = onnx.helper.make_node(
            "Constant", inputs=[], outputs=["values"], value=tensors[0]
        )

        inputs = [
            helper.make_tensor_value_info(
                "input_value", onnx.TensorProto.FLOAT, self.initializer_value.shape
            )
        ]

        graph = helper.make_graph(
            [constant_node],
            "test_graph",
            inputs=inputs,
            outputs=[],
            initializer=[tensors[1]],
        )
        return helper.make_model(graph)

    def test_check_model(self) -> None:
        if self.serialization_format != "protobuf":
            pytest.skip("check_model supports protobuf only when provided as a path")
        checker.check_model(self.model)

    def test_convert_model_to_external_data_with_size_threshold(self) -> None:
        model_file_path = self.get_temp_model_filename()

        convert_model_to_external_data(self.model, size_threshold=1024)
        onnx.save_model(self.model, model_file_path, self.serialization_format)

        model = onnx.load_model(model_file_path, self.serialization_format)
        initializer_tensor = model.graph.initializer[0]
        assert not initializer_tensor.HasField("data_location")

    def test_convert_model_to_external_data_without_size_threshold(self) -> None:
        model_file_path = self.get_temp_model_filename()
        convert_model_to_external_data(self.model, size_threshold=0)
        onnx.save_model(self.model, model_file_path, self.serialization_format)

        model = onnx.load_model(model_file_path, self.serialization_format)
        initializer_tensor = model.graph.initializer[0]
        assert initializer_tensor.HasField("data_location")
        np.testing.assert_allclose(to_array(initializer_tensor), self.initializer_value)

    def test_convert_model_to_external_data_from_one_file_with_location(self) -> None:
        model_file_path = self.get_temp_model_filename()
        external_data_file = str(uuid.uuid4())

        convert_model_to_external_data(
            self.model,
            size_threshold=0,
            all_tensors_to_one_file=True,
            location=external_data_file,
        )
        onnx.save_model(self.model, model_file_path, self.serialization_format)

        assert os.path.isfile(os.path.join(self.temp_dir, external_data_file))

        model = onnx.load_model(model_file_path, self.serialization_format)

        # test convert model from external data
        convert_model_from_external_data(model)
        model_file_path = self.get_temp_model_filename()
        onnx.save_model(model, model_file_path, self.serialization_format)
        model = onnx.load_model(model_file_path, self.serialization_format)
        initializer_tensor = model.graph.initializer[0]
        assert not len(initializer_tensor.external_data)
        assert initializer_tensor.data_location == TensorProto.DEFAULT
        np.testing.assert_allclose(to_array(initializer_tensor), self.initializer_value)

        attribute_tensor = model.graph.node[0].attribute[0].t
        assert not len(attribute_tensor.external_data)
        assert attribute_tensor.data_location == TensorProto.DEFAULT
        np.testing.assert_allclose(to_array(attribute_tensor), self.attribute_value)

    def test_convert_model_to_external_data_from_one_file_without_location_uses_model_name(
        self,
    ) -> None:
        model_file_path = self.get_temp_model_filename()

        convert_model_to_external_data(
            self.model, size_threshold=0, all_tensors_to_one_file=True
        )
        onnx.save_model(self.model, model_file_path, self.serialization_format)

        assert os.path.isfile(model_file_path)
        assert os.path.isfile(os.path.join(self.temp_dir, model_file_path))

    def test_convert_model_to_external_data_one_file_per_tensor_without_attribute(
        self,
    ) -> None:
        model_file_path = self.get_temp_model_filename()

        convert_model_to_external_data(
            self.model,
            size_threshold=0,
            all_tensors_to_one_file=False,
            convert_attribute=False,
        )
        onnx.save_model(self.model, model_file_path, self.serialization_format)

        assert os.path.isfile(model_file_path)
        assert os.path.isfile(os.path.join(self.temp_dir, "input_value"))
        assert not os.path.isfile(os.path.join(self.temp_dir, "attribute_value"))

    def test_convert_model_to_external_data_one_file_per_tensor_with_attribute(
        self,
    ) -> None:
        model_file_path = self.get_temp_model_filename()

        convert_model_to_external_data(
            self.model,
            size_threshold=0,
            all_tensors_to_one_file=False,
            convert_attribute=True,
        )
        onnx.save_model(self.model, model_file_path, self.serialization_format)

        assert os.path.isfile(model_file_path)
        assert os.path.isfile(os.path.join(self.temp_dir, "input_value"))
        assert os.path.isfile(os.path.join(self.temp_dir, "attribute_value"))

    def test_convert_model_to_external_data_does_not_convert_attribute_values(
        self,
    ) -> None:
        model_file_path = self.get_temp_model_filename()

        convert_model_to_external_data(
            self.model,
            size_threshold=0,
            convert_attribute=False,
            all_tensors_to_one_file=False,
        )
        onnx.save_model(self.model, model_file_path, self.serialization_format)

        assert os.path.isfile(os.path.join(self.temp_dir, "input_value"))
        assert not os.path.isfile(os.path.join(self.temp_dir, "attribute_value"))

        model = onnx.load_model(model_file_path, self.serialization_format)
        initializer_tensor = model.graph.initializer[0]
        assert initializer_tensor.HasField("data_location")

        attribute_tensor = model.graph.node[0].attribute[0].t
        assert not attribute_tensor.HasField("data_location")

    def test_convert_model_to_external_data_converts_attribute_values(self) -> None:
        model_file_path = self.get_temp_model_filename()

        convert_model_to_external_data(
            self.model, size_threshold=0, convert_attribute=True
        )
        onnx.save_model(self.model, model_file_path, self.serialization_format)

        model = onnx.load_model(model_file_path, self.serialization_format)

        initializer_tensor = model.graph.initializer[0]
        np.testing.assert_allclose(to_array(initializer_tensor), self.initializer_value)
        assert initializer_tensor.HasField("data_location")

        attribute_tensor = model.graph.node[0].attribute[0].t
        np.testing.assert_allclose(to_array(attribute_tensor), self.attribute_value)
        assert attribute_tensor.HasField("data_location")

    def test_save_model_does_not_convert_to_external_data_and_saves_the_model(
        self,
    ) -> None:
        model_file_path = self.get_temp_model_filename()
        onnx.save_model(
            self.model,
            model_file_path,
            self.serialization_format,
            save_as_external_data=False,
        )
        assert os.path.isfile(model_file_path)

        model = onnx.load_model(model_file_path, self.serialization_format)
        initializer_tensor = model.graph.initializer[0]
        assert not initializer_tensor.HasField("data_location")

        attribute_tensor = model.graph.node[0].attribute[0].t
        assert not attribute_tensor.HasField("data_location")

    def test_save_model_does_convert_and_saves_the_model(self) -> None:
        model_file_path = self.get_temp_model_filename()
        onnx.save_model(
            self.model,
            model_file_path,
            self.serialization_format,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=None,
            size_threshold=0,
            convert_attribute=False,
        )

        model = onnx.load_model(model_file_path, self.serialization_format)

        initializer_tensor = model.graph.initializer[0]
        assert initializer_tensor.HasField("data_location")
        np.testing.assert_allclose(to_array(initializer_tensor), self.initializer_value)

        attribute_tensor = model.graph.node[0].attribute[0].t
        assert not attribute_tensor.HasField("data_location")
        np.testing.assert_allclose(to_array(attribute_tensor), self.attribute_value)

    def test_save_model_without_loading_external_data(self) -> None:
        model_file_path = self.get_temp_model_filename()
        onnx.save_model(
            self.model,
            model_file_path,
            self.serialization_format,
            save_as_external_data=True,
            location=None,
            size_threshold=0,
            convert_attribute=False,
        )
        # Save without load_external_data
        model = onnx.load_model(
            model_file_path, self.serialization_format, load_external_data=False
        )
        onnx.save_model(
            model,
            model_file_path,
            self.serialization_format,
            save_as_external_data=True,
            location=None,
            size_threshold=0,
            convert_attribute=False,
        )
        # Load the saved model again; Only works if the saved path is under the same directory
        model = onnx.load_model(model_file_path, self.serialization_format)

        initializer_tensor = model.graph.initializer[0]
        assert initializer_tensor.HasField("data_location")
        np.testing.assert_allclose(to_array(initializer_tensor), self.initializer_value)

        attribute_tensor = model.graph.node[0].attribute[0].t
        assert not attribute_tensor.HasField("data_location")
        np.testing.assert_allclose(to_array(attribute_tensor), self.attribute_value)

    def test_save_model_with_existing_raw_data_should_override(self) -> None:
        model_file_path = self.get_temp_model_filename()
        original_raw_data = self.model.graph.initializer[0].raw_data
        onnx.save_model(
            self.model,
            model_file_path,
            self.serialization_format,
            save_as_external_data=True,
            size_threshold=0,
        )
        assert os.path.isfile(model_file_path)

        model = onnx.load_model(
            model_file_path, self.serialization_format, load_external_data=False
        )
        initializer_tensor = model.graph.initializer[0]
        initializer_tensor.raw_data = b"dummpy_raw_data"
        # If raw_data and external tensor exist at the same time, override existing raw_data
        load_external_data_for_tensor(initializer_tensor, self.temp_dir)
        assert initializer_tensor.raw_data == original_raw_data


@pytest.mark.parametrize("serialization_format", ["protobuf", "textproto"])
class TestExternalDataToArray:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path, serialization_format: str) -> None:
        self.serialization_format = serialization_format
        self.temp_dir = str(tmp_path)
        self._model_file_path: str = os.path.join(self.temp_dir, "model.onnx")
        self.large_data = np.random.rand(10, 60, 100).astype(np.float32)
        self.small_data = (200, 300)
        self.model = self.create_test_model()

    @property
    def model_file_path(self):
        return self._model_file_path

    def create_test_model(self) -> ModelProto:
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, self.large_data.shape)
        input_init = helper.make_tensor(
            name="X",
            data_type=TensorProto.FLOAT,
            dims=self.large_data.shape,
            vals=onnx.numpy_helper.tobytes_little_endian(self.large_data),
            raw=True,
        )

        shape_data = np.array(self.small_data, np.int64)
        shape_init = helper.make_tensor(
            name="Shape",
            data_type=TensorProto.INT64,
            dims=shape_data.shape,
            vals=onnx.numpy_helper.tobytes_little_endian(shape_data),
            raw=True,
        )
        C = helper.make_tensor_value_info("C", TensorProto.INT64, self.small_data)

        reshape = onnx.helper.make_node(
            "Reshape",
            inputs=["X", "Shape"],
            outputs=["Y"],
        )
        cast = onnx.helper.make_node(
            "Cast", inputs=["Y"], outputs=["C"], to=TensorProto.INT64
        )

        graph_def = helper.make_graph(
            [reshape, cast],
            "test-model",
            [X],
            [C],
            initializer=[input_init, shape_init],
        )
        return helper.make_model(graph_def, producer_name="onnx-example")

    def test_check_model(self) -> None:
        if self.serialization_format != "protobuf":
            pytest.skip("check_model supports protobuf only when provided as a path")

        checker.check_model(self.model)

    def test_reshape_inference_with_external_data_fail(self) -> None:
        onnx.save_model(
            self.model,
            self.model_file_path,
            self.serialization_format,
            save_as_external_data=True,
            all_tensors_to_one_file=False,
            size_threshold=0,
        )
        model_without_external_data = onnx.load(
            self.model_file_path, self.serialization_format, load_external_data=False
        )
        # Shape inference of Reshape uses ParseData
        # ParseData cannot handle external data and should throw the error as follows:
        # Cannot parse data from external tensors. Please load external data into raw data for tensor: Shape
        with pytest.raises(shape_inference.InferenceError):
            shape_inference.infer_shapes(
                model_without_external_data,
                strict_mode=True,
            )

    def test_to_array_with_external_data(self) -> None:
        onnx.save_model(
            self.model,
            self.model_file_path,
            self.serialization_format,
            save_as_external_data=True,
            all_tensors_to_one_file=False,
            size_threshold=0,
        )
        # raw_data of external tensor is not loaded
        model = onnx.load(
            self.model_file_path, self.serialization_format, load_external_data=False
        )
        # Specify self.temp_dir to load external tensor
        loaded_large_data = to_array(model.graph.initializer[0], self.temp_dir)
        np.testing.assert_allclose(loaded_large_data, self.large_data)

    def test_to_array_does_not_mutate_external_tensor(self) -> None:
        # to_array() must not leave the tensor in a state that mixes stale
        # external_data metadata with a populated raw_data field, otherwise
        # a subsequent save tries to rewrite (rather than append to) the
        # existing external data file.
        onnx.save_model(
            self.model,
            self.model_file_path,
            self.serialization_format,
            save_as_external_data=True,
            all_tensors_to_one_file=False,
            size_threshold=0,
        )
        model = onnx.load(
            self.model_file_path, self.serialization_format, load_external_data=False
        )
        initializer_tensor = model.graph.initializer[0]
        assert initializer_tensor.data_location == TensorProto.EXTERNAL
        assert not initializer_tensor.HasField("raw_data")

        to_array(initializer_tensor, self.temp_dir)

        assert initializer_tensor.data_location == TensorProto.EXTERNAL
        assert not initializer_tensor.HasField("raw_data")

        # Saving the model again, in the same directory as the original
        # external data file, must not fail.
        resaved_model_path = os.path.join(self.temp_dir, "resaved.onnx")
        onnx.save_model(model, resaved_model_path, self.serialization_format)

        reloaded_model = onnx.load(resaved_model_path, self.serialization_format)
        np.testing.assert_allclose(
            to_array(reloaded_model.graph.initializer[0], self.temp_dir),
            self.large_data,
        )

    def test_save_model_with_external_data_multiple_times(self) -> None:
        # Test onnx.save should respectively handle typical tensor and external tensor properly
        # 1st save: save two tensors which have raw_data
        # Only w_large will be stored as external tensors since it's larger than 1024
        onnx.save_model(
            self.model,
            self.model_file_path,
            self.serialization_format,
            save_as_external_data=True,
            all_tensors_to_one_file=False,
            location=None,
            size_threshold=1024,
            convert_attribute=True,
        )
        model_without_loading_external = onnx.load(
            self.model_file_path, self.serialization_format, load_external_data=False
        )
        large_input_tensor = model_without_loading_external.graph.initializer[0]
        assert large_input_tensor.HasField("data_location")
        np.testing.assert_allclose(
            to_array(large_input_tensor, self.temp_dir), self.large_data
        )

        small_shape_tensor = model_without_loading_external.graph.initializer[1]
        assert not small_shape_tensor.HasField("data_location")
        np.testing.assert_allclose(to_array(small_shape_tensor), self.small_data)

        # 2nd save: one tensor has raw_data (small); one external tensor (large)
        # Save them both as external tensors this time
        onnx.save_model(
            model_without_loading_external,
            self.model_file_path,
            self.serialization_format,
            save_as_external_data=True,
            all_tensors_to_one_file=False,
            location=None,
            size_threshold=0,
            convert_attribute=True,
        )

        model_without_loading_external = onnx.load(
            self.model_file_path, self.serialization_format, load_external_data=False
        )
        large_input_tensor = model_without_loading_external.graph.initializer[0]
        assert large_input_tensor.HasField("data_location")
        np.testing.assert_allclose(
            to_array(large_input_tensor, self.temp_dir), self.large_data
        )

        small_shape_tensor = model_without_loading_external.graph.initializer[1]
        assert small_shape_tensor.HasField("data_location")
        np.testing.assert_allclose(
            to_array(small_shape_tensor, self.temp_dir), self.small_data
        )


class TestNotAllowToLoadExternalDataOutsideModelDirectory(TestLoadExternalDataBase):
    """Essential test to check that onnx (validate) C++ code will not allow to load external_data outside the model
    directory.
    """

    def create_external_data_tensor(
        self, value: list[Any], tensor_name: str, location: str = ""
    ) -> TensorProto:
        tensor = from_array(np.array(value))
        tensor.name = tensor_name
        tensor_filename = location or f"{tensor_name}.bin"

        set_external_data(tensor, location=tensor_filename)

        tensor.ClearField("raw_data")
        tensor.data_location = onnx.TensorProto.EXTERNAL
        return tensor

    def test_check_model(self) -> None:
        """We only test the model validation as onnxruntime uses this to load the model."""
        self.model_filename = self.create_test_model("../../file.bin")
        with pytest.raises(onnx.checker.ValidationError):
            checker.check_model(self.model_filename)

    def test_check_model_relative(self) -> None:
        """More relative path test."""
        self.model_filename = self.create_test_model("../test/../file.bin")
        with pytest.raises(onnx.checker.ValidationError):
            checker.check_model(self.model_filename)

    def test_check_model_absolute(self) -> None:
        """ONNX checker disallows using absolute path as location in external tensor."""
        self.model_filename = self.create_test_model("//file.bin")
        with pytest.raises(onnx.checker.ValidationError):
            checker.check_model(self.model_filename)


@pytest.mark.skipif(os.name != "nt", reason="Skip Windows test")
class TestNotAllowToLoadExternalDataOutsideModelDirectoryOnWindows(
    TestNotAllowToLoadExternalDataOutsideModelDirectory
):
    """Essential test to check that onnx (validate) C++ code will not allow to load external_data outside the model
    directory.
    """

    def test_check_model(self) -> None:
        """We only test the model validation as onnxruntime uses this to load the model."""
        self.model_filename = self.create_test_model("..\\..\\file.bin")
        with pytest.raises(onnx.checker.ValidationError):
            checker.check_model(self.model_filename)

    def test_check_model_relative(self) -> None:
        """More relative path test."""
        self.model_filename = self.create_test_model("..\\test\\..\\file.bin")
        with pytest.raises(onnx.checker.ValidationError):
            checker.check_model(self.model_filename)

    def test_check_model_absolute(self) -> None:
        """ONNX checker disallows using absolute path as location in external tensor."""
        self.model_filename = self.create_test_model("C:/file.bin")
        with pytest.raises(onnx.checker.ValidationError):
            checker.check_model(self.model_filename)


class TestCheckExternalDataBounds:
    """check_model validates offset and length against the external data file the
    same way onnx.load does, and that the data fits the tensor's shape and type.
    """

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path: Path) -> None:
        self.temp_dir = str(tmp_path)
        self.value = np.arange(6, dtype=np.float32)  # 24 bytes

    def create_test_model(self, external_data: dict[str, str], data: bytes) -> str:
        with open(os.path.join(self.temp_dir, "data.bin"), "wb") as data_file:
            data_file.write(data)
        tensor = from_array(self.value, "weight")
        tensor.ClearField("raw_data")
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in {"location": "data.bin", **external_data}.items():
            entry = tensor.external_data.add()
            entry.key = key
            entry.value = value
        graph = helper.make_graph(
            [helper.make_node("Identity", ["weight"], ["y"])],
            "test_graph",
            inputs=[],
            outputs=[
                helper.make_tensor_value_info("y", TensorProto.FLOAT, self.value.shape)
            ],
            initializer=[tensor],
        )
        model_filename = os.path.join(self.temp_dir, "model.onnx")
        with open(model_filename, "wb") as model_file:
            model_file.write(helper.make_model(graph).SerializeToString())
        return model_filename

    @pytest.mark.parametrize("offset", [0, 8])
    @pytest.mark.parametrize("payload_size", [15, 16])
    def test_check_model_segment(self, offset: int, payload_size: int) -> None:
        model_filename = self.create_test_model(
            {"offset": str(offset)}, bytes(offset + payload_size)
        )
        model = onnx.load(model_filename, load_external_data=False)
        model.graph.initializer[0].segment.begin = 1
        model.graph.initializer[0].segment.end = 5
        with open(model_filename, "wb") as model_file:
            model_file.write(model.SerializeToString())

        segment_size = 4 * self.value.dtype.itemsize
        if payload_size == segment_size:
            checker.check_model(model_filename)
        else:
            with pytest.raises(checker.ValidationError, match="too small"):
                checker.check_model(model_filename)

    def test_check_model_empty_segment(self) -> None:
        model_filename = self.create_test_model({}, b"")
        model = onnx.load(model_filename, load_external_data=False)
        segment = model.graph.initializer[0].segment
        segment.begin = segment.end = self.value.size
        with open(model_filename, "wb") as model_file:
            model_file.write(model.SerializeToString())
        checker.check_model(model_filename)

    @pytest.mark.parametrize(
        ("external_data", "prefix", "suffix"),
        [
            ({}, b"", b""),
            ({"offset": "8", "length": "24"}, b"\x00" * 8, b"\x00" * 8),
            ({"offset": "8"}, b"\x00" * 8, b""),
            # Data beyond what the shape needs is allowed, as for raw_data.
            ({}, b"", b"\x00" * 8),
        ],
        ids=["whole_file", "offset_and_length", "offset_to_end", "trailing_data"],
    )
    def test_check_model_valid(
        self, external_data: dict[str, str], prefix: bytes, suffix: bytes
    ) -> None:
        model_filename = self.create_test_model(
            external_data, prefix + self.value.tobytes() + suffix
        )
        checker.check_model(model_filename)
        onnx.load(model_filename)

    @pytest.mark.parametrize(
        "suffix_size", [0, 23, 24, 31, 32, 33, 65503, 65504, 65505]
    )
    def test_checksum_covers_whole_file(self, suffix_size: int) -> None:
        prefix = b"prefix!!"
        suffix = bytes(suffix_size)
        data = prefix + self.value.tobytes() + suffix
        checksum = hashlib.sha1(data, usedforsecurity=False).hexdigest().upper()
        model_filename = self.create_test_model(
            {
                "offset": str(len(prefix)),
                "length": str(self.value.nbytes),
                "checksum": checksum,
            },
            data,
        )

        checker.check_model(model_filename)
        loaded = onnx.load(model_filename)
        np.testing.assert_array_equal(to_array(loaded.graph.initializer[0]), self.value)

    def test_checksum_mismatch_rejected_by_checker_warned_by_loader(self) -> None:
        model_filename = self.create_test_model(
            {"checksum": "0" * 40}, self.value.tobytes()
        )

        # Metadata-only checking must retain its no-file-access behavior.
        checker.check_model(model_filename, check_external_data_files=False)
        with pytest.raises(checker.ValidationError) as excinfo:
            checker.check_model(model_filename)
        assert excinfo.value.code == "external-data-checksum-mismatch"

        # Loaders ignored checksums before, so a mismatch only warns.
        with pytest.warns(UserWarning, match="checksum mismatch"):
            loaded = onnx.load(model_filename)
        np.testing.assert_array_equal(to_array(loaded.graph.initializer[0]), self.value)

    def test_checksum_digest_is_cached_per_location(self) -> None:
        data = self.value.tobytes()
        data_path = os.path.join(self.temp_dir, "data.bin")
        with open(data_path, "wb") as data_file:
            data_file.write(data)
        checksum = hashlib.sha1(data, usedforsecurity=False).hexdigest()
        context = onnx.external_data_helper._ExternalDataContext(self.temp_dir)

        def verify() -> None:
            fd = context.open("data.bin", "weight", True)
            try:
                context.verify_checksum(fd, "data.bin", "weight", checksum)
            finally:
                os.close(fd)

        verify()
        # Same size and modification time: the cached digest is reused, so
        # tensors sharing one file hash it once.
        stat = os.stat(data_path)
        with open(data_path, "r+b") as data_file:
            data_file.write(b"\xff")
        os.utime(data_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        verify()
        # A size change invalidates the cached digest.
        with open(data_path, "ab") as data_file:
            data_file.write(b"\0")
        with pytest.raises(checker.ValidationError) as excinfo:
            verify()
        assert excinfo.value.code == "external-data-checksum-mismatch"

    def test_empty_file_checksum(self) -> None:
        data_path = os.path.join(self.temp_dir, "empty.bin")
        with open(data_path, "wb"):
            pass
        tensor = TensorProto(
            name="empty",
            data_type=TensorProto.UINT8,
            dims=[0],
            data_location=TensorProto.EXTERNAL,
        )
        tensor.external_data.add(key="location", value="empty.bin")
        tensor.external_data.add(
            key="checksum",
            value=hashlib.sha1(b"", usedforsecurity=False).hexdigest(),
        )

        load_external_data_for_tensor(tensor, self.temp_dir)
        assert tensor.raw_data == b""

    @pytest.mark.parametrize("check_files", [False, True])
    def test_malformed_checksum_is_invalid_metadata(self, check_files: bool) -> None:
        model_filename = self.create_test_model(
            {"checksum": "sha1:not-a-digest"}, self.value.tobytes()
        )

        with pytest.raises(checker.ValidationError) as excinfo:
            checker.check_model(model_filename, check_external_data_files=check_files)
        assert excinfo.value.code == "external-data-entry-invalid"

    def test_malformed_checksum_warned_by_loader(self) -> None:
        model_filename = self.create_test_model(
            {"checksum": "sha1:not-a-digest"}, self.value.tobytes()
        )

        with pytest.warns(UserWarning, match="40-character hexadecimal SHA1"):
            loaded = onnx.load(model_filename)
        np.testing.assert_array_equal(to_array(loaded.graph.initializer[0]), self.value)

    def test_check_model_inspects_every_location(self) -> None:
        model_filename = self.create_test_model({}, self.value.tobytes())
        model = onnx.load(model_filename, load_external_data=False)
        external_data = model.graph.initializer[0].external_data
        # The last location describes the data, but earlier ones are still checked.
        entries = [("location", "missing.bin")] + [
            (entry.key, entry.value) for entry in external_data
        ]
        del external_data[:]
        for key, value in entries:
            external_data.add(key=key, value=value)
        with open(model_filename, "wb") as model_file:
            model_file.write(model.SerializeToString())

        with pytest.raises(checker.ValidationError) as excinfo:
            checker.check_model(model_filename)
        assert excinfo.value.code == "external-data-file-missing"

    def test_check_model_in_memory_does_not_resolve_against_cwd(self) -> None:
        model_filename = self.create_test_model({}, self.value.tobytes())
        model = onnx.load(model_filename, load_external_data=False)
        with pytest.raises(
            checker.ValidationError, match="not checked from a file path"
        ):
            checker.check_model(model)

    def test_check_model_in_memory_hash_dotdot_location_still_rejected(self) -> None:
        # '#unused/../data.bin' normalizes to 'data.bin', so it refers to a
        # file even though the raw location starts with '#'.
        model_filename = self.create_test_model(
            {"location": "#unused/../data.bin"}, self.value.tobytes()
        )
        model = onnx.load(model_filename, load_external_data=False)
        with pytest.raises(
            checker.ValidationError, match="not checked from a file path"
        ):
            checker.check_model(model)

    def test_check_model_bare_filename_still_resolves_against_cwd(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model_filename = self.create_test_model({}, self.value.tobytes())
        monkeypatch.chdir(self.temp_dir)
        checker.check_model(os.path.basename(model_filename))

    @pytest.mark.parametrize(
        ("external_data", "data_size", "match"),
        [
            ({"offset": "abc"}, 24, "must be a non-negative integer"),
            ({"offset": "-1"}, 24, "must be a non-negative integer"),
            ({"offset": ""}, 24, "must be a non-negative integer"),
            ({"length": "1.5"}, 24, "must be a non-negative integer"),
            ({"length": "99999999999999999999"}, 24, "must be a non-negative integer"),
            ({"offset": "100"}, 24, "exceeds file size"),
            ({"offset": "8", "length": "24"}, 24, "exceeds available data"),
            ({}, 12, "too small for the declared shape"),
            ({"length": "12"}, 24, "too small for the declared shape"),
            ({"offset": "16"}, 24, "too small for the declared shape"),
        ],
        ids=[
            "offset_not_a_number",
            "offset_negative",
            "offset_empty",
            "length_not_an_integer",
            "length_overflows_int64",
            "offset_past_end",
            "length_past_end",
            "file_too_small",
            "length_too_small",
            "offset_leaves_too_little",
        ],
    )
    def test_check_model_invalid(
        self, external_data: dict[str, str], data_size: int, match: str
    ) -> None:
        model_filename = self.create_test_model(
            external_data, self.value.tobytes()[:data_size]
        )
        with pytest.raises(checker.ValidationError, match=match):
            checker.check_model(model_filename)

    def test_check_model_uses_last_value_of_each_key(self) -> None:
        # onnx.load uses the last "length"; it must be the one that is checked.
        model_filename = self.create_test_model({"length": "24"}, self.value.tobytes())
        model = onnx.load(model_filename, load_external_data=False)
        entry = model.graph.initializer[0].external_data.add()
        entry.key, entry.value = "length", "12"
        with open(model_filename, "wb") as model_file:
            model_file.write(model.SerializeToString())
        with pytest.raises(checker.ValidationError, match="too small"):
            checker.check_model(model_filename)

    @pytest.mark.parametrize("key", ["offset", "length"])
    def test_check_model_ignores_invalid_superseded_value(self, key: str) -> None:
        model_filename = self.create_test_model({key: "invalid"}, self.value.tobytes())
        model = onnx.load(model_filename, load_external_data=False)
        entry = model.graph.initializer[0].external_data.add()
        entry.key, entry.value = key, "0" if key == "offset" else "24"
        with open(model_filename, "wb") as model_file:
            model_file.write(model.SerializeToString())

        checker.check_model(model_filename)
        onnx.load(model_filename)

    @pytest.mark.parametrize("key", ["offset", "length"])
    def test_check_model_rejects_omitted_value(self, key: str) -> None:
        model_filename = self.create_test_model({}, self.value.tobytes())
        model = onnx.load(model_filename, load_external_data=False)
        entry = model.graph.initializer[0].external_data.add()
        entry.key = key
        with open(model_filename, "wb") as model_file:
            model_file.write(model.SerializeToString())

        with pytest.raises(checker.ValidationError, match="non-negative integer"):
            checker.check_model(model_filename)


class TestCheckExternalDataWithoutFiles:
    """With check_external_data_files=False, check_model validates external data
    references from the model alone and never accesses the files.
    """

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path: Path) -> None:
        self.temp_dir = str(tmp_path)
        self.value = np.arange(6, dtype=np.float32)  # 24 bytes

    def create_test_model(self, external_data: dict[str, str]) -> str:
        """Saves a model whose initializer refers to external data, without the file."""
        tensor = from_array(self.value, "weight")
        tensor.ClearField("raw_data")
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in external_data.items():
            entry = tensor.external_data.add()
            entry.key = key
            entry.value = value
        graph = helper.make_graph(
            [helper.make_node("Identity", ["weight"], ["y"])],
            "test_graph",
            inputs=[],
            outputs=[
                helper.make_tensor_value_info("y", TensorProto.FLOAT, self.value.shape)
            ],
            initializer=[tensor],
        )
        model_filename = os.path.join(self.temp_dir, "model.onnx")
        with open(model_filename, "wb") as model_file:
            model_file.write(helper.make_model(graph).SerializeToString())
        return model_filename

    @pytest.mark.parametrize(
        "external_data",
        [
            {"location": "data.bin"},
            {"location": "data.bin", "offset": "4096", "length": "24"},
            # Data beyond what the shape needs is allowed, as for raw_data.
            {"location": "nested/data.bin", "length": "32"},
            # The 24 bytes the shape needs end exactly at the largest file size.
            {"location": "data.bin", "offset": str(2**63 - 1 - 24)},
        ],
        ids=[
            "location_only",
            "offset_and_length",
            "nested_location",
            "offset_at_largest_file_size",
        ],
    )
    def test_missing_file_passes(self, external_data: dict[str, str]) -> None:
        model_filename = self.create_test_model(external_data)
        with pytest.raises(checker.ValidationError):
            checker.check_model(model_filename)
        checker.check_model(model_filename, check_external_data_files=False)

    @pytest.mark.parametrize("check_files", [False, True])
    def test_in_memory_model_fails(
        self, monkeypatch: pytest.MonkeyPatch, check_files: bool
    ) -> None:
        model_filename = self.create_test_model({"location": "data.bin"})
        model = onnx.load(model_filename, load_external_data=False)
        # Locations are relative to the model directory, which an in-memory model
        # does not have; a file of the same name in the working directory does not
        # count.
        monkeypatch.chdir(self.temp_dir)
        with open("data.bin", "wb") as data_file:
            data_file.write(self.value.tobytes())
        with pytest.raises(
            checker.ValidationError, match="not checked from a file path"
        ):
            checker.check_model(model, check_external_data_files=check_files)

    def test_file_contents_are_not_checked(self) -> None:
        model_filename = self.create_test_model({"location": "data.bin"})
        with open(os.path.join(self.temp_dir, "data.bin"), "wb") as data_file:
            data_file.write(b"\x00")
        with pytest.raises(checker.ValidationError, match="too small"):
            checker.check_model(model_filename)
        checker.check_model(model_filename, check_external_data_files=False)

    @pytest.mark.parametrize(
        ("external_data", "match"),
        [
            ({}, "doesn't have a location"),
            ({"location": ""}, "should not be empty"),
            ({"location": "../data.bin"}, "points outside the directory"),
            ({"location": "nested/../../data.bin"}, "points outside the directory"),
            ({"location": "."}, "should name a file"),
            ({"location": "nested/.."}, "should name a file"),
            ({"location": "nested/"}, "should name a file"),
            ({"location": "nested\\"}, "should name a file"),
            ({"location": "data.bin", "offset": "-1"}, "non-negative integer"),
            ({"location": "data.bin", "length": "abc"}, "non-negative integer"),
            ({"location": "data.bin", "length": "12"}, "too small"),
            (
                {
                    "location": "data.bin",
                    "offset": str(2**63 - 1),
                    "length": "24",
                },
                "largest possible file size",
            ),
            # Without a length, the data the shape needs must fit after offset.
            (
                {"location": "data.bin", "offset": str(2**63 - 1 - 23)},
                "largest possible file size",
            ),
        ],
        ids=[
            "no_location",
            "empty_location",
            "parent_directory",
            "nested_parent_directory",
            "current_directory",
            "directory_after_normalization",
            "trailing_separator",
            "trailing_backslash",
            "negative_offset",
            "length_not_an_integer",
            "length_too_small",
            "offset_plus_length_overflows",
            "offset_plus_shape_overflows",
        ],
    )
    def test_invalid_metadata_fails(
        self, external_data: dict[str, str], match: str
    ) -> None:
        model_filename = self.create_test_model(external_data)
        with pytest.raises(checker.ValidationError, match=match):
            checker.check_model(model_filename, check_external_data_files=False)

    @pytest.mark.parametrize("check_files", [False, True])
    @pytest.mark.parametrize(
        ("location", "match"),
        [
            ("..\\data.bin", "points outside the directory"),
            ("nested\\..\\..\\data.bin", "points outside the directory"),
            ("...", "only of dots and spaces"),
            ("nested/...", "only of dots and spaces"),
            ("nested/.. ", "only of dots and spaces"),
            (" ", "only of dots and spaces"),
        ],
        ids=[
            "backslash_parent_directory",
            "backslash_nested_parent_directory",
            "three_dots",
            "nested_three_dots",
            "dots_and_trailing_space",
            "space",
        ],
    )
    def test_location_windows_reads_as_directory_fails(
        self, location: str, match: str, check_files: bool
    ) -> None:
        # Windows separates components at '\\' and trims trailing dots and spaces
        # from each of them, so it reads these locations as a directory or as a
        # path outside the model directory. They are rejected on every platform.
        model_filename = self.create_test_model({"location": location})
        with pytest.raises(checker.ValidationError, match=match):
            checker.check_model(model_filename, check_external_data_files=check_files)

    @pytest.mark.parametrize("check_files", [False, True])
    def test_location_with_nul_fails(self, check_files: bool) -> None:
        model_filename = self.create_test_model({"location": "data.bin\0ignored"})
        with open(os.path.join(self.temp_dir, "data.bin"), "wb") as data_file:
            data_file.write(self.value.tobytes())
        with pytest.raises(checker.ValidationError, match="NUL") as excinfo:
            checker.check_model(model_filename, check_external_data_files=check_files)
        assert excinfo.value.code == "external-data-location-invalid"
        # The loader must not open the prefix 'data.bin' instead.
        with pytest.raises(checker.ValidationError, match="NUL"):
            onnx.load(model_filename)

    @pytest.mark.parametrize("check_files", [False, True])
    @pytest.mark.parametrize(
        "location",
        ["w.bin:stream", "C:w.bin", "sub/a:b"],
        ids=["alternate_data_stream", "drive_relative", "nested"],
    )
    def test_location_with_colon_fails(self, location: str, check_files: bool) -> None:
        # On Windows, ':' selects an NTFS alternate data stream or a drive, so the
        # file opened would not be the one the location appears to name. Locations
        # are relative POSIX paths, so ':' is rejected on every platform.
        model_filename = self.create_test_model({"location": location})
        if os.name != "nt":
            # On POSIX these are ordinary filenames; they are rejected even when
            # the file exists.
            path = os.path.join(self.temp_dir, *location.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as data_file:
                data_file.write(self.value.tobytes())
        with pytest.raises(
            checker.ValidationError, match="must not contain ':'"
        ) as excinfo:
            checker.check_model(model_filename, check_external_data_files=check_files)
        assert excinfo.value.code == "external-data-location-invalid"
        with pytest.raises(checker.ValidationError, match="must not contain ':'"):
            onnx.load(model_filename)

    def test_shape_too_large_without_length_fails(self) -> None:
        model_filename = self.create_test_model({"location": "data.bin"})
        model = onnx.load(model_filename, load_external_data=False)
        # 2**62 FLOAT elements need 2**64 bytes, which overflows int64.
        model.graph.initializer[0].dims[:] = [2**62]
        with open(model_filename, "wb") as model_file:
            model_file.write(model.SerializeToString())
        with pytest.raises(checker.ValidationError, match="too large"):
            checker.check_model(model_filename, check_external_data_files=False)

    @pytest.mark.skipif(
        os.name == "nt", reason="'/data.bin' is not absolute on Windows"
    )
    def test_absolute_location_fails(self) -> None:
        model_filename = self.create_test_model({"location": "/data.bin"})
        with pytest.raises(checker.ValidationError, match="should be a relative path"):
            checker.check_model(model_filename, check_external_data_files=False)

    @pytest.mark.parametrize("check_files", [False, True])
    @pytest.mark.parametrize(
        "location", ["model..weights.bin", "..weights.bin", ".weights.bin"]
    )
    def test_double_dot_in_filename_passes(
        self, location: str, check_files: bool
    ) -> None:
        model_filename = self.create_test_model({"location": location})
        with open(os.path.join(self.temp_dir, location), "wb") as data_file:
            data_file.write(self.value.tobytes())
        checker.check_model(model_filename, check_external_data_files=check_files)

    @pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
    @pytest.mark.parametrize(
        ("location", "match"),
        [
            ("C:/data.bin", "should be a relative path"),
            ("\\\\server\\share\\data.bin", "should be a relative path"),
            ("/data.bin", "resolves outside model directory"),
            ("{other_drive}data.bin", "must not contain ':'"),
        ],
        ids=["absolute", "unc", "root_relative", "other_drive"],
    )
    def test_windows_rooted_location_fails(self, location: str, match: str) -> None:
        drive = os.path.splitdrive(self.temp_dir)[0]
        other_drive = "Y:" if drive.upper() == "Z:" else "Z:"
        location = location.format(other_drive=other_drive)
        model_filename = self.create_test_model({"location": location})
        with pytest.raises(checker.ValidationError, match=match):
            checker.check_model(model_filename, check_external_data_files=False)

    @pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
    @pytest.mark.parametrize("check_files", [False, True])
    def test_windows_same_drive_location_fails(self, check_files: bool) -> None:
        # Joined to the model directory, "C:data.bin" would name
        # C:\<model dir>\data.bin, but locations are relative POSIX paths.
        drive = os.path.splitdrive(self.temp_dir)[0]
        model_filename = self.create_test_model({"location": f"{drive}data.bin"})
        with open(os.path.join(self.temp_dir, "data.bin"), "wb") as data_file:
            data_file.write(self.value.tobytes())
        with pytest.raises(checker.ValidationError, match="must not contain ':'"):
            checker.check_model(model_filename, check_external_data_files=check_files)

    @pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
    @pytest.mark.parametrize("check_files", [False, True])
    @pytest.mark.parametrize(
        ("location", "match"),
        [
            ("..\\data.bin", "must not contain ':'"),
            ("...", "must not contain ':'"),
        ],
    )
    def test_windows_drive_relative_directory_fails(
        self, location: str, match: str, check_files: bool
    ) -> None:
        drive = os.path.splitdrive(self.temp_dir)[0]
        model_filename = self.create_test_model({"location": drive + location})
        with pytest.raises(checker.ValidationError, match=match):
            checker.check_model(model_filename, check_external_data_files=check_files)

    @pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
    @pytest.mark.parametrize("check_files", [False, True])
    @pytest.mark.parametrize(
        "model_path", ["model.onnx", "./model.onnx", "nested/model.onnx"]
    )
    def test_windows_same_drive_location_with_relative_model_path_fails(
        self, monkeypatch: pytest.MonkeyPatch, check_files: bool, model_path: str
    ) -> None:
        monkeypatch.chdir(self.temp_dir)
        self.temp_dir = str(
            pathlib.Path(self.temp_dir) / pathlib.Path(model_path).parent
        )
        pathlib.Path(self.temp_dir).mkdir(exist_ok=True)
        drive = os.path.splitdrive(self.temp_dir)[0]
        self.create_test_model({"location": f"{drive}data.bin"})
        with open(os.path.join(self.temp_dir, "data.bin"), "wb") as data_file:
            data_file.write(self.value.tobytes())
        with pytest.raises(checker.ValidationError, match="must not contain ':'"):
            checker.check_model(
                model_path,
                check_external_data_files=check_files,
            )

    def test_inline_data_with_external_location_fails(self) -> None:
        model_filename = self.create_test_model({"location": "data.bin"})
        model = onnx.load(model_filename, load_external_data=False)
        model.graph.initializer[0].raw_data = self.value.tobytes()
        with pytest.raises(checker.ValidationError, match="should not have data field"):
            checker.check_model(model, check_external_data_files=False)

    @pytest.mark.parametrize("check_files", [False, True])
    def test_hash_filename_length_is_checked(self, check_files: bool) -> None:
        model_filename = self.create_test_model(
            {"location": "#weights.bin", "length": "12"}
        )
        # With a model directory, this is a filename, not an in-memory sentinel.
        with open(os.path.join(self.temp_dir, "#weights.bin"), "wb") as data_file:
            data_file.write(self.value.tobytes())
        with pytest.raises(checker.ValidationError, match="too small"):
            checker.check_model(model_filename, check_external_data_files=check_files)

    def test_missing_hash_filename_length_is_checked(self) -> None:
        model_filename = self.create_test_model(
            {"location": "#weights.bin", "length": "12"}
        )
        with pytest.raises(checker.ValidationError, match="too small"):
            checker.check_model(model_filename, check_external_data_files=False)
        model_filename = self.create_test_model(
            {"location": "#weights.bin", "length": "24"}
        )
        checker.check_model(model_filename, check_external_data_files=False)

    @pytest.mark.parametrize(
        ("location", "valid"), [("data.bin", True), ("../data.bin", False)]
    )
    def test_command_line(
        self, monkeypatch: pytest.MonkeyPatch, location: str, valid: bool
    ) -> None:
        model_filename = self.create_test_model({"location": location})
        monkeypatch.setattr(
            "sys.argv",
            ["check-model", "--no-check-external-data-files", model_filename],
        )
        if valid:
            checker_cli.check_model()
        else:
            with pytest.raises(checker.ValidationError, match="outside the directory"):
                checker_cli.check_model()

    def test_command_line_stdin_fails(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Locations are relative to the model directory, which standard input
        # does not have.
        stdin = io.TextIOWrapper(io.BytesIO())
        monkeypatch.setattr("sys.stdin", stdin)
        monkeypatch.setattr(
            "sys.argv", ["check-model", "--no-check-external-data-files", "-"]
        )
        with pytest.raises(SystemExit):
            checker_cli.check_model()
        assert "not standard input" in capsys.readouterr().err
        assert not stdin.buffer.closed

    @pytest.mark.parametrize("check_files", [False, True])
    def test_in_memory_sentinel_preserved(self, check_files: bool) -> None:
        model_filename = self.create_test_model(
            {"location": "#weights.bin", "length": "12"}
        )
        model = onnx.load(model_filename, load_external_data=False)
        checker.check_model(model, check_external_data_files=check_files)


class TestCheckExternalSparseIndicesWithoutFiles:
    @staticmethod
    def make_model(indices: np.ndarray, *, external_indices: bool = True) -> ModelProto:
        index_tensor = from_array(indices, "indices")
        if external_indices:
            set_external_data(index_tensor, "indices.bin", length=indices.nbytes)
            index_tensor.ClearField("raw_data")
        sparse = helper.make_sparse_tensor(
            from_array(np.array([1, 2], dtype=np.float32), "weight"),
            index_tensor,
            [2, 3],
        )
        graph = helper.make_graph(
            [helper.make_node("Identity", ["weight"], ["y"])],
            "sparse_graph",
            inputs=[],
            outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
            sparse_initializer=[sparse],
        )
        return helper.make_model(graph)

    @pytest.mark.parametrize("indices", [[0, 5], [[0, 0], [1, 2]]])
    @pytest.mark.parametrize("external_values", [False, True])
    def test_missing_indices_pass(
        self, tmp_path: Path, indices: list, external_values: bool
    ) -> None:
        model = self.make_model(np.array(indices, dtype=np.int64))
        if external_values:
            values = model.graph.sparse_initializer[0].values
            set_external_data(values, "values.bin", length=len(values.raw_data))
            values.ClearField("raw_data")
        model_path = tmp_path / "model.onnx"
        model_path.write_bytes(model.SerializeToString())
        with pytest.raises(checker.ValidationError):
            checker.check_model(model_path)
        checker.check_model(model_path, check_external_data_files=False)

    @pytest.mark.parametrize("indices", [[0, 5], [[0, 0], [1, 2]]])
    def test_present_indices_fail_by_default(
        self, tmp_path: Path, indices: list
    ) -> None:
        index_array = np.array(indices, dtype=np.int64)
        model_path = tmp_path / "model.onnx"
        model_path.write_bytes(self.make_model(index_array).SerializeToString())
        (tmp_path / "indices.bin").write_bytes(index_array.tobytes())
        # The checker does not read external data, so it cannot check the order and
        # range of the index values and rejects them instead of passing them.
        with pytest.raises(
            checker.ValidationError, match="cannot check their order and range"
        ):
            checker.check_model(model_path)
        checker.check_model(model_path, check_external_data_files=False)

    @pytest.mark.parametrize(
        ("index_shape", "dtype", "dense_shape", "length", "match"),
        [
            ([3], np.int64, [2, 3], 48, "NNZ"),
            ([3, 2], np.int64, [2, 3], 48, "NNZ"),
            ([2, 1], np.int64, [2, 3], 48, "second dimension"),
            ([2, 1, 1], np.int64, [2, 3], 48, "rank 1 or 2"),
            ([2], np.float32, [2, 3], 48, "INT64"),
            ([2], np.int64, [0, 3], 48, "not positive"),
            ([2], np.int64, [2, 3], 8, "too small"),
            ([2, 2], np.int64, [2, 3], 16, "too small"),
            # Two distinct indices cannot both be in range of a 1-element tensor.
            ([2], np.int64, [1], 16, "more than the number of elements"),
            ([2, 1], np.int64, [1], 16, "more than the number of elements"),
        ],
    )
    def test_invalid_metadata_fails(
        self,
        tmp_path: Path,
        index_shape: list[int],
        dtype: Any,
        dense_shape: list[int],
        length: int,
        match: str,
    ) -> None:
        model = self.make_model(np.zeros(index_shape, dtype=dtype))
        sparse = model.graph.sparse_initializer[0]
        sparse.dims[:] = dense_shape
        for entry in sparse.indices.external_data:
            if entry.key == "length":
                entry.value = str(length)
        model_path = tmp_path / "model.onnx"
        model_path.write_bytes(model.SerializeToString())
        with pytest.raises(checker.ValidationError, match=match):
            checker.check_model(model_path, check_external_data_files=False)

    @pytest.mark.parametrize(
        ("indices", "match"),
        [
            ([5, 0], "sorted order"),
            ([0, 6], "out of range"),
            ([[1, 2], [0, 0]], "sorted order"),
            ([[0, 0], [2, 0]], "out of range"),
        ],
    )
    def test_inline_indices_are_still_checked(self, indices: list, match: str) -> None:
        model = self.make_model(
            np.array(indices, dtype=np.int64), external_indices=False
        )
        with pytest.raises(checker.ValidationError, match=match):
            checker.check_model(model, check_external_data_files=False)


class TestSaveExternalDataLocation:
    """Saving applies the same location checks as checking and loading, so it
    never writes external data that cannot be loaded on another platform.
    """

    @pytest.mark.parametrize(
        ("location", "match"),
        [
            ("..\\data.bin", "points outside the directory"),
            ("data/", "should name a file"),
            ("data\\", "should name a file"),
            ("...", "only of dots and spaces"),
            ("nested/.. ", "only of dots and spaces"),
        ],
        ids=[
            "backslash_parent_directory",
            "trailing_separator",
            "trailing_backslash",
            "three_dots",
            "dots_and_trailing_space",
        ],
    )
    def test_invalid_location_fails(
        self, tmp_path: Path, location: str, match: str
    ) -> None:
        tensor = from_array(np.arange(6, dtype=np.float32), "weight")
        set_external_data(tensor, location)
        with pytest.raises(checker.ValidationError, match=match):
            save_external_data(tensor, str(tmp_path))
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        "location",
        ["w.bin:stream", "C:w.bin", "sub/a:b"],
        ids=["alternate_data_stream", "drive_relative", "nested"],
    )
    def test_location_with_colon_fails(self, tmp_path: Path, location: str) -> None:
        # 'sub' exists, so only the ':' check stops a POSIX save from creating
        # 'sub/a:b'.
        (tmp_path / "sub").mkdir()
        tensor = from_array(np.arange(6, dtype=np.float32), "weight")
        set_external_data(tensor, location)
        with pytest.raises(checker.ValidationError, match="must not contain ':'"):
            save_external_data(tensor, str(tmp_path))
        model, _ = _make_external_data_test_model()
        set_external_data(model.graph.initializer[0], location)
        with pytest.raises(checker.ValidationError, match="must not contain ':'"):
            write_external_data_tensors(model, str(tmp_path))
        assert [p.name for p in tmp_path.rglob("*")] == ["sub"]

    @pytest.mark.parametrize(
        "location",
        ["w.bin:stream", "C:w.bin", "sub/a:b"],
        ids=["alternate_data_stream", "drive_relative", "nested"],
    )
    def test_save_model_location_with_colon_fails(
        self, tmp_path: Path, location: str
    ) -> None:
        (tmp_path / "sub").mkdir()
        model, _ = _make_external_data_test_model()
        with pytest.raises(ValueError, match="must not contain ':'"):
            convert_model_to_external_data(model, location=location)
        with pytest.raises(ValueError, match="must not contain ':'"):
            onnx.save_model(
                model,
                str(tmp_path / "model.onnx"),
                save_as_external_data=True,
                location=location,
            )
        assert [p.name for p in tmp_path.rglob("*")] == ["sub"]


class TestCheckExternalStringTensor:
    """STRING tensors cannot be stored externally: onnx.load would put their bytes
    into raw_data, which cannot hold strings.
    """

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path: Path) -> None:
        self.temp_dir = str(tmp_path)

    @staticmethod
    def make_external_string_tensor(name: str) -> TensorProto:
        tensor = TensorProto(name=name, data_type=TensorProto.STRING, dims=[2])
        tensor.data_location = TensorProto.EXTERNAL
        tensor.external_data.add(key="location", value="strings.bin")
        return tensor

    def save(self, model: ModelProto, *, with_data_file: bool) -> str:
        if with_data_file:
            with open(os.path.join(self.temp_dir, "strings.bin"), "wb") as data_file:
                data_file.write(b"catdog")
        model_filename = os.path.join(self.temp_dir, "model.onnx")
        with open(model_filename, "wb") as model_file:
            model_file.write(model.SerializeToString())
        return model_filename

    @staticmethod
    def make_model(where: str, tensor: TensorProto) -> ModelProto:
        output = helper.make_tensor_value_info("y", TensorProto.STRING, [2])
        if where == "initializer":
            nodes = [helper.make_node("Identity", [tensor.name], ["y"])]
            return helper.make_model(
                helper.make_graph(nodes, "g", [], [output], [tensor])
            )
        constant = helper.make_node("Constant", [], ["y"], value=tensor)
        if where == "attribute":
            return helper.make_model(helper.make_graph([constant], "g", [], [output]))
        # where == "subgraph"
        branch = helper.make_graph([constant], "branch", [], [output])
        if_node = helper.make_node(
            "If", ["cond"], ["y"], then_branch=branch, else_branch=branch
        )
        cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
        return helper.make_model(helper.make_graph([if_node], "g", [cond], [output]))

    @pytest.mark.parametrize("with_data_file", [True, False])
    @pytest.mark.parametrize("where", ["initializer", "attribute", "subgraph"])
    def test_check_model_rejects(self, where: str, with_data_file: bool) -> None:
        model = self.make_model(where, self.make_external_string_tensor("labels"))
        model_filename = self.save(model, with_data_file=with_data_file)
        with pytest.raises(
            checker.ValidationError,
            match=r"STRING data .* should not be stored externally",
        ):
            checker.check_model(model_filename)

    def test_check_tensor_rejects(self) -> None:
        with pytest.raises(
            checker.ValidationError, match="should not be stored externally"
        ):
            checker.check_tensor(self.make_external_string_tensor("labels"))


class TestSaveAllTensorsAsExternalDataWithPath(TestSaveAllTensorsAsExternalData):
    def get_temp_model_filename(self) -> pathlib.Path:
        return pathlib.Path(super().get_temp_model_filename())


class TestExternalDataToArrayWithPath(TestExternalDataToArray):
    @property
    def model_file_path(self) -> pathlib.Path:
        return pathlib.Path(self._model_file_path)


class TestFunctionsAndSubGraphs:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path) -> None:
        temp_dir = str(tmp_path)
        self._model_file_path: str = os.path.join(temp_dir, "model.onnx")
        array = np.arange(4096).astype(np.float32)
        self._tensor = from_array(array, "tensor")

    def _check_is_internal(self, tensor: TensorProto) -> None:
        assert tensor.data_location == TensorProto.DEFAULT

    def _check_is_external(self, tensor: TensorProto) -> None:
        assert tensor.data_location == TensorProto.EXTERNAL

    def _check(self, model: ModelProto, nodes: Sequence[NodeProto]) -> None:
        """Check that the tensors in the model are externalized.

        The tensors in the specified sequence of Constant nodes are set to self._tensor,
        an internal tensor. The model is then converted to external data format.
        The tensors are then checked to ensure that they are externalized.

        Arguments:
            model: The model to check.
            nodes: A sequence of Constant nodes.

        """
        for node in nodes:
            assert node.op_type == "Constant"
            tensor = node.attribute[0].t
            tensor.CopyFrom(self._tensor)
            self._check_is_internal(tensor)

        convert_model_to_external_data(model, size_threshold=0, convert_attribute=True)

        for node in nodes:
            tensor = node.attribute[0].t
            self._check_is_external(tensor)

    def test_function(self) -> None:
        model_text = """
           <ir_version: 7,  opset_import: ["": 15, "local": 1]>
           agraph (float[N] X) => (float[N] Y)
            {
              Y = local.add(X)
            }

            <opset_import: ["" : 15],  domain: "local">
            add (float[N] X) => (float[N] Y) {
              C = Constant <value = float[1] {1.0}> ()
              Y = Add (X, C)
           }
        """
        model = parser.parse_model(model_text)
        self._check(model, [model.functions[0].node[0]])

    def test_subgraph(self) -> None:
        model_text = """
           <ir_version: 7,  opset_import: ["": 15, "local": 1]>
           agraph (bool flag, float[N] X) => (float[N] Y)
            {
              Y = if (flag) <
                then_branch = g1 () => (float[N] Y_then) {
                    B = Constant <value = float[1] {0.0}> ()
                    Y_then = Add (X, C)
                },
                else_branch = g2 () => (float[N] Y_else) {
                    C = Constant <value = float[1] {1.0}> ()
                    Y_else = Add (X, C)
                }
              >
            }
        """
        model = parser.parse_model(model_text)
        if_node = model.graph.node[0]
        constant_nodes = [attr.g.node[0] for attr in if_node.attribute]
        self._check(model, constant_nodes)


def _make_external_data_test_model() -> tuple[ModelProto, np.ndarray]:
    """Create a simple model with a large initializer suitable for external data tests."""
    model = parser.parse_model(
        """
        <ir_version: 7, opset_import: ["": 17]>
        agraph (float[100, 100] input) => (float[100, 100] output) {
            output = Identity(input)
        }
        """
    )
    array = np.ones((100, 100), dtype=np.float32)
    model.graph.initializer.append(from_array(array, name="weight"))
    return model, array


@pytest.mark.skipif(
    os.name == "nt", reason="Symlinks require elevated privileges on Windows"
)
class TestSaveExternalDataSymlinkProtection(TestLoadExternalDataBase):
    """Test that save_external_data rejects symlinks to prevent arbitrary file overwrites."""

    def test_save_rejects_symlink_target(self) -> None:
        """Saving external data must refuse to follow symlinks."""
        sensitive_file = os.path.join(self.temp_dir, "sensitive.txt")
        with open(sensitive_file, "w") as f:
            f.write("SENSITIVE DATA")

        model, array = _make_external_data_test_model()
        model_path = os.path.join(self.temp_dir, "model.onnx")
        ext_data = "data.bin"
        onnx.save_model(
            model,
            model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=ext_data,
            size_threshold=1024,
        )

        # Replace external data file with a symlink to the sensitive file
        ext_data_path = os.path.join(self.temp_dir, ext_data)
        os.remove(ext_data_path)
        os.symlink(sensitive_file, ext_data_path)

        loaded_model = onnx.load(model_path, load_external_data=False)
        loaded_model.graph.initializer[0].raw_data = array.tobytes()

        with pytest.raises(checker.ValidationError):
            onnx.save_model(
                loaded_model,
                model_path,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=ext_data,
                size_threshold=1024,
            )

        # Sensitive file must not be modified
        with open(sensitive_file) as f:
            assert f.read() == "SENSITIVE DATA"


@pytest.mark.skipif(
    os.name == "nt", reason="Symlinks require elevated privileges on Windows"
)
class TestLoadExternalDataSymlinkProtection(TestLoadExternalDataBase):
    """Test that loading external data rejects symlinks to prevent arbitrary file reads."""

    def test_load_rejects_symlink_external_data(self) -> None:
        """Loading a model whose external data is a symlink must raise ValidationError."""
        model, _ = _make_external_data_test_model()
        model_path = os.path.join(self.temp_dir, "model.onnx")
        ext_data = "data.bin"
        onnx.save_model(
            model,
            model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=ext_data,
            size_threshold=1024,
        )

        # Create a target file and replace external data with a symlink to it
        target_file = os.path.join(self.temp_dir, "target.txt")
        with open(target_file, "w") as f:
            f.write("SENSITIVE DATA")

        ext_data_path = os.path.join(self.temp_dir, ext_data)
        os.remove(ext_data_path)
        os.symlink(target_file, ext_data_path)

        # Loading with onnx.load (which loads external data) must fail
        with pytest.raises(checker.ValidationError):
            onnx.load(model_path)

    def test_load_external_data_for_model_rejects_symlink(self) -> None:
        """load_external_data_for_model must reject symlinked external data."""
        model, _ = _make_external_data_test_model()
        model_path = os.path.join(self.temp_dir, "model.onnx")
        ext_data = "data.bin"
        onnx.save_model(
            model,
            model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=ext_data,
            size_threshold=1024,
        )

        # Replace external data with a symlink
        target_file = os.path.join(self.temp_dir, "target.txt")
        with open(target_file, "w") as f:
            f.write("SENSITIVE DATA")

        ext_data_path = os.path.join(self.temp_dir, ext_data)
        os.remove(ext_data_path)
        os.symlink(target_file, ext_data_path)

        # Load model without external data, then try to load external data explicitly
        loaded_model = onnx.load(model_path, load_external_data=False)
        with pytest.raises(checker.ValidationError):
            load_external_data_for_model(loaded_model, self.temp_dir)

    def test_load_rejects_parent_directory_symlink(self) -> None:
        """A symlink in the parent directory must be caught by realpath containment."""
        # Create a "sensitive" directory outside the model directory with a data file
        sensitive_dir = os.path.join(self.temp_dir, "sensitive")
        os.makedirs(sensitive_dir)
        secret_file = os.path.join(sensitive_dir, "secret.bin")
        with open(secret_file, "wb") as f:
            f.write(b"SENSITIVE DATA" * 100)

        # Create a model directory with a real subdir for saving
        model_dir = os.path.join(self.temp_dir, "model_dir")
        os.makedirs(model_dir)
        subdir_path = os.path.join(model_dir, "subdir")
        os.makedirs(subdir_path)

        # Create model with external data location "subdir/secret.bin"
        model, _ = _make_external_data_test_model()
        model_path = os.path.join(model_dir, "model.onnx")
        onnx.save_model(
            model,
            model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="subdir/secret.bin",
            size_threshold=1024,
        )

        # Replace the real subdir with a symlink to the sensitive directory
        shutil.rmtree(subdir_path)
        os.symlink(sensitive_dir, subdir_path)

        # Loading must fail because realpath resolves outside model_dir.
        loaded_model = onnx.load(model_path, load_external_data=False)
        with pytest.raises(checker.ValidationError):
            load_external_data_for_model(loaded_model, model_dir)

    def test_empty_base_dir_rejects_parent_directory_symlink(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty base directory must mean the current directory for containment."""
        sensitive_dir = os.path.join(self.temp_dir, "sensitive")
        os.makedirs(sensitive_dir)
        with open(os.path.join(sensitive_dir, "secret.bin"), "wb") as f:
            f.write(b"SENSITIVE DATA" * 100)

        model_dir = os.path.join(self.temp_dir, "model_dir")
        os.makedirs(model_dir)
        subdir_path = os.path.join(model_dir, "subdir")
        os.makedirs(subdir_path)

        model, _ = _make_external_data_test_model()
        model_path = os.path.join(model_dir, "model.onnx")
        onnx.save_model(
            model,
            model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="subdir/secret.bin",
            size_threshold=1024,
        )
        shutil.rmtree(subdir_path)
        os.symlink(sensitive_dir, subdir_path)

        monkeypatch.chdir(model_dir)
        loaded_model = onnx.load("model.onnx", load_external_data=False)
        with pytest.raises(checker.ValidationError):
            load_external_data_for_model(loaded_model, "")
        with pytest.raises(checker.ValidationError):
            checker.check_model("model.onnx")


@pytest.mark.skipif(os.name == "nt", reason="Hardlinks behave differently on Windows")
class TestLoadExternalDataHardlinkProtection(TestLoadExternalDataBase):
    """Test that loading external data rejects files with multiple hardlinks."""

    def test_load_rejects_hardlinked_external_data(self) -> None:
        """Loading a model whose external data has multiple hardlinks must raise ValidationError."""
        model, _ = _make_external_data_test_model()
        model_path = os.path.join(self.temp_dir, "model.onnx")
        ext_data = "data.bin"
        onnx.save_model(
            model,
            model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=ext_data,
            size_threshold=1024,
        )

        # Create a hardlink to the external data file
        ext_data_path = os.path.join(self.temp_dir, ext_data)
        hardlink_path = os.path.join(self.temp_dir, "hardlink_data.bin")
        os.link(ext_data_path, hardlink_path)

        # Loading must fail because the external data file has multiple hardlinks.
        # Either the C++ checker or Python code catches this as ValidationError.
        with pytest.raises(checker.ValidationError):
            onnx.load(model_path)


class TestSaveExternalDataAbsolutePathValidation(TestLoadExternalDataBase):
    """Test that save_external_data rejects absolute paths."""

    def test_save_rejects_absolute_path(self) -> None:
        """Absolute paths must be rejected as external data locations."""
        array = np.ones((100,), dtype=np.float32)
        tensor = from_array(array, name="weight")
        set_external_data(tensor, location="/etc/passwd")
        with pytest.raises(checker.ValidationError):
            save_external_data(tensor, self.temp_dir)


def _tensor_with_offset(offset: int, location: str) -> TensorProto:
    """Create an in-memory tensor object that references an external 'location'."""
    tensor = from_array(np.ones((4,), dtype=np.float32), name="weight")
    set_external_data(tensor, location=location, offset=offset)
    return tensor


class TestSaveExternalDataOffsetBounds:
    """Test that save_external_data only writes at the end of the external file.

    A legitimate offset lands at the current end of the file, optionally bumped
    forward by an alignment gap. An offset before the end would overwrite existing
    bytes; one far past it would pad with an unbounded amount of zeros.
    """

    # On a fresh directory the external file does not exist yet, so its size is 0
    # and the padding written equals the offset itself.
    @pytest.mark.parametrize(
        "offset", [0, _MAX_EXTERNAL_DATA_PADDING], ids=["no_padding", "max_padding"]
    )
    def test_padding_up_to_the_cap_is_accepted(
        self, offset: int, tmp_path: Path
    ) -> None:
        """Padding a fresh file up to (and including) the cap is legitimate."""
        location = "data.bin"
        tensor = _tensor_with_offset(offset, location)
        save_external_data(tensor, str(tmp_path))
        assert (tmp_path / location).stat().st_size == offset + len(tensor.raw_data)

    @pytest.mark.parametrize(
        ("existing_data", "offset"),
        [
            (b"", _MAX_EXTERNAL_DATA_PADDING + 1),
            (b"some bytes longer than the offset", 4),
        ],
        ids=["padding_over_cap", "offset_inside_existing_file"],
    )
    def test_out_of_bounds_offset_rejected_without_writing(
        self, existing_data: bytes, offset: int, tmp_path: Path
    ) -> None:
        """Offsets past the cap or before the file's end are rejected, file untouched.

        Past the cap would pad with an unbounded amount of zeros; before the end
        would overwrite existing bytes. In both cases nothing must be written.
        """
        location = "data.bin"
        (tmp_path / location).write_bytes(existing_data)
        tensor = _tensor_with_offset(offset, location)
        with pytest.raises(checker.ValidationError, match=r"offset.*must be between"):
            save_external_data(tensor, str(tmp_path))
        assert (tmp_path / location).read_bytes() == existing_data


class TestWriteExternalDataTensorsOffsetOrder:
    """write_external_data_tensors() must write tensors in offset order.

    save_external_data() validates that a tensor's pre-assigned offset lands at the
    current end of its external file. If tensors are processed in graph order while
    their pre-assigned offsets describe a different file layout, that validation
    depends on graph order and rejects an otherwise valid layout.
    """

    def test_write_order_follows_offset_not_graph_order(self, tmp_path: Path) -> None:
        """Two initializers with a layout ('second' then 'first') opposite of graph order."""
        location = "data.bin"
        first = from_array(np.zeros((4,), dtype=np.float32), name="first")
        second = from_array(np.ones((4,), dtype=np.float32), name="second")
        first_bytes = first.raw_data
        second_bytes = second.raw_data

        # 'first' precedes 'second' in the graph's initializer list, but the
        # pre-assigned offsets place 'second' first in the external file.
        set_external_data(second, location, offset=0, length=len(second_bytes))
        set_external_data(
            first, location, offset=len(second_bytes), length=len(first_bytes)
        )

        graph = helper.make_graph(
            nodes=[],
            name="test",
            inputs=[],
            outputs=[],
            initializer=[first, second],
        )
        model = helper.make_model(graph)

        write_external_data_tensors(model, str(tmp_path))

        assert (tmp_path / location).read_bytes() == second_bytes + first_bytes


class TestExternalDataInfoSecurity:
    """Tests for ExternalDataInfo hardening against attribute injection and bounds.

    Covers all attack vectors from the security advisory: unknown key injection,
    dunder attribute injection, negative offset/length bypass, and validates
    that legitimate keys still work correctly.
    """

    @staticmethod
    def _make_tensor_with_external_data(
        entries: dict[str, str],
        tensor_name: str = "test_tensor",
    ) -> TensorProto:
        """Create a TensorProto with given external_data key-value entries."""
        tensor = TensorProto()
        tensor.name = tensor_name
        tensor.data_type = TensorProto.FLOAT
        tensor.dims.extend([4])
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in entries.items():
            entry = tensor.external_data.add()
            entry.key = key
            entry.value = value
        return tensor

    def test_valid_external_data_accepted(self) -> None:
        """All valid external_data keys must be accepted and correctly parsed."""
        tensor = self._make_tensor_with_external_data(
            {
                "location": "weights.bin",
                "offset": "16",
                "length": "1024",
                "checksum": "sha256:abc123",
            }
        )
        info = ExternalDataInfo(tensor)
        assert info.location == "weights.bin"
        assert info.offset == int(tensor.external_data[1].value)
        assert isinstance(info.offset, int)
        assert info.length == int(tensor.external_data[2].value)
        assert isinstance(info.length, int)
        assert info.checksum == "sha256:abc123"

    def test_unknown_key_rejected(self) -> None:
        """Unknown external_data keys must not be set as object attributes (CWE-915)."""
        tensor = self._make_tensor_with_external_data(
            {"location": "weights.bin", "malicious_attr": "evil_value"}
        )
        with warnings.catch_warnings(record=True, action="always") as caught:
            info = ExternalDataInfo(tensor)
        # Unknown attribute must NOT be set on the object
        assert not hasattr(info, "malicious_attr"), (
            "Unknown key 'malicious_attr' should not become an attribute"
        )
        # Valid key must still work
        assert info.location == "weights.bin"
        # A warning must have been emitted for the unknown key
        assert any("malicious_attr" in str(w.message) for w in caught), (
            "Expected warning about unknown key 'malicious_attr'"
        )

    def test_dunder_key_rejected(self) -> None:
        """Dunder keys like '__class__' must not be injected via external_data (CWE-915).

        Without the whitelist, setattr(self, '__class__', ...) would corrupt
        the object type, enabling type confusion attacks.
        """
        tensor = self._make_tensor_with_external_data({"location": "weights.bin"})
        # Add __class__ key via protobuf add() to mimic direct protobuf injection
        dunder_entry = tensor.external_data.add()
        dunder_entry.key = "__class__"
        dunder_entry.value = "builtins.dict"

        original_class = ExternalDataInfo
        with warnings.catch_warnings(record=True, action="always") as caught:
            info = ExternalDataInfo(tensor)
        # Object type must not have been corrupted
        assert isinstance(info, original_class)
        assert type(info).__name__ == "ExternalDataInfo"
        assert info.location == "weights.bin"
        # A warning must have been emitted for the dunder key
        assert any("__class__" in str(w.message) for w in caught), (
            "Expected warning about dunder key '__class__'"
        )

    def test_negative_offset_rejected(self) -> None:
        """Negative offset must raise ValueError to prevent seek(-1) attacks."""
        tensor = self._make_tensor_with_external_data(
            {"location": "weights.bin", "offset": "-1"}
        )
        with pytest.raises(ValueError, match="non-negative"):
            ExternalDataInfo(tensor)

    def test_negative_length_rejected(self) -> None:
        """Negative length must raise ValueError to prevent underflow attacks."""
        tensor = self._make_tensor_with_external_data(
            {"location": "weights.bin", "length": "-100"}
        )
        with pytest.raises(ValueError, match="non-negative"):
            ExternalDataInfo(tensor)

    def test_zero_offset_and_length_accepted(self) -> None:
        """Zero values for offset/length should be accepted (edge case for bounds check)."""
        tensor = self._make_tensor_with_external_data(
            {"location": "weights.bin", "offset": "0", "length": "0"}
        )
        # Should not raise — zero is a valid non-negative value
        info = ExternalDataInfo(tensor)
        assert info.location == "weights.bin"
        assert info.offset == 0
        assert info.length == 0

    def test_multiple_unknown_keys_all_rejected(self) -> None:
        """Multiple unknown keys in a single tensor must all be rejected."""
        tensor = self._make_tensor_with_external_data(
            {
                "location": "weights.bin",
                "evil_one": "a",
                "evil_two": "b",
                "__dict__": "c",
            }
        )
        with warnings.catch_warnings(record=True, action="always") as caught:
            info = ExternalDataInfo(tensor)
        assert not hasattr(info, "evil_one")
        assert not hasattr(info, "evil_two")
        assert info.location == "weights.bin"
        unknown_key_warnings = [
            str(w.message)
            for w in caught
            if "unknown external data key" in str(w.message).lower()
        ]
        assert len(unknown_key_warnings) == 1, (
            "Expected 1 aggregated warning for unknown keys"
        )
        # All unknown keys should be mentioned in the single warning
        assert "evil_one" in unknown_key_warnings[0]
        assert "evil_two" in unknown_key_warnings[0]
        assert "__dict__" in unknown_key_warnings[0]

    def test_allowed_keys_constant_is_frozen(self) -> None:
        """The whitelist must be a frozenset to prevent runtime mutation."""
        assert isinstance(_ALLOWED_EXTERNAL_DATA_KEYS, frozenset)
        assert (
            frozenset({"location", "offset", "length", "checksum", "basepath"})
            == _ALLOWED_EXTERNAL_DATA_KEYS
        )

    def test_non_numeric_offset_raises(self) -> None:
        """Non-numeric offset string must raise ValueError from int() conversion."""
        tensor = self._make_tensor_with_external_data(
            {"location": "weights.bin", "offset": "abc"}
        )
        with pytest.raises(ValueError):
            ExternalDataInfo(tensor)

    def test_non_numeric_length_raises(self) -> None:
        """Non-numeric length string must raise ValueError from int() conversion."""
        tensor = self._make_tensor_with_external_data(
            {"location": "weights.bin", "length": "not_a_number"}
        )
        with pytest.raises(ValueError):
            ExternalDataInfo(tensor)


class TestLoadExternalDataFileSizeValidation(TestLoadExternalDataBase):
    """Tests for defense-in-depth file-size validation in load_external_data_for_tensor."""

    def test_offset_exceeds_file_size_raises(self) -> None:
        """Offset beyond file size must raise ValueError."""
        array = np.ones((4,), dtype=np.float32)
        tensor = from_array(array, name="weight")
        set_external_data(tensor, location="data.bin")

        data_path = os.path.join(self.temp_dir, "data.bin")
        with open(data_path, "wb") as f:
            f.write(tensor.raw_data)

        file_size = os.path.getsize(data_path)
        # Set offset beyond file size
        set_external_data(tensor, location="data.bin", offset=file_size + 100)
        tensor.ClearField("raw_data")

        with pytest.raises(ValueError, match=r"offset.*exceeds file size"):
            load_external_data_for_tensor(tensor, self.temp_dir)

    def test_length_exceeds_available_data_raises(self) -> None:
        """Length that overflows available data must raise ValueError."""
        array = np.ones((4,), dtype=np.float32)
        tensor = from_array(array, name="weight")
        set_external_data(tensor, location="data.bin")

        data_path = os.path.join(self.temp_dir, "data.bin")
        with open(data_path, "wb") as f:
            f.write(tensor.raw_data)

        file_size = os.path.getsize(data_path)
        # Set length much larger than file
        set_external_data(tensor, location="data.bin", length=file_size * 1000)
        tensor.ClearField("raw_data")

        with pytest.raises(ValueError, match=r"length.*exceeds available data"):
            load_external_data_for_tensor(tensor, self.temp_dir)

    def test_valid_offset_and_length_load_correctly(self) -> None:
        """Valid offset+length within file size should load correctly."""
        array = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        tensor = from_array(array, name="weight")
        raw = tensor.raw_data

        data_path = os.path.join(self.temp_dir, "data.bin")
        with open(data_path, "wb") as f:
            f.write(raw)

        set_external_data(tensor, location="data.bin", offset=0, length=len(raw))
        tensor.ClearField("raw_data")

        load_external_data_for_tensor(tensor, self.temp_dir)
        assert tensor.raw_data == raw


class TestRemoveExternalDataField:
    @staticmethod
    def _make_tensor(entries: Sequence[tuple[str, str]]) -> TensorProto:
        tensor = TensorProto(name="t", data_location=TensorProto.EXTERNAL)
        for key, value in entries:
            entry = tensor.external_data.add()
            entry.key = key
            entry.value = value
        return tensor

    @staticmethod
    def _entries(tensor: TensorProto) -> list[tuple[str, str]]:
        return [(entry.key, entry.value) for entry in tensor.external_data]

    def test_removes_single_entry(self) -> None:
        tensor = self._make_tensor(
            [("location", "a.bin"), ("offset", "0"), ("length", "4")]
        )
        remove_external_data_field(tensor, "offset")
        assert self._entries(tensor) == [("location", "a.bin"), ("length", "4")]

    def test_removes_adjacent_duplicate_entries(self) -> None:
        tensor = self._make_tensor(
            [
                ("location", "a.bin"),
                ("basepath", "x"),
                ("basepath", "y"),
                ("basepath", "z"),
                ("length", "4"),
            ]
        )
        remove_external_data_field(tensor, "basepath")
        assert self._entries(tensor) == [("location", "a.bin"), ("length", "4")]

    def test_missing_key_is_noop(self) -> None:
        tensor = self._make_tensor([("location", "a.bin")])
        remove_external_data_field(tensor, "checksum")
        assert self._entries(tensor) == [("location", "a.bin")]


class TestModelFileAccess:
    def test_model_filename_with_nul_is_rejected(self, tmp_path: Path) -> None:
        (tmp_path / "model.onnx").write_bytes(b"model")
        context = external_data_helper._ExternalDataContext(str(tmp_path))
        # A native open would stop at the NUL and open 'model.onnx' instead.
        with pytest.raises(checker.ValidationError, match="NUL"):
            context.open_model_file("model.onnx\0ignored")

    @pytest.mark.skipif(os.name != "nt", reason="Windows drive-relative paths")
    @pytest.mark.parametrize(
        "path_kind", ["relative", "drive_relative", "rooted", "absolute"]
    )
    def test_windows_model_path_forms(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_kind: str
    ) -> None:
        monkeypatch.chdir(tmp_path)
        destination = str(tmp_path / "model.onnx")
        drive, tail = os.path.splitdrive(destination)
        path = {
            "relative": "model.onnx",
            "drive_relative": drive + "model.onnx",
            "rooted": tail,
            "absolute": destination,
        }[path_kind]
        assert onnx._get_file_path(path) == destination
        model = helper.make_model(helper.make_graph([], "test", [], []))
        onnx.save_model(model, path)
        assert onnx.load_model(path) == model

    @pytest.mark.skipif(
        os.name == "nt", reason="POSIX symlink and '..' lookup semantics"
    )
    @pytest.mark.parametrize("relative", [True, False])
    @pytest.mark.parametrize("named_file", [True, False])
    def test_symlink_dotdot_selects_model_and_sidecar_directory(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        relative: bool,
        named_file: bool,
    ) -> None:
        base = tmp_path / "base"
        other = tmp_path / "other"
        base.mkdir()
        (other / "subdir").mkdir(parents=True)
        (base / "link").symlink_to(other / "subdir", target_is_directory=True)
        sentinel = b"do not overwrite the lexically normalized path"
        (base / "model.onnx").write_bytes(sentinel)
        monkeypatch.chdir(tmp_path)
        path = os.path.join("base", "link", "..", "model.onnx")
        if not relative:
            path = os.path.join(str(tmp_path), path)
        values = np.arange(6, dtype=np.float32)
        model = helper.make_model(
            helper.make_graph([], "test", [], [], [from_array(values, name="weight")])
        )
        if named_file:
            with open(path, "wb") as stream:
                onnx.save_model(
                    model,
                    stream,
                    save_as_external_data=True,
                    location="weights.bin",
                    size_threshold=0,
                )
            with open(path, "rb") as stream:
                loaded = onnx.load_model(stream)
        else:
            onnx.save_model(
                model,
                path,
                save_as_external_data=True,
                location="weights.bin",
                size_threshold=0,
            )
            loaded = onnx.load_model(path)
        np.testing.assert_array_equal(to_array(loaded.graph.initializer[0]), values)
        assert (base / "model.onnx").read_bytes() == sentinel
        assert not (base / "weights.bin").exists()
        assert (other / "weights.bin").read_bytes() == values.tobytes()

    @pytest.mark.parametrize("use_container", [True, False])
    def test_file_created_during_serialization_is_not_overwritten(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_container: bool
    ) -> None:
        destination = tmp_path / "model.onnx"
        sentinel = b"file created by another writer"
        model = helper.make_model(helper.make_graph([], "test", [], []))
        serialize = ModelProto.SerializeToString

        def create_destination(proto, *args, **kwargs):
            destination.write_bytes(sentinel)
            return serialize(proto, *args, **kwargs)

        monkeypatch.setattr(ModelProto, "SerializeToString", create_destination)
        if use_container:
            save = model_container.make_large_model(model.graph).save
        else:
            save = partial(onnx.save_model, model)
        with pytest.raises(checker.ValidationError):
            save(str(destination))

        assert destination.read_bytes() == sentinel

    @pytest.mark.parametrize("existing", [True, False])
    def test_serialization_failure_preserves_model_destination(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: bool
    ) -> None:
        destination = tmp_path / "model.onnx"
        sentinel = b"existing model must survive"
        if existing:
            destination.write_bytes(sentinel)
        model = helper.make_model(helper.make_graph([], "test", [], []))

        def fail_serialization(*_args, **_kwargs):
            raise RuntimeError("Cannot serialize model")

        monkeypatch.setattr(
            onnx._get_serializer("protobuf"), "serialize_proto", fail_serialization
        )
        with pytest.raises(RuntimeError, match="Cannot serialize model"):
            onnx.save_model(model, destination)
        if existing:
            assert destination.read_bytes() == sentinel
        else:
            assert not destination.exists()

    @pytest.mark.skipif(os.name == "nt", reason="Requires POSIX file permissions")
    @pytest.mark.parametrize("named_file", [True, False])
    def test_save_write_only_model_with_external_data(
        self, tmp_path: Path, named_file: bool
    ) -> None:
        destination = tmp_path / "model.onnx"
        destination.write_bytes(b"stale data" * 1000)
        destination.chmod(0o200)
        try:
            if os.access(destination, os.R_OK):
                pytest.skip("Current user can bypass read permission checks")
            values = np.arange(6, dtype=np.float32)
            model = helper.make_model(
                helper.make_graph(
                    [], "test", [], [], [from_array(values, name="weight")]
                )
            )
            if named_file:
                with open(destination, "wb") as stream:
                    onnx.save_model(
                        model,
                        stream,
                        save_as_external_data=True,
                        location="weights.bin",
                        size_threshold=0,
                    )
            else:
                onnx.save_model(
                    model,
                    destination,
                    save_as_external_data=True,
                    location="weights.bin",
                    size_threshold=0,
                )
        finally:
            destination.chmod(0o600)
        loaded = onnx.load_model(destination)
        np.testing.assert_array_equal(to_array(loaded.graph.initializer[0]), values)

    @pytest.mark.skipif(os.name == "nt", reason="Requires POSIX FIFOs")
    @pytest.mark.parametrize(
        "operation",
        [
            "load_model",
            "load_tensor",
            "load_tensors",
            "load_container",
            "load_main",
            "save_main",
            "check_main",
        ],
    )
    def test_fifo_is_rejected_without_blocking(
        self, tmp_path: Path, operation: str
    ) -> None:
        values = np.arange(6, dtype=np.float32)
        tensor = from_array(values, name="weight")
        set_external_data(tensor, location="weights.bin")
        tensor.ClearField("raw_data")
        model = helper.make_model(helper.make_graph([], "test", [], [], [tensor]))
        (tmp_path / "model.onnx").write_bytes(model.SerializeToString())
        os.mkfifo(tmp_path / "weights.bin")
        os.mkfifo(tmp_path / "main.onnx")
        # Keep a regression bounded even if the native open blocks with the GIL held.
        script = """
import os
import sys
import onnx
from onnx import external_data_helper, model_container

operation = sys.argv[1]
base = sys.argv[2]
try:
    if operation == "load_model":
        onnx.load_model(os.path.join(base, "model.onnx"))
    elif operation == "load_container":
        model_container.ModelContainer().load(os.path.join(base, "model.onnx"))
    elif operation == "load_main":
        onnx.load_model(os.path.join(base, "main.onnx"))
    elif operation == "save_main":
        onnx.save_model(onnx.ModelProto(), os.path.join(base, "main.onnx"))
    elif operation == "check_main":
        onnx.checker.check_model(os.path.join(base, "main.onnx"))
    else:
        model = onnx.load_model(os.path.join(base, "model.onnx"), load_external_data=False)
        if operation == "load_tensor":
            external_data_helper.load_external_data_for_tensor(model.graph.initializer[0], base)
        else:
            external_data_helper.load_external_data_for_model(model, base)
except onnx.checker.ValidationError:
    pass
else:
    raise AssertionError("FIFO was accepted")
"""
        result = subprocess.run(  # noqa: S603 - fixed script and parametrized test operations
            [sys.executable, "-c", script, operation, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr


def test_save_model_pins_main_model_and_external_data_to_same_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replacing the output directory before the model write must not split the output."""
    base_path = tmp_path / "output"
    original_path = tmp_path / "output-original"
    base_path.mkdir()
    model_path = base_path / "model.onnx"
    model, _ = _make_external_data_test_model()
    original_context = onnx._ExternalDataContext
    replaced = False

    class ReplacingContext:
        def __init__(self, base_dir: str) -> None:
            self._context = original_context(base_dir)

        def open(self, location: str, tensor_name: str, read_only: bool) -> int:
            return self._context.open(location, tensor_name, read_only)

        def open_existing_model_file_for_write(self, location: str) -> int:
            nonlocal replaced
            try:
                return self._context.open_existing_model_file_for_write(location)
            finally:
                if not replaced:
                    base_path.rename(original_path)
                    base_path.mkdir()
                    replaced = True

        def create_model_file(self, location: str) -> int:
            return self._context.create_model_file(location)

    monkeypatch.setattr(onnx, "_ExternalDataContext", ReplacingContext)
    try:
        onnx.save_model(
            model,
            model_path,
            save_as_external_data=True,
            location="data.bin",
        )

        assert (original_path / "model.onnx").is_file()
        assert (original_path / "data.bin").is_file()
        assert not (base_path / "model.onnx").exists()
        assert not (base_path / "data.bin").exists()
    finally:
        if replaced:
            shutil.rmtree(base_path)
            original_path.rename(base_path)


def test_main_model_filename_may_contain_two_dots(tmp_path: Path) -> None:
    """Model filenames containing two dots remain valid."""
    model, _ = _make_external_data_test_model()
    model_path = tmp_path / "model..onnx"

    onnx.save_model(model, model_path)

    loaded = onnx.load_model(model_path)
    assert loaded.graph.name == model.graph.name


@pytest.mark.parametrize("mode", ["wb", "w+b"])
def test_named_model_file_object_saves_external_data(tmp_path: Path, mode: str) -> None:
    """A verified named output handle and its sidecars share one authority."""
    model, array = _make_external_data_test_model()
    model_path = tmp_path / "model.onnx"
    with open(model_path, mode) as model_file:
        onnx.save_model(
            model,
            model_file,
            save_as_external_data=True,
            location="data.bin",
        )

    loaded = onnx.load_model(model_path)
    np.testing.assert_allclose(to_array(loaded.graph.initializer[0]), array)


def _named_output_for_other_file(tmp_path: Path) -> io.FileIO:
    """Return a handle writing 'other.onnx' whose name claims 'model.onnx'."""
    (tmp_path / "model.onnx").write_bytes(b"sentinel")
    model_file = open(tmp_path / "other.onnx", "wb", buffering=0)  # noqa: SIM115
    model_file.name = str(tmp_path / "model.onnx")
    return model_file


def test_named_output_identity_mismatch_rejects_external_data(
    tmp_path: Path,
) -> None:
    """Sidecars are not written beside a pathname that names another file."""
    model, _ = _make_external_data_test_model()
    with (
        _named_output_for_other_file(tmp_path) as model_file,
        pytest.raises(ValueError, match="named model file object"),
    ):
        onnx.save_model(
            model,
            model_file,
            save_as_external_data=True,
            location="data.bin",
        )

    assert not (tmp_path / "data.bin").exists()
    assert (tmp_path / "model.onnx").read_bytes() == b"sentinel"
    assert (tmp_path / "other.onnx").read_bytes() == b""


def test_named_output_identity_mismatch_saves_model_without_external_data(
    tmp_path: Path,
) -> None:
    """A model without external data needs no directory authority."""
    model = helper.make_model(helper.make_graph([], "test", [], []))
    with _named_output_for_other_file(tmp_path) as model_file:
        onnx.save_model(model, model_file)

    assert (tmp_path / "model.onnx").read_bytes() == b"sentinel"
    assert onnx.load_model(tmp_path / "other.onnx") == model


def test_save_model_filename_with_nul_preserves_prefix_file(
    tmp_path: Path,
) -> None:
    """A NUL in the output name must not truncate it to an existing file."""
    model = helper.make_model(helper.make_graph([], "test", [], []))
    (tmp_path / "model.onnx").write_bytes(b"sentinel")

    with pytest.raises((ValueError, checker.ValidationError)):
        onnx.save_model(model, str(tmp_path / "model.onnx") + "\0ignored")

    assert (tmp_path / "model.onnx").read_bytes() == b"sentinel"
    assert sorted(os.listdir(tmp_path)) == ["model.onnx"]


def _make_sidecar_test_model(
    sizes: Sequence[int] = (1000, 300, 2000),
) -> tuple[ModelProto, dict[str, np.ndarray]]:
    """A model with one float32 initializer per size, each with distinct values."""
    arrays = {
        f"w{i}": np.arange(size, dtype=np.float32) + 1000 * i
        for i, size in enumerate(sizes)
    }
    graph = helper.make_graph(
        nodes=[],
        name="sidecars",
        inputs=[],
        outputs=[],
        initializer=[from_array(array, name) for name, array in arrays.items()],
    )
    return helper.make_model(graph), arrays


def _external_data_fields(tensor: TensorProto) -> dict[str, str]:
    return {entry.key: entry.value for entry in tensor.external_data}


def _assert_model_data(path: Path, arrays: dict[str, np.ndarray]) -> None:
    model = onnx.load(str(path))
    assert {
        tensor.name: to_array(tensor).tolist() for tensor in model.graph.initializer
    } == {name: array.tolist() for name, array in arrays.items()}


class TestSaveTruncatesSidecars:
    """A save replaces the contents of each sidecar it writes.

    Within one save, a sidecar is truncated the first time it is opened, and
    later tensors of the same save append to it.
    """

    def test_resave_to_same_path_keeps_sidecar_size(self, tmp_path: Path) -> None:
        model, arrays = _make_sidecar_test_model()
        model_path = tmp_path / "model.onnx"
        onnx.save_model(
            model, str(model_path), save_as_external_data=True, location="w.bin"
        )
        size = (tmp_path / "w.bin").stat().st_size
        assert size == sum(array.nbytes for array in arrays.values())

        for _ in range(2):
            onnx.save_model(
                onnx.load(str(model_path)),
                str(model_path),
                save_as_external_data=True,
                location="w.bin",
            )
            assert (tmp_path / "w.bin").stat().st_size == size
            _assert_model_data(model_path, arrays)

    def test_save_replaces_unrelated_existing_file(self, tmp_path: Path) -> None:
        (tmp_path / "w.bin").write_bytes(b"unrelated" * 1000)
        model, arrays = _make_sidecar_test_model()
        onnx.save_model(
            model,
            str(tmp_path / "model.onnx"),
            save_as_external_data=True,
            location="w.bin",
        )
        assert (tmp_path / "w.bin").read_bytes() == b"".join(
            array.tobytes() for array in arrays.values()
        )
        _assert_model_data(tmp_path / "model.onnx", arrays)

    def test_tensors_in_one_file_have_consecutive_offsets(self, tmp_path: Path) -> None:
        (tmp_path / "w.bin").write_bytes(b"stale" * 100)
        model, arrays = _make_sidecar_test_model()
        model_path = tmp_path / "model.onnx"
        onnx.save_model(
            model, str(model_path), save_as_external_data=True, location="w.bin"
        )
        loaded = onnx.load(str(model_path), load_external_data=False)
        offset = 0
        for tensor, array in zip(
            loaded.graph.initializer, arrays.values(), strict=True
        ):
            fields = _external_data_fields(tensor)
            assert fields["location"] == "w.bin"
            assert int(fields["offset"]) == offset
            assert int(fields["length"]) == array.nbytes
            offset += array.nbytes
        assert (tmp_path / "w.bin").stat().st_size == offset

    def test_several_locations(self, tmp_path: Path) -> None:
        model, arrays = _make_sidecar_test_model()
        for name in arrays:
            (tmp_path / name).write_bytes(b"stale" * 1000)
        model_path = tmp_path / "model.onnx"
        for _ in range(2):
            onnx.save_model(
                model,
                str(model_path),
                save_as_external_data=True,
                all_tensors_to_one_file=False,
                size_threshold=0,
            )
            for name, array in arrays.items():
                assert (tmp_path / name).read_bytes() == array.tobytes()
            _assert_model_data(model_path, arrays)
            model = onnx.load(str(model_path))

    def test_write_external_data_tensors_truncates_each_file_once(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "a.bin").write_bytes(b"stale" * 1000)
        (tmp_path / "b.bin").write_bytes(b"stale" * 1000)
        model, arrays = _make_sidecar_test_model()
        w0, w1, w2 = model.graph.initializer
        # './a.bin' and 'a.bin' name one file, which must be truncated only once.
        # Tensors are written in location order, so w0 comes first.
        set_external_data(w0, "./a.bin")
        set_external_data(w1, "a.bin")
        set_external_data(w2, "b.bin")
        write_external_data_tensors(model, str(tmp_path))
        assert (tmp_path / "a.bin").read_bytes() == (
            arrays["w0"].tobytes() + arrays["w1"].tobytes()
        )
        assert (tmp_path / "b.bin").read_bytes() == arrays["w2"].tobytes()
        assert [int(_external_data_fields(t)["offset"]) for t in (w0, w1, w2)] == [
            0,
            arrays["w0"].nbytes,
            0,
        ]
        for tensor in (w0, w1, w2):
            assert not tensor.HasField("raw_data")
        load_external_data_for_model(model, str(tmp_path))
        assert [to_array(t).tolist() for t in (w0, w1, w2)] == [
            array.tolist() for array in arrays.values()
        ]

    @pytest.mark.skipif(os.name == "nt", reason="symlinks and hardlinks on POSIX")
    @pytest.mark.parametrize("link", ["symlink", "hardlink"])
    def test_linked_sidecar_is_rejected_without_truncation(
        self, tmp_path: Path, link: str
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        target = outside / "secret.bin"
        target.write_bytes(b"secret")
        save_dir = tmp_path / "save"
        save_dir.mkdir()
        if link == "symlink":
            (save_dir / "w.bin").symlink_to(target)
        else:
            os.link(target, save_dir / "w.bin")
        model, _ = _make_sidecar_test_model()
        with pytest.raises(checker.ValidationError):
            onnx.save_model(
                model,
                str(save_dir / "model.onnx"),
                save_as_external_data=True,
                location="w.bin",
            )
        assert target.read_bytes() == b"secret"

    def test_save_external_data_still_appends(self, tmp_path: Path) -> None:
        (tmp_path / "w.bin").write_bytes(b"keep")
        tensor = from_array(np.arange(4, dtype=np.float32), "t")
        set_external_data(tensor, "w.bin")
        save_external_data(tensor, str(tmp_path))
        assert (tmp_path / "w.bin").read_bytes() == b"keep" + np.arange(
            4, dtype=np.float32
        ).tobytes()
        assert _external_data_fields(tensor)["offset"] == "4"


class TestSaveWithUnloadedExternalData:
    """Truncating a sidecar must never destroy data the model still refers to.

    A model loaded with load_external_data=False keeps referring to its sidecar.
    A save that would truncate that file fails before changing any file.
    """

    @pytest.fixture
    def saved(self, tmp_path: Path) -> tuple[Path, dict[str, np.ndarray]]:
        model, arrays = _make_sidecar_test_model()
        model_path = tmp_path / "model.onnx"
        onnx.save_model(
            model, str(model_path), save_as_external_data=True, location="w.bin"
        )
        return model_path, arrays

    @pytest.mark.parametrize("reference", ["w.bin", "./w.bin"])
    def test_save_over_unloaded_data_fails_without_changes(
        self, saved: tuple[Path, dict[str, np.ndarray]], reference: str
    ) -> None:
        model_path, arrays = saved
        tmp_path = model_path.parent
        model = onnx.load(str(model_path), load_external_data=False)
        for tensor in model.graph.initializer:
            for entry in tensor.external_data:
                if entry.key == "location":
                    entry.value = reference
        new = np.full((500,), 7, dtype=np.float32)
        model.graph.initializer.append(from_array(new, "new"))
        before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
        model_before = model.SerializeToString()

        with pytest.raises(checker.ValidationError, match="is not loaded"):
            onnx.save_model(
                model, str(model_path), save_as_external_data=True, location="w.bin"
            )
        assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
        # The failed save does not leave the model half converted.
        assert model.SerializeToString() == model_before
        converted = ModelProto()
        converted.CopyFrom(model)
        set_external_data(converted.graph.initializer[-1], "w.bin")
        converted_before = converted.SerializeToString()
        with pytest.raises(checker.ValidationError, match="is not loaded"):
            write_external_data_tensors(converted, str(tmp_path))
        assert converted.SerializeToString() == converted_before
        assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
        _assert_model_data(model_path, arrays)

        # Loading the data first makes the same save succeed.
        load_external_data_for_model(model, str(tmp_path))
        onnx.save_model(
            model, str(model_path), save_as_external_data=True, location="w.bin"
        )
        _assert_model_data(model_path, {**arrays, "new": new})
        assert (tmp_path / "w.bin").stat().st_size == sum(
            array.nbytes for array in arrays.values()
        ) + new.nbytes

    def test_save_to_other_file_keeps_unloaded_data(
        self, saved: tuple[Path, dict[str, np.ndarray]]
    ) -> None:
        model_path, arrays = saved
        tmp_path = model_path.parent
        sidecar = (tmp_path / "w.bin").read_bytes()
        model = onnx.load(str(model_path), load_external_data=False)
        new = np.full((500,), 7, dtype=np.float32)
        model.graph.initializer.append(from_array(new, "new"))
        onnx.save_model(
            model, str(model_path), save_as_external_data=True, location="new.bin"
        )
        assert (tmp_path / "w.bin").read_bytes() == sidecar
        assert (tmp_path / "new.bin").read_bytes() == new.tobytes()
        _assert_model_data(model_path, {**arrays, "new": new})

    def test_resave_without_new_data_keeps_sidecar(
        self, saved: tuple[Path, dict[str, np.ndarray]]
    ) -> None:
        # Nothing is written to w.bin, so it is neither truncated nor checked.
        model_path, arrays = saved
        sidecar = (model_path.parent / "w.bin").read_bytes()
        model = onnx.load(str(model_path), load_external_data=False)
        onnx.save_model(
            model, str(model_path), save_as_external_data=True, location="w.bin"
        )
        assert (model_path.parent / "w.bin").read_bytes() == sidecar
        _assert_model_data(model_path, arrays)


class TestFailedSaveLeavesModelUnchanged:
    def test_write_failure_keeps_metadata_and_raw_data(self, tmp_path: Path) -> None:
        model, _ = _make_sidecar_test_model()
        w0, w1, _w2 = model.graph.initializer
        set_external_data(w0, "w.bin", offset=0)
        # w1 is written after w0, and its offset needs more padding than allowed.
        set_external_data(w1, "w.bin", offset=10 * _MAX_EXTERNAL_DATA_PADDING)
        model_before = model.SerializeToString()
        with pytest.raises(checker.ValidationError, match="must be between"):
            write_external_data_tensors(model, str(tmp_path))
        assert model.SerializeToString() == model_before

    def test_save_model_failure_undoes_conversion(self, tmp_path: Path) -> None:
        # A directory named like the sidecar makes writing the sidecar fail.
        (tmp_path / "w.bin").mkdir()
        model, _ = _make_sidecar_test_model()
        model_before = model.SerializeToString()
        with pytest.raises(checker.ValidationError):
            onnx.save_model(
                model,
                str(tmp_path / "model.onnx"),
                save_as_external_data=True,
                location="w.bin",
            )
        assert model.SerializeToString() == model_before
        assert not (tmp_path / "model.onnx").exists()


@pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"), reason="needs /proc/self/fd to count fds"
)
class TestNoDescriptorLeak:
    @pytest.mark.parametrize("operation", ["save", "load"])
    def test_fdopen_failure_closes_descriptor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
    ) -> None:
        tensor = from_array(np.arange(4, dtype=np.float32), "t")
        set_external_data(tensor, "w.bin")
        save_external_data(tensor, str(tmp_path))
        set_external_data(tensor, "w.bin")

        def failing_fdopen(*_args: object, **_kwargs: object) -> None:
            raise OSError("fdopen failed")

        gc.collect()
        run = partial(
            save_external_data
            if operation == "save"
            else load_external_data_for_tensor,
            tensor,
            str(tmp_path),
        )
        open_fds = len(os.listdir("/proc/self/fd"))
        monkeypatch.setattr(os, "fdopen", failing_fdopen)
        with pytest.raises(OSError, match="fdopen failed"):
            run()
        monkeypatch.undo()
        # The traceback keeps the one-shot directory context alive until collected.
        gc.collect()
        assert len(os.listdir("/proc/self/fd")) == open_fds


class TestResaveIgnoresWorkingDirectory:
    """An existing sidecar is replaced wherever the save runs from.

    ONNX 1.18 to 1.23 raised FileExistsError when the location existed relative
    to the current working directory rather than the model's directory.
    """

    def test_resave_from_model_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        model, arrays = _make_sidecar_test_model()
        size = sum(array.nbytes for array in arrays.values())
        onnx.save_model(
            model, "model.onnx", save_as_external_data=True, location="w.bin"
        )
        for _ in range(2):
            onnx.save_model(
                onnx.load("model.onnx"),
                "model.onnx",
                save_as_external_data=True,
                location="w.bin",
            )
            assert (tmp_path / "w.bin").stat().st_size == size
            _assert_model_data(tmp_path / "model.onnx", arrays)
        assert sorted(os.listdir(tmp_path)) == ["model.onnx", "w.bin"]

    def test_convert_then_save_from_model_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model, arrays = _make_sidecar_test_model()
        onnx.save_model(
            model,
            str(tmp_path / "model.onnx"),
            save_as_external_data=True,
            location="w.bin",
        )
        monkeypatch.chdir(tmp_path)
        model = onnx.load("model.onnx")
        convert_model_to_external_data(model, location="w.bin")
        onnx.save_model(model, "model.onnx")
        assert (tmp_path / "w.bin").stat().st_size == sum(
            array.nbytes for array in arrays.values()
        )
        _assert_model_data(tmp_path / "model.onnx", arrays)

    def test_file_in_working_directory_is_irrelevant(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        (cwd / "w.bin").write_bytes(b"unrelated")
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        monkeypatch.chdir(cwd)
        model, arrays = _make_sidecar_test_model()
        onnx.save_model(
            model,
            str(model_dir / "model.onnx"),
            save_as_external_data=True,
            location="w.bin",
        )
        assert (cwd / "w.bin").read_bytes() == b"unrelated"
        _assert_model_data(model_dir / "model.onnx", arrays)


class TestSidecarIsModelFile:
    """A sidecar location that is the model file itself is rejected up front."""

    @staticmethod
    def _snapshot(directory: Path) -> dict[str, bytes]:
        return {
            str(path.relative_to(directory)): path.read_bytes()
            for path in sorted(directory.rglob("*"))
            if path.is_file()
        }

    def _assert_rejected(
        self, model: ModelProto, model_path: Path, **kwargs: Any
    ) -> None:
        before = self._snapshot(model_path.parent)
        model_before = model.SerializeToString()
        with pytest.raises(checker.ValidationError, match="the model file itself"):
            onnx.save_model(model, str(model_path), **kwargs)
        assert self._snapshot(model_path.parent) == before
        assert model.SerializeToString() == model_before

    @pytest.mark.parametrize(
        "location", ["model.onnx", "./model.onnx", "sub/../model.onnx"]
    )
    @pytest.mark.parametrize("existing", [False, True])
    def test_location_naming_model_is_rejected(
        self, tmp_path: Path, location: str, existing: bool
    ) -> None:
        (tmp_path / "sub").mkdir()
        model, _ = _make_sidecar_test_model()
        model_path = tmp_path / "model.onnx"
        if existing:
            onnx.save_model(model, str(model_path))
        self._assert_rejected(
            model, model_path, save_as_external_data=True, location=location
        )
        assert model_path.exists() == existing

    def test_location_differing_in_case(self, tmp_path: Path) -> None:
        model, arrays = _make_sidecar_test_model()
        model_path = tmp_path / "model.onnx"
        # Without a model file to compare with, names are compared ignoring case.
        self._assert_rejected(
            model, model_path, save_as_external_data=True, location="MODEL.onnx"
        )
        onnx.save_model(model, str(model_path))
        if (tmp_path / "MODEL.onnx").exists():
            # A case-insensitive file system: both names are the same file.
            self._assert_rejected(
                model, model_path, save_as_external_data=True, location="MODEL.onnx"
            )
        else:
            onnx.save_model(
                model,
                str(model_path),
                save_as_external_data=True,
                location="MODEL.onnx",
            )
            _assert_model_data(model_path, arrays)

    def test_tensor_named_like_model(self, tmp_path: Path) -> None:
        model, _ = _make_sidecar_test_model()
        model.graph.initializer[1].name = "model.onnx"
        model_path = tmp_path / "model.onnx"
        onnx.save_model(model, str(model_path))
        self._assert_rejected(
            model,
            model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=False,
            size_threshold=0,
        )

    def test_convert_then_save(self, tmp_path: Path) -> None:
        model, _ = _make_sidecar_test_model()
        convert_model_to_external_data(model, location="model.onnx")
        self._assert_rejected(model, tmp_path / "model.onnx")
        assert os.listdir(tmp_path) == []

    def test_write_external_data_tensors_then_save(self, tmp_path: Path) -> None:
        # write_external_data_tensors does not know the model path; the separate
        # model save must not overwrite the data it wrote.
        model, arrays = _make_sidecar_test_model()
        for tensor in model.graph.initializer:
            set_external_data(tensor, "model.onnx")
        write_external_data_tensors(model, str(tmp_path))
        data = (tmp_path / "model.onnx").read_bytes()
        assert data == b"".join(array.tobytes() for array in arrays.values())
        self._assert_rejected(model, tmp_path / "model.onnx")
        assert (tmp_path / "model.onnx").read_bytes() == data

    def test_named_file_object(self, tmp_path: Path) -> None:
        model, _ = _make_sidecar_test_model()
        model_before = model.SerializeToString()
        with (
            open(tmp_path / "model.onnx", "wb") as f,
            pytest.raises(checker.ValidationError, match="the model file itself"),
        ):
            onnx.save_model(
                model, f, save_as_external_data=True, location="./model.onnx"
            )
        assert (tmp_path / "model.onnx").read_bytes() == b""
        assert os.listdir(tmp_path) == ["model.onnx"]
        assert model.SerializeToString() == model_before

    @pytest.mark.skipif(os.name == "nt", reason="hard links on POSIX")
    def test_hard_link_to_model(self, tmp_path: Path) -> None:
        model, _ = _make_sidecar_test_model()
        model_path = tmp_path / "model.onnx"
        onnx.save_model(model, str(model_path))
        os.link(model_path, tmp_path / "link.onnx")
        before = self._snapshot(tmp_path)
        model_before = model.SerializeToString()
        # Hard-linked sidecars are rejected before anything is written.
        with pytest.raises(checker.ValidationError, match="hard links"):
            onnx.save_model(
                model,
                str(model_path),
                save_as_external_data=True,
                location="link.onnx",
            )
        assert self._snapshot(tmp_path) == before
        assert model.SerializeToString() == model_before

    @pytest.mark.parametrize("existing", [False, True])
    @pytest.mark.parametrize(
        "location", ["model.onnx.data", "sub/model.onnx", "model.onnx2"]
    )
    def test_other_locations_are_unaffected(
        self, tmp_path: Path, location: str, existing: bool
    ) -> None:
        (tmp_path / "sub").mkdir()
        model, arrays = _make_sidecar_test_model()
        model_path = tmp_path / "model.onnx"
        if existing:
            onnx.save_model(model, str(model_path))
        onnx.save_model(
            model, str(model_path), save_as_external_data=True, location=location
        )
        assert (tmp_path / location).stat().st_size == sum(
            array.nbytes for array in arrays.values()
        )
        _assert_model_data(model_path, arrays)
