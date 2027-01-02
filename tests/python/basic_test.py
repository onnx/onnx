# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import io
import os
import pathlib
import stat
import tempfile

import google.protobuf.message
import google.protobuf.text_format
import pytest

import onnx
from onnx import serialization


def _simple_model() -> onnx.ModelProto:
    model = onnx.ModelProto()
    model.ir_version = onnx.IR_VERSION
    model.producer_name = "onnx-test"
    model.graph.name = "test"
    return model


def _simple_tensor() -> onnx.TensorProto:
    return onnx.helper.make_tensor(
        name="test-tensor",
        data_type=onnx.TensorProto.FLOAT,
        dims=(2, 3, 4),
        vals=[x + 0.5 for x in range(24)],
    )


@pytest.mark.parametrize("format", ["protobuf", "textproto", "json", "onnxtxt"])
class TestIO:
    def test_load_model_when_input_is_bytes(self, format) -> None:  # noqa: A002
        proto = _simple_model()
        proto_string = serialization.registry.get(format).serialize_proto(proto)
        loaded_proto = onnx.load_model_from_string(proto_string, format=format)
        assert proto == loaded_proto

    def test_save_and_load_model_when_input_has_read_function(self, format) -> None:  # noqa: A002
        proto = _simple_model()
        # When the proto is a bytes representation provided to `save_model`,
        # it should always be a serialized binary protobuf representation. Aka. format="protobuf"
        # The saved file format is specified by the `format` argument.
        proto_string = serialization.registry.get("protobuf").serialize_proto(proto)
        f = io.BytesIO()
        onnx.save_model(proto_string, f, format=format)
        loaded_proto = onnx.load_model(io.BytesIO(f.getvalue()), format=format)
        assert proto == loaded_proto

    @pytest.mark.parametrize("path_type", [str, pathlib.Path])
    def test_save_and_load_model_when_input_is_file_path(
        self,
        tmp_path,
        format,  # noqa: A002
        path_type,
    ) -> None:
        proto = _simple_model()
        model_path = path_type(tmp_path / "model.onnx")
        onnx.save_model(proto, model_path, format=format)
        loaded_proto = onnx.load_model(model_path, format=format)
        assert proto == loaded_proto


@pytest.mark.parametrize(
    "format",
    [
        "protobuf",
        "textproto",
        "json",
        # The onnxtxt format does not support saving/loading tensors yet
    ],
)
class TestIOTensor:
    """Test loading and saving of TensorProto."""

    def test_load_tensor_when_input_is_bytes(self, format) -> None:  # noqa: A002
        proto = _simple_tensor()
        proto_string = serialization.registry.get(format).serialize_proto(proto)
        loaded_proto = onnx.load_tensor_from_string(proto_string, format=format)
        assert proto == loaded_proto

    def test_save_and_load_tensor_when_input_has_read_function(self, format) -> None:  # noqa: A002
        # Test if input has a read function
        proto = _simple_tensor()
        f = io.BytesIO()
        onnx.save_tensor(proto, f, format=format)
        loaded_proto = onnx.load_tensor(io.BytesIO(f.getvalue()), format=format)
        assert proto == loaded_proto

    @pytest.mark.parametrize("path_type", [str, pathlib.Path])
    def test_save_and_load_tensor_when_input_is_file_path(
        self,
        format,  # noqa: A002
        tmp_path,
        path_type,
    ) -> None:
        # Test if input is a file name
        proto = _simple_tensor()
        model_path = path_type(tmp_path / "model.onnx")
        onnx.save_tensor(proto, model_path, format=format)
        loaded_proto = onnx.load_tensor(model_path, format=format)
        assert proto == loaded_proto


class TestSaveAndLoadFileExtensions:
    def test_save_model_picks_correct_format_from_extension(self) -> None:
        proto = _simple_model()
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, "model.textproto")
            # No format is specified, so the extension should be used to determine the format
            onnx.save_model(proto, model_path)
            loaded_proto = onnx.load_model(model_path, format="textproto")
            assert proto == loaded_proto

    def test_load_model_picks_correct_format_from_extension(self) -> None:
        proto = _simple_model()
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, "model.textproto")
            onnx.save_model(proto, model_path, format="textproto")
            # No format is specified, so the extension should be used to determine the format
            loaded_proto = onnx.load_model(model_path)
            assert proto == loaded_proto

    def test_save_model_uses_format_when_it_is_specified(self) -> None:
        proto = _simple_model()
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, "model.textproto")
            # `format` is specified. It should take precedence over the extension
            onnx.save_model(proto, model_path, format="protobuf")
            loaded_proto = onnx.load_model(model_path, format="protobuf")
            assert proto == loaded_proto
            with pytest.raises(google.protobuf.text_format.ParseError):
                # Loading it as textproto (by file extension) should fail
                onnx.load_model(model_path)

    def test_load_model_uses_format_when_it_is_specified(self) -> None:
        proto = _simple_model()
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, "model.protobuf")
            onnx.save_model(proto, model_path)
            with pytest.raises(google.protobuf.text_format.ParseError):
                # `format` is specified. It should take precedence over the extension
                # Loading it as textproto should fail
                onnx.load_model(model_path, format="textproto")

            loaded_proto = onnx.load_model(model_path, format="protobuf")
            assert proto == loaded_proto

    def test_load_and_save_model_to_path_without_specifying_extension_succeeds(
        self,
    ) -> None:
        proto = _simple_model()
        with tempfile.TemporaryDirectory() as temp_dir:
            # No extension is specified
            model_path = os.path.join(temp_dir, "model")
            onnx.save_model(proto, model_path, format="textproto")
            with pytest.raises(google.protobuf.message.DecodeError):
                # `format` is not specified. load_model should assume protobuf
                # and fail to load it
                onnx.load_model(model_path)

            loaded_proto = onnx.load_model(model_path, format="textproto")
            assert proto == loaded_proto

    def test_load_and_save_model_without_specifying_extension_or_format_defaults_to_protobuf(
        self,
    ) -> None:
        proto = _simple_model()
        with tempfile.TemporaryDirectory() as temp_dir:
            # No extension is specified
            model_path = os.path.join(temp_dir, "model")
            onnx.save_model(proto, model_path)
            with pytest.raises(google.protobuf.text_format.ParseError):
                # The model is saved as protobuf, so loading it as textproto should fail
                onnx.load_model(model_path, format="textproto")

            loaded_proto = onnx.load_model(model_path)
            assert proto == loaded_proto
            loaded_proto_as_explicitly_protobuf = onnx.load_model(
                model_path, format="protobuf"
            )
            assert proto == loaded_proto_as_explicitly_protobuf


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs O_NOFOLLOW")
class TestSaveToPathDoesNotFollowSymlinks:
    """A symlink at the output name must not make a save truncate its target."""

    @pytest.mark.parametrize(
        "save",
        [
            lambda path: onnx.save_model(_simple_model(), path),
            lambda path: onnx.save_tensor(_simple_tensor(), path),
        ],
        ids=["save_model", "save_tensor"],
    )
    def test_symlink_to_regular_file_is_refused(self, tmp_path, save) -> None:
        target = tmp_path / "target.bin"
        target.write_bytes(b"KEEP")
        link = tmp_path / "model.onnx"
        link.symlink_to(target)
        with pytest.raises(OSError, match="Refusing to write through a symlink"):
            save(link)
        assert target.read_bytes() == b"KEEP"
        assert link.is_symlink()

    def test_dangling_symlink_is_refused_without_creating_target(
        self, tmp_path
    ) -> None:
        target = tmp_path / "missing.onnx"
        link = tmp_path / "model.onnx"
        link.symlink_to(target)
        with pytest.raises(OSError, match="Refusing to write through a symlink"):
            onnx.save_model(_simple_model(), link)
        assert not target.exists()

    def test_symlink_to_character_device_is_written(self, tmp_path) -> None:
        link = tmp_path / "model.onnx"
        link.symlink_to(os.devnull)
        onnx.save_model(_simple_model(), link)

    def test_symlinked_directory_is_followed(self, tmp_path) -> None:
        real = tmp_path / "real"
        real.mkdir()
        (tmp_path / "alias").symlink_to(real, target_is_directory=True)
        onnx.save_model(_simple_model(), tmp_path / "alias" / "model.onnx")
        assert onnx.load_model(real / "model.onnx") == _simple_model()

    def test_new_file_mode_follows_umask(self, tmp_path) -> None:
        old_umask = os.umask(0o022)
        try:
            onnx.save_model(_simple_model(), tmp_path / "model.onnx")
        finally:
            os.umask(old_umask)
        assert stat.S_IMODE((tmp_path / "model.onnx").stat().st_mode) == 0o644

    def test_existing_file_is_truncated(self, tmp_path) -> None:
        path = tmp_path / "model.onnx"
        path.write_bytes(b"x" * 4096)
        os.link(path, tmp_path / "second_link.onnx")
        onnx.save_model(_simple_model(), path)
        assert onnx.load_model(path) == _simple_model()


class TestBasicFunctions:
    def test_load_and_save_aliases_are_public(self) -> None:
        assert "load" in onnx.__all__
        assert "save" in onnx.__all__
        assert onnx.load is onnx.load_model
        assert onnx.save is onnx.save_model

    def test_version_exists(self) -> None:
        model = onnx.ModelProto()
        # When we create it, graph should not have a version string.
        assert not model.HasField("ir_version")
        # We should touch the version so it is annotated with the current
        # ir version of the running ONNX
        model.ir_version = onnx.IR_VERSION
        model_string = model.SerializeToString()
        model.ParseFromString(model_string)
        assert model.HasField("ir_version")
        # Check if the version is correct.
        assert model.ir_version == onnx.IR_VERSION

    def test_model_and_graph_repr(self) -> None:
        # Check if the __repr__ methods work without error
        model = _simple_model()
        model_repr = repr(model)
        assert (
            model_repr
            == "ModelProto(ir_version=14, producer_name='onnx-test', graph=GraphProto('test'))"
        )

        text_model = """
           <
             ir_version: 10,
             opset_import: [ "" : 19]
           >
           agraph (float[N] X) => (float[N] C)
           <
             float[1] weight = {1}
           >
           {
              C = Cast<to=1>(X)
           }
        """
        model = onnx.parser.parse_model(text_model)
        model_repr = repr(model)
        assert (
            model_repr
            == "ModelProto(ir_version=10, opset_import={'': 19}, graph=GraphProto('agraph', input=<1 inputs>, output=<1 outputs>, initializer=<1 initializers>, node=<1 nodes>))"
        )

        graph_repr = repr(model.graph)
        assert (
            graph_repr
            == "GraphProto('agraph', input=<1 inputs>, output=<1 outputs>, initializer=<1 initializers>, node=<1 nodes>)"
        )

    def test_function_repr(self) -> None:
        text = """
            <
            ir_version: 9,
            opset_import: [ "" : 15, "custom_domain" : 1],
            producer_name: "FunctionProtoTest",
            producer_version: "1.0",
            model_version: 1,
            doc_string: "A test model for model local functions."
          >
         agraph (float[N] x) => (float[N] out)
         {
            out = custom_domain.Selu<alpha=2.0, gamma=3.0>(x)
         }
         <
         domain: "custom_domain",
         opset_import: [ "" : 15],
         doc_string: "Test function proto"
         >
           Selu
           <alpha: float=1.67326319217681884765625, gamma: float=1.05070102214813232421875>
           (X) => (C)
           {
               constant_alpha = Constant<value_float: float=@alpha>()
               constant_gamma = Constant<value_float: float=@gamma>()
               alpha_x = CastLike(constant_alpha, X)
               gamma_x = CastLike(constant_gamma, X)
               exp_x = Exp(X)
               alpha_x_exp_x = Mul(alpha_x, exp_x)
               alpha_x_exp_x_ = Sub(alpha_x_exp_x, alpha_x)
               neg = Mul(gamma_x, alpha_x_exp_x_)
               pos = Mul(gamma_x, X)
               _zero = Constant<value_float=0.0>()
               zero = CastLike(_zero, X)
               less_eq = LessOrEqual(X, zero)
               C = Where(less_eq, neg, pos)
           }
        """
        model = onnx.parser.parse_model(text)
        assert (
            repr(model)
            == "ModelProto(ir_version=9, opset_import={'': 15, 'custom_domain': 1}, producer_name='FunctionProtoTest', producer_version='1.0', graph=GraphProto('agraph', input=<1 inputs>, output=<1 outputs>, node=<1 nodes>), functions=<1 functions>)"
        )
        function_repr = repr(model.functions[0])
        assert (
            function_repr
            == "FunctionProto('Selu', domain='custom_domain', opset_import={'': 15}, input=<1 inputs>, output=<1 outputs>, node=<13 nodes>)"
        )
