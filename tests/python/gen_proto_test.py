# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for the .proto generator (onnx/gen_proto.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from onnx import gen_proto

PROTO_DIR = Path(__file__).parents[2] / "onnx"


def _run_main(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr("sys.argv", ["gen_proto.py", *args])
    gen_proto.main()


@pytest.mark.parametrize(
    ("args", "stems"),
    [
        (["--lite"], ["onnx", "onnx-operators"]),
        # The committed onnx-data files are the ones written by the ML run.
        (["--lite", "--ml"], ["onnx-ml", "onnx-operators-ml", "onnx-data"]),
    ],
)
def test_main_reproduces_committed_files(
    args: list[str],
    stems: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "new" / "directory"
    _run_main(monkeypatch, *args, "--output", str(output))
    for stem in stems:
        for extension in ("proto", "proto3"):
            name = f"{stem}.{extension}"
            generated = (output / name).read_text(encoding="utf-8")
            committed = (PROTO_DIR / name).read_text(encoding="utf-8")
            assert generated == committed, (
                f"onnx/{name} is outdated, run python onnx/gen_proto.py {' '.join(args)}"
            )


@pytest.mark.parametrize(
    ("args", "module"),
    [([], "onnx_operators_pb2"), (["--ml"], "onnx_operators_ml_pb2")],
)
def test_python_wrapper_imports_the_generated_module(
    args: list[str], module: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_main(monkeypatch, *args, "--output", str(tmp_path), "onnx-operators")
    wrapper = (tmp_path / "onnx_operators_pb.py").read_text(encoding="utf-8")
    assert f"from .{module} import *" in wrapper.splitlines()[-1]
    # Only the requested stem is generated.
    assert not list(tmp_path.glob("onnx-data*"))


@pytest.mark.parametrize("lite", [True, False])
def test_lite_option(
    lite: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = ["--lite"] if lite else []
    _run_main(monkeypatch, *args, "--output", str(tmp_path), "onnx")
    for name in ("onnx.proto", "onnx.proto3"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert ("optimize_for = LITE_RUNTIME" in text) is lite


@pytest.mark.parametrize(
    ("args", "suffix"), [([], ""), (["--ml"], "-ml")], ids=["default", "ml"]
)
def test_custom_package_name(
    args: list[str], suffix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_main(
        monkeypatch,
        *args,
        "--package",
        "custom",
        "--output",
        str(tmp_path),
        "onnx-operators",
    )
    base = f"onnx-operators_custom{suffix}"
    proto = (tmp_path / f"{base}.proto").read_text(encoding="utf-8")
    assert "package custom;" in proto
    assert f'import "onnx/onnx_custom{suffix}.proto";' in proto
    proto3 = (tmp_path / f"{base}.proto3").read_text(encoding="utf-8")
    assert f'import "onnx/onnx_custom{suffix}.proto3";' in proto3
    # The wrappers keep the default names and refer to the renamed files.
    header = (tmp_path / f"onnx-operators{suffix}.pb.h").read_text(encoding="utf-8")
    assert header == f'#pragma once\n#include "{base}.pb.h"\n'
    wrapper = (tmp_path / "onnx_operators_pb.py").read_text(encoding="utf-8")
    module = f"{base}_pb2".replace("-", "_")
    assert f"from .{module} import *" in wrapper


def test_protoc_validates_proto3_and_its_output_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "onnx"
    commands = []

    def fake_run(command: list[str], *, check: bool) -> None:
        assert check
        commands.append(command)
        (output / "onnx.proto3.pb.h").touch()
        (output / "onnx.proto3.pb.cc").touch()

    monkeypatch.setattr(gen_proto.subprocess, "run", fake_run)
    _run_main(
        monkeypatch, "--output", str(output), "--protoc_path", "my-protoc", "onnx"
    )

    root = str(tmp_path)
    assert commands == [
        [
            "my-protoc",
            str(output / "onnx.proto3"),
            "-I",
            root,
            "--cpp_out",
            root,
            "--python_out",
            root,
        ]
    ]
    assert sorted(p.name for p in output.iterdir()) == [
        "onnx.proto",
        "onnx.proto3",
        "onnx_pb.py",
    ]


@pytest.mark.parametrize(
    ("onnx_ml", "expected"),
    [(True, ["before", "ml", "after"]), (False, ["before", "core", "after"])],
)
def test_process_ifs_selects_one_branch(onnx_ml: bool, expected: list[str]) -> None:
    lines = [
        "before",
        "// #if ONNX-ML",
        "ml",
        "// #else",
        "core",
        "// #endif",
        "after",
    ]
    assert list(gen_proto.process_ifs(lines, onnx_ml=onnx_ml)) == expected


@pytest.mark.parametrize(
    "lines",
    [
        ["// #if ONNX-ML", "// #if ONNX-ML"],
        ["// #else"],
        ["// #endif"],
        ["// #if ONNX-ML", "// #else", "// #else"],
    ],
    ids=["nested-if", "else-without-if", "endif-without-if", "second-else"],
)
def test_process_ifs_rejects_unbalanced_directives(lines: list[str]) -> None:
    with pytest.raises(AssertionError):
        list(gen_proto.process_ifs(lines, onnx_ml=True))


def test_convert_to_proto3() -> None:
    lines = [
        'syntax = "proto2";',
        'import "onnx/onnx.proto";',
        "  optional string name = 1;",
        "  repeated int64 dims = 2;",
    ]
    assert list(gen_proto.convert_to_proto3(lines)) == [
        'syntax = "proto3";',
        'import "onnx/onnx.proto3";',
        "  string name = 1;",
        "  repeated int64 dims = 2;",
    ]


def test_translate_rejects_unknown_proto_version() -> None:
    with pytest.raises(AssertionError):
        gen_proto.translate("", proto=4, onnx_ml=False, package_name="onnx")
