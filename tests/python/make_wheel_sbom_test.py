# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).parents[2]
SCRIPT_PATH = ROOT / "tools" / "make_wheel_sbom.py"
if not SCRIPT_PATH.is_file() or not (ROOT / "sbom.cdx.json").is_file():
    pytest.skip(
        "Repository-only tool is not included in source distributions",
        allow_module_level=True,
    )

SPEC = importlib.util.spec_from_file_location("make_wheel_sbom", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None
make_wheel_sbom = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = make_wheel_sbom
SPEC.loader.exec_module(make_wheel_sbom)

WHEEL_NAME = "onnx_weekly-1.25.0.dev20261213-cp312-abi3-manylinux_2_28_x86_64.whl"
METADATA = """\
Metadata-Version: 2.4
Name: onnx-weekly
Version: 1.25.0.dev20261213
License-Expression: Apache-2.0
Requires-Dist: numpy>=1.26
Requires-Dist: protobuf>=6.31.1
Requires-Dist: ml_dtypes>=0.5.4
Provides-Extra: reference
Requires-Dist: Pillow>=12.2.0; extra == "reference"
"""
WHEEL = """\
Wheel-Version: 1.0
Generator: scikit-build-core
Root-Is-Purelib: false
Tag: cp312-abi3-manylinux_2_28_x86_64
"""


def _write_wheel(
    directory: Path,
    metadata: str = METADATA,
    extra_files: dict[str, bytes] | None = None,
) -> Path:
    embedded = json.loads((ROOT / "sbom.cdx.json").read_text(encoding="utf-8"))
    embedded["metadata"]["component"].update(
        {
            "name": "onnx-weekly",
            "version": "1.25.0.dev20261213",
            "purl": "pkg:pypi/onnx-weekly@1.25.0.dev20261213",
        }
    )
    path = directory / WHEEL_NAME
    dist_info = "onnx_weekly-1.25.0.dev20261213.dist-info"
    with ZipFile(path, "w") as archive:
        archive.writestr(f"{dist_info}/METADATA", metadata)
        archive.writestr(f"{dist_info}/WHEEL", WHEEL)
        archive.writestr(f"{dist_info}/sboms/sbom.cdx.json", json.dumps(embedded))
        for name, data in (extra_files or {}).items():
            archive.writestr(name, data)
    return path


@pytest.fixture
def wheel(tmp_path: Path) -> Path:
    return _write_wheel(tmp_path)


def test_describes_the_wheel_file(wheel: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "SOURCE_DATE_EPOCH"):
        monkeypatch.delenv(variable, raising=False)

    bom = make_wheel_sbom.make_wheel_sbom(wheel)

    component = bom["metadata"]["component"]
    assert component["name"] == "onnx-weekly"
    assert component["version"] == "1.25.0.dev20261213"
    assert component["purl"] == (
        "pkg:pypi/onnx-weekly@1.25.0.dev20261213?file_name=" + WHEEL_NAME
    )
    assert component["hashes"] == [
        {"alg": "SHA-256", "content": hashlib.sha256(wheel.read_bytes()).hexdigest()}
    ]
    assert {"name": "onnx:wheel:tag", "value": "cp312-abi3-manylinux_2_28_x86_64"} in (
        component["properties"]
    )
    assert "externalReferences" not in component
    assert component["licenses"] == [
        {"expression": "Apache-2.0", "acknowledgement": "declared"}
    ]
    assert component["supplier"]["name"] == "ONNX Project"
    assert bom["metadata"]["authors"] == [{"name": "ONNX Project Contributors"}]
    tool = bom["metadata"]["tools"]["components"][0]
    assert (tool["name"], tool["version"]) == (
        "onnx-make-wheel-sbom",
        "1.25.0.dev20261213",
    )
    assert bom["compositions"][0]["aggregate"] == "incomplete"
    assert bom["serialNumber"] == make_wheel_sbom.make_wheel_sbom(wheel)["serialNumber"]


def test_adds_runtime_dependencies(wheel: Path) -> None:
    bom = make_wheel_sbom.make_wheel_sbom(wheel)

    runtime = {c["name"]: c for c in bom["components"] if c.get("isExternal")}
    assert runtime["numpy"]["versionRange"] == "vers:pypi/>=1.26"
    assert runtime["numpy"]["scope"] == "required"
    assert runtime["ml_dtypes"]["purl"] == "pkg:pypi/ml-dtypes"
    assert runtime["Pillow"]["scope"] == "optional"
    assert {"name": "onnx:python:extra", "value": "reference"} in runtime["Pillow"][
        "properties"
    ]
    # The C++ protobuf library and the Python protobuf package stay distinct.
    assert runtime["protobuf"]["bom-ref"] == "pkg:pypi/protobuf"
    refs = [c["bom-ref"] for c in bom["components"]]
    assert len(refs) == len(set(refs))

    root = next(d for d in bom["dependencies"] if d["ref"] == "onnx")
    assert {"abseil-cpp", "pkg:pypi/numpy", "pkg:pypi/pillow"} <= set(root["dependsOn"])


@pytest.mark.parametrize(
    ("specifier", "expected"),
    [
        (">=1.26", "vers:pypi/>=1.26"),
        ("==1.26", "vers:pypi/1.26"),
        # vers requires ascending version order, whatever the PEP 440 order.
        ("<2.0,>=1.26", "vers:pypi/>=1.26|<2.0"),
        (">=1.26,!=1.27.1,<2", "vers:pypi/>=1.26|!=1.27.1|<2"),
        ("!=1.27", "vers:pypi/!=1.27"),
        ("", None),
        ("~=1.26", None),
        ("==1.*", None),
        (">=2.0rc1", None),
        (">=1.26,>=1.30", None),
        ("<1.26,>2", None),
        (">=1.0,<1", None),
    ],
)
def test_vers_range(specifier: str, expected: str | None) -> None:
    assert make_wheel_sbom._vers_range(specifier) == expected


def test_repeated_requirement_gets_unique_references(tmp_path: Path) -> None:
    metadata = METADATA + 'Requires-Dist: numpy>=2; extra == "reference"\n'

    bom = make_wheel_sbom.make_wheel_sbom(_write_wheel(tmp_path, metadata))

    numpy = [c for c in bom["components"] if c["name"] == "numpy"]
    assert [c["scope"] for c in numpy] == ["required", "optional"]
    assert {c["purl"] for c in numpy} == {"pkg:pypi/numpy"}
    refs = [c["bom-ref"] for c in bom["components"]]
    assert len(refs) == len(set(refs))
    root = next(d for d in bom["dependencies"] if d["ref"] == "onnx")
    assert {c["bom-ref"] for c in numpy} <= set(root["dependsOn"])


def _fake_dll(version: tuple[int, int, int, int], company: str) -> bytes:
    """Bytes carrying the version resource fields that DLLs record."""
    fixed_file_info = struct.pack(
        "<4I",
        0xFEEF04BD,
        0x00010000,
        (version[0] << 16) | version[1],
        (version[2] << 16) | version[3],
    )
    company_name = "CompanyName\0".encode("utf-16-le") + b"\0\0"
    company_name += (company + "\0").encode("utf-16-le")
    return b"MZ" + b"\0" * 62 + fixed_file_info + b"\0" * 8 + company_name


def test_lists_libraries_copied_in_by_the_repair_tool(tmp_path: Path) -> None:
    dll = _fake_dll((14, 44, 35211, 0), "Microsoft Corporation")
    so = b"\x7fELF fake shared object"
    wheel = _write_wheel(
        tmp_path,
        extra_files={
            "onnx_weekly.libs/msvcp140-400aa17deeaa4c051cb94131ca31aa1f.dll": dll,
            "onnx_weekly.libs/libgomp-a34b3233.so.1.0.0": so,
            "onnx/.dylibs/libomp.dylib": so,
            "onnx/onnx_cpp2py_export.pyd": so,
        },
    )

    bom = make_wheel_sbom.make_wheel_sbom(wheel)

    copied = {
        c["name"]: c
        for c in bom["components"]
        if c.get("description", "").startswith("Shared library copied")
    }
    assert set(copied) == {"msvcp140.dll", "libgomp.so.1.0.0", "libomp.dylib"}
    msvcp = copied["msvcp140.dll"]
    assert msvcp["version"] == "14.44.35211.0"
    assert msvcp["supplier"] == {"name": "Microsoft Corporation"}
    assert msvcp["hashes"] == [
        {"alg": "SHA-256", "content": hashlib.sha256(dll).hexdigest()}
    ]
    assert "version" not in copied["libgomp.so.1.0.0"]
    root = next(d for d in bom["dependencies"] if d["ref"] == "onnx")
    assert {c["bom-ref"] for c in copied.values()} <= set(root["dependsOn"])


def test_lists_statically_linked_libstdcxx(tmp_path: Path) -> None:
    build_dir = (
        b"/builddir/build/BUILD/gcc-14.2.1-20250110/obj-x86_64-redhat-linux/"
        b"x86_64-redhat-linux/libstdc++-v3/include/bits/fs_path.h"
    )
    comment = (
        b"GCC: (GNU) 14.2.1 20250110 (Red Hat 14.2.1-11)\0"
        b"GCC: (GNU) 8.5.0 20210514 (Red Hat 8.5.0-29)\0"
    )
    wheel = _write_wheel(
        tmp_path,
        extra_files={
            "onnx/onnx_cpp2py_export.abi3.so": b"\x7fELF" + build_dir + b"\0" + comment,
            "onnx/other.abi3.so": b"\x7fELF no static runtime code" + comment,
        },
    )

    bom = make_wheel_sbom.make_wheel_sbom(wheel)

    (libstdcxx,) = [c for c in bom["components"] if c["name"] == "libstdc++"]
    assert libstdcxx["version"] == "14.2.1"
    assert libstdcxx["cpe"] == "cpe:2.3:a:gnu:gcc:14.2.1:*:*:*:*:*:*:*"
    assert {"name": "onnx:gcc:build", "value": "Red Hat 14.2.1-11"} in libstdcxx[
        "properties"
    ]
    assert {
        "name": "onnx:wheel:path",
        "value": "onnx/onnx_cpp2py_export.abi3.so",
    } in libstdcxx["properties"]
    root = next(d for d in bom["dependencies"] if d["ref"] == "onnx")
    assert libstdcxx["bom-ref"] in root["dependsOn"]


def test_keeps_only_the_build_tools_used(wheel: Path) -> None:
    bom = make_wheel_sbom.make_wheel_sbom(wheel, ["protoc-linux-x86_64"])

    excluded = [c["name"] for c in bom["components"] if c.get("scope") == "excluded"]
    assert excluded == ["protoc-linux-x86_64"]
    assert "protoc-win64" not in {d["ref"] for d in bom["dependencies"]}

    with pytest.raises(ValueError, match="protoc-unknown"):
        make_wheel_sbom.make_wheel_sbom(wheel, ["protoc-unknown"])


def test_records_ci_context(wheel: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "onnx/onnx")
    monkeypatch.setenv("GITHUB_SHA", "0123abc")
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1765584000")

    bom = make_wheel_sbom.make_wheel_sbom(wheel)

    assert bom["metadata"]["timestamp"] == "2025-12-13T00:00:00Z"
    assert bom["metadata"]["component"]["externalReferences"] == [
        {
            "type": "vcs",
            "url": "https://github.com/onnx/onnx/tree/0123abc",
            "comment": "Source commit 0123abc",
        },
        {
            "type": "build-system",
            "url": "https://github.com/onnx/onnx/actions/runs/42/attempts/2",
            "comment": "CI run that built the wheel",
        },
    ]


def test_main_writes_sidecar_file(wheel: Path, tmp_path: Path) -> None:
    output_dir = tmp_path / "sboms"

    assert make_wheel_sbom.main([str(wheel), "--output-dir", str(output_dir)]) == 0

    written = json.loads(
        (output_dir / f"{WHEEL_NAME}.cdx.json").read_text(encoding="utf-8")
    )
    assert written["specVersion"] == "1.7"
    assert written["metadata"]["component"]["name"] == "onnx-weekly"
