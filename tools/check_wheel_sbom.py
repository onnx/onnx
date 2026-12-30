# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Verify that the embedded CycloneDX SBOM identifies the built wheel."""

from __future__ import annotations

import json
import sys
from email import message_from_bytes
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile


def check_wheel(wheel: Path) -> None:
    with ZipFile(wheel) as archive:
        (metadata_path,) = (
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = message_from_bytes(archive.read(metadata_path))
        dist_info = metadata_path.rsplit("/", 1)[0]
        sbom = json.loads(archive.read(f"{dist_info}/sboms/sbom.cdx.json"))

    name = metadata["Name"]
    version = metadata["Version"]
    expected = {
        "name": name,
        "version": version,
        "purl": f"pkg:pypi/{name}@{quote(version, safe='')}",
    }
    component = sbom["metadata"]["component"]
    for field, value in expected.items():
        if component.get(field) != value:
            raise ValueError(
                f"{wheel.name}: SBOM {field} is {component.get(field)!r}, expected {value!r}"
            )


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        check_wheel(Path(filename))
