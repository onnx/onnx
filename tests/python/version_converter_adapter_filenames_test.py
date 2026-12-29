# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path


def test_adapter_header_filenames_are_lowercase() -> None:
    adapters = (
        Path(__file__).resolve().parents[2] / "onnx" / "version_converter" / "adapters"
    )
    headers = [
        path
        for path in adapters.iterdir()
        if path.is_file() and path.suffix.lower() == ".h"
    ]
    assert headers, f"No adapter headers found in {adapters}"
    uppercase_names = sorted(
        path.name for path in headers if path.name != path.name.lower()
    )
    assert not uppercase_names, (
        f"Adapter header filenames must be lowercase: {uppercase_names}"
    )
