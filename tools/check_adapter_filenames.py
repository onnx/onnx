# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Check version-converter adapter header filenames."""

from __future__ import annotations

from pathlib import Path


def check_adapter_filenames(adapters: Path) -> int:
    headers = [
        path
        for path in adapters.iterdir()
        if path.is_file() and path.suffix.lower() == ".h"
    ]
    if not headers:
        print(f"No adapter headers found in {adapters}")
        return 1
    uppercase_names = sorted(
        path.name for path in headers if path.name != path.name.lower()
    )
    if uppercase_names:
        print(f"Adapter header filenames must be lowercase: {uppercase_names}")
        return 1
    return 0


if __name__ == "__main__":
    adapters = Path(__file__).resolve().parents[1] / "onnx/version_converter/adapters"
    raise SystemExit(check_adapter_filenames(adapters))
