# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import runpy
from pathlib import Path


def test_adapter_filenames(tmp_path: Path, capsys) -> None:
    script = Path(__file__).resolve().parents[2] / "tools/check_adapter_filenames.py"
    check_adapter_filenames = runpy.run_path(str(script))["check_adapter_filenames"]
    assert check_adapter_filenames(tmp_path) == 1
    assert "No adapter headers found" in capsys.readouterr().out

    (tmp_path / "adapter.h").touch()
    (tmp_path / "CMakeLists.txt").touch()
    assert check_adapter_filenames(tmp_path) == 0

    (tmp_path / "Attention.h").touch()
    (tmp_path / "other.H").touch()
    assert check_adapter_filenames(tmp_path) == 1
    message = capsys.readouterr().out
    assert "Attention.h" in message
    assert "other.H" in message
