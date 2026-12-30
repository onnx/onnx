# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Write Python and C++ statement and branch coverage for the Actions summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def cell(covered: int, total: int) -> str:
    return f"{covered / total:.2%} ({covered:,}/{total:,})" if total else "—"


def summary(python: dict[str, int], cpp: dict[str, int]) -> str:
    # (covered statements, statements, covered branches, branches)
    py = (
        python["covered_lines"],
        python["num_statements"],
        python["covered_branches"],
        python["num_branches"],
    )
    native = (
        cpp["line_covered"],
        cpp["line_total"],
        cpp["branch_covered"],
        cpp["branch_total"],
    )
    combined = tuple(a + b for a, b in zip(py, native, strict=True))
    lines = [
        "## Test coverage",
        "",
        "| Scope | Statements | Branches |",
        "| --- | ---: | ---: |",
    ]
    for label, counts in (("Python", py), ("C++", native), ("Combined", combined)):
        lines.append(f"| {label} | {cell(*counts[:2])} | {cell(*counts[2:])} |")
    notes = (
        "C++ statements are source lines, with template instances merged. C++ "
        "branches exclude those the compiler generates for exception handling. "
        "Python excludes the fuzz harnesses in `onnx/fuzz`.\n\n"
        "Codecov shows a lower percentage because it counts a line as uncovered "
        "when only some of its branches were taken."
    )
    lines += ["", notes]
    return "\n".join(lines)


def main() -> None:
    python_path, cpp_path = map(Path, sys.argv[1:])
    python = json.loads(python_path.read_bytes())["totals"]
    cpp = json.loads(cpp_path.read_bytes())
    sys.stdout.buffer.write((summary(python, cpp) + "\n").encode())


if __name__ == "__main__":
    main()
