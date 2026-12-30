# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Compare two Pyrefly public type coverage reports for the Actions summary."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Counts:
    total: int = 0
    annotated: int = 0
    strict: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(
            self.total + other.total,
            self.annotated + other.annotated,
            self.strict + other.strict,
        )

    def format(self, count: int) -> str:
        if not self.total:
            return "—"
        return f"{count / self.total:.2%} ({count:,}/{self.total:,})"


def read_report(path: Path) -> dict[str, Counts]:
    modules: dict[str, Counts] = {}
    for module in json.loads(path.read_bytes())["module_reports"]:
        name = module["name"]
        counts = Counts(
            module["n_typable"],
            module["n_typed"] + module["n_any"],
            module["n_typed"],
        )
        modules[name] = modules.get(name, Counts()) + counts
    return modules


def row(label: str, base: Counts, head: Counts) -> str:
    return (
        f"| {label} | {base.format(base.annotated)} | {head.format(head.annotated)} "
        f"| {base.format(base.strict)} | {head.format(head.strict)} |"
    )


def summary(base: dict[str, Counts], head: dict[str, Counts]) -> str:
    header = [
        "| Scope | Base | Head | Strict base | Strict head |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines = [
        "## Python type coverage",
        "",
        "Pyrefly counts public API annotations. Strict coverage excludes types containing `Any`.",
        "",
        *header,
    ]
    names = base.keys() | head.keys()
    backend = {
        name
        for name in names
        if name == "onnx.backend.test" or name.startswith("onnx.backend.test.")
    }
    for label, group in (
        ("**All modules**", names),
        ("Excluding backend tests", names - backend),
        ("Backend tests only", backend),
    ):
        before = sum((base.get(name, Counts()) for name in group), Counts())
        after = sum((head.get(name, Counts()) for name in group), Counts())
        lines.append(row(label, before, after))

    changes = []
    for name in names:
        before = base.get(name, Counts())
        after = head.get(name, Counts())
        if before != after:
            delta = max(
                abs(after.annotated - before.annotated),
                abs(after.strict - before.strict),
                abs(after.total - before.total),
            )
            changes.append((-delta, name))
    if changes:
        lines.extend(
            [
                "",
                "Up to 10 changed modules, ordered by largest count change.",
                "",
                *header,
            ]
        )
        for _, name in sorted(changes)[:10]:
            label = name.replace("`", "").replace("|", r"\|")
            lines.append(
                row(f"`{label}`", base.get(name, Counts()), head.get(name, Counts()))
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.write(
        summary(read_report(Path(sys.argv[1])), read_report(Path(sys.argv[2])))
    )
