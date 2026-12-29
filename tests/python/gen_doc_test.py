# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for the operator documentation generator (onnx/defs/gen_doc.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from onnx import defs, helper
from onnx.defs import gen_doc

DOCS_DIR = Path(__file__).parents[2] / "docs"
HAS_ML = any(s.domain == defs.ONNX_ML_DOMAIN for s in defs.get_all_schemas())

OpSchema = defs.OpSchema
Differentiation = OpSchema.DifferentiationCategory
Option = OpSchema.FormalParameterOption


def _attribute_line(default_value: object) -> str:
    """Return the documentation line of an attribute with this default value."""
    schema = OpSchema(
        "GenDocTest",
        "test",
        1,
        attributes=[
            OpSchema.Attribute("attr", helper.make_attribute("attr", default_value))
        ],
    )
    text = gen_doc.display_schema(schema, [schema], "Changelog.md")
    (line,) = [line for line in text.splitlines() if "<tt>attr</tt>" in line]
    return line


@pytest.mark.parametrize("suffix", ["", "-ml"])
def test_main_reproduces_committed_docs(
    suffix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = [f"Operators{suffix}.md", f"Changelog{suffix}.md"]
    if not all((DOCS_DIR / name).is_file() for name in names):
        pytest.skip("Operator documentation is not included in source distributions")
    if suffix and not HAS_ML:
        pytest.skip("ONNX was built without the ai.onnx.ml operators")
    # main() writes to the docs directory of the tree that contains the script.
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(
        gen_doc, "__file__", str(tmp_path / "onnx" / "defs" / "gen_doc.py")
    )

    gen_doc.main(gen_doc.Args(*names))

    assert sorted(p.name for p in (tmp_path / "docs").iterdir()) == sorted(names)
    for name in names:
        generated = (tmp_path / "docs" / name).read_text(encoding="utf-8")
        committed = (DOCS_DIR / name).read_text(encoding="utf-8")
        # Not a plain assert: pytest would diff files of several megabytes.
        if generated != committed:
            pytest.fail(f"docs/{name} is outdated, run python onnx/defs/gen_doc.py")


@pytest.mark.parametrize(
    ("default_value", "expected"),
    [
        (0.5, "default is 0.5"),
        (0.0, "default is 0.0"),
        # Rounding to five decimals would turn this value into zero.
        (1e-9, "default is (1.000000e-09)"),
        # The rounded value is too long to be readable.
        (16777216.0 * 1024, "default is (1.717987e+10)"),
        (3, "default is 3"),
        ("NOTSET", "default is NOTSET"),
        ([1, 2], "default is ['1', '2']"),
        (["a", "b"], "default is ['a', 'b']"),
    ],
)
def test_attribute_default_value(default_value: object, expected: str) -> None:
    assert f"({expected})" in _attribute_line(default_value)


@pytest.mark.parametrize("required", [True, False])
def test_attribute_without_default_value(required: bool) -> None:
    schema = OpSchema(
        "GenDocTest",
        "test",
        1,
        attributes=[
            OpSchema.Attribute(
                "axes", OpSchema.AttrType.INTS, "The axes.", required=required
            )
        ],
    )
    text = gen_doc.display_schema(schema, [schema], "Changelog.md")
    option = " (required)" if required else ""
    assert (
        f"<dt><tt>axes</tt> : list of ints{option}</dt>\n<dd>The axes.</dd>\n" in text
    )


@pytest.mark.parametrize(
    ("option", "is_homogeneous", "category", "expected"),
    [
        (Option.Single, True, Differentiation.Unknown, ""),
        (Option.Optional, True, Differentiation.Unknown, " (optional)"),
        (Option.Variadic, True, Differentiation.Unknown, " (variadic)"),
        (
            Option.Variadic,
            False,
            Differentiation.Unknown,
            " (variadic, heterogeneous)",
        ),
        (Option.Single, True, Differentiation.Differentiable, " (differentiable)"),
        (
            Option.Optional,
            True,
            Differentiation.NonDifferentiable,
            " (optional, non-differentiable)",
        ),
    ],
)
def test_formal_parameter_tags(
    option: defs.OpSchema.FormalParameterOption,
    is_homogeneous: bool,
    category: defs.OpSchema.DifferentiationCategory,
    expected: str,
) -> None:
    parameter = OpSchema.FormalParameter(
        "X",
        "T",
        param_option=option,
        is_homogeneous=is_homogeneous,
        differentiation_category=category,
    )
    assert gen_doc.generate_formal_parameter_tags(parameter) == expected


def test_display_schema_links_other_versions() -> None:
    versions = [defs.get_schema("Relu", version) for version in (6, 13, 14)]
    text = gen_doc.display_schema(versions[-1], versions, "Changelog.md")
    assert "available since version 14 of the default ONNX operator set." in text
    assert (
        "Other versions of this operator: "
        '<a href="Changelog.md#Relu-6">6</a>, <a href="Changelog.md#Relu-13">13</a>\n'
    ) in text


def test_display_schema_of_deprecated_operator_stops_after_version() -> None:
    schema = defs.get_schema("Upsample", 10)
    assert schema.deprecated
    text = gen_doc.display_schema(schema, [schema], "Changelog.md")
    assert "has been deprecated since version 10" in text
    assert "#### Inputs" not in text


@pytest.mark.parametrize(
    ("domain", "output", "expected"),
    [
        ("", "Operators.md", True),
        ("", "Operators-ml.md", False),
        (defs.ONNX_ML_DOMAIN, "Operators.md", False),
        (defs.ONNX_ML_DOMAIN, "Operators-ml.md", True),
    ],
)
def test_ml_domain_is_rendered_separately(
    domain: str, output: str, expected: bool
) -> None:
    assert gen_doc.should_render_domain(domain, output) is expected
