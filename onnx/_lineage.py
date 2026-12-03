# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Parsing and validation of the ``onnx.lineage`` model metadata property.

The convention is described in docs/MetadataProps.md#model-lineage. The public
API is onnx.helper.append_lineage and onnx.helper.get_lineage; onnx.checker
uses the same validation.
"""

from __future__ import annotations

import json
import re
from typing import Any

LINEAGE_KEY = "onnx.lineage"

_REQUIRED_FIELDS = ("tool", "version", "action")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def _reject_constant(name: str) -> Any:
    # json.loads accepts NaN, Infinity and -Infinity by default, but they are
    # not JSON and other parsers reject them.
    raise ValueError(f"{name} is not valid JSON")


def check_entry(entry: Any, index: int) -> None:
    """Raise ValueError if ``entry`` is not a valid lineage entry."""
    if not isinstance(entry, dict):
        # The type belongs to the parsed metadata value, not to an argument.
        raise ValueError(  # noqa: TRY004
            f"lineage entry {index} must be a JSON object, not {type(entry).__name__}"
        )
    for field in _REQUIRED_FIELDS:
        value = entry.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"lineage entry {index} must have a non-empty string {field!r}"
            )
    if "timestamp" in entry and not isinstance(entry["timestamp"], str):
        raise ValueError(f"lineage entry {index}: 'timestamp' must be a string")
    if "details" in entry and not isinstance(entry["details"], dict):
        raise ValueError(f"lineage entry {index}: 'details' must be a JSON object")
    if "input_sha256" in entry:
        digest = entry["input_sha256"]
        if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
            raise ValueError(
                f"lineage entry {index}: 'input_sha256' must be 64 lowercase "
                "hexadecimal digits"
            )


def parse(value: str) -> list[dict[str, Any]]:
    """Parse the value of an ``onnx.lineage`` metadata property.

    Raises:
        ValueError: If the value is not a JSON array of valid lineage entries.
    """
    try:
        entries = json.loads(value, parse_constant=_reject_constant)
    except ValueError as e:  # json.JSONDecodeError is a ValueError
        raise ValueError(f"{LINEAGE_KEY} is not valid JSON: {e}") from None
    except RecursionError:
        raise ValueError(f"{LINEAGE_KEY} is nested too deeply") from None
    if not isinstance(entries, list):
        raise ValueError(  # noqa: TRY004
            f"{LINEAGE_KEY} must be a JSON array, not {type(entries).__name__}"
        )
    for index, entry in enumerate(entries):
        check_entry(entry, index)
    return entries
