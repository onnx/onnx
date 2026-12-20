# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Parsing and validation of the ``onnx.lineage`` model metadata property.

The convention is described in docs/MetadataProps.md#model-lineage. The public
API is onnx.helper.append_model_lineage and onnx.helper.get_model_lineage.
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


def _check_json_strings(value: Any, index: int) -> None:
    """Reject object keys that JSON would coerce and invalid Unicode strings."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(
                f"lineage entry {index} contains a string that is not valid UTF-8"
            ) from None
    elif isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"lineage entry {index}: JSON object keys must be strings"
                )
            _check_json_strings(key, index)
            _check_json_strings(child, index)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _check_json_strings(child, index)


def append(value: str | None, entry: dict[str, Any]) -> str:
    """Validate and append ``entry`` without re-serializing existing entries."""
    entries = [] if value is None else parse(value)
    index = len(entries)
    check_entry(entry, index)

    # Serialize before mutating the model. In particular, allow_nan=False
    # rejects non-finite floats and json.dumps detects unsupported values and
    # circular references. Check keys separately because json.dumps otherwise
    # coerces integer, float, boolean, and null object keys to strings.
    serialized_entry = json.dumps(entry, allow_nan=False, separators=(",", ":"))
    _check_json_strings(entry, index)

    if value is None:
        return f"[{serialized_entry}]"

    # parse() established that the last closing bracket terminates the array.
    # Insert before it so every byte of the earlier entries remains unchanged.
    closing_bracket = value.rfind("]")
    separator = "," if entries else ""
    return (
        f"{value[:closing_bracket]}{separator}{serialized_entry}"
        f"{value[closing_bracket:]}"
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
