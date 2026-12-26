# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Write a CycloneDX build SBOM for each built wheel.

The SBOM embedded in a wheel (PEP 770) cannot record the wheel's own hash, and
it is identical for every platform. This script writes a sidecar SBOM,
``<wheel filename>.cdx.json``, that starts from the embedded SBOM and adds:

* the wheel file itself as the described component: its file name, SHA-256
  and compatibility tags;
* the runtime dependencies declared in the wheel's ``Requires-Dist`` metadata,
  as external components with their accepted version ranges;
* the shared libraries a wheel repair tool copied into the wheel, such as the
  C++ runtime DLL that delvewheel bundles on Windows;
* parts of the GCC C++ standard library that manylinux toolchains link
  statically into the extension (from ``libstdc++_nonshared.a``);
* only the build tools that were actually used for this wheel (``--build-tool``);
* links to the source commit and the CI run when run in GitHub Actions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import uuid
from datetime import UTC, datetime
from email import message_from_bytes
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zipfile import ZipFile

_REQUIREMENT = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*"
    r"\(?(?P<specifier>[^;()]*)\)?\s*(?:;\s*(?P<marker>.+))?$"
)
_EXTRA_MARKER = re.compile(r"""\bextra\s*==\s*["']([^"']+)["']""")
# PEP 440 comparators and their "vers" equivalents; vers writes equality
# without an operator.
_VERS_OPERATORS = {">=": ">=", "<=": "<=", ">": ">", "<": "<", "!=": "!=", "==": ""}
# Only plain release versions are converted, because they can be ordered
# without a full PEP 440 implementation.
_SPECIFIER = re.compile(r"^(?P<op>>=|<=|==|!=|>|<)\s*(?P<version>\d+(?:\.\d+)*)$")
_LOWER_BOUNDS = {">", ">="}
_UPPER_BOUNDS = {"<", "<="}
_SUPPLIER = {"name": "ONNX Project", "url": ["https://onnx.ai/"]}
_AUTHORS = [{"name": "ONNX Project Contributors"}]
# Where wheel repair tools put the shared libraries they copy in: auditwheel
# and delvewheel use "<package>.libs/", delocate uses "<package>/.dylibs/".
_GRAFTED_LIBRARY = re.compile(r"^[^/]+\.libs/[^/]+$|^[^/]+/\.dylibs/[^/]+$")
# auditwheel and delvewheel add a content hash to the file name.
_MANGLED_SUFFIX = re.compile(r"-[0-9a-f]{8,32}(?=\.)")
_VS_FIXEDFILEINFO_SIGNATURE = b"\xbd\x04\xef\xfe"
_COMPANY_NAME_KEY = "CompanyName\0".encode("utf-16-le")
# manylinux images build with a newer GCC than the system libstdc++ and link
# the missing parts statically from libstdc++_nonshared.a. Code from that
# archive carries the build path of the GCC package, which ONNX's own code
# (compiled against the installed headers) does not.
_STATIC_LIBSTDCXX = re.compile(
    rb"/builddir/build/BUILD/gcc-(?P<version>\d+(?:\.\d+)+)-\d{8}/[^\0]*?/libstdc\+\+-v3/"
)
_GCC_COMMENT = re.compile(
    rb"GCC: \(GNU\) (?P<version>[\d.]+) \d{8} \((?P<build>[^)]+)\)"
)


def _normalize_pypi_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _release_key(version: str) -> tuple[int, ...]:
    parts = [int(part) for part in version.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def _vers_range(specifier: str) -> str | None:
    """Convert a PEP 440 specifier to a canonical vers range.

    vers requires the constraints in ascending version order, each version at
    most once, and the bounds to describe a valid range. Return None when the
    specifier cannot be expressed that way, for example with wildcards,
    ``~=``, pre-release versions or an empty range; the original requirement
    is still recorded as a property.
    """
    constraints = []
    for part in filter(None, (item.strip() for item in specifier.split(","))):
        match = _SPECIFIER.match(part)
        if match is None:
            return None
        version = match.group("version")
        constraints.append((_release_key(version), match.group("op"), version))
    if not constraints:
        return None
    constraints.sort(key=lambda constraint: constraint[0])
    if len({key for key, _, _ in constraints}) != len(constraints):
        return None

    bounds = [op for _, op, _ in constraints if op != "!="]
    if "==" in bounds:
        valid = len(constraints) == 1
    else:
        # At most one lower bound, followed by at most one upper bound.
        lower = 1 if bounds and bounds[0] in _LOWER_BOUNDS else 0
        upper = bounds[lower:]
        valid = len(upper) <= 1 and all(op in _UPPER_BOUNDS for op in upper)
    if not valid:
        return None
    return "vers:pypi/" + "|".join(
        _VERS_OPERATORS[op] + version for _, op, version in constraints
    )


def _runtime_dependency(requirement: str) -> dict[str, Any]:
    match = _REQUIREMENT.match(requirement)
    if match is None:
        raise ValueError(f"Cannot parse Requires-Dist entry {requirement!r}")
    name = match.group("name")
    specifier = match.group("specifier").strip()
    marker = (match.group("marker") or "").strip()
    purl = f"pkg:pypi/{_normalize_pypi_name(name)}"

    component: dict[str, Any] = {
        "type": "library",
        "bom-ref": purl,
        "name": name,
        "purl": purl,
        "isExternal": True,
        "scope": "optional" if _EXTRA_MARKER.search(marker) else "required",
    }
    properties = [{"name": "onnx:python:requirement", "value": requirement}]
    version_range = _vers_range(specifier)
    if version_range is not None:
        component["versionRange"] = version_range
    if extra := _EXTRA_MARKER.search(marker):
        properties.append({"name": "onnx:python:extra", "value": extra.group(1)})
    component["properties"] = properties
    return component


def _github_references() -> list[dict[str, str]]:
    server = os.environ.get("GITHUB_SERVER_URL")
    repository = os.environ.get("GITHUB_REPOSITORY")
    if not (server and repository):
        return []
    references = []
    if sha := os.environ.get("GITHUB_SHA"):
        references.append(
            {
                "type": "vcs",
                "url": f"{server}/{repository}/tree/{sha}",
                "comment": f"Source commit {sha}",
            }
        )
    if run_id := os.environ.get("GITHUB_RUN_ID"):
        attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
        references.append(
            {
                "type": "build-system",
                "url": f"{server}/{repository}/actions/runs/{run_id}/attempts/{attempt}",
                "comment": "CI run that built the wheel",
            }
        )
    return references


def _pe_version_info(data: bytes) -> tuple[str | None, str | None]:
    """Return the file version and company name recorded in a Windows DLL."""
    version = None
    offset = data.find(_VS_FIXEDFILEINFO_SIGNATURE)
    if offset >= 0 and offset + 16 <= len(data):
        _, _, high, low = struct.unpack_from("<4I", data, offset)
        version = f"{high >> 16}.{high & 0xFFFF}.{low >> 16}.{low & 0xFFFF}"

    company = None
    offset = data.find(_COMPANY_NAME_KEY)
    if offset >= 0:
        start = offset + len(_COMPANY_NAME_KEY)
        while data[start : start + 2] == b"\0\0":  # alignment padding
            start += 2
        end = start
        while end + 1 < len(data) and data[end : end + 2] != b"\0\0":
            end += 2
        company = data[start:end].decode("utf-16-le", errors="replace") or None
    return version, company


def _static_libstdcxx(path: str, data: bytes) -> dict[str, Any] | None:
    """Return a component for statically linked libstdc++ code in ``data``."""
    match = _STATIC_LIBSTDCXX.search(data)
    if match is None:
        return None
    version = match.group("version").decode()
    component: dict[str, Any] = {
        "type": "library",
        "bom-ref": f"libstdc++-static:{path}",
        "name": "libstdc++",
        "version": version,
        "description": "Parts of the GCC C++ standard library linked statically "
        "from libstdc++_nonshared.a",
        "scope": "required",
        "cpe": f"cpe:2.3:a:gnu:gcc:{version}:*:*:*:*:*:*:*",
        "licenses": [
            {
                "expression": "GPL-3.0-or-later WITH GCC-exception-3.1",
                "acknowledgement": "declared",
            }
        ],
        "properties": [{"name": "onnx:wheel:path", "value": path}],
    }
    for comment in _GCC_COMMENT.finditer(data):
        if comment.group("version").decode() == version:
            component["properties"].append(
                {"name": "onnx:gcc:build", "value": comment.group("build").decode()}
            )
            break
    return component


def _grafted_library(path: str, data: bytes) -> dict[str, Any]:
    file_name = path.rsplit("/", 1)[1]
    component: dict[str, Any] = {
        "type": "library",
        "bom-ref": f"wheel-file:{path}",
        "name": _MANGLED_SUFFIX.sub("", file_name, count=1),
        "description": "Shared library copied into the wheel by the repair tool",
        "scope": "required",
        "hashes": [{"alg": "SHA-256", "content": hashlib.sha256(data).hexdigest()}],
        "properties": [{"name": "onnx:wheel:path", "value": path}],
    }
    if file_name.lower().endswith(".dll"):
        version, company = _pe_version_info(data)
        if version:
            component["version"] = version
        if company:
            component["supplier"] = {"name": company}
    return component


def make_wheel_sbom(
    wheel: Path, build_tools: list[str] | None = None
) -> dict[str, Any]:
    """Return the CycloneDX SBOM document for ``wheel``.

    Args:
        wheel: Path of the built wheel.
        build_tools: Names of the excluded (build-only) components used for
            this wheel, such as the host protoc. Other excluded components of
            the embedded SBOM are dropped. ``None`` keeps all of them.
    """
    with ZipFile(wheel) as archive:
        (metadata_path,) = (
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        dist_info = metadata_path.rsplit("/", 1)[0]
        metadata = message_from_bytes(archive.read(metadata_path))
        wheel_info = message_from_bytes(archive.read(f"{dist_info}/WHEEL"))
        bom: dict[str, Any] = json.loads(
            archive.read(f"{dist_info}/sboms/sbom.cdx.json")
        )
        grafted = [
            _grafted_library(path, archive.read(path))
            for path in archive.namelist()
            if _GRAFTED_LIBRARY.match(path)
        ]
        linked = [
            component
            for path in archive.namelist()
            if path.endswith(".so")
            and not _GRAFTED_LIBRARY.match(path)
            and (component := _static_libstdcxx(path, archive.read(path)))
        ]

    sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    name = metadata["Name"]
    version = metadata["Version"]
    purl = (
        f"pkg:pypi/{_normalize_pypi_name(name)}@{quote(version, safe='')}"
        f"?file_name={quote(wheel.name, safe='')}"
    )

    bom["serialNumber"] = uuid.uuid5(uuid.NAMESPACE_URL, f"{purl}#sha256={sha256}").urn
    bom["version"] = 1
    metadata_section = bom.setdefault("metadata", {})
    if epoch := os.environ.get("SOURCE_DATE_EPOCH"):
        metadata_section["timestamp"] = (
            datetime.fromtimestamp(int(epoch), tz=UTC)
            .isoformat()
            .replace("+00:00", "Z")
        )
    metadata_section["lifecycles"] = [{"phase": "build"}]

    root = metadata_section["component"]
    root_ref = root.get("bom-ref", purl)
    root.update(
        {
            "bom-ref": root_ref,
            "name": name,
            "version": version,
            "purl": purl,
            "hashes": [{"alg": "SHA-256", "content": sha256}],
            "properties": [
                {"name": "onnx:wheel:file_name", "value": wheel.name},
                *(
                    {"name": "onnx:wheel:tag", "value": tag}
                    for tag in wheel_info.get_all("Tag", [])
                ),
            ],
        }
    )
    root["supplier"] = _SUPPLIER
    if license_expression := metadata["License-Expression"]:
        root["licenses"] = [
            {"expression": license_expression, "acknowledgement": "declared"}
        ]
    metadata_section["authors"] = _AUTHORS
    metadata_section["supplier"] = _SUPPLIER
    metadata_section["tools"] = {
        "components": [
            {
                "type": "application",
                "name": "onnx-make-wheel-sbom",
                "version": version,
                "description": "tools/make_wheel_sbom.py from the ONNX source tree",
                "supplier": _SUPPLIER,
            }
        ]
    }
    if references := _github_references():
        root["externalReferences"] = references

    components = bom.get("components", [])
    if build_tools is not None:
        unknown = set(build_tools) - {c["name"] for c in components}
        if unknown:
            raise ValueError(f"Unknown build tools: {', '.join(sorted(unknown))}")
        components = [
            component
            for component in components
            if component.get("scope") != "excluded" or component["name"] in build_tools
        ]

    runtime = []
    used_refs = {c["bom-ref"] for c in components + grafted + linked} | {root_ref}
    for requirement in metadata.get_all("Requires-Dist", []):
        component = _runtime_dependency(requirement)
        base_ref = component["bom-ref"]
        suffix = 1
        while component["bom-ref"] in used_refs:
            component["bom-ref"] = f"{base_ref}#requirement-{suffix}"
            suffix += 1
        used_refs.add(component["bom-ref"])
        runtime.append(component)
    added = grafted + linked + runtime
    bom["components"] = components + added

    refs = {component["bom-ref"] for component in bom["components"]} | {root_ref}
    dependencies = [
        dependency
        for dependency in bom.get("dependencies", [])
        if dependency["ref"] in refs
    ]
    for dependency in dependencies:
        if dependency["ref"] == root_ref:
            dependency["dependsOn"] = [
                *dependency.get("dependsOn", []),
                *(component["bom-ref"] for component in added),
            ]
            break
    else:
        dependencies.insert(
            0,
            {"ref": root_ref, "dependsOn": [c["bom-ref"] for c in added]},
        )
    dependencies.extend({"ref": component["bom-ref"]} for component in added)
    bom["dependencies"] = dependencies
    # Bundled components, libraries copied in by the repair tool and runtime
    # requirements are listed, but libraries provided by the operating system
    # or the Python installation (such as the C runtime) are not, so the
    # inventory is declared incomplete.
    bom["compositions"] = [
        {
            "aggregate": "incomplete",
            "assemblies": [root_ref],
            "dependencies": [root_ref],
        }
    ]
    return bom


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wheels", nargs="+", type=Path, help="wheel files")
    parser.add_argument(
        "--build-tool",
        action="append",
        dest="build_tools",
        help="name of a build-only SBOM component used for these wheels; "
        "repeat for several (default: keep all)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="directory for the SBOM files (default: next to each wheel)",
    )
    args = parser.parse_args(argv)

    for wheel in args.wheels:
        output_dir = args.output_dir or wheel.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"{wheel.name}.cdx.json"
        bom = make_wheel_sbom(wheel, args.build_tools)
        output.write_text(json.dumps(bom, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
