<!--
Copyright (c) ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

# External Data Security

This document describes the security model for loading and saving external data files in ONNX models. It is intended for maintainers working on the external data code paths.

## Threat Model

When an ONNX model references external data files via relative paths, an attacker who controls the model file can attempt:

- **Symlink traversal**: A final-component symlink in the external data path pointing to a sensitive file (e.g., `/etc/shadow`), causing ONNX to read or overwrite arbitrary files.
- **Parent-directory symlink**: A symlink in a parent directory component of the external data path, bypassing a check that only inspects the final component.
- **Hardlink attacks**: A hardlink to a sensitive file appearing as a normal file, bypassing symlink-only checks while still exposing unintended data.
- **Path traversal**: Using `..` segments or absolute paths to escape the model directory.
- **Model directory swap**: Another user who can rename entries next to the model directory (or next to a directory above it) replaces it with a symlink to another directory between validation and open.

## Defense Layers

We use a 4-layer defense-in-depth approach. Each entry point applies the layers appropriate to its context (see the table below).

### Layer 1: Canonical Path Containment

- **C++**: `std::filesystem::weakly_canonical()` resolves the path, then verifies it starts with the canonical base directory.

This catches `..` traversal and symlinks in any path component (not just the final one).

### Layer 2: Symlink Detection

- **C++**: `std::filesystem::is_symlink(data_path)` rejects the final-component symlink, and `check_no_linked_subdirectory` rejects symlinks (on Windows also junctions) in the directories between the model directory and the file.

This is a belt-and-suspenders check alongside containment that provides a clear, specific error message. Links below the model directory are rejected even if they stay inside it, for example `weights -> weights-v1` with the location `weights/w.bin`. Checking, loading and saving behave the same way on every platform. Use a real directory or link the whole model directory instead.

### Layer 3: Secure File Open with Post-Open Checks

On POSIX, the model directory is opened once as a directory file descriptor, and the external data file is opened relative to that descriptor. Layers 1, 2 and 4 work on path strings and give specific error messages; this layer is what keeps the open inside the model directory.

How the model directory is opened depends on what the caller provides:

- **A model file**: `onnx.load` with a path or an open file, `ModelContainer.load`, `extract_model` and `check_model(path)` open the directory of the model file directly. Symlinks on the path to that directory are followed without an ownership check. The external data is then opened relative to the directory with `open_external_data_at()`. If `onnx.load` receives an open file, it fails when the file is no longer the one found under its name in that directory.
- **Only a directory**: `load_external_data_for_model`, `load_external_data_for_tensor` and `numpy_helper.to_array` with a directory, and all functions that save external data, use `open_external_data()`. It walks the path one component at a time with `openat(O_DIRECTORY | O_NOFOLLOW)`. A symlink on the path is followed only when no other user can replace it: the directory that holds it must be owned by root or the current user, and it must not be group- or world-writable unless it is a sticky directory (such as `/tmp`) and the link is also owned by root or the current user. Otherwise the open fails.

Two cases use the second method although the caller provides a model file: access to its directory is denied and the platform has no lookup-only open, or `onnx.load` receives a stream whose name is not a file, such as standard input. External data of a model on standard input is read from the current directory.

Renaming the model directory, or a directory above it, after validation does not change which directory is used. Only search permission is needed on these directories where the platform provides `O_PATH` or `O_SEARCH`.

`open_external_data_at()` then opens the file with the POSIX fallback described below on every POSIX platform. `open_external_data()` uses a platform-specific strategy, in order of preference:

- **Linux 5.6+**: `openat2(RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS)` — atomic kernel containment. No TOCTOU. Falls back on `ENOSYS`.
- **FreeBSD 13+ / macOS 15+**: `openat(O_RESOLVE_BENEATH | O_NOFOLLOW)` — equivalent BSD-style containment.
- **POSIX fallback**: open each intermediate directory with `openat(O_DIRECTORY | O_NOFOLLOW)` relative to a held directory descriptor, then open the file with `openat(O_NOFOLLOW)`. Fail closed if `O_NOFOLLOW` is unavailable. This binds each traversal step to the directory already opened instead of rechecking a mutable pathname.
- **Windows**: open each path component relative to a held directory handle with `NtCreateFile(OBJ_DONT_REPARSE)`, rejecting junctions and symlinks before traversing them. The final handle is converted to a CRT fd via `_open_osfhandle()`.

`OBJ_DONT_REPARSE` requires Windows 10 version 1803 or later. On older Windows, external-data opens fail closed with a version-specific error.

`NtCreateFile` does not apply the name rules of other Windows calls. Names that end in a dot or space, contain a colon, or that Windows reads as a device (such as `NUL`) are therefore rejected before the open. When each tensor is saved to its own file, tensor names of this kind are replaced by a generated file name on every platform.

All POSIX fds are opened with `O_CLOEXEC`. All platforms return a CRT file descriptor.

Hardlinks are detected via `fstat()` link count (POSIX) or `GetFileInformationByHandle()` (Windows), always fail closed.

### Layer 4: Pre-Open Hardlink Count Check

- **C++**: `std::filesystem::hard_link_count(data_path) > 1` rejects files with multiple hardlinks before opening.

This is defense-in-depth alongside Layer 3's post-open hardlink check. It provides a clear error message at the path level before any file I/O occurs.

## Protected Entry Points

On POSIX, `load_model(path)` pins the model directory before opening the model file. External data is then opened relative to the same directory descriptor with `open_external_data_at()`. This keeps tensor reads in the directory that supplied the model even if its path is replaced during loading; a symlinked model directory is still supported.

On POSIX, `ModelContainer.load` and `utils.extract_model` also pin the input model directory and open the model through that descriptor before loading external data through it. The large-model shape-inference path uses a descriptor path under `/proc/self/fd` or `/dev/fd` when available. On platforms such as macOS where a child cannot be resolved through the descriptor path, it copies the model from the pinned directory to a temporary file next to the output before shape inference; this needs temporary disk space roughly equal to the model size. Callers that supply a directory to `load_external_data_for_model` or `numpy_helper.to_array` choose that directory; these entry points do not pin it to a model file. Windows model-directory pinning remains a follow-up to the Windows handle-walk change.

On POSIX, `check_model(path)` also pins the directory that supplied the model and checks each external file's size with `fstat()` on a contained descriptor. This prevents a directory swap between pathname validation and file-size lookup from disclosing outside-file metadata. If a platform lacks `O_PATH` and opening an execute-only model directory fails with `EACCES`, the checker falls back to the path-based reader for compatibility; that case does not have the pinned-directory guarantee.

Checking external-data sizes requires read access to those files.

`open_external_data_at()` receives an open directory and does not use Layers 1, 2 and 4, which work on path strings. It applies the lexical checks to the location, walks the components below the directory without following links, and then checks on the opened file that it is a regular file with a single hard link.

Entry points that receive only a directory use the C++ `open_external_data()` function. In **read mode** it applies all four layers (pre-open validation via `resolve_external_data_location` for Layers 1, 2, 4, then Layer 3 post-open). In **write mode** it applies Layers 1 and 3 only — Layers 2 and 4 are skipped because the file may not yet exist. On Windows, the C++ checker calls `resolve_external_data_location` directly without opening files, so Layer 3 does not apply there; on POSIX, `check_model(path)` uses a contained descriptor. With `check_external_data_files=False`, the checker does not call it at all: it applies only the lexical checks that reading and writing also apply to each location (relative; no `..` component and no component made only of dots and spaces, with `\` a separator on every platform; names a file) and, on Windows, rejects a root directory or other drive, so Layers 1, 2 and 4 do not run and a symlink or hardlink in the model directory goes undetected.

| Entry Point | File | Mode | Layers |
|---|---|---|---|
| `resolve_external_data_location` | `onnx/checker.cc` | read | 1, 2, 4 |
| POSIX `check_model(path)` | `onnx/checker.cc` | read metadata | lexical validation, pinned directory, descriptor file type and size |
| `check_model(..., check_external_data_files=False)` | `onnx/checker.cc` | none (no file access) | none (lexical checks only) |
| `open_external_data` | `onnx/checker.cc` | read | 1, 2, 3, 4 |
| `open_external_data` | `onnx/checker.cc` | write | 1, 3 |
| `open_external_data_at` (POSIX) | `onnx/checker.cc` | read | lexical validation, 3 (component walk and checks on the opened file) |
| `load_external_data_for_tensor` with a directory | `onnx/external_data_helper.py` | read | 1, 2, 3, 4 (via `open_external_data`) |
| `load_external_data_for_tensor` with an open directory (used by `load_model` and `extract_model`) | `onnx/external_data_helper.py` | read | as `open_external_data_at` |
| `save_external_data` | `onnx/external_data_helper.py` | write | 1, 3 (via `open_external_data`) |
| `ModelContainer._load_large_initializers` | `onnx/model_container.py` | read | as `open_external_data_at` on POSIX, otherwise 1, 2, 3, 4 (via `open_external_data`) |

## Known Limitations

Models deserialized through ONNX's `load_model` or `load_model_from_string`
reject tensors that combine an external-data location with inline `raw_data`.
The `save_model(bytes, ...)` path applies the same check. Code that calls
`ModelProto.ParseFromString()` directly bypasses these entry points and must
validate an untrusted model with `check_model` before saving it. In-memory
models prepared by `convert_model_to_external_data()` may temporarily have
both fields before `save_model` writes the sidecar and clears `raw_data`.

### Directories other users can modify

On POSIX, functions that receive only a directory, and functions that save external data, refuse a symlink on the directory path when other users could replace it (see Layer 3), even if it points to the right place. This includes a link in a directory that belongs to another user, such as a deployment account, and a link in a group-writable directory. Resolve such a path yourself (for example with `os.path.realpath`) if you trust it. Functions that receive a model file, such as `onnx.load(path)` and `check_model(path)`, follow these links, so the path must not lead through directories that untrusted users can modify. A real directory in such a place is still used, so another user can exchange it for a directory of their own: the data then comes from that user, as if they had replaced the model. Keep model directories, and the directories above them, out of reach of untrusted users.

### Windows

- Reparse points (symlinks, junctions) are rejected before traversal by opening each path component relative to a held directory handle with `NtCreateFile(OBJ_DONT_REPARSE)`.
- Symlink and hardlink tests are skipped on Windows in the test suite.

### Case-Insensitive Filesystems

The canonical path containment checks (Layers 1 and 3) use string comparison. On case-insensitive filesystems (Windows NTFS, macOS HFS+), paths with different casing may incorrectly fail containment. This fails closed (false rejection, not a bypass).

## Testing

Test coverage is in:

- **C++**: `tests/cpp/checker_test.cc` — `*SymLink*` tests for symlink detection and containment, `OpenExternalData*` for secure open and verification.
- **Python**: `tests/python/external_data_test.py`:
  - `TestSaveExternalDataSymlinkProtection` — save-side symlink rejection.
  - `TestLoadExternalDataSymlinkProtection` — load-side symlink rejection, parent-directory symlink, `load_external_data_for_model` rejection.
  - `TestSymlinkedModelDirectory` — symlinks on the model directory path: followed in private and sticky directories, refused in directories other users can modify.
  - `TestLoadExternalDataHardlinkProtection` — load-side hardlink rejection.
  - `TestSaveExternalDataAbsolutePathValidation` — absolute path rejection.

Symlink and hardlink tests are skipped on Windows (`os.name == "nt"`).

---

## External Data Attribute Validation

This section describes the security model for validating external data attributes in `ExternalDataInfo`. It covers defenses against attribute injection (CWE-915) and resource exhaustion (CWE-400) via crafted `external_data` entries in `TensorProto`.

**Advisory:** [GHSA-538c-55jv-c5g9](https://github.com/onnx/onnx/security/advisories/GHSA-538c-55jv-c5g9)

### Threat Model

An attacker provides a malicious ONNX model with crafted `external_data` entries in `TensorProto`. The `external_data` field is a repeated `StringStringEntryProto` — a key-value store that accepts arbitrary strings for both key and value.

The attack is triggered during `onnx.load()` with no explicit checker invocation required. `ExternalDataInfo.__init__` processes these key-value pairs to populate object attributes.

Attack vectors:

- **Arbitrary attribute injection**: Setting unknown keys (e.g. `evil_attr`) causes `setattr()` to create arbitrary attributes on the `ExternalDataInfo` object. While no current consumer iterates over attributes, injected attributes create latent risk for future code.
- **Dunder attribute injection**: Setting keys like `__class__` or `__dict__` corrupts the Python object's internal state, enabling type confusion attacks.
- **Negative offset/length**: Negative values for `offset` cause `file.seek()` to raise `OSError`. Negative `length` causes `file.read(-1)` to read the entire file to EOF, bypassing intended size limits.
- **Resource exhaustion (DoS)**: Setting `length` to a multi-petabyte value causes unbounded memory allocation when reading external data, even if the actual data file is small.

Four Python consumers of `ExternalDataInfo` exist: `load_external_data_for_tensor`, `set_external_data` / `write_external_data_tensors`, `ModelContainer._load_large_initializers`, and `ReferenceEvaluator` (in `onnx/reference/reference_evaluator.py`). (The C++ checker validates paths but does not use the Python `ExternalDataInfo` class.)

## Defense Layers

We use a 3-layer defense-in-depth approach. Each layer addresses a different class of attack and operates at a different point in the processing pipeline.

### Layer 1: Attribute Whitelist (CWE-915 Mitigation)

`ExternalDataInfo.__init__` only accepts keys in `_ALLOWED_EXTERNAL_DATA_KEYS`: `location`, `offset`, `length`, `checksum`, `basepath`. Unknown keys are warned via `warnings.warn()` and ignored — this prevents arbitrary attribute injection.

This also blocks dunder attribute injection (e.g. `__class__`, `__dict__`) that could cause object type confusion.

**Rationale**: While we cannot prevent someone from constructing malicious protobuf directly, rejecting unknown keys at the Python object level is defense-in-depth that limits the attack surface. The whitelist is a `frozenset` to prevent runtime mutation.

### Layer 2: Bounds Validation at Parse Time (CWE-400 Mitigation)

`offset` and `length` must be non-negative integers. Non-numeric strings raise `ValueError`. This catches obviously invalid values early, before any file I/O occurs.

**Rationale**: Negative `offset` causes `file.seek(-1)` to raise `OSError`; negative `length` causes `file.read(-1)` to read the entire file, bypassing intended size limits. Validating at parse time provides a clear error message at the point closest to the malicious input.

### Layer 3: File-Size Validation at Consumption Time (CWE-400 Mitigation, Defense-in-Depth)

In `load_external_data_for_tensor()` and `ModelContainer._load_large_initializers`, before reading: `offset <= file_size` and `offset + length <= file_size` are verified. A 1KB data file cannot cause a multi-petabyte memory allocation.

**Rationale**: This is the critical safety net. It prevents memory exhaustion regardless of how the model was constructed — even via direct protobuf APIs that bypass Python-level parsing entirely. Validation happens at the point of actual file I/O, the last opportunity before harm occurs.

## Why Layered Defense

- **Layer 1 (whitelist)** catches the broadest class of attacks at parse time. It blocks attribute injection, dunder corruption, and any future unknown-key attack vector.
- **Layer 2 (bounds validation)** catches obviously invalid numeric values at parse time, providing clear error messages.
- **Layer 3 (file-size validation)** is the critical safety net that prevents actual harm at the I/O boundary. This layer cannot be bypassed even if an attacker crafts a model using protobuf APIs directly, because validation happens at the point of actual file read.

## Protected Entry Points

| Entry Point | File | Layers |
|---|---|---|
| `ExternalDataInfo.__init__` | `onnx/external_data_helper.py` | 1, 2 |
| `load_external_data_for_tensor` | `onnx/external_data_helper.py` | 1, 2, 3 |
| `set_external_data` | `onnx/external_data_helper.py` | 1 (whitelist by overwrite) |
| `ModelContainer._load_large_initializers` | `onnx/model_container.py` | 1, 2, 3 |

## Testing

Test coverage is in `tests/python/external_data_test.py`:

- `TestExternalDataInfoSecurity`:
  - **CWE-915 (attribute injection):** `test_unknown_key_rejected`, `test_dunder_key_rejected`, `test_multiple_unknown_keys_all_rejected`, `test_allowed_keys_constant_is_frozen`
  - **CWE-400 (bounds/DoS):** `test_negative_offset_rejected`, `test_negative_length_rejected`, `test_non_numeric_offset_raises`, `test_non_numeric_length_raises`
  - **Regression guards:** `test_valid_external_data_accepted`, `test_zero_offset_and_length_accepted`
- `TestLoadExternalDataFileSizeValidation`:
  - **File-size validation:** `test_offset_exceeds_file_size_raises`, `test_length_exceeds_available_data_raises`, `test_valid_offset_and_length_load_correctly`
