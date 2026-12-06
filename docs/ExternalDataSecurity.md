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

## Defense Layers

File access uses one pinned directory authority for the lifetime of a model-level
load, save, or check. The authority is created from the caller-selected base
directory once. Path-based operations open the main model and every sidecar
relative to that same authority; subsequent locations are never resolved again
from a base-directory pathname.

### Layer 1: Lexical Location Validation

Locations must be non-empty relative paths, must name a file, and must not
contain a parent-directory component after lexical normalization. Filenames
containing two dots remain valid. Absolute and rooted paths are rejected before file access.
Locations must not contain a NUL character, which would end the path a native
open sees, or `:`, which Windows reads as a drive prefix (`C:data.bin`) or an
NTFS alternate data stream (`data.bin:stream`). Both are rejected on every
platform, since locations are relative POSIX paths.

### Layer 2: Pinned, Component-Relative Resolution

- **POSIX**: The base directory is pinned by a file descriptor. Each parent is
  opened relative to the preceding descriptor with `openat(O_DIRECTORY |
  O_NOFOLLOW)`, and the leaf is opened relative to its verified parent with
  `openat(O_NOFOLLOW)`. A path assembled from strings is never reopened.
- **Windows**: The base directory is pinned by a handle. Each component is
  opened relative to the preceding handle, with reparse-point traversal
  disabled and every opened component checked for reparse attributes.

Replacing or renaming the original pathname therefore does not redirect later
accesses: they remain relative to the pinned directory identity.

The caller-selected base-directory path and main-model leaf may each be a
symlink. They are followed once when their handles are opened; external-data
components remain link-free.

### Layer 3: Same-Object Validation

The opened external-data leaf must be a regular file with at most one hard link. Reads and
writes validate the opened handle with `fstat()` or
`GetFileInformationByHandle()`. Checker metadata uses descriptor-relative
`fstatat(AT_SYMLINK_NOFOLLOW)` on POSIX or the relative Windows handle, so its
file type, link count, and size refer to the same authority as loading.

All POSIX descriptors use `O_CLOEXEC`. All platforms return a CRT file
descriptor to Python. Write mode creates missing leaves with owner-only
permissions on POSIX and delays truncation until after validation.

### Checksum Verification

When a tensor declares `checksum`, it must be a 40-character hexadecimal SHA1
digest. `ExternalDataContext::verify_checksum` hashes the entire file named by
`location`, not only the tensor's `offset`/`length` range, and rewinds the same
validated descriptor before the tensor bytes are read. Each context caches the
digest per `location` while the file's size and modification time stay the
same, so tensors that share one file cause one hash per model-level operation.
Hashing runs without holding the Python GIL.

The C++ checker rejects a malformed checksum with `external-data-entry-invalid`
and, when file checks are enabled, a mismatch with
`external-data-checksum-mismatch`. Metadata-only checking validates the
digest's syntax without opening or hashing the sidecar.

Loading is backward compatible: earlier releases ignored `checksum`, so the
shared Python byte reader used by model loading, `numpy_helper`, and
`ModelContainer` emits a warning for a malformed or mismatched checksum and
still returns the data. Run `onnx.checker.check_model` on the model path to
reject such models.

The checksum is a best-effort integrity check against corrupted or truncated
files, not protection against tampering. An attacker who can change the
sidecar can also change the checksum in the model, and the tensor bytes are
read after hashing, so a concurrent writer can still change them in between.

## Protected Entry Points

All Python entry points use the C++ `ExternalDataContext`. Model-level entry
points reuse one context across every tensor; single-tensor entry points create
a one-shot context. Path-based model load/save and the C++ checker retain one
context from the main-model open through all sidecar operations.

| Entry Point | File | Mode | Authority lifetime |
|---|---|---|---|
| `open_external_data` | `onnx/checker.cc` | read/write | one file |
| `check_model(path)` | `onnx/checker.cc` | model read/metadata | main model and all sidecars |
| `load_model(path)` / `save_model(path)` | `onnx/__init__.py` | read/write | main model and all sidecars |
| `load_external_data_for_tensor` | `onnx/external_data_helper.py` | read | one tensor |
| `load_external_data_for_model` | `onnx/external_data_helper.py` | read | whole model |
| `save_external_data` | `onnx/external_data_helper.py` | write | one tensor |
| `write_external_data_tensors` | `onnx/external_data_helper.py` | write | whole model |
| `ModelContainer` load/save | `onnx/model_container.py` | read/write | whole model operation |

## Known Limitations

### File-Like Python Objects

For an already-open Python file object with a `.name`, ONNX opens that name
relative to a newly pinned parent directory and compares `fstat()` identities.
Sidecars use the directory authority only when both handles name the same file.
If the identity cannot be verified (for example, an external-data model is read
from a custom object without `fileno()`), automatic sidecar processing fails
closed. Models without external data remain usable with such objects.

### Windows

- Reparse points (including symlinks and junctions) are rejected for every
  external-data component.
- Windows path lookup remains case-insensitive, matching ordinary NTFS
  behavior.

### Save Failures

For path-based outputs, both model save APIs serialize the completed model before
creating or truncating the model destination. Existing destinations are pinned before sidecar writes;
missing destinations are created exclusively after serialization. If another
writer creates the destination in between, saving fails without overwriting it.
Sidecar writes are not transactional and may already have occurred on failure.
If writing the sidecars fails, the in-memory model is left unchanged: offsets
and lengths are applied, and `raw_data` cleared, only after every sidecar has
been written and closed.

### Sidecar Truncation

`save_model` and `write_external_data_tensors` replace the previous contents of
each sidecar they write: within one save, a sidecar is truncated the first time
it is opened, and later tensors of the same save append to it. Re-saving a model
to the same path therefore does not grow its sidecar, and an unrelated file that
happens to have the sidecar's name is replaced rather than appended to.
Truncation happens through the descriptor returned by the directory context,
after containment, link, and file-type validation, never by reopening a path.
Files are told apart by `fstat()` identity, so two spellings of one location
(`w.bin`, `./w.bin`) are truncated only once.

A model loaded with `load_external_data=False` can still refer to data in a file
the save would truncate. Before truncating anything, the save opens the files
that tensors without loaded data refer to, and fails with a `ValidationError` if
one of them is a file it would write. Load the external data first (for example
with `load_external_data_for_model`) or save to a different location.
`save_external_data`, the single-tensor primitive, never truncates; it appends.

Because sidecars are replaced through the directory context, `save_model` no
longer refuses a `location` that already exists. The `FileExistsError` that ONNX
1.18 to 1.23 raised there checked `os.path.exists(location)` relative to the
current working directory, not the model's directory, so it did not protect the
files a save writes.

### Sidecar Is the Model File

A sidecar location that is the model file itself (`location="model.onnx"`,
`"./model.onnx"`, or any other spelling of the model's name) would make the
sidecar writes and the model write overwrite each other. Before writing
anything, `save_model` compares the model destination with the location of every
tensor that stores its data externally, including tensors whose data is not
loaded (as after `write_external_data_tensors` followed by a separate
`save_model`), and fails with a `ValidationError` on a match. An existing model
file, including a named file object, is compared by `fstat()` identity with each
location that can be opened through the directory context. A model file that
does not exist yet is compared by name: the location is lexically normalized
and compared with the model filename ignoring case and Unicode normalization
form, as Windows and common macOS file systems do; on a case-sensitive file
system this also rejects a location that differs from the model filename only in
case. A hard link to the model is rejected when the sidecars are opened, like
any hard-linked sidecar.

### Metadata-Only Checking

`check_model(path, check_external_data_files=False)` still opens and parses the
main model. It validates external-data metadata without accessing the sidecars.
The directory context does not change that behavior.

## Testing

Test coverage is in:

- **C++**: `tests/cpp/checker_test.cc` — `*SymLink*` tests for symlink detection and containment, `OpenExternalData*` for secure open and verification.
- **Python**: `tests/python/external_data_test.py`:
  - `TestSaveExternalDataSymlinkProtection` — save-side symlink rejection.
  - `TestLoadExternalDataSymlinkProtection` — load-side symlink rejection, parent-directory symlink, `load_external_data_for_model` rejection.
  - `TestLoadExternalDataHardlinkProtection` — load-side hardlink rejection.
  - `TestSaveExternalDataAbsolutePathValidation` — absolute path rejection.
  - `TestCheckExternalDataBounds` — checksum format, whole-file digest verification, and mismatch rejection.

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
