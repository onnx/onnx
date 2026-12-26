<!-- Copyright (c) ONNX Project Contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ONNX OSS-Fuzz Harnesses

This directory contains [atheris](https://github.com/google/atheris)-based Python fuzz
targets used by [OSS-Fuzz](https://github.com/google/oss-fuzz) to continuously test ONNX
for crashes, hangs, and sanitizer violations.

## Harnesses

| File | Entry point fuzzed | Input path |
|---|---|---|
| `fuzz_checker.py` | `checker.check_model` | Raw bytes → protobuf parser |
| `fuzz_compose.py` | `compose.merge_models` | Raw (length-prefixed model pair) **and** structured (toggle byte) |
| `fuzz_external_data.py` | External-data metadata, read/write helpers, model loading, and `ModelContainer` | Structured bytes + disposable filesystem fixtures |
| `fuzz_helpers.py` | `numpy_helper` conversions, `helper` constructors and printers, `serialization` formats, `utils.Extractor`, `tools.update_model_dims`, `tools.replace_constants` | Structured bytes, plus mutated serialized messages |
| `fuzz_inliner.py` | `inliner.inline_local_functions`, `inline_selected_functions` (incl. schema functions) | Raw bytes **and** structured model with local functions (toggle byte) |
| `fuzz_model_loader.py` | `load_model_from_string` + `checker.check_model` | Raw bytes → protobuf parser |
| `fuzz_parser.py` | `parser.parse_model`, `parse_graph`, `parse_function`, `parse_node` | UTF-8 text (ONNX text format) |
| `fuzz_reference_evaluator.py` | `reference.ReferenceEvaluator` (single-operator models for the default and `ai.onnx.ml` domains) | Raw bytes **and** structured model (toggle byte) |
| `fuzz_reference_ops.py` | `ReferenceEvaluator` kernels for operators with structured operands (convolution, pooling, Resize, GridSample, recurrent, Attention, ML SVM and tree ensembles, …) | Structured bytes → well-formed single-node models |
| `fuzz_reference_ops_extra.py` | `ReferenceEvaluator` kernels for the remaining operators with shape contracts (LinearAttention, RotaryEmbedding, AffineGrid, Gemm, normalization, DFT, Loop/If, training optimizers, functions, …) | Structured bytes → well-formed single-node models |
| `fuzz_shape_inference.py` | `shape_inference.infer_shapes` | Raw bytes **and** structured model (toggle byte) |
| `fuzz_version_converter.py` | `version_converter.convert_version` | Raw bytes **and** structured model (toggle byte) |
| `make_seed_corpus.py` | *(seed generator, not a fuzzer)* | Produces seed zips for OSS-Fuzz |

## CI regression check

[`.github/workflows/fuzz.yml`](../../.github/workflows/fuzz.yml) runs each harness in this
repo's own CI (a short smoke run on PRs/pushes that touch `onnx/`, a longer nightly run) as
a regression check — e.g. to catch a harness failing to import or a documented harness file
going missing. This is separate from, and much shallower than, OSS-Fuzz's own continuous
fuzzing campaigns; OSS-Fuzz findings are not surfaced in this repo's CI.

The CI build enables AddressSanitizer and UndefinedBehaviorSanitizer (`-DONNX_USE_ASAN=ON`),
so memory errors and undefined behavior in the C++ code are reported as crashes. Crashing
inputs are saved under `crashes/<harness>/`, replayed to print the sanitizer and Python
stack traces, and uploaded as the `fuzz-crashes` artifact.

## How OSS-Fuzz uses these files

The companion OSS-Fuzz project ([google/oss-fuzz#15382](https://github.com/google/oss-fuzz/pull/15382))
clones this repository and runs each `fuzz_*.py` file via `compile_python_fuzzer`.
The `build.sh` in that repo references these files from `$SRC/onnx/fuzz/` so that the
harnesses are version-controlled here alongside the code they test.

Anyone can check whether ONNX builds are passing on the
[public OSS-Fuzz build-status dashboard](https://oss-fuzz-build-logs.storage.googleapis.com/index.html#onnx).
Maintainers can view crash reports and fuzzer statistics in the
[ClusterFuzz dashboard](https://oss-fuzz.com/). Sign in with the Google Account listed
for you under `primary_contact` or `auto_ccs` in the
[ONNX OSS-Fuzz project configuration](https://github.com/google/oss-fuzz/blob/master/projects/onnx/project.yaml).

## Running a harness locally

Atheris requires a libFuzzer-instrumented Python build; the easiest way is via the
OSS-Fuzz Docker image. For quick local smoke-tests you can run without fuzzing by
passing `-runs=0` (just loads the harness):

```bash
pip install atheris
python onnx/fuzz/fuzz_checker.py -runs=1000
python onnx/fuzz/fuzz_compose.py -runs=1000
python onnx/fuzz/fuzz_external_data.py -runs=1000
python onnx/fuzz/fuzz_helpers.py -runs=1000
python onnx/fuzz/fuzz_inliner.py -runs=1000
python onnx/fuzz/fuzz_reference_evaluator.py -runs=1000
python onnx/fuzz/fuzz_parser.py -runs=1000
python onnx/fuzz/fuzz_reference_ops.py -runs=1000
python onnx/fuzz/fuzz_reference_ops_extra.py -runs=1000
python onnx/fuzz/fuzz_shape_inference.py -runs=1000
python onnx/fuzz/fuzz_version_converter.py -runs=1000
```

To generate the seed corpora that OSS-Fuzz uses as starting inputs. The compose
and external-data outputs are optional, so existing 4-zip and 5-zip invocations
keep working unchanged:

```bash
python onnx/fuzz/make_seed_corpus.py \
    /tmp/vc_seeds.zip /tmp/parser_seeds.zip /tmp/checker_seeds.zip \
    /tmp/shape_inference_seeds.zip \
    [/tmp/compose_seeds.zip [/tmp/external_data_seeds.zip]]
```

## Design notes

### Why `except Exception: return`?

Fuzz targets must never crash on expected errors — only on *unexpected* ones
(memory corruption, hangs, sanitizer reports). All protobuf parse failures,
`ValidationError`, `InferenceError`, `DecodeError`, etc. are expected when the
fuzzer feeds random bytes. Swallowing them lets libFuzzer keep searching for
inputs that cause real bugs.

Swallowing exceptions alone would hide wrong results, so harnesses also check
the outcome of every successful call:

| Harness | Finding |
|---|---|
| `fuzz_checker.py` | A model accepted by `check_model(full_check=True)` has a string field that is not valid UTF-8 |
| `fuzz_model_loader.py` | The printed text of a valid model does not parse, or parses to different text |
| `fuzz_parser.py` | Printing a parsed model, graph, function, or node does not round-trip through the same parser entry point |
| `fuzz_version_converter.py` | Converting a model that passes `check_model(full_check=True)` succeeds but produces a model that fails `check_model(full_check=True)` or does not carry the target opset |

The parser harness ignores only invalid UTF-8 and `parser.ParseError`; other
exceptions are findings. Decimal literals must parse as float and double
values unless they overflow, in which case they must be rejected. Escaped string
attributes must preserve their UTF-8 bytes, including NUL. Integer attributes
and signed/unsigned tensors must preserve in-range values and reject
out-of-range literals; unsigned literals must not carry a sign, even `-0`.

### Why `TestOneInput`?

`TestOneInput` is the [required entry-point name](https://github.com/google/atheris#usage)
for atheris harnesses. Ruff's `N802` (lowercase function names) is suppressed for
`onnx/fuzz/**` in `pyproject.toml` for this reason.

### `fuzz_shape_inference.py` toggle byte

The harness first attempts to load the complete input as a serialized model.
Valid models always reach shape inference, irrespective of the final byte. If
loading fails, the final byte determines whether to build a structured model:

| Bit | Meaning |
|---|---|
| `0x01` | `strict_mode=True` |
| `0x02` | `check_type=True` |
| `0x04` | Allow the structured fallback if the serialized model cannot be loaded |
| `0x08` | `data_prop=True` |

The raw path consumes the complete input; only the structured fallback removes
the final control byte. Existing `.onnx` seeds remain complete, unframed models.

The structured builder samples either If/Loop/Scan subgraphs or a short chain of
nodes of registered operator schema versions, including historical and
`ai.onnx.ml` schemas. Each input is untyped, typed (arbitrarily or within the
schema's type constraint), a constant initializer of any data type, omitted, or
an output of an earlier node; alternatively all inputs of the first node come
from a custom-domain producer and so have unknown types. Required attributes
are generated from the schema, and optional ones are sampled. Generated
attribute values include data type enum values, integer and floating-point
edge cases, non-ASCII and invalid UTF-8 strings, and tensors of any data type.

Besides crashes, a successful inference is a finding when inferring its result
again fails or changes an inferred type, or when an inferred output type differs
from the type its type constraint takes from valid inputs. Outputs whose type
comes from an attribute, such as Cast's `to`, are not checked: without
`check_type`, inference does not validate such attributes. Both checks include
nested graphs, with enclosing-scope types available to the output constraint
check. That check skips unchanged annotations supplied by the original model
and opset versions outside the schema lookup API's signed 32-bit range.

### `fuzz_compose.py` toggle byte

The compose harness drives two ModelProtos plus an io_map into
`compose.merge_models`. The last byte selects the input strategy:

| Bit | Meaning |
|---|---|
| `0x01` | pass `prefix1`/`prefix2` (collision-resolution path) |
| `0x04` | structured: build both models from `FuzzedDataProvider` (else raw: a 4-byte length prefix splits the remaining bytes into m1 \| m2) |
| `0x08` | random io_map (else derive it from m1's output names and m2's input names) |

`merge_models` transitively exercises `merge_graphs`, `check_overlapping_names`,
the recursive `connect_io` subgraph rewrite, `add_prefix`, and a final
`checker.check_model` on the merged result.

### `fuzz_version_converter.py` toggle byte

The harness first attempts to load the complete input as a serialized model.
Valid models always take the raw path, irrespective of the final byte. If
loading fails, the final byte controls the structured fallback:

| Bit | Meaning |
|---|---|
| `0x01` | Sample an additional fuzzer-chosen target opset in `[1, latest]` alongside adjacent/latest targets |
| `0x04` | Allow the structured fallback if the serialized model cannot be loaded |

The structured builder samples a short chain of default-domain operator schemas
across all historical opset versions, with typed inputs, constant initializers,
optional/omitted inputs, and schema-derived attributes, to reach upgrade and
downgrade adapters in `onnx/version_converter/adapters/`.

### `fuzz_external_data.py` filesystem boundary

The external-data harness uses a fresh model directory inside a disposable
workspace on every iteration. Fuzzer-selected locations include ordinary and
nested files, missing files, traversal paths, absolute paths, UNC and Windows
drive forms, encoded traversal text, symlinks, and hardlinks. All escape and
link cases target a sentinel outside the model directory. The harness reports a
finding if an external-data open resolves to that sentinel (same device and
inode) or if an operation modifies it, even when the operation also raises an
otherwise expected validation error. Fixture setup failures are not treated as
expected errors.

The six-byte input header selects the operation, location, duplicate-metadata
flags, offset, length, and alternate location. Remaining bytes become bounded
tensor data. This covers `ExternalDataInfo`, tensor and whole-model reads,
single- and multi-tensor writes, `onnx.save_model`, and `ModelContainer` load and
regular save/load paths. Filesystem concurrency is intentionally left to
deterministic regression tests rather than introducing scheduler-dependent fuzz
results.

## Adding a new harness

1. Create `onnx/fuzz/fuzz_<name>.py` following the pattern of an existing harness.
2. If the fuzzer benefits from seed inputs, add them to `make_seed_corpus.py` and
   wire up the output zip in the OSS-Fuzz `build.sh`.
3. Open a PR here; once merged, update the OSS-Fuzz `build.sh` if a new seed zip
   was added.
