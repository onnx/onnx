<!--
SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

# ONNX 12-Month Roadmap (Q4 2026 – Q3 2027)

> This is a living document and a starting point — not yet a complete picture of all ONNX SIGs and Working Groups.
> Every group is invited to add or update their milestones below.
> Milestones are **estimations**, not commitments, unless stated otherwise.

---

## Table of contents

- [How to contribute](#how-to-contribute)
- [Special Interest Groups & Working Groups](#special-interest-groups--working-groups)
  - [SIG Architecture & Infrastructure](#sig-architecture--infrastructure)
  - [Operator SIG](#operator-sig)
  - [Converters SIG](#converters-sig)
  - [SONNX Working Group](#sonnx-working-group)
  - [Optimizations SIG](#optimizations-sig)
  - [Template for new SIG/WG sections](#sigwg-name)

---

## How to contribute

1. Find your SIG/WG section below (or add a new one following the [template](#sigwg-name) and link it in the table of contents).
2. Fill in your objectives per quarter.
3. Submit a PR or send your input to the roadmap coordinator.

---

## Special Interest Groups & Working Groups

---

### SIG Architecture & Infrastructure

**Lead(s):** Andreas Fehlner (TRUMPF Laser), Christian Bourjau (QuantCo)

**Last updated:** 2026-12-02

#### Q4 2026 — delivered or substantially delivered
- Deliver CI-validated CycloneDX SBOMs embedded in ONNX wheels
- Establish the C++ hardening baseline with compiler hardening, CodeQL, and clang-tidy
- Integrate fuzz harnesses into CI and continuous OSS-Fuzz coverage
- Publish the security and incident-response process
- Provide signed provenance meeting SLSA Build Level 2

#### Q1 2027
- Complete immutable GitHub releases with verifiable artifacts ([#8829](https://github.com/onnx/onnx/pull/8829))
- Complete the OpenSSF Best Practices Gold and OSPS Baseline Level 3 gap analysis and criterion tracker
- Move to C++20 ([#7904](https://github.com/onnx/onnx/issues/7904))
- Decide the normative status, versioning, and distribution model for the conformance corpus ([#8287](https://github.com/onnx/onnx/issues/8287), [#8288](https://github.com/onnx/onnx/issues/8288), [#8290](https://github.com/onnx/onnx/issues/8290))
- Define the scope, compatibility contract, and ownership of a stable C API
- Assess the remaining gaps from SLSA Build Level 2 to Level 3

#### Q2 2027
- Implement prioritized OpenSSF Gold and OSPS Baseline controls, including release-signing and SBOM evidence
- Deliver a versioned conformance-test export and a parameterized, filterable runner usable by non-Python runtimes
- Implement the first stable C API slice, subject to the Q1 design decision
- Continue C++ hardening, static-analysis remediation, and fuzz-coverage expansion
- Implement the agreed SLSA Build Level 3 plan

#### Q3 2027
- Complete the OpenSSF Gold badge evidence and publish measured OSPS progress and remaining gaps
- Verify the SLSA Build Level 3 target or document any external build-platform dependency
- Stabilize the C API and conformance interfaces using downstream feedback
- Audit residual hardening gaps and prepare the next 12-month roadmap

---

### Operator SIG

**Lead(s):** G. Ramalingam, Michal Karzynski

**Last updated:** 2026-12-03

Note: The items below may be reprioritized as needed. It may be better to view the following as
an unprioritized list of items for the next year.

#### Q3 2026:
- ~~Attention op (fix causal-mask position-anchoring issue)~~ (landing in [#8068](https://github.com/onnx/onnx/pull/8068))
- Attention op (add support for local window) (completed via PR 8108)
- Activation function SwiGLU added
- Improve bloat16 support in ops
- New FP6 type added

#### Q4 2026:
- Support Mixture-of-Experts (via Grouped MatMul operator) (completed)
- Support quantized formats defined by the GGUF format (completed via DequantizePacked)
- Support for ternary-value quantization and single-bit quantization (completed via Pack/Unpack)
- New ops Expm1 and Log1p for accuracy near zero
- New op GeGLU

#### Q1 2027:
- LinearAttention (support for Gated DeltaNet-2)
- RotaryEmbedding for visual models (2D)

#### Q2 2027:

- Attention op (add support for pre-softcap additive bias)
- Variable length scan support
- Support symbolic shape inference

---

### Converters SIG

**Lead(s):** Xavier Dupre (Microsoft), Kevin Chen (NVIDIA)

**Last updated:** 2026-12-02

#### Q4 2026
- Publish a new [`tensorflow-onnx`](https://github.com/onnx/tensorflow-onnx) release

#### Q1 2027
- Publish new [`sklearn-onnx`](https://github.com/onnx/sklearn-onnx) and [`onnxmltools`](https://github.com/onnx/onnxmltools) releases

---

### SONNX Working Group

**Lead(s):** Eric JENN, Jean SOUYRIS
**Last updated:** 2026-06-01

#### Q3 2026
- First subset of ONNX operators (i) fully specified in compliance with the SONNX guidelines, (ii) fully formally specified and proved, (iii) implemented, (iv) tested and (v) integrated in the AIDGE framework.
- Final version of the informal specification guidelines.
- First version of the formal specification guidelines.
- First version of the verification guidelines (testing).
- First version of the graph execution semantics formally specified (excluding control flow ops).

#### Q4 2026
- Second subset of ONNX operators (i) fully specified in compliance with the SONNX guidelines, (ii) fully formally specified and proved, (iii) implemented, (iv) tested and (v) integrated in the AIDGE framework.
- Final version of the formal specification guidelines.
- First version of the numerical accuracy analysis guidelines.

#### Q1 2027
- Third subset of ONNX operators (i) fully specified in compliance with the SONNX guidelines, (ii) fully formally specified and proved, (iii) implemented, (iv) tested and (v) integrated in the AIDGE framework.
- Final version of the numerical accuracy analysis guidelines.
- Final version of the verification guidelines (all techniques).
- First subset of operators with numerical accuracy analysis.
- Final version of the graph execution formal specification (including control flow ops).

#### Q2 2027
- Fourth subset of ONNX operators (i) fully specified in compliance with the SONNX guidelines, (ii) fully formally specified and proved, (iii) implemented, (iv) tested and (v) integrated in the AIDGE framework.
- Second subset of operators with numerical accuracy analysis.

---


### Optimizations SIG

**Lead(s):** Freddy Chiu, Justin Chu

**Last updated:** 2026-11-13

Note: All milestones are tentative. SIG projects: [onnx/optimizer](https://github.com/onnx/optimizer), [onnx-shape-inference](https://github.com/onnx/onnx-shape-inference), [neural-compressor](https://github.com/onnx/neural-compressor).

#### Q4 2026
- Migration of the onnx-shape-inference project as a SIG-owned project
- onnx/optimizer: new release (last: v0.4.2, Jan 2026) with new fusion passes, a C++ IR entry point, ONNX function preservation, wheels for free-threaded Python and ARM, and many correctness fixes
- onnx/optimizer: resolve the reported output-mismatch bugs found by differential testing

#### Q1 2027
- Fusion passes for LLM patterns (e.g. GELU, attention, rotary embeddings) that target the native `Attention` and `RotaryEmbedding` operators; coordinate with the ONNX Script rewriter to avoid duplicate work
- Quantization: survey of ONNX-level quantization tools (ONNX Runtime quantization, AMD Quark, neural-compressor, vendor SDK forks) and a feature comparison for SDK users; decide the future role of neural-compressor
- Differential-testing regression suite for optimization passes, built from the reported cases and run on a schedule

#### Q2 2027
- Quantization: shared QDQ conventions and reference recipes, so that vendor tools produce comparable results; align with the Operator SIG's quantized-format work (GGUF formats, low-bit quantization)
- Lowered representation for kernel generators such as tinygrad: design note on an explicit form (e.g. no implicit broadcasting), using a separate domain only if needed (with the Operator SIG)
- Clarify the roles of onnx/optimizer, onnx-shape-inference, onnxsim, and the ONNX Script optimizer (which passes and analyses live where)
- Extend differential testing to the ONNX reference implementation, using the improved conformance test suite (Architecture & Infrastructure SIG)

#### Q3 2027
- onnx/optimizer: stable C++ API based on the IR entry point, so other tools can embed the passes
- onnx/optimizer: pass that makes broadcasting explicit, as a first step toward the lowered representation
- Quantized reference models in the shared test corpus
- Evaluate a remote model executor (onnx-remote) for measuring and tuning models on devices without a native converter (e.g. Snapdragon phones)

---


### Probabilistic Programming Working Group

**Lead(s):** Brian Parbhu, Adam Pocock (Oracle)

**Last updated:** 2026-11-13

Note: All milestones are tentative and depend on the Operator SIG review of the RNG proposal.

#### Q4 2026
- Deterministic, stateless random number generation: new PRNG state operators (`InitPRNG`, `SplitPRNG`) and updated `RandomNormal`, `RandomUniform`, `RandomNormalLike`, and `RandomUniformLike` with explicit PRNG state, reviewed and merged as one PR ([#8420](https://github.com/onnx/onnx/pull/8420))
- Address Operator SIG feedback: documented rationale for the PRNG algorithm (Threefry vs. Philox and others), seeding semantics, and determinism guarantees (bit-exact PRNG state transitions; sampled values agree across platforms within a tolerance)

#### Q1 2027
- Align `Multinomial` and `Bernoulli` with the explicit PRNG state model
- Propose a `Poisson` sampling operator
- Build demo converter using the updated set of PRNG ops for a small set of Stan models

#### Q2 2027
- ONNX Runtime implementation of the updated random operators
- Identify the distributions needed by real-world probabilistic programs (e.g. Stan models); likely candidates: Beta, Dirichlet, Gamma, Inverse Gamma
- Define how distributions are represented in the specification (sampling and log-probability operators, and whether the spec relates them)

#### Q3 2027
- Special functions needed for distribution log-probabilities (e.g. `LogGamma`, `Digamma`)
- Initial distribution operators (sampling and log-probability), validated against NumPy and SciPy
- Initial converter from a probabilistic programming language, for demos

#### Q4 2027
- Decide how likelihood evaluation is expressed: dedicated operators or graphs generated by PPL exporters
- Design of inference support (e.g. HMC): dedicated operators only for parts not expressible in ONNX; the rest (e.g. the Metropolis–Hastings test) as ONNX functions or converter-generated graphs
- Extend the demo converter towards the first exporters (Stan, PyMC)

---


### [SIG/WG Name]

**Lead(s):** _TBD_
**Last updated:** _YYYY-MM-DD_

#### Q3 2026
- _Objective 1_
- _Objective 2_
- _Objective 3_

#### Q4 2026
- _Objective 1_
- _Objective 2_
- _Objective 3_

#### Q1 2027
- _Objective 1_
- _Objective 2_
- _Objective 3_

#### Q2 2027
- _Objective 1_
- _Objective 2_
- _Objective 3_

---

<!-- Add additional SIG/WG sections by copying the template block above -->
