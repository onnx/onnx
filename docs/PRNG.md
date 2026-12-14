<!--
Copyright (c) ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

# Explicit PRNG sampling

Starting with opset 29, `RandomNormal`, `RandomNormalLike`, `RandomUniform`,
and `RandomUniformLike` accept an optional `prng_state` input. `InitPRNG`
creates a key from an int64 seed, and `SplitPRNG` derives keys for separate
random computations. The key is an int64 tensor of shape `[2]`, storing two
unsigned 32-bit Threefry2x32-20 key words as nonnegative values.

Sampling with a key is a pure operation: identical inputs and attributes
reproduce the same result within an implementation. It neither reads hidden
random state nor modifies or returns an updated key. Reusing a key repeats its
stream. Omitting the state input preserves legacy seed-based behavior;
supplying both a state and the `seed` attribute is invalid.

For example, the two draws below can execute in either order:

```text
root = InitPRNG(seed)
a_key, b_key = SplitPRNG(root)
a = RandomNormal<shape = [16]>(a_key)
b = RandomUniform<shape = [16]>(b_key)
```

Repeating the graph with the same seed reproduces both outputs. Adding a draw
on another split branch leaves existing draws unchanged. `SplitPRNG` also
accepts stable identifiers through its optional `data` input, which keeps keys
attached to those identifiers when their order changes.

The Like operators use only the input tensor's shape and, when `dtype` is
omitted, its element type. They accept the key as their second input. Scalar
and zero-sized outputs are supported, and still require a valid state and
valid distribution parameters.

The conversion from PRNG bits to distribution samples is implementation-defined.
In particular, this proposal does not mandate a normal-distribution transform
or bitwise-identical samples across backends. The algorithms below describe
the Python reference evaluator; they are not additional conformance requirements.

## Reference evaluator

The reference implementation supports float16, bfloat16, float32, and float64.
Distribution attributes retain protobuf FLOAT precision for all output types.
It flattens tensors in row-major order and uses counter `(i >> 32, i &
0xffffffff)` for block index `i`, starting at zero. With Threefry result words
`(w0, w1)`, it computes the 53-bit integer

```text
m_i = ((uint64(w0) << 32) | uint64(w1)) >> 11
```

Counter numbering is independent of shape and dtype. A uniform output uses
one block per element; a normal output uses two blocks per pair of elements.
Requests exceeding the 64-bit counter space are rejected.

For uniform samples, the evaluator computes `u_i = m_i * 2^-53`, followed by
`low + (high - low) * u_i`, with binary64 intermediates. After casting, it
clamps the result to the representable values in `[low, high)`. Bounds must be
finite, `low < high`, and the interval must contain at least one finite value
representable in the requested output type.

For normal samples, the evaluator uses Box-Muller. Pair `j` uses blocks `2*j`
and `2*j+1`:

```text
u = (m_(2*j) + 1) * 2^-53
v = m_(2*j+1) * 2^-53
r = sqrt(-2 * log(u))
theta = (2 * pi) * v
z_(2*j) = r * cos(theta)
z_(2*j+1) = r * sin(theta)
```

It computes `mean + scale * z` in binary64 and casts once to the output type.
For odd element counts, the unused final sample is discarded. Mean and scale
must be finite, and scale must be nonnegative. Math-library differences may
change the last bits of normal samples even across platforms running the
reference evaluator.

## Executable demonstrations

`tests/python/prng_test.py` checks all four operators through
`ReferenceEvaluator`, including:

- Replay and unchanged input keys for scalar, empty, and multidimensional outputs.
- Reordering independent draws and adding unrelated work.
- Stable identifiers passed to `SplitPRNG`.
- Like/non-Like agreement and dtype inference or overrides.
- Reference sample formulas and low-precision uniform bounds.
- Legacy seed behavior during upgrades and downgrades.
- Rejection of downgrades that would discard explicit PRNG-state semantics.

For example:

```bash
pytest tests/python/prng_test.py -k 'split_draws_survive_reordering or structured_split_preserves_draws' -v
```

The backend examples use zero normal scale and uniform intervals with a single
representable float32 value, so they exercise the state input without imposing
a distribution transform on other implementations.
