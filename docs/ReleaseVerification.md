<!--
Copyright (c) ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

# Verifying ONNX PyPI Releases with Sigstore Attestations

ONNX PyPI releases include **Sigstore attestations** compliant with **PEP 740**, enabling cryptographic verification of **integrity, provenance, and publisher identity**.

## Security Guarantees

Verification confirms that:

- the artifact **has not been modified**,
- it was **built and published by ONNX CI**,
- the signature is **publicly auditable** in Sigstore’s transparency log,
- the publisher identity matches **`onnx/onnx`**.

## Verify a Release

```bash
pip install pypi-attestations

pypi-attestations verify pypi \
  --repository https://github.com/onnx/onnx \
  pypi:onnx-1.20.1-cp313-cp313t-win_amd64.whl
```

## Reproducible Builds

ONNX build and release workflows set
[`SOURCE_DATE_EPOCH`](https://reproducible-builds.org/docs/source-date-epoch/)
to the source commit timestamp. This removes timestamp-dependent variation from
supported build steps and makes independent build comparison easier.

`SOURCE_DATE_EPOCH` alone does not guarantee byte-for-byte identical artifacts
across different environments. A reproducibility check must also use the same
source revision, dependency versions, toolchain, target platform, and build
configuration, and then compare the resulting artifacts.

### Why this matters

A fixed build timestamp removes one known source of nondeterminism. When
independent builds use the same controlled inputs, their artifacts can be
compared byte for byte, with cryptographic digests providing a practical
shortcut. A byte-for-byte match demonstrates identical outputs, while a
mismatch identifies a difference that needs investigation. This comparison
complements release provenance attestations; it does not replace them.

Release artifacts are available from [PyPI](https://pypi.org/project/onnx/).

## References

- PEP 740 – Digital Attestations for Python Packages
  https://peps.python.org/pep-0740/

- Sigstore
  https://www.sigstore.dev/

- PyPI Attestations
  https://pypi.org/project/pypi-attestations/
