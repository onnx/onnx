<!--
SPDX-FileCopyrightText: Copyright (c) ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

# Security Policy

## Reporting a Vulnerability

Security vulnerabilities that are easily discovered using widely available tooling are considered publicly known.
Please open a public issue or PR if you discovered an issue in this manner.
If you believe you have discovered a non-trivial security vulnerability in ONNX that does not fall into the above category, please report it privately using GitHub Security Advisories.

👉 Open a private report: https://github.com/onnx/onnx/security/advisories/new

This allows maintainers to triage the issue, collaborate on a fix, and coordinate disclosure.

Please include the package name and exact version from the environment where you observed the issue. For a Python installation, run `python -m pip show onnx` (use `onnx-weekly` for a weekly build). For a source checkout, include the commit SHA. If you cannot determine the version, say so in the report. Maintainers will verify the affected range during triage.

If you are unable to use GitHub for reporting, you may contact the maintainers at onnx-security@lists.lfaidata.foundation as a fallback.

After your report is received, a maintainer will acknowledge it, work with you to understand impact and remediation, and keep you informed about progress toward a fix and public disclosure. We aim to provide an initial response within 14 business days. ONNX is a volunteer-driven open-source project, so response times may vary.

Please do not disclose the vulnerability publicly until a fix and advisory have been released.

Reporters are credited in the published advisory unless they request to remain anonymous.

## Response Process

Once a report is received, maintainers follow this process:

1. **Confirm.** Verify the report describes a genuine security issue (not an ordinary bug or feature request) and assign an incident lead from the security team (the GitHub team with access to private advisories). The GitHub Security Advisory draft serves as the private coordination channel.
2. **Triage.** Assess severity case by case using [CVSS](https://www.first.org/cvss/) (v3.1 is preferred, but v4.0 is also accepted).
The security team decides per incident whether the fix warrants an out-of-cycle patch release or can be included in the next scheduled release. Not every report results in a CVE — a CVE is issued only when there is a confirmed, exploitable vulnerability with real-world impact.
Reports describing expected behavior, unrealistic preconditions, or issues outside the project's threat model may be closed without a CVE.
3. **Fix.** A patch is developed in a private fork or Security Advisory draft and reviewed by a second maintainer.
4. **Disclose.** Merge the fix and release the patched version. Verify the advisory's package name, affected version range, and first patched version against the published releases before publishing the GitHub Security Advisory — this requests a CVE if applicable and serves as the public announcement.

Out-of-cycle releases are triggered for confirmed Critical/High vulnerabilities or active exploitation.

## Supported Versions

Security fixes are developed on `main` and ship in the next ONNX release. Only the latest release is supported; older releases do not receive backported security fixes.

GitHub Security Advisories and CVEs are published only for vulnerabilities that affect the latest stable release when the report is triaged. A report is closed without an advisory or CVE if the issue is already fixed in a published stable release, or if it affects only code that no longer ships (for example, a removed module). If you checked the latest stable release or `main`, include the result for each version you checked.

## Security announcements

Security advisories are published via GitHub Security Advisories. Users depending on ONNX will be notified automatically via GitHub's dependency graph.

## Security Requirements

Open Neural Network Exchange (ONNX) manages reported vulnerabilities according to its documented security policy and delivers remediations in maintained releases. The project employs established secure development practices such as automated testing, continuous integration, and tooling intended to identify defects during development. Third-party dependencies and build components are periodically reviewed and updated to address known issues and to mitigate supply-chain risk. ONNX does not guarantee that models or inputs are trustworthy, and operators are responsible for validating provenance and applying appropriate isolation, resource limits, and runtime safeguards when executing untrusted workloads.

For the project's threat model, secure design principles, and the weaknesses they mitigate, see the [Security Assurance Case](docs/AssuranceCase.md).

## Supply Chain Security

ONNX release artifacts (wheels and source distributions) meet [SLSA Build Level 2](https://slsa.dev/spec/v1.0/levels#build-l2). Artifacts published to PyPI from this repository's GitHub Actions workflows have a corresponding signed provenance attestation generated by GitHub Actions and stored in GitHub's attestation store.

### Verifying attestations

Install the [GitHub CLI](https://cli.github.com/) and run:

```bash
gh attestation verify <artifact> --owner onnx
```

For example:

```bash
pip download onnx --no-deps -d ./dist
gh attestation verify ./dist/onnx-*.whl --owner onnx
```

A successful verification confirms that the artifact was built by GitHub Actions in the `onnx/onnx` repository and has not been tampered with since it was built.

### Software Bill of Materials (SBOM)

Each wheel also embeds a [CycloneDX 1.7](https://cyclonedx.org/) SBOM (`.cdx.json`) listing the bundled third-party components shipped inside the wheel (e.g. statically linked C++ libraries).

The release workflows additionally write a build SBOM for every wheel, named `<wheel filename>.cdx.json`. It identifies the wheel file by name and SHA-256, and lists the bundled components, the runtime Python dependencies, and the build tools used for that wheel. These SBOMs are uploaded as `sbom-*` workflow artifacts and are covered by the same build provenance attestation as the wheels.

### Vulnerability Exploitability eXchange (VEX)

When a published vulnerability in a dependency does not affect ONNX, maintainers record this as an [OpenVEX](https://openvex.dev/) statement in the [`.vex/`](.vex/) directory. Vulnerability scanners that accept OpenVEX input can use these documents to suppress findings that do not apply to ONNX. A `not_affected` statement only covers the dependency as used by ONNX; if your own code uses the same dependency directly, assess the vulnerability for that usage separately.

The SBOM ([`sbom.cdx.json`](sbom.cdx.json)) and the VEX documents are released under [CC0-1.0](LICENSES/CC0-1.0.txt), so they can be copied into other SBOMs and vulnerability databases without attribution. This covers only these documents; the components they describe keep their own licenses.

## EU Cyber Resilience Act (CRA) Stewardship

ONNX is hosted by [LF AI & Data](https://lfaidata.foundation/), a Linux Foundation project. Under the Linux Foundation's CRA stewardship framework, LF AI & Data's CRA steward is the Linux Foundation, and its policy is available at https://www.linuxfoundation.org/security. The Linux Foundation is registered with ENISA's single reporting platform and handles the CRA-mandated regulatory reporting timelines (a 24-hour early warning followed by a 72-hour formal notification) for actively exploited vulnerabilities and severe security incidents affecting in-scope digital products.

This does not change how to report a vulnerability in ONNX — continue to use the process described above. If you believe you have found an actively exploited vulnerability or a severe security incident (for example, a compromise of the release process), report it immediately through those same channels so maintainers can begin remediation. Maintainers will notify the LF steward's CRA contact in parallel with fixing the problem, never instead of fixing it.
