<!--
Copyright (c) ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

# ONNX and the Open Source Project Security Baseline

## Current assessment

ONNX's OpenSSF Best Practices project is [project 3313](https://www.bestpractices.dev/en/projects/3313).
As checked on 2026-12-13, its [OSPS Baseline Level 1 assessment](https://www.bestpractices.dev/en/projects/3313/baseline-1)
is in progress: **1 of 24 controls is marked Met**. The project has not earned
an OSPS Baseline Level 1 badge, and no Level 2 or Level 3 claim is made here.

The assessment uses OSPS Baseline **v2026.08.28**, the current version at the
time of review. The Best Practices profile is a public self-assessment; its
status is not an independent audit or certification. The profile currently
records OSPS-LE-02.01 (the source-code license meets an accepted open-source
definition) as Met.

The existing Silver Best Practices badge on the same project profile belongs
to the separate Best Practices criteria series. It is not an OSPS Baseline
badge.

## Security process

The following describes the documented security process and points to evidence
relevant to OSPS. These mappings are not, by themselves, compliance
determinations; controls must be assessed against the current OSPS criteria and
the project's actual configuration.

1. **Report privately.** Report non-trivial vulnerabilities through
   [GitHub Security Advisories](https://github.com/onnx/onnx/security/advisories/new).
   Email to `onnx-security@lists.lfaidata.foundation` is the fallback. Reports
   that are readily discoverable with widely available tooling can be filed
   publicly.
2. **Acknowledge and triage.** A maintainer acknowledges reports, aims to
   respond within 14 business days, confirms whether the report is a security
   issue, assigns an incident lead, and assesses severity case by case using
   CVSS (v3.1 preferred; v4.0 accepted).
3. **Develop and review a fix.** Confirmed fixes are coordinated privately in
   an advisory draft or private fork and reviewed by a second maintainer.
   Maintainers decide whether remediation belongs in a scheduled release or
   requires an out-of-cycle release. Confirmed Critical/High issues and active
   exploitation trigger an out-of-cycle release.
4. **Disclose.** After the fix is merged and a patched version is released,
   maintainers publish a GitHub Security Advisory. A CVE is requested when
   appropriate; reporters are credited unless they ask to remain anonymous.
5. **Support the process with engineering controls.** The project documents
   its threat model and security testing, runs CI security and dependency
   checks, and publishes release verification instructions, SBOMs, provenance
   attestations, and OpenVEX statements where applicable.

## OSPS evidence map

| OSPS control | Level | Documented evidence |
|---|---:|---|
| OSPS-VM-02.01 - publish security contacts | 1 | [Security policy](../SECURITY.md) gives the private reporting channel and fallback contact. |
| OSPS-VM-01.01 - coordinated vulnerability disclosure policy with a response timeframe | 2 | [Security policy](../SECURITY.md) describes the disclosure sequence and a 14-business-day initial-response goal. |
| OSPS-VM-03.01 - provide private vulnerability reporting | 2 | The policy links to GitHub private vulnerability reporting and gives an email fallback. |
| OSPS-VM-04.01 - publicly publish discovered vulnerability data | 2 | The policy describes publication through GitHub Security Advisories after remediation and release. |
| OSPS-SA-01.01 and OSPS-SA-03.01 - document design and assess security risks | 2 | [Security Assurance Case](AssuranceCase.md) records the threat model, design principles, mitigations, and security testing. The assessment must still verify that design documentation covers all actors and actions and that a security assessment is performed for releases. |
| OSPS-QA-02.02 - provide an SBOM with compiled releases | 3 | The [security policy](../SECURITY.md) documents the CycloneDX SBOM embedded in each wheel. |
| OSPS-VM-04.02 - account for non-applicable dependency vulnerabilities with VEX | 3 | The [security policy](../SECURITY.md) describes OpenVEX statements in the [`.vex/` directory](../.vex/). |
| OSPS-DO-03.01 and OSPS-DO-03.02 - document release integrity and publisher verification | 3 | [Release verification instructions](ReleaseVerification.md) explain artifact and publisher identity verification. |

This evidence map describes existing documentation, not the status of the
corresponding entries in the Best Practices assessment. In particular, controls
that depend on repository or organization settings, workflow behavior, or
release operations require direct verification before being marked Met.

## Completing the assessment

Use the [Level 1 profile](https://www.bestpractices.dev/en/projects/3313/baseline-1)
as the assessment record. For each of its 24 controls, record Met, Unmet, or
N/A with a justification and links to current evidence; leave it unknown until
verified. Do not infer a Met status solely from the presence of a policy
document. Verify GitHub and CI settings with the maintainers who can inspect
the authoritative configuration. After Level 1 is complete, assess Level 2
and then Level 3 separately.

## References

- [OSPS Baseline current version and checklist](https://baseline.openssf.org/)
- [OSPS Baseline Level 1 criteria](https://baseline.openssf.org/versions/2026-08-28)
- [ONNX Best Practices and Baseline profile](https://www.bestpractices.dev/en/projects/3313)
- [OpenSSF guide to the Best Practices Baseline assessment](https://openssf.org/blog/2026/02/25/getting-an-openssf-baseline-badge-with-the-best-practices-badge-system/)
