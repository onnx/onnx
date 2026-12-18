<!--
Copyright (c) ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

<p align="center"><img width="40%" src="https://github.com/onnx/onnx/raw/main/docs/onnx-horizontal-color.png" /></p>

[![PyPI - Version](https://img.shields.io/pypi/v/onnx.svg)](https://pypi.org/project/onnx)
[![CI](https://github.com/onnx/onnx/actions/workflows/main.yml/badge.svg)](https://github.com/onnx/onnx/actions/workflows/main.yml)
[![CII Best Practices](https://bestpractices.coreinfrastructure.org/projects/3313/badge)](https://bestpractices.coreinfrastructure.org/projects/3313)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/onnx/onnx/badge)](https://api.securityscorecards.dev/projects/github.com/onnx/onnx)
[![SLSA 2](https://slsa.dev/images/gh-badge-level2.svg)](https://slsa.dev)
[![REUSE compliant](https://api.reuse.software/badge/github.com/onnx/onnx)](https://api.reuse.software/info/github.com/onnx/onnx)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![abi3 compatible](https://img.shields.io/badge/abi3-compatible-brightgreen)](https://docs.python.org/3/c-api/stable.html)

[Open Neural Network Exchange (ONNX)](https://onnx.ai) is an open ecosystem that empowers AI developers
to choose the right tools as their project evolves. ONNX provides an open source format for AI models, both deep learning and traditional ML. It defines an extensible computation graph model, as well as definitions of built-in operators and standard
data types. Currently we focus on the capabilities needed for inferencing (scoring).

ONNX is [widely supported](https://onnx.ai/supported-tools) and can be found in many frameworks, tools, and hardware. Enabling interoperability between different frameworks and streamlining the path from research to production helps increase the speed of innovation in the AI community. We invite the community to join us and further evolve ONNX.

# Join the community

ONNX is built in the open by people from many companies, universities, and independent projects. Everyone is welcome: you do not need to be an expert or work for a member company to take part. Most work happens in Special Interest Groups (SIGs) and Working Groups (WGs). Their meetings are open to all, and listening in is a good way to start.

## Special Interest Groups

SIGs are long-lived groups that own a part of the project. Pick the one closest to your interests:

| SIG | Focus |
| --- | --- |
| [Architecture & Infra](https://github.com/onnx/sigs/tree/main/infra) | Core ONNX format, build and CI systems, releases, and tools to test against the standard |
| [Operators](https://github.com/onnx/sigs/tree/main/operators) | Operator definitions and documentation in the ONNX and ONNX-ML domains, and versioning |
| [Converters](https://github.com/onnx/sigs/tree/main/converters) | Converters between ONNX and other frameworks |
| [Compilers](https://github.com/onnx/sigs/tree/main/compilers) | Compiler technology for optimizing and lowering ONNX models |
| [Optimizations](https://github.com/onnx/sigs/tree/main/optimizations) | Model optimization, such as quantization, pruning, and distillation |
| [Models and Tutorials](https://github.com/onnx/sigs/tree/main/models-tutorials) | ONNX models and tutorials that help users get started |

See [how to join a SIG](https://github.com/onnx/onnx/blob/main/community/sigs.md).

## Working Groups

Working Groups are temporary groups that tackle a topic across SIG boundaries and disband when their goal is met. See the [active working groups](https://github.com/onnx/working-groups#active-working-groups), [how to join one](https://github.com/onnx/onnx/blob/main/community/working-groups.md#joining-a-working-group), and [how to propose a new one](https://github.com/onnx/onnx/blob/main/community/working-groups.md#proposing-a-new-working-group).

## Community meetings

The schedules of the regular meetings of the Steering Committee, the working groups and the SIGs can be found on the [ONNX calendar](https://onnx.ai/calendar). Steering Committee meetings are open to everyone in the community, too.

Community Meetups are held at least once a year. Agendas, slides, and recordings of previous meetups are in the [community-meetups repository](https://github.com/onnx/community-meetups).

Support community participation by contributing to the [ONNX Community Travel Fund](https://crowdfunding.linuxfoundation.org/initiatives/onnx-community-travel-fund).

## Discuss

We encourage you to open [Issues](https://github.com/onnx/onnx/issues), start a [GitHub Discussion](https://github.com/onnx/onnx/discussions), or use [Slack](https://lfaifoundation.slack.com/) for more real-time discussion. If you have not joined Slack yet, use this [invite link](https://join.slack.com/t/lfaifoundation/shared_invite/zt-3wx5vohc3-MeSYi3_dscb~u~cqs7zlPg). Each SIG and WG has its own channel.

## Contribute

We encourage you to contribute feedback, ideas, documentation, and code. To get started:

1. Read the [contribution guide](https://github.com/onnx/onnx/blob/main/CONTRIBUTING.md). It covers the development setup, testing, coding style, and the DCO sign-off that every commit needs.
2. Look for an [issue labeled "good first issue"](https://github.com/onnx/onnx/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22), or ask in the Slack channel of the SIG you are interested in.
3. If you think an operator should be added to the ONNX specification, read [this document](https://github.com/onnx/onnx/blob/main/docs/AddNewOp.md) first.

## Governance and roadmap

ONNX is a community project. Read about the [ONNX open governance model](https://github.com/onnx/onnx/blob/main/community/readme.md), including community roles and how the Steering Committee, SIGs, and WGs work.

A roadmap process takes place every year. More details can be found in [ROADMAP.md](https://github.com/onnx/onnx/blob/main/ROADMAP.md).

# Use ONNX

* [Documentation of ONNX Python Package](https://onnx.ai/onnx/)
* [Tutorials for creating ONNX models](https://github.com/onnx/tutorials)
* [Pre-trained ONNX models](https://huggingface.co/onnx-community)

# Learn about the ONNX spec

* [Overview](https://github.com/onnx/onnx/blob/main/docs/Overview.md)
* [ONNX intermediate representation spec](https://github.com/onnx/onnx/blob/main/docs/IR.md)
* [Versioning principles of the spec](https://github.com/onnx/onnx/blob/main/docs/Versioning.md)
* [Operators documentation](https://github.com/onnx/onnx/blob/main/docs/Operators.md) (main branch)
* [Operators documentation](https://onnx.ai/onnx/operators/index.html) (latest release)
* [Python API Overview](https://github.com/onnx/onnx/blob/main/docs/PythonAPIOverview.md)

# Programming utilities for working with ONNX Graphs

* [Shape and Type Inference](https://github.com/onnx/onnx/blob/main/docs/ShapeInference.md)
* [Graph Optimization](https://github.com/onnx/optimizer)
* [Opset Version Conversion](https://github.com/onnx/onnx/blob/main/docs/docsgen/source/api/version_converter.md)

# Installation

ONNX released packages are published in PyPi.

```sh
pip install onnx # or pip install onnx[reference] for optional reference implementation dependencies
```

[ONNX weekly packages](https://pypi.org/project/onnx-weekly/) are published in PyPI to enable experimentation and early testing.

The wheels are [abi3 compatible](https://github.com/onnx/onnx/blob/main/INSTALL.md#python-abi3-compatibility) for Python 3.12 and later. Detailed install instructions, including vcpkg and conda packages, building from source, Common Build Options and Common Errors can be found in [INSTALL.md](https://github.com/onnx/onnx/blob/main/INSTALL.md).

# Development and testing

Instructions for building ONNX from source, running the Python and C++ tests, and following the coding style are in the [contribution guide](https://github.com/onnx/onnx/blob/main/CONTRIBUTING.md#development).

# Security, SBOM and reproducible builds

* [Security policy and how to report a vulnerability](https://github.com/onnx/onnx/blob/main/SECURITY.md)
* [Software Bill of Materials (SBOM) and VEX](https://github.com/onnx/onnx/blob/main/SECURITY.md#software-bill-of-materials-sbom)
* [Verifying releases with Sigstore attestations](https://github.com/onnx/onnx/blob/main/docs/ReleaseVerification.md)
* [Reproducible build support](https://github.com/onnx/onnx/blob/main/docs/ReleaseVerification.md#reproducible-builds)

# Follow Us

Stay up to date with the latest ONNX news. [[Facebook](https://www.facebook.com/onnxai/)] [[Twitter/X](https://twitter.com/onnxai)]

# License

[Apache License v2.0](https://github.com/onnx/onnx/blob/main/LICENSE)

# Trademark
Checkout [https://trademarks.justia.com](https://trademarks.justia.com/877/25/onnx-87725026.html) for the trademark.

[General rules of the Linux Foundation on Trademark usage](https://www.linuxfoundation.org/legal/trademark-usage)

# Code of Conduct

[ONNX Open Source Code of Conduct](https://onnx.ai/codeofconduct.html)
