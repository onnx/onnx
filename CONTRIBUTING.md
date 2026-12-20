<!--
Copyright (c) ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

# ONNX Community Involvement and Contribution Guidelines

ONNX is a community project and we welcome your contributions! In addition to contributing code, you can also contribute in many other ways:

- Meetings and Discussions

    Join SIGs, Working Groups, Community meetings to learn about what is needed and then where there is a good fit to interest and areas of expertise, find ways to actively contribute.  Meeting times can be found on the [ONNX calendar](https://onnx.ai/calendar).  Participate in [ONNX technical discussions](https://github.com/onnx/onnx/discussions) on GitHub.  Join the [ONNX Slack channels](https://lfaifoundation.slack.com/) at LF AI and Data ([invite link](https://join.slack.com/t/lfaifoundation/shared_invite/zt-3wx5vohc3-MeSYi3_dscb~u~cqs7zlPg)), help answer questions and welcome new members.

- Use Cases and Tools

    Develop use cases for ONNX and advocate for ONNX in developer conferences and meetups.  Develop tools that import and export using the ONNX spec, and help grow the community of ONNX users.  Become a champion for ONNX in your company or organization.

- Roadmap and Features

    Understand the [ONNX roadmap](ROADMAP.md), feature priorities, and help implement them.  Become an ONNX code and documentation contributor, and work towards committer status on important repos.

- Releases

    Help in achieving a release of ONNX by contributing to the Architecture & Infra SIG.

- Models and Tutorials

    Contribute ONNX models to the [ONNX community on Hugging Face](https://huggingface.co/onnx-community) and tutorials that exercise ONNX features and help users get started with ONNX.

- Publications and Blogs

    Add to the growing number of arXiv papers that refer to ONNX.  Create blogs, presentations, books, articles and other materials that help increase the adoption of ONNX, and grow the community of users and contributors.

- Steering Committee

    Attend ONNX Steering Committee meetings - they are open to all in the community. Help out where needed and appropriate on SC to-do items. Note that SIG and Working Groups leaders as well as others with demonstrated commitment and contributions to ONNX community may want to self-nominate during the annual SC election cycle.

## Adding a new operator or creating a new version of an existing operator

ONNX is an open standard, and we encourage developers to contribute high
quality operators to ONNX specification.

Before proposing a new operator, please read [the tutorial](docs/AddNewOp.md).

## Reporting bugs

Bugs are tracked as [GitHub issues](https://github.com/onnx/onnx/issues). Most bugs, including easily-discovered security issues, can be filed as a normal public issue — see [SECURITY.md](SECURITY.md) for the disclosure policy that applies to non-trivial security vulnerabilities.

## Contributing code

You can submit a pull request (PR) with your code. The [SIG](community/sigs.md) or [Working Group](community/working-groups.md) that is responsible for the area of the project your PR touches will review it and merge once any comments are addressed. See [Code review](#code-review) for what reviewers check and what a PR needs before it can be merged.

If you are new to ONNX, issues labeled [good first issue](https://github.com/onnx/onnx/labels/good%20first%20issue) are small, well-scoped tasks that are a good place to start. Comment on the issue to let others know you are working on it.

### Pixi-based development

The easiest and most reproducible developer experience for this project is provided through [Pixi](https://pixi.prefix.dev/latest/) - a cross-platform package manager based on conda-forge.

Running

```bash
pixi run install
```

In the root of this repository compiles and installs the onnx package editably in a pixi-managed environment.
Optionally, users may subsequently call `ln -s .setuptools-cmake-build/compile_commands.json` on Unix systems to create a `compile_commands.json` symlink where tools such as `clangd` (code navigation) and `clang-tidy` expect it.

Pre-commit hooks, that are identical to those run on CI, can be installed by running:

```bash
pixi run pre-commit-install
```

A list of all pixi tasks is available by running `pixi run`.
The following is a list of the most common ones:

- `pixi run gen-all` to regenerate all auto-generated files
- `pixi run gtest` to run the googletest suite
- `pixi run pytest` to run the Python test suite
- `pixi run lint` to run the pre-commit hooks on all files
- `pixi run docs-build` to build the documentation locally (may require a prior `rm -rf .setuptools-cmake-build && pixi run -e docs install`)

The following section provides guidance for developing onnx without Pixi and is not relevant to Pixi users.

### Development

To build ONNX from source please follow the instructions in [INSTALL.md](INSTALL.md#build-onnx-from-source).

Then, after you have made changes to Python and C++ files:

- `Python files`: The changes are effective immediately in your installation. You don't need to install these again.
- `C++ files`: You need to install these again to trigger the native extension build.

Assuming the build succeeds in the initial step, simply running

```sh
pip install -e . -v
```

from onnx root dir should work.

### Folder structure

- `onnx/`: the main folder that all code lies under
  - `onnx.in.proto`: the protobuf source that defines all the structures (auto-generated `onnx.proto` — do not edit directly)
  - `checker.py`: a utility to check whether a serialized ONNX proto is legal
  - `shape_inference.py`: a utility to infer types and shapes for ONNX models
  - `version_converter.py`: a utility to upgrade or downgrade version for ONNX models
  - `parser.py`: a utility to create an ONNX model or graph from a textual representation
  - `compose.py`: a utility to merge ONNX models
  - `helper.py`: tools for graph operation
  - `defs/`: a subfolder that defines the ONNX operators
  - `backend/`: reference implementation and backend test framework
- `tests/`: test files

### Auto generated files

Various files in this project are auto generated and may have to be updated in a PR.

#### Generate operator documentation

Operator docs ([Operators.md](docs/Operators.md), [Operators-ml.md](docs/Operators-ml.md)) and Changelog docs ([Changelog.md](docs/Changelog.md), [Changelog-ml.md](docs/Changelog-ml.md)) are automatically generated based on C++ operator definitions and backend Python snippets. To refresh all these docs, run the following commands from the repo root and commit the results by setting "ONNX_ML=1". By contrast, setting `ONNX_ML=0` will only update `Operators.md` and `Changelog.md`.

```pwsh
# Windows
$env:ONNX_ML = "1"
pip install -e . -v
python onnx/defs/gen_doc.py
```

```sh
# UNIX
export ONNX_ML=1
pip install -e . -v
python onnx/defs/gen_doc.py
```

#### Generate test coverage report

<!-- TODO(justinchuby): Get rid of the need for manually running stat_coverage -->

The test coverage report can be generated by running:

```sh
python onnx/backend/test/stat_coverage.py
```

#### Generate protobuf definitions

Variants of the `.proto` files are generated for the default and ml opset using the following commands:

```
python onnx/gen_proto.py -l
python onnx/gen_proto.py -l --ml
```

### Coding style

We adopted the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) and [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) for this project. `.proto`/`.in.proto` files follow the [Google Protocol Buffer Style Guide](https://protobuf.dev/programming-guides/style/) (2-space indentation, no tabs).

We use `lintrunner` to drive multiple linters defined in `.lintrunner.toml` to lint the codebase.

Pixi users can run `pixi run lint` directly. For non-Pixi users, install `lintrunner` and the linters with

```sh
pip install lintrunner lintrunner-adapters
lintrunner init
```

Then lint with

```sh
lintrunner
```

format with

```sh
# Display all lints and apply the fixes
lintrunner -a
# Or apply fixes only (faster)
lintrunner f
```

Run `lintrunner --help` and see the `.lintrunner.toml` file for more usage examples, as well as instructions on how to adopt new linters.

#### Naming for legacy helper functions in `onnx/defs/*/old.cc`

When adding or renaming helper functions in legacy schema files (`old.cc`), prefer explicit opset-based names over numeric suffixes. This keeps intent clear and avoids ambiguity.

- Prefer `..._opsetN` for a single opset.
- Prefer `..._opsetN_to_M` for helpers shared across a contiguous opset range.
- Avoid names like `...1`, `...2`, `..._9`, or `...Opset9`.

Examples: `RNNShapeInference_opset7_to_13`, `PoolOpSchemaGenerator_opset10_to_11`.

### Testing

ONNX uses [pytest](https://docs.pytest.org) as a test driver. Pixi users can run `pixi run pytest` directly. For non-Pixi users, first install pytest:

```sh
pip install pytest
```

Then run from the root of the repo:

```sh
pytest
```

#### Cpp tests (googletest)

Some functionalities are tested with googletest. Those tests are listed in `tests/cpp`, and include tests for shape inference, data propagation, parser, and others.

To run them, first build ONNX with `ONNX_BUILD_TESTS=1 pip install -e . -v`.
On Windows PowerShell, set `$env:ONNX_BUILD_TESTS = "1"` before running
`pip install -e . -v`.

##### Linux

The cpp tests require dynamically linking to built libraries.

```sh
export LD_LIBRARY_PATH="./.setuptools-cmake-build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.setuptools-cmake-build/onnx_gtests
```

##### macOS

```sh
export DYLD_LIBRARY_PATH="./.setuptools-cmake-build${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
.setuptools-cmake-build/onnx_gtests
```

##### Windows

```pwsh
# If you set DEBUG=1, use `.setuptools-cmake-build\Debug\onnx_gtests.exe` instead
.setuptools-cmake-build\Release\onnx_gtests.exe
```

## Code review

Every change to `main` goes through a pull request and is reviewed before it is merged. Changes cannot be pushed to `main` directly.

### Who reviews

Reviewers are assigned automatically from [CODEOWNERS](CODEOWNERS). The [Architecture & Infra SIG](https://github.com/onnx/sigs/tree/main/infra) approvers own the repository by default, including the security-sensitive code paths: the checker, model loading and serialization, external data handling, and the fuzz harnesses. Operator definitions, shape inference, the reference implementation and the backend test data are owned by the [Operators SIG](https://github.com/onnx/sigs/tree/main/operators) approvers, and the `community/` folder by the Steering Committee. Anyone may review a PR and is encouraged to do so; an approval counts toward merging only when it comes from an approver of the affected area. Approver roles are described in [community/readme.md](community/readme.md).

### Merge requirements

A PR can be merged into `main` only when all of the following hold. GitHub enforces each of them:

- At least one approval, including an approval from a code owner of every area the PR changes.
- No approval is older than the latest push. Pushing new commits dismisses earlier approvals, so the final diff is always reviewed.
- All review conversations are resolved.
- Every commit has a DCO sign-off (see [DCO](#dco)).
- The required CI checks pass (`DCO`, `clang-tidy`, `Enforce style`, the lint jobs and the required test job). Reviewers also expect the remaining CI jobs to pass, see [CIPipelines.md](docs/CIPipelines.md).

PRs are merged as a single squashed commit.

New operators and new versions of existing operators additionally need sign-off from at least two Operators SIG contributors, as described in [AddNewOp.md](docs/AddNewOp.md#sign-off).

### What reviewers check

Reviewers use the following checklist. Authors can save a round trip by checking it themselves before asking for review.

- **Purpose**: The PR description explains what changes and why, and fills in the sections of the [pull request template](.github/pull_request_template.md). The human author confirms they have reviewed the whole PR, including any parts produced with AI tools.
- **Correctness and tests**: New behavior and bug fixes come with tests (`pytest` and, for C++ changes, googletest; see [Testing](#testing)). Bug fixes include a regression test where practical.
- **Specification and compatibility**: Changes to operator semantics follow [Versioning.md](docs/Versioning.md#operator-versioning). A released operator version is never changed; a breaking change adds a new version in a new opset, keeps the previous schema in `old.cc`, and adds a version converter adapter. Changes to the IR or protobuf files follow the IR versioning rules in the same document.
- **Generated files**: Operator docs, test data and protobuf variants are regenerated with `pixi run gen-all` (or the commands in [Auto generated files](#auto-generated-files)) and committed with the change, never edited by hand.
- **Security**: Code that parses untrusted models, reads files or follows external data paths validates sizes, offsets and paths, and does not widen what an untrusted model can reach. The threat model in [AssuranceCase.md](docs/AssuranceCase.md) defines what is in scope. Vulnerabilities themselves are reported privately according to [SECURITY.md](SECURITY.md), not in a PR.
- **Dependencies**: New or updated dependencies are justified, have a compatible license, and pass the dependency review check. GitHub Actions are pinned to a full commit SHA.
- **Style and docs**: Code follows the [Coding style](#coding-style) and passes `lintrunner`. User-visible changes update the relevant documentation.

A reviewer who requests changes explains what is needed. If authors and reviewers cannot agree, the question goes to the owning SIG, which decides as described in [Decision making](community/readme.md#decision-making).

## DCO

ONNX has adopted the [DCO](https://en.wikipedia.org/wiki/Developer_Certificate_of_Origin). All code repositories under ONNX require a DCO. (ONNX previously used a CLA, which was replaced with the DCO.)

DCO is provided by including a sign-off-by line in commit messages. Using the `-s` flag for `git commit` will automatically append this line. For example, running `git commit -s -m 'commit info.'` it will produce a commit that has the message `commit info. Signed-off-by: My Name <my_email@my_company.com>`. The DCO bot will ensure commits are signed with an email address that matches the commit author before they are eligible to be merged.

If you are using a GUI like the GitHub web site or GitHub Desktop, you'll need to append the `Signed-off-by: My Name <my_email@my_company.com>` manually to each commit message. For the onnx organization [sign-off](https://github.blog/changelog/2022-06-08-admins-can-require-sign-off-on-web-based-commits/) for web based commits is enabled. When this is activated you will see "Sign off and propose changes" instead of "Propose changes" when you are editing files directly at github. It is recommended to set this setting for your own fork as well, since commits in the review process are made on this fork.

NOTE: the sign-off is needed for each commit in the PR, not at the PR level.

If you have old commits that are not signed, use the following commands to squash the old PR (original branch) into a single commit. This is an easier way to sign off old commits in an old PR.

```bash
git checkout main
git checkout -b temporary_patch              # create a new branch as temporary
git merge --squash original_patch            # copy from old branch
git branch -d original_patch                 # remove old branch
git checkout -b original_patch               # create a new branch with the same name (override)
git commit -m 'type your own commit msg' -s  # signoff that single commit
git push origin original_patch -f            # forcibly override the old branch
```

## CI Pipelines

Every PR needs to pass CIs before merge. CI pipelines are described in [CIPipelines.md](docs/CIPipelines.md).

## Other developer documentation

- [Installation and build instructions](INSTALL.md)
- [Project roadmap](ROADMAP.md)
- [How to implement ONNX backend (ONNX to something converter)](docs/ImplementingAnOnnxBackend.md)
- [Backend test infrastructure and how to add tests](docs/OnnxBackendTest.md)
- [Backport policy](RELEASE-MANAGEMENT.md#long-term-support-lts) — ONNX has no LTS branches; backports to superseded releases are assessed case by case.

## License

[Apache License v2.0](/LICENSE)

## Code of Conduct

[ONNX Open Source Code of Conduct](https://onnx.ai/codeofconduct.html)
