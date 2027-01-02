<!--
Copyright (c) ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

# ONNX CI Pipelines

## Core CI

| Workflow | When it runs | What it does |
|---|---|---|
| [CI](/.github/workflows/main.yml) | Every PR, merge_group, push to main, daily (midnight UTC) | C++ and Python tests across Linux, Windows, macOS; Python 3.11–3.14 (including free-threading variants); doc generation; proto generation; node test generation; reports Python coverage and a separate GCC C++ coverage report to Codecov. The job summary of the C++ coverage job shows statement and branch coverage for Python and C++. |
| [CI / Compare ReferenceEvaluator with ONNX Runtime](/.github/workflows/main.yml) | Every PR, merge_group, push to main, daily, manual | Runs the Python reference evaluator tests against the ONNX Runtime CPU wheel on Ubuntu. Reports the number of completed `ai.onnx.ml` comparisons and fails if none run. |
| [Windows\_No\_Exception\_CI](/.github/workflows/win_no_exception_ci.yml) | Push and PR to main and rel-\* | C++ tests compiled without exceptions; selective schema loading |
| [Lint / Enforce style](/.github/workflows/lint.yml) | Every PR | Required — runs lintrunner (ruff, mypy, clang-format, etc.) and verifies auto-generated files are up to date |
| [Lint / Python type coverage](/.github/workflows/lint.yml) | Every PR | Non-blocking — compares public API annotations on the base and head commits with Pyrefly. The job summary shows overall and strict coverage (excluding types containing `Any`), with separate counts for backend tests. |
| [Require label](/.github/workflows/check_pr_label.yml) | Every PR | Requires at least one `topic:` or `module:` label (skipped for Dependabot PRs) |
| [DCO](/.github/workflows/dco_merge_group.yml) | merge\_group | Placeholder DCO job required to enable the GitHub merge queue |

### CI credentials and report uploads

PRs, merge groups and manually dispatched feature branches run the test and
lint jobs with read-only GitHub token permissions and no upload secrets or OIDC
permission. CodeQL uses the same policy for PRs and manually dispatched feature
branches. The required PR check names and test matrix are unchanged.
The jobs for reviewed `onnx/onnx` main commits reuse the same steps and retain
authenticated report uploads. A manual run on a different branch does not
select those main jobs.

Codecov receives PR reports without a token, with an explicit colon-prefixed
branch name, commit SHA and PR number. This covers same-repository PRs as well
as forks. Python coverage, C++ coverage and JUnit results use the same metadata;
the C++ report retains its `cpp` flag. Authentication remains enabled for main
uploads; do not disable Codecov authentication for the organization.

GitHub permits SARIF uploads triggered by `pull_request` without granting
`security-events: write`. Only the main lint and CodeQL jobs request that
permission. Merge-group lint runs retain their SARIF in the `lint-results`
artifact. Manually dispatched CodeQL runs on feature branches retain SARIF as
`codeql-results-<language>` artifacts. The CodeQL language categories and the
`lintrunner` category remain unchanged.

#### Codecov environment setup

Repository maintainers must complete the credential migration alongside this
workflow change:

1. Create the `codecov-main` environment and configure **Selected branches and
   tags** with a single **branch** rule for `main`. Do not add PR refs or tag
   rules. Configure the restriction before relying on the environment.
2. Store the repository-scoped Codecov upload token as `CODECOV_TOKEN` in that
   environment. GitHub does not expose existing secret values; obtain it from
   the authorized Codecov configuration or the project's secret store.
3. After the updated workflows are on main, verify a main upload using the
   environment secret and remove the repository-level `CODECOV_TOKEN`. Also
   check for organization secrets that expose the same credential. Leaving a
   repository-level copy permits modified internal PR workflows to request it.
4. Verify internal PR and fork coverage/JUnit/SARIF, merge-group required checks,
   and main uploads. A feature-branch or PR run must not be able to enter the
   `codecov-main` environment. Inventory other repository secrets separately.

Until the migration is complete, the YAML change alone does not establish
credential isolation. The repository's default token permissions also do not
cap permissions explicitly requested by a modified workflow. Repository write
access remains a trust boundary. Main builds intentionally retain access to
their upload credential; separating their upload runner would be additional
hardening against compromised build dependencies.

## Release Builds (1)

| Workflow | When it runs | What it does |
|---|---|---|
| [Create Releases](/.github/workflows/create_release.yml) | Push to main/rel-\*, labeled/synchronize PR events targeting main/rel-\* (jobs gated by labels), weekly (Monday 00:00 UTC), workflow\_dispatch | Orchestrator — calls WindowsRelease, LinuxRelease, MacRelease, PyodideRelease, and sdistRelease as reusable workflows |
| [WindowsRelease](/.github/workflows/release_windows_cibw.yml) | Called by Create Releases | Builds Windows wheels for x64, x86, and arm64; runs wheel tests (2)(3) |
| [LinuxRelease](/.github/workflows/release_linux_cibw.yml) | Called by Create Releases | Builds Linux wheels for x86\_64 (manylinux\_2\_28) and aarch64; runs wheel tests (3) |
| [MacRelease](/.github/workflows/release_macos_cibw.yml) | Called by Create Releases | Builds macOS wheels (macos-15, MACOSX\_DEPLOYMENT\_TARGET=13.3); runs wheel tests (3) |
| [PyodideRelease](/.github/workflows/release_pyodide_cibw.yml) | Called by Create Releases or workflow\_dispatch | Builds a Pyodide (WebAssembly) wheel on Ubuntu using `cibuildwheel` with a pre-downloaded host `protoc` and protobuf source; runs a basic import test (3) |
| [sdistRelease](/.github/workflows/release_sdist.yml) | Called by Create Releases | Builds and uploads source distribution |

## Reproducible Build Verification

| Workflow | When it runs | What it does |
|---|---|---|
| [ReproducibleBuild](/.github/workflows/reproducible_build.yml) | Weekly (Monday 06:00 UTC), workflow\_dispatch, PRs that change the build configuration (any `CMakeLists.txt`, `cmake/`, `pyproject.toml`, `sbom.cdx.json`, the cibw workflows and the actions they use) | Calls each platform cibw workflow twice, one call after the other, with tests and wheel validation skipped (artifact prefixes `repro-build1` and `repro-build2`, kept for one day). Every run builds the full release matrix of each platform. A `compare` job then checks that each pair of wheels with the same name is byte-identical. A mismatch on any platform fails the workflow. |

The three cibw workflows (`release_linux_cibw.yml`, `release_macos_cibw.yml`, `release_windows_cibw.yml`) accept an `artifact_name_prefix` input, a `skip_tests` input that skips the test-command and the wheel validation, and a `retention_days` input for the wheel artifacts.

The two builds run on separate runners, so differences between runners are detected. They check out the same commit into the same workspace path, so differences caused by the checkout path are not. A timestamp is detected only if it changes between the two builds: the second build starts after the first one has finished, so a value with second or minute resolution differs, but a date usually does not.

Runners with the same label can run different image versions while GitHub rolls out an update, and a different compiler or bundled runtime also changes the wheel. Each build lists its runner image and, on macOS and Windows, its toolchain versions in the job summary. When a comparison fails, check those first.

### Diagnosing a mismatch with diffoscope

When the checksum comparison fails, [`diffoscope`](https://diffoscope.org/) can produce a human-readable diff that identifies _where_ non-determinism crept in — timestamps in zip metadata, embedded build paths, debug info, etc.

```bash
# Install (Linux)
pip install diffoscope
# or: apt install diffoscope  (includes binutils for ELF support)

# Compare two wheels (wheels are zip archives)
diffoscope build1/onnx-*.whl build2/onnx-*.whl --html diffoscope.html
```

For **Windows PE** (`.pyd`) files, install `binutils-mingw-w64-x86-64` so diffoscope can disassemble them. For the **macOS Mach-O** extension module (`onnx_cpp2py_export*.so`), install `llvm` (provides `llvm-objdump`). Common causes of non-determinism on each platform:

| Platform | Typical cause | Fix |
|---|---|---|
| Linux | zip timestamp in `.whl` archive | `SOURCE_DATE_EPOCH`, set from the commit time; cibuildwheel passes it into the manylinux container |
| macOS | archive member timestamps; ad-hoc codesign hash embedding build path | `ZERO_AR_DATE=1` (set in `release_macos_cibw.yml`); avoid absolute paths in CMake |
| Windows | PE `TimeDateStamp` header field; timestamps in object files and static libraries | `/Brepro` for Release builds (set for MSVC in the top-level `CMakeLists.txt`) |

## Security and Supply Chain

| Workflow | When it runs | What it does |
|---|---|---|
| [CodeQL](/.github/workflows/codeql.yml) | Every PR, push to main/rel-\*, weekly (Friday) | Static analysis of C++ and Python for security vulnerabilities |
| [Scorecard](/.github/workflows/scorecard.yml) | Push to main, weekly (Saturday) | OpenSSF supply-chain security scorecard; publishes results to code-scanning dashboard |
| [Dependency Review](/.github/workflows/dependency-review.yml) | Every PR | Flags vulnerable or license-incompatible dependencies introduced by a PR |

## Documentation and Maintenance

| Workflow | When it runs | What it does |
|---|---|---|
| [Pages](/.github/workflows/pages.yml) | PRs to main, push to main | Builds and publishes ONNX documentation to GitHub Pages |
| [Pixi CI](/.github/workflows/pixi_build.yml) | Weekly (Sunday 23:59 UTC) and on PRs | Builds, lints, and tests with the [pixi](https://pixi.sh/) environment manager on Linux, macOS, and Windows; opens an issue on failure when scheduled |
| [Check URLs](/.github/workflows/check_urls.yml) | Push to main/rel-\*, monthly | Checks for broken URLs in the codebase |
| [Stale](/.github/workflows/stale.yml) | Daily | Warns and eventually closes stale issues and PRs |
| [Dependabot](/.github/dependabot.yml) | Monthly | Creates PRs for updated dependency versions |

---

* **(1)** Release CIs run when:
  * A PR is merged into main or a rel-\* branch
  * Weekly (Monday 00:00 UTC) — publishes a Python wheel to the [onnx-weekly](https://pypi.org/project/onnx-weekly/) package on PyPI
  * Labeled/synchronize events for PRs targeting main or rel-\* with `run release CIs`; targeting a release branch alone is not sufficient
  * The `ci-slsa-provenance` label also enables the orchestrator's PR jobs, subject to each reusable workflow's own conditions
  * Manually via workflow\_dispatch

* **(2)** Minimum supported dependency versions are listed in `[project.dependencies]` in [pyproject.toml](/pyproject.toml).

* **(3)** The [PEP 770](https://peps.python.org/pep-0770/) SBOM (`dist-info/sboms/sbom.cdx.json`) is embedded in any wheel build where `SKBUILD_METADATA_DIR` is set (including local `pip wheel` builds). Only the cibuildwheel release pipeline patches the SBOM to reflect the actual protobuf tarball version, URL, and SHA-256 used for that specific build; other wheel builds embed the template values from `sbom.cdx.json`. The embedded SBOM also records, as the `onnx:protobuf:library` property of the protobuf component, which protobuf runtime the extension links: `libprotobuf-lite` in release wheels (`ONNX_USE_LITE_PROTO=ON`), `libprotobuf` otherwise.
