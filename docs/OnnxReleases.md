<!--
Copyright (c) ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

# ONNX Releases

The ONNX project plans to release roughly every three months. We follow the [Semver](https://semver.org/) versioning approach and make decisions as a community on a release-by-release basis on whether to produce a major or minor release.

## Preparation

* Reach out to the Architecture & Infra SIG leads to confirm whether the required status checks for release branches are current and whether any rely on outdated, hardcoded runner images. Update the checks or branch protection rules as needed.
* Determine version (X.Y.Z) for the new release
    * Discuss in Slack channel for Releases (https://lfaifoundation.slack.com/archives/C018VGGJUGK)
    * For (v.X.Y.Z), if release is to be 1.16.0,
        * X=1, Y=16, Z=0
        * The new branch will be `rel-1.16.0`
            * Branch protections rules are automatically applied to branches following this format.
        * The new tag will be `v1.16.0`
* Create new page for the release in [Release logistics wiki](https://github.com/onnx/onnx/wiki) (Add the release manager to the ONNX organization, if not already seen, so that the manager has write permissions in the wiki.)
* Before creating a release branch, it is highly recommended to have in mind to compile **preliminary release notes** — ideally maintained in a shared location such as the **release wiki page**. These notes should include a clear summary of the **new features**, a list of **bug fixes**, any **known issues**, and especially any **deprecations or removals**, with links to relevant tickets or documentation where applicable. Having this information ready ensures that the team can confidently and promptly create a `rc1` (release candidate 1) immediately after the branch is cut, without delays. Acting quickly at this stage also helps to **reduce the need for parallel work on both the main and release branches**, minimizing merge conflicts, duplicated effort, and coordination overhead. This practice supports a smoother, more transparent release process.
   * To generate good release notes, it is helpful if pull requests have meaningful names and corresponding labels. Labels can also be added retrospectively to PRs that have already been merged.
   * The labels used can be found [here](https://github.com/onnx/onnx/blob/main/.github/release.yml)
   * The preliminary release notes one gets if one drafts a release on GitHub.
* Include the [Win32 wheel deprecation](../INSTALL.md#win32-wheel-deprecation) in the ONNX 1.25 release notes: 1.25 is the last release series with `win32` wheels; ONNX 1.26 and later require 64-bit Python on Windows to install official wheels.

## Create Release Branch

* In `main` branch, before creating the release branch:
    1. Make sure the release version ([/VERSION_NUMBER](/VERSION_NUMBER)), IR version, ai.onnx opset version, ai.onnx.ml opset version, and ai.onnx.training opset version are correct for the new release in [ONNX proto files](/onnx/onnx.in.proto), [Versioning.md](Versioning.md), [schema.h](/onnx/defs/schema.h), [helper.py](/onnx/helper.py), and [helper_test.py](/tests/python/helper_test.py).

* Create a release branch
    1. Click "New branch" from [branches](https://github.com/onnx/onnx/branches) and choose `main` as Source.
    1. Make sure all tests pass on the new branch.

* After cutting the release branch:
    1. Create PR to set [VERSION_NUMBER](/VERSION_NUMBER) file in `main` to the next future release, `X.Y+1.0`.
        * Before advancing `main` to 1.26.0, review the use cases reported in response to the [Win32 wheel deprecation notice](../INSTALL.md#win32-wheel-deprecation) and assess whether continued Win32 wheel publication is needed. If the removal proceeds, remove `cp311-win32` and `cp312-win32` from [the Windows wheel build matrix](../.github/workflows/release_windows_cibw.yml), together with any Win32-only cibuildwheel overrides in [pyproject.toml](../pyproject.toml). Keep the Win32 builds on the 1.25 release branch. Confirm that 1.26 development and release-candidate artifacts contain no `win32` wheels and still include x86-64 and ARM64 wheels.
    1. Create PR to set `VERSION_NUMBER` file in the new release's branch to `X.Y.Zrc1`.
        * For example the first release candidate for 1.16.0 would be `1.16.0rc1`
    1. Bump opset version for ai.onnx domain in `onnx/defs/operator_sets.h` and `onnx/defs/schema.h` for use by future operator additions and changes.
        * For example, this [demo PR](https://github.com/onnx/onnx/pull/6001).

## Prepare an immutable GitHub Release draft

Follow these steps before every public release upload, including each release candidate and the final release. Every version has its own immutable release; for example, `v1.20.0rc1`, `v1.20.0rc2`, and `v1.20.0` are three separate releases.

* Confirm that an ONNX repository administrator has enabled [immutable releases](https://docs.github.com/en/code-security/how-tos/secure-your-supply-chain/establish-provenance-and-integrity/prevent-release-changes). This setting must be enabled before the draft is created and applies only to future releases.
* Read the exact version from [`VERSION_NUMBER`](/VERSION_NUMBER), then [draft a release](https://github.com/onnx/onnx/releases/new) for that version:
    * Tag: `v` followed by the exact version, including any RC suffix, such as `v1.20.0rc1` or `v1.20.0`.
    * Target: The release branch and commit that the workflow will build.
    * RC only: Select **Set as a pre-release**. Do not select it for a final release.
    * Use the previous release and the [Release logistics wiki](https://github.com/onnx/onnx/wiki) to prepare the release notes.
    * DO NOT click **Publish release**. Click **Save draft**.
* The official PyPI workflow validates the exact version, prerelease status, and target commit. It builds once, attaches the wheels, source distribution, and build provenance to the matching draft, and publishes the same distributions to PyPI.
* After the workflow succeeds, inspect the draft assets and click **Publish release**. Publishing creates the version tag, locks the tag and assets, and generates a release attestation. Do not publish the draft if the PyPI workflow fails.
    * GitHub generates the source-code `.tar.gz` and `.zip` archives when the release is published.
* Never move or reuse a published version tag. If an RC needs changes, increment the RC number and create a new draft instead of replacing the published RC.

## Upload release candidate to PyPI

First prepare a draft for the exact RC version as described above, including the RC suffix in the tag and marking the draft as a prerelease.

Confirm that `VERSION_NUMBER` on `rel-X.Y.Z` is the candidate you intend to publish (for example, `1.24.0rc1`).
In **Actions**, open [Create Releases](https://github.com/onnx/onnx/actions/workflows/create_release.yml), choose **Run workflow**, and select `rel-X.Y.Z`. Use these settings to publish the candidate to PyPI:

| Workflow input | Value |
|---|---|
| Publish to pypi-weekly | `no` |
| Caution: Publish to pypi-release | `yes` |
| Specify the build mode (release or preview) | `release` |

* This button triggers the build of the different OS

<img width="1059" height="755" alt="create_releases_overview_jobs" src="https://github.com/user-attachments/assets/d56018f4-a26e-4a38-af0f-6d34f36510c7" />

* All artifacts of the single runs could be found associated to the job

<img width="1556" height="335" alt="create_releases_artifact_overview" src="https://github.com/user-attachments/assets/5f1cb1db-9a22-4a15-84bf-bb68c488898a" />

* After reviewing the build artifacts, complete any publication approval configured in the deployment environment.

## Package verification

**Partner Validation**

 * User should install the rc-packages with `pip install onnx=={rc version}`
 * Open Issues for external repos:
     * Create GitHub issues in converters' repos to provide them the package links and oppuruntity to test the release before it goes public.
        * https://github.com/microsoft/onnxruntime
            * Example: https://github.com/microsoft/onnxruntime/issues/19783
            * Note: [How_To_Update_ONNX_Dev_Notes](https://github.com/microsoft/onnxruntime/blob/main/docs/How_To_Update_ONNX_Dev_Notes.md) exists in their repo documenting how to pull in new ONNX releases.
        * https://github.com/pytorch/pytorch
            * Example: https://github.com/pytorch/pytorch/issues/121258
        * https://github.com/onnx/tensorflow-onnx
            * Example: https://github.com/onnx/tensorflow-onnx/issues/2310
        * https://github.com/onnx/onnx-tensorrt
            * Example: https://github.com/onnx/onnx-tensorrt/issues/956
        * https://github.com/onnx/sklearn-onnx
            * Example: https://github.com/onnx/sklearn-onnx/issues/1079
        * [ONNX Converter Common](https://pypi.org/project/onnxconverter-common/)
            * Coordinate release candidate testing with the package maintainers while the public issue tracker is unavailable.
        * https://github.com/onnx/onnxmltools
            * Example: https://github.com/onnx/onnxmltools/issues/685
        * https://github.com/Quantco/spox
        * https://github.com/openvinotoolkit/openvino
        * https://github.com/conda-forge/onnx-feedstock

 * If issues are found, the bugs are to be fixed in the onnx `main` branch and then cherry-picked into the release branch.
    * Follow up with reporter to ensure issues are resolved (and validated in a new rc) or deferred to a new release.

# Official Release

Validation steps must be completed before this point. This is the point of no return.

* git tags should not be changed once published
* Once pushed to PyPI there is no way to update the release. A new release must be made instead

## Set final version number

* Create PR to remove "`rcX`" suffix from `VERSION_NUMBER` file in the new release's branch.

## Create final GitHub Release draft

After the final-version PR merges, prepare a new draft for the exact final version as described in [Prepare an immutable GitHub Release draft](#prepare-an-immutable-github-release-draft). Use tag `vX.Y.Z` and do not mark the draft as a prerelease. This draft is separate from every RC draft.

## Upload to Official PyPI

Confirm that `VERSION_NUMBER` on the release branch is the final version `X.Y.Z`. Run **Create Releases** on that branch with the [same PyPI settings as the release candidate](#upload-release-candidate-to-pypi).

The workflow uploads every wheel, the source distribution, and `onnx-<VERSION_NUMBER>.sigstore.json` to the draft GitHub Release before publishing the same distributions to PyPI. The Sigstore bundle contains the SLSA build provenance generated for the release artifacts.

After the workflow succeeds, inspect the draft assets and click `Publish release`. Publishing creates the release tag, locks the tag and assets through GitHub's native release immutability, and generates a release attestation. Do not publish the draft if the PyPI workflow fails.

### NOTES:

* Once the packages are uploaded to PyPI, **you cannot overwrite it on the same PyPI instance**.
  * Validate packages using weekly `onnx-weekly` builds and release candidates (`rc1`, `rc2`, etc.) before uploading the final release.
* Publishing uses GitHub Actions, protected deployment environments, and PyPI Trusted Publishing. Release managers do not enter PyPI passwords or API tokens into the workflow. The Architecture & Infra SIG administers the deployment environments and PyPI project access.

## After PyPI Release

**Announce**

* Slack:
    * Post in the [onnx-release](https://lfaifoundation.slack.com/archives/C018VGGJUGK) and [onnx-general](https://lfaifoundation.slack.com/archives/C016UBNDBL2) channels.
* Notify ONNX partners via email lists:
    * onnxdiscussions@service.microsoft.com
    * onnxconverterteam@service.microsoft.com
    * onnxruntimeteam@microsoft.com
* [ONNX News](https://onnx.ai/news.html) Post
    * Update [news.json](https://github.com/onnx/onnx.github.io/blob/main/js/news.json), see [example news.json PR](https://github.com/onnx/onnx.github.io/pull/197)

**Update conda-forge package with the new ONNX version**

Conda builds of ONNX are done via [conda-forge/onnx-feedstock](https://github.com/conda-forge/onnx-feedstock), which runs infrastructure for building packages and uploading them to conda-forge.

* A PR should be created automatically by `regro-cf-autotick-bot` a few hours after the release is available at https://github.com/onnx/onnx/releases.

* If the automatic PR has build failures:
    1. Make a personal fork of conda-forge/onnx-feedstock
    1. Create a personal branch based on the automated PR branch
    1. Resolve the build issue
    1. Submit a replacement PR based on your branch

    * Example: https://github.com/conda-forge/onnx-feedstock/pull/116

* If the automatic PR is not created, you need to submit a PR manually
    * Example: https://github.com/conda-forge/onnx-feedstock/pull/50
    * Note: Use the sha256 hash (`sha256sum onnx-X.Y.Z.tar.gz`) of the release's tar.gz file from https://github.com/onnx/onnx/releases.

**Merge into main branch**

* Check which changes to the release branch are also relevant for main:
   * If urgent changes were made directly into the release branch, merge the release branch back into main branch.
   * If all PRs merged into the release branch (after it was cut) were cherry-picks from main, the merge PR will show as empty and this step is not needed.

PyPI storage cleanup is not part of the release manager's responsibilities. It
is performed separately by Architecture & Infra SIG administrators as described
in [Release Administration](ReleaseAdministration.md).
