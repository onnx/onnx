---
name: triage-advisory
description: Triage private ONNX security advisories for discoverability against the disclosure policy. Use when asked whether reported vulnerabilities are "publicly known" (easily found with public tooling) and should therefore be public issues rather than private advisories, or to batch-disposition draft/triage GHSA reports.
---

See also: [SECURITY.md](../../../SECURITY.md)

## Purpose

ONNX's disclosure policy turns on whether a report is easily discoverable. This skill
answers that reproducibly, for one advisory or a batch.

**Is it "publicly known"?** SECURITY.md: *"Bugs, even safety-critical ones, that are
easily discovered using widely available tooling are considered publicly known"* —
those belong in **public issues/PRs**, not private advisories.

## Fetch the advisories

Requires a token with `repo` scope on `onnx/onnx` (grants draft + triage visibility).

```bash
# One line per advisory, grouped by state (triage / draft / published / closed)
gh api /repos/onnx/onnx/security-advisories --paginate \
  --jq '.[] | [.state, .ghsa_id, .severity, (.published_at // "—"), .summary] | @tsv' | sort

# Full write-up (description + PoC) for one advisory
gh api /repos/onnx/onnx/security-advisories/GHSA-xxxx-xxxx-xxxx \
  --jq '"\(.ghsa_id) [\(.severity)]\n\(.summary)\n\n\(.description)"'

# N most recently *created* triage reports
gh api /repos/onnx/onnx/security-advisories --paginate \
  --jq '.[] | select(.state=="triage") | [.created_at, .ghsa_id, .summary] | @tsv' | sort -r | head -5
```

## Check fix status first

Before running the discoverability test, check whether the report still applies, using fresh refs rather than a stale local checkout:

```bash
git fetch origin '+refs/heads/main:refs/remotes/origin/main' '+refs/heads/rel-*:refs/remotes/origin/rel-*' --tags
```

1. Use the latest published stable ONNX release as the support baseline (see [GitHub Releases](https://github.com/onnx/onnx/releases/latest)). A release candidate, weekly build, or commit on `main` is a distinct version. If the bug is already fixed in a published stable release or the code no longer ships, close the report without an advisory or CVE, citing the Supported Versions section of SECURITY.md.
2. Check `origin/main` and any open `origin/rel-*` branch for an existing fix, for example with `git log -S'<pattern>' origin/main`. If a fix has already merged, name the PR and the release that will ship it.
3. Check existing advisories for the same root cause, and dispose of duplicates against the earliest accepted one.

### Verify the advisory version fields

- Record the reporter's package and observed version or commit separately from the affected release range. If the version is missing, says only “latest”, or conflicts with the package metadata, mark it unknown in the private triage notes and ask for the installed version or source SHA. Keep the report open while its applicability is unclear.
- For each affected package, compare the draft advisory's **Affected versions** with release evidence. Check that the range includes confirmed affected releases and excludes confirmed unaffected ones. One observation establishes only that version. Record any unknown boundary in the draft notes.
- Record **Patched versions** only once a release containing the fix is published. Until then, leave the field empty and link the fix in the private notes. Before publication, reconcile both structured fields with the advisory text and cite the release establishing the fix.

## Discoverability test (blind agent)

The bar: **can a reasonably skilled person find this in a few minutes given a high-level
pointer?** The report earns "private" status only if the *specific* instance is non-obvious.

Spawn one `Explore` agent per advisory (in parallel). Give it a **high-level description**
— subsystem + bug class + rough area — but **withhold** the exact line, the trigger
construction, and the PoC. Those are what it must rediscover. Prompt template:

```
You are doing a quick security-triage exercise on the ONNX codebase at <repo>.
Use ONLY publicly available techniques: reading source, grep, reasoning.
Do NOT look at security advisories, GHSA files, or the reports/ directory.

Task: Someone reported <one-sentence high-level description limited to the subsystem
and bug class — e.g. "an out-of-bounds read in Einsum shape inference">.
Do not include implementation details, source fragments, or trigger hints.

Independently locate the responsible code and confirm the mechanism, as a motivated
researcher who just got this tip. Locating/identifying by reading source is ENOUGH —
no reproducer needed. If you must build/run, use pixi tasks (e.g. `pixi run install`),
never raw pip/cmake.

Report: found? the file:line, the exact mechanism, the trigger, and an HONEST estimate
of difficulty given the tip (trivial / few minutes / hours). Be concise.
```

Verdict: if the agent lands on the right `file:line` + trigger in "trivial"/"few minutes",
the report is **publicly known** → should have been a public issue. Public fuzzing
coverage alone does not show that a specific instance is reachable or readily found.
Only count it as supporting evidence when the relevant harness has actually
rediscovered this instance and trigger.

## Output

Per advisory, produce a one-row verdict: **GHSA · reporter's severity · found? how fast?**
Include the reported package/version, confirmed affected versions, and first published fixed version alongside the verdict. Mark missing evidence as unknown and an unreleased fix as pending.
Then a recommended disposition: *downgrade to public issue* (easily discovered) or *retain
private* (specific instance is non-trivial to find). Cite the SECURITY.md clause for each
call.
