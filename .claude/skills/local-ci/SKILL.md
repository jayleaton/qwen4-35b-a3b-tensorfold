---
name: local-ci
description: Every CI check in this repo runs locally; GitHub Actions is never what you wait on. Use before any commit, push or PR, and whenever asked to "run CI" or check that a change passes.
---

# Local CI

Every check runs on your machine. GitHub only records, as the `local-ci` commit status, that they passed on an exact head. The checks are `.local-ci/checks.sh` (`run_checks`): `recipe check, publish-check and tests at the pinned kit`.

1. **Before every commit and push: `.local-ci/run check`.** Fix what it finds. A change adds no lint or format findings, warnings included. Never `git push --no-verify`.
2. **Attest the pushed head: `.local-ci/run attest [PR]`.** Commit, push, open the PR (the [github-prs](../github-prs/SKILL.md) skill), then run it in a clean checkout of exactly that head. It runs the checks again, posts `local-ci` (success or failure) on the SHA and fills the PR body's "Local CI" section. Every push or rebase needs a new attestation. Never edit that section or post the status by hand.
3. **A failed head is final.** `attest` refuses a head that already failed. Fix forward with a new commit.
4. **Never rerun remotely what you ran locally.** No `gh workflow run` and no "re-run checks" as verification. No GitHub workflow runs on pull requests.
5. Change the checks only in `.local-ci/checks.sh`, in the same PR as the reason, and keep them to the project's own commands.

Opening and merging PRs: the [github-prs](../github-prs/SKILL.md) skill.
