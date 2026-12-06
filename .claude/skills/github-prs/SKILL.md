---
name: github-prs
description: How every agent opens and merges pull requests in this repo after verifying with the local-ci skill. Use before any `gh pr create` or `gh pr merge`, and whenever you are about to wait on CI or merge a PR.
---

# Pull requests

Verify and attest first: the [local-ci](../local-ci/SKILL.md) skill.

## Open

- One concern per PR, from a topic branch into `wip/bf16-boot`. Never push to `wip/bf16-boot`.
- `gh pr create --base wip/bf16-boot`, ready (never draft). Title: a plain-language conventional commit. Body: the problem, then the fix.
- Commit with your approved public identity; no AI co-author or "generated" trailers.
- Push follow-ups to the same branch; never close and reopen a PR.

## Merge

```bash
.local-ci/run attest <PR>         # on the pushed head, clean tree: checks, local-ci status, PR body
.local-ci/run merge <PR> [<PR>...] # merges each PR whose exact head local-ci passed
```

- Merge only with `.local-ci/run merge`; never `gh pr merge` by hand and never your own merge script. It squash-merges pinned to the attested head (`--match-head-commit`) and comments the receipt on the PR.
- It never waits. Anything not mergeable (closed, draft, unattested, failed, conflicting, behind its base) is reported with its next step: rebase, push, attest, merge again.
- **Standing auto-merge.** JJ has authorized agents to merge as soon as local-ci passes on the head. When the required review is the only blocker, `merge` adds `--admin` and says so in the receipt. Every other refusal stands.
- Merge each PR the moment it is attested; don't wait for another PR. Leave the branch (stacked PRs may build on it).
