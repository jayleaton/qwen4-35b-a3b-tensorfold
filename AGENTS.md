# AGENTS.md

## Verifying and merging

The [local-ci](.claude/skills/local-ci/SKILL.md) and [github-prs](.claude/skills/github-prs/SKILL.md) skills. `.local-ci/run check` before every push; `.local-ci/run attest <PR>` on the pushed head posts the `local-ci` status; `.local-ci/run merge <PR>` merges. No GitHub workflow gates a pull request: never wait on one.
