# This repo's checks, sourced by .local-ci/run. run_checks runs every check and stops at the first failure.
# shellcheck shell=bash disable=SC2034 # sourced by .local-ci/run, which reads these variables
# The kit is a checkout at $TF_KIT_DIR (default: tensorfold-recipe-kit next to this repo's main checkout), used at
# the revision recipe.toml pins; a failed run leaves that worktree for the next run to replace.
checks_summary="recipe check, publish-check and tests at the pinned kit"
merge_method=squash
run_checks() {
  local rev main kit wt
  rev=$(sed -n '/^\[kit\]/,/^\[/s/^rev *= *"\([0-9a-f]\{40\}\)".*/\1/p' recipe.toml)
  main=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
  kit=${TF_KIT_DIR:-$main/../tensorfold-recipe-kit}
  git -C "$kit" cat-file -e "$rev^{commit}" || git -C "$kit" fetch -q origin
  wt=$(git rev-parse --path-format=absolute --git-common-dir)/local-ci/kit
  git -C "$kit" worktree remove --force "$wt" 2>/dev/null || true
  git -C "$kit" worktree add --quiet --detach "$wt" "$rev"
  "$wt/bin/recipe" check --recipe .
  "$wt/bin/recipe" publish-check .
  PYTHONPATH="$wt/testkit/src" python3 -B -m unittest discover -s tests
  git -C "$kit" worktree remove --force "$wt"
}
