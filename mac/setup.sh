#!/usr/bin/env bash
# Builds the engine: TensorFold at the pinned upstream commit, patches/metal applied in order, then the release binary.
#   ./setup.sh ENGINE_DIR
# ENGINE_DIR is cloned when missing; an existing checkout must be clean, and is moved to the pinned commit. The patched
# tree is checked against pins.json's patched_tree before building. XGRAMMAR=DIR builds libtfgrammar from that xgrammar
# checkout (tool_choice required/named and response_format json_schema need it); XGRAMMAR=none, the default, skips it.
# Needs git, jq, an Apple Silicon Mac with Xcode's Metal toolchain, and zig at pins.json's version.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pins=$here/pins.json
[ $# -eq 1 ] || { echo "usage: setup.sh ENGINE_DIR" >&2; exit 2; }
die() { echo "setup.sh: $*" >&2; exit 1; }
[ "$(uname -s) $(uname -m)" = "Darwin arm64" ] || die "this is $(uname -s) $(uname -m), not an Apple Silicon Mac"
for t in git jq zig xcrun; do command -v "$t" > /dev/null || die "needs $t"; done
xcrun -sdk macosx -f metal > /dev/null 2>&1 || die "no Metal compiler (xcrun -f metal): install Xcode or its Metal toolchain"
want_zig=$(jq -er .engine.zig "$pins")
[ "$(zig version)" = "$want_zig" ] || die "zig $(zig version), this engine builds with $want_zig"
repo=$(jq -er .engine.repo "$pins") rev=$(jq -er .engine.rev "$pins")
tree=$(jq -er .engine.tree "$pins") patched=$(jq -er .engine.patched_tree "$pins")
engine=$1

if [ ! -e "$engine/.git" ]; then
  git clone --filter=blob:none --no-checkout "$repo" "$engine"
fi
engine=$(cd "$engine" && pwd -P)
g=(git -C "$engine")
# A --no-checkout clone has an empty index, so every file reads as deleted: there is nothing to keep, so skip the check.
if [ -n "$("${g[@]}" ls-files | head -1)" ]; then
  [ -z "$("${g[@]}" status --porcelain --untracked-files=no)" ] || die "$engine has local changes: commit or discard them first"
fi
"${g[@]}" cat-file -e "$rev^{commit}" 2> /dev/null || "${g[@]}" fetch --filter=blob:none "$repo" "$rev"
[ "$("${g[@]}" rev-parse "$rev^{tree}")" = "$tree" ] || die "$rev's tree is not the pinned $tree"
"${g[@]}" -c advice.detachedHead=false checkout -q --detach "$rev"
"${g[@]}" am --abort > /dev/null 2>&1 || true
series=$(jq -er .engine.series "$pins")
for p in "$here/$series"/*.patch; do
  "${g[@]}" -c user.name=recipe -c user.email=recipe@localhost am -q --committer-date-is-author-date "$p" ||
    die "$(basename "$p") does not apply (git -C $engine am --abort to clean up)"
  echo "setup.sh: applied $(basename "$p")"
done
[ "$("${g[@]}" rev-parse 'HEAD^{tree}')" = "$patched" ] || die "the patched tree is not the pinned $patched"

build=()
while IFS= read -r a; do build+=("$a"); done < <(jq -r '.engine.build[]' "$pins")
(cd "$engine" && "${build[@]}")
bin=$engine/$(jq -er .engine.binary "$pins")
[ -x "$bin" ] || die "the build left no $bin"

grammar=${XGRAMMAR:-none}
if [ "$grammar" != none ]; then
  want=$(jq -er .engine.grammar.commit "$pins")
  [ "$(git -C "$grammar" rev-parse HEAD)" = "$want" ] ||
    die "$grammar is not xgrammar $(jq -er .engine.grammar.tag "$pins") ($want): git clone --branch $(jq -er .engine.grammar.tag "$pins") --recurse-submodules $(jq -er .engine.grammar.repo "$pins")"
  (cd "$engine" && zig build grammar -Dxgrammar="$grammar")
fi

caps=$("$bin" capabilities --json)
jq -e '.families.qwen4 // [] | index("exl3")' <<< "$caps" > /dev/null || die "$bin lists no qwen4 EXL3 support"
echo "setup.sh: built $bin ($("$bin" --version 2>&1 | head -1))"
