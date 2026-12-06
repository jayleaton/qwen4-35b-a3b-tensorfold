#!/usr/bin/env bash
# Builds the engine: TensorFold at the pinned upstream commit, patches/hip applied in order, then the HIP server binary.
#   ./setup.sh ENGINE_DIR
# ENGINE_DIR is cloned when missing; an existing checkout must be clean, and is moved to the pinned commit. The patched
# tree is checked against pins.json's patched_tree before building. HIPCC (default /opt/rocm/bin/hipcc) names the HIP
# compiler and JOBS (default 12) the build's thread cap. Needs Linux on x86_64, ROCm with hipcc for gfx1201, git, jq
# and zig at pins.json's version.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pins=$here/pins.json
[ $# -eq 1 ] || { echo "usage: setup.sh ENGINE_DIR" >&2; exit 2; }
die() { echo "setup.sh: $*" >&2; exit 1; }
[ "$(uname -s) $(uname -m)" = "Linux x86_64" ] || die "this is $(uname -s) $(uname -m), not Linux on x86_64"
for t in git jq zig; do command -v "$t" > /dev/null || die "needs $t"; done
hipcc=${HIPCC:-/opt/rocm/bin/hipcc}
jobs=${JOBS:-12}
[ -x "$hipcc" ] || die "no HIP compiler at $hipcc: install ROCm or set HIPCC"
want_zig=$(jq -er .engine.zig "$pins")
[ "$(zig version)" = "$want_zig" ] || die "zig $(zig version), this engine builds with $want_zig"
repo=$(jq -er .engine.repo "$pins") rev=$(jq -er .engine.rev "$pins")
tree=$(jq -er .engine.tree "$pins") patched=$(jq -er .engine.patched_tree "$pins")
arch=$(jq -er .engine.arch "$pins")
engine=$1

if [ ! -e "$engine/.git" ]; then
  git clone --filter=blob:none --no-checkout "$repo" "$engine"
fi
engine=$(cd "$engine" && pwd -P)
g=(git -C "$engine")
[ -z "$("${g[@]}" status --porcelain --untracked-files=no)" ] ||
  die "$engine has local changes: commit or discard them first"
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

(cd "$engine" && zig build -Dgpu="$arch" -Dhipcc="$hipcc" -j"$jobs")
bin=$engine/$(jq -er .engine.binary "$pins")
[ -x "$bin" ] || die "the build left no $bin"

caps=$("$bin" capabilities --json)
jq -e '.families.qwen4_exp // [] | index("exl3")' <<< "$caps" > /dev/null || die "$bin lists no qwen4_exp EXL3 support"
echo "setup.sh: built $bin ($("$bin" --version 2>&1 | head -1))"
