#!/usr/bin/env bash
# Builds the engine: TensorFold at the pinned upstream commit, patches/hip applied in order, then the HIP server binary.
#   ./setup.sh ENGINE_DIR
# ENGINE_DIR is cloned when missing; an existing checkout must be clean, and is moved to the pinned commit. The patched
# tree is checked against pins.json's patched_tree before building. HIPCC (default /opt/rocm/bin/hipcc) names the HIP
# compiler and JOBS (default 12) the build's thread cap. libtfgrammar (structured output, required tool calls) is built
# from an xgrammar checkout at pins.json's commit: XGRAMMAR names one, else it is cloned to ENGINE_DIR/.deps/xgrammar.
# Needs Linux on x86_64, ROCm with hipcc for gfx1201, git, jq and zig at pins.json's version.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pins=$here/pins.json
[ $# -eq 1 ] || { echo "usage: setup.sh ENGINE_DIR" >&2; exit 2; }
die() { echo "setup.sh: $*" >&2; exit 1; }
[ "$(uname -s) $(uname -m)" = "Linux x86_64" ] || die "this is $(uname -s) $(uname -m), not Linux on x86_64"
for t in git jq; do
  command -v "$t" > /dev/null || die "needs $t (Ubuntu: sudo apt update && sudo apt install -y git jq curl python3)"
done

want_zig=$(jq -er .engine.zig "$pins")
find_zig() {
  local cand
  for cand in \
    "${ZIG:-}" \
    "$(command -v zig 2>/dev/null || true)" \
    "$HOME/opt/zig-$want_zig/zig" \
    "$HOME/.local/bin/zig" \
    "/usr/local/bin/zig"; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    if [ "$("$cand" version 2>/dev/null || true)" = "$want_zig" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}
zig_bin=$(find_zig || true)
if [ -z "$zig_bin" ]; then
  have_zig=$(command -v zig >/dev/null 2>&1 && zig version || echo "not found")
  cat >&2 <<EOF
setup.sh: needs zig $want_zig (found: $have_zig).
Install Zig $want_zig on Ubuntu x86_64:
  mkdir -p ~/opt && curl -fL https://ziglang.org/download/$want_zig/zig-x86_64-linux-$want_zig.tar.xz | tar -xJ -C ~/opt
  mv ~/opt/zig-x86_64-linux-$want_zig ~/opt/zig-$want_zig
  export PATH="\$HOME/opt/zig-$want_zig:\$PATH"
EOF
  exit 1
fi

find_hipcc() {
  local cand
  for cand in \
    "${HIPCC:-}" \
    "/opt/rocm/bin/hipcc" \
    "/opt/rocm/core/bin/hipcc" \
    "$(command -v hipcc 2>/dev/null || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    printf '%s\n' "$cand"
    return 0
  done
  return 1
}
hipcc=$(find_hipcc || true)
jobs=${JOBS:-12}
if [ -z "$hipcc" ]; then
  die "no HIP compiler found (checked HIPCC, /opt/rocm/bin/hipcc, /opt/rocm/core/bin/hipcc, PATH): install ROCm HIP SDK or set HIPCC"
fi
repo=$(jq -er .engine.repo "$pins") rev=$(jq -er .engine.rev "$pins")
tree=$(jq -er .engine.tree "$pins") patched=$(jq -er .engine.patched_tree "$pins")
arch=$(jq -er .engine.arch "$pins")
engine=$1

fresh=0
if [ ! -e "$engine/.git" ]; then
  git clone --filter=blob:none --no-checkout "$repo" "$engine"
  fresh=1 # a --no-checkout clone lists every file as deleted until the checkout below
fi
engine=$(cd "$engine" && pwd -P)
g=(git -C "$engine")
[ $fresh = 1 ] || [ -z "$("${g[@]}" status --porcelain --untracked-files=no)" ] ||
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

hip_extra=()
if [ ! -d "$(dirname "$hipcc")/../include/hip" ] && [ -d /opt/rocm/include/hip ]; then
  hip_extra+=(-Dhip-include=/opt/rocm/include)
fi
(cd "$engine" && "$zig_bin" build -Dgpu="$arch" -Dhipcc="$hipcc" "${hip_extra[@]}" -j"$jobs")
bin=$engine/$(jq -er .engine.binary "$pins")
[ -x "$bin" ] || die "the build left no $bin"

xg_repo=$(jq -er .engine.grammar.repo "$pins") xg_tag=$(jq -er .engine.grammar.tag "$pins")
xg_commit=$(jq -er .engine.grammar.commit "$pins")
xg=${XGRAMMAR:-$engine/.deps/xgrammar}
[ -e "$xg/.git" ] || git -c advice.detachedHead=false clone -q --branch "$xg_tag" --recurse-submodules "$xg_repo" "$xg"
[ "$(git -C "$xg" rev-parse HEAD)" = "$xg_commit" ] || die "$xg is not xgrammar $xg_commit"
(cd "$engine" && "$zig_bin" build grammar -Dxgrammar="$xg" -j"$jobs")
install -D "$engine/zig-out/native/lib/libtfgrammar.so" "$(dirname "$bin")/../lib/libtfgrammar.so"

caps=$("$bin" capabilities --json)
jq -e '.families.qwen4_exp // [] | index("exl3")' <<< "$caps" > /dev/null || die "$bin lists no qwen4_exp EXL3 support"
echo "setup.sh: built $bin ($("$bin" --version 2>&1 | head -1))"
