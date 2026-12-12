#!/usr/bin/env bash
# Builds the engine: TensorFold at the pinned upstream commit, patches/cuda applied in order, then the CUDA server binary.
#   ./setup.sh ENGINE_DIR
# ENGINE_DIR is cloned when missing; an existing checkout must be clean, and is moved to the pinned commit. The patched
# tree is checked against pins.json's patched_tree before building. NVCC (default /usr/local/cuda/bin/nvcc) names the
# CUDA compiler and GPU (default spark) the -Dgpu target. XGRAMMAR=DIR builds libtfgrammar from that xgrammar checkout
# (tool_choice required/named and response_format json_schema need it); XGRAMMAR=none, the default, skips it.
# Needs Linux on aarch64 (NVIDIA DGX Spark GB10), CUDA Toolkit 13.0+ (nvcc), git, jq, and zig at pins.json's version.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pins=$here/pins.json
[ $# -eq 1 ] || { echo "usage: setup.sh ENGINE_DIR" >&2; exit 2; }
die() { echo "setup.sh: $*" >&2; exit 1; }
[ "$(uname -s) $(uname -m)" = "Linux aarch64" ] || die "this is $(uname -s) $(uname -m), not Linux on aarch64 (NVIDIA DGX Spark)"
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
Install Zig $want_zig on Ubuntu aarch64:
  mkdir -p ~/opt && curl -fL https://ziglang.org/download/$want_zig/zig-aarch64-linux-$want_zig.tar.xz | tar -xJ -C ~/opt
  mv ~/opt/zig-aarch64-linux-$want_zig ~/opt/zig-$want_zig
  export PATH="\$HOME/opt/zig-$want_zig:\$PATH"
EOF
  exit 1
fi

find_nvcc() {
  local cand
  for cand in \
    "${NVCC:-}" \
    "/usr/local/cuda/bin/nvcc" \
    "$(command -v nvcc 2>/dev/null || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    printf '%s\n' "$cand"
    return 0
  done
  return 1
}
nvcc=$(find_nvcc || true)
if [ -z "$nvcc" ]; then
  die "no CUDA compiler found (checked NVCC, /usr/local/cuda/bin/nvcc, PATH): install CUDA Toolkit 13.0+ or set NVCC"
fi
gpu=${GPU:-$(jq -er .engine.gpu "$pins")}
repo=$(jq -er .engine.repo "$pins") rev=$(jq -er .engine.rev "$pins")
tree=$(jq -er .engine.tree "$pins") patched=$(jq -er .engine.patched_tree "$pins")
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

(cd "$engine" && "$zig_bin" build -Dgpu="$gpu" -Dnvcc="$nvcc" -Dflashnext-shape=a3b)
bin=$engine/$(jq -er .engine.binary "$pins")
[ -x "$bin" ] || die "the build left no $bin"

grammar=${XGRAMMAR:-none}
if [ "$grammar" != none ]; then
  xg_repo=$(jq -er .engine.grammar.repo "$pins") xg_tag=$(jq -er .engine.grammar.tag "$pins")
  xg_commit=$(jq -er .engine.grammar.commit "$pins")
  [ -e "$grammar/.git" ] || git -c advice.detachedHead=false clone -q --branch "$xg_tag" --recurse-submodules "$xg_repo" "$grammar"
  [ "$(git -C "$grammar" rev-parse HEAD)" = "$xg_commit" ] || die "$grammar is not xgrammar $xg_commit"
  (cd "$engine" && "$zig_bin" build grammar -Dxgrammar="$grammar")
fi

caps=$("$bin" capabilities --json)
jq -e '(.backends // [] | index("cuda")) != null and (.families.qwen4_exp != null)' <<< "$caps" > /dev/null ||
  die "$bin lists no CUDA qwen4_exp support"
echo "setup.sh: built $bin ($("$bin" --version 2>&1 | head -1))"
