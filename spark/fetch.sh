#!/usr/bin/env bash
# Fetches the checkpoint at its pinned revision and checks every file against pins.json:
#   ./fetch.sh MODELS_DIR [--with-drafter]
# MODELS_DIR gets Qwen4-35B-A3B-EXL3/ (about 62 GB, of which the n-gram table is 41 GB). --with-drafter also fetches
# the optional DFlash2 drafter into Qwen4-35B-A3B-Dflash2/ (0.79 GB); its repository declares no licence (README).
# Files already there are kept when their size matches; partial downloads (.part) resume. Every file is then checked by
# sha256, and MODELS_DIR/<name>.verified records the pass so a rerun checks sizes only. HF_TOKEN, if set, is sent to
# huggingface.co only (curl reads it from stdin, never argv). Needs curl, jq, sha256sum and python3.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pins=$here/pins.json
usage="usage: fetch.sh MODELS_DIR [--with-drafter]"
drafter=0
case "${2:-}" in
  "") ;;
  --with-drafter) drafter=1 ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
[ $# -ge 1 ] && [ $# -le 2 ] || { echo "$usage" >&2; exit 2; }
die() { echo "fetch.sh: $*" >&2; exit 1; }
for t in curl jq sha256sum python3; do command -v "$t" > /dev/null || die "needs $t"; done
mkdir -p "$1"
models=$(cd "$1" && pwd -P)
verify=(python3 -I "$here/tools/verify_pins.py" "$pins")
size_of() { wc -c < "$1" | tr -d ' '; }
download() { # URL OUT
  local args=(-fL --show-error --connect-timeout 30 -C - -o "$2" "$1")
  if [ -t 2 ]; then
    args=(--progress-bar "${args[@]}")
  else
    args=(-s "${args[@]}")
  fi
  if [ -n "${HF_TOKEN:-}" ]; then
    printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" | curl -K - "${args[@]}"
  else
    curl "${args[@]}"
  fi
}

fetch() { # PART DIR
  local part=$1 dir=$2 repo rev stamp have path size dest try
  repo=$(jq -er ".$part.repo" "$pins") rev=$(jq -er ".$part.revision" "$pins")
  stamp=$dir.verified have="$repo@$rev $(jq -cS ".$part.files" "$pins" | sha256sum | cut -d' ' -f1)"
  if [ "$(cat "$stamp" 2> /dev/null)" = "$have" ] && "${verify[@]}" "$part" "$dir" --sizes 2> /dev/null; then
    echo "fetch.sh: $repo @ ${rev:0:12}: verified before, sizes unchanged"
    return
  fi
  rm -f "$stamp"
  while read -r path size; do
    dest=$dir/$path
    if [ -f "$dest" ]; then
      [ "$(size_of "$dest")" = "$size" ] || die "$dest has $(size_of "$dest") bytes, pinned $size: move it away first"
      continue
    fi
    mkdir -p "$(dirname "$dest")"
    echo "fetch.sh: downloading $repo/$path ($size bytes)"
    for try in 1 2 3 4 5 6 7 8; do
      if [ -f "$dest.part" ] && [ "$(size_of "$dest.part")" -gt "$size" ]; then rm -f "$dest.part"; fi
      if [ -f "$dest.part" ] && [ "$(size_of "$dest.part")" = "$size" ]; then break; fi
      download "https://huggingface.co/$repo/resolve/$rev/$path" "$dest.part" && continue
      echo "fetch.sh: attempt $try for $path stopped; resuming" >&2
      sleep 5
    done
    [ -f "$dest.part" ] && [ "$(size_of "$dest.part")" = "$size" ] ||
      die "download of $repo/$path failed (rerun to resume; set HF_TOKEN if huggingface.co asks for one)"
    mv "$dest.part" "$dest"
  done < <(jq -r ".$part.files | to_entries[] | \"\\(.key) \\(.value[0])\"" "$pins")
  echo "fetch.sh: checking every file's sha256 in $dir"
  "${verify[@]}" "$part" "$dir" || die "$dir differs from the pins (above): delete the named files and rerun"
  printf '%s\n' "$have" > "$stamp"
  echo "fetch.sh: $repo @ ${rev:0:12}: $(jq ".$part.files | length" "$pins") files verified"
}

fetch checkpoint "$models/Qwen4-35B-A3B-EXL3"
if [ "$drafter" = 1 ]; then
  echo "fetch.sh: the DFlash2 drafter's repository declares no licence: check its terms before you use it"
  fetch drafter "$models/Qwen4-35B-A3B-Dflash2"
fi
echo "fetch.sh: next: ./setup.sh ENGINE_DIR"
