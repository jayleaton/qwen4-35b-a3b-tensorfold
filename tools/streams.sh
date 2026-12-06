#!/bin/bash
# usage: streams.sh OUT_DIR BINARY MODEL [CONTEXT] [LOCK] — how many streams the CUDA budget admits at CONTEXT
# (default 460800), then boot that many; under flock LOCK when given (a GPU shared with other jobs).
set -u
out=$1; bin=$2; model=$3; ctx=${4:-460800}; lock=${5:-}
rm -rf -- "$out"; mkdir -p "$out"
# MemAvailable stops rising: on unified memory a dead server's pages come back seconds after it exits
settle() {
  local a b
  a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  for _ in $(seq 60); do
    sleep 0.5; b=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
    [ $((b - a)) -lt 262144 ] && break; a=$b
  done
}
if [ -n "$lock" ]; then exec 9>"$lock"; flock 9; fi
echo "lock held $(date -Is)" > "$out/lock"
settle; free -g | sed -n 2p > "$out/mem-before"
"$bin" serve "$model" --name q4 --context "$ctx" --parallel 16 --port 8093 > "$out/try16.log" 2>&1
n=$(grep -o "serve --parallel [0-9]*" "$out/try16.log" | grep -o "[0-9]*$"); echo "admits $n" > "$out/result"
if [ -n "$n" ]; then
  settle
  setsid "$bin" serve "$model" --name q4 --context "$ctx" --parallel "$n" --port 8093 > "$out/serve.log" 2>&1 &
  pg=$!
  for _ in $(seq 1 120); do
    sleep 5; kill -0 $pg 2>/dev/null || break
    curl -s -m 2 localhost:8093/v1/models > /dev/null && { echo "up with $n" >> "$out/result"; break; }
  done
  free -g | sed -n 2p >> "$out/result"
  kill -- -$pg 2>/dev/null; sleep 10; kill -9 -- -$pg 2>/dev/null
fi
echo "lock released $(date -Is)" >> "$out/lock"; echo "done" > "$out/done"
