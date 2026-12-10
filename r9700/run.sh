#!/usr/bin/env bash
# Single-command lifecycle CLI for Qwen4-35B-A3B (EXL3) on an AMD Radeon AI PRO R9700 (Ubuntu + ROCm/HIP).
#
# Usage:
#   ./run.sh start [options]   Preflight checks, fetch weights & build engine if needed, start server in background
#   ./run.sh stop              Stop server cleanly and confirm port & GPU VRAM are released
#   ./run.sh status            Show server state, endpoint health, GPU VRAM, and log path
#   ./run.sh logs [-f] [-n N]  Inspect server logs (default: last 50 lines)
#   ./run.sh check             Run Ubuntu + AMD/HIP preflight checks only
#
# Environment overrides (all optional):
#   MODEL_DIR=/path/to/models       Where weights are stored (default: ~/models)
#   ENGINE_DIR=/path/to/tensorfold  Where TensorFold is cloned/built (default: ~/src/tensorfold)
#   TENSORFOLD_BIN=/path/to/bin     Use an already-built tensorfold-native binary (skips build)
#   HOST=127.0.0.1                  Bind address (default: 127.0.0.1)
#   PORT=8080                       Listen port (default: 8080)
#   NAME=qwen4-35b-a3b              Served OpenAI model name (default: qwen4-35b-a3b)
#   PROFILE=default                 default | mtp | long | x16 (default: default)
#   KV_DIR=./kv                     SSD/NVMe directory for long (400K) KV cache (default: r9700/kv)
#   STATE_DIR=./.run                PID/log directory (default: r9700/.run)
#   STARTUP_TIMEOUT=300             Seconds to wait for /v1/models readiness (default: 300)
#   HF_TOKEN=...                    Optional Hugging Face token for downloads
#   HIPCC=/opt/rocm/bin/hipcc       Optional HIP compiler override
#   ZIG=/path/to/zig                Optional Zig 0.17.0 override
#   JOBS=12                         Parallel build jobs (default: 12)
#   TENSORFOLD_HIP=...              Optional explicit path to libamdhip64.so
#   HIP_VISIBLE_DEVICES=...         Optional GPU ordinal override
#   SKIP_FETCH=0                    Set to 1 to skip fetch.sh verification
#   SKIP_PREFLIGHT=0                Set to 1 to skip preflight checks
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
pins="$here/pins.json"

MODEL_DIR=${MODEL_DIR:-"$HOME/models"}
ENGINE_DIR=${ENGINE_DIR:-"$HOME/src/tensorfold"}
TENSORFOLD_BIN=${TENSORFOLD_BIN:-}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
NAME=${NAME:-qwen4-35b-a3b}
PROFILE=${PROFILE:-default}
KV_DIR=${KV_DIR:-"$here/kv"}
STATE_DIR=${STATE_DIR:-"$here/.run"}
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-300}
SKIP_FETCH=${SKIP_FETCH:-0}
SKIP_PREFLIGHT=${SKIP_PREFLIGHT:-0}
NO_DRAFTER=0
FOREGROUND=0

PID_FILE="$STATE_DIR/server.pid"
ENV_FILE="$STATE_DIR/server.env"
LOG_FILE="$STATE_DIR/server.log"

CHECKPOINT_SUBDIR="Qwen4-35B-A3B-EXL3-4.36bpw-v3"
DRAFTER_SUBDIR="Qwen4-35B-A3B-Dflash2"

usage() {
  cat <<'EOF'
Usage: ./run.sh <command> [options]

Commands:
  start      Run Ubuntu/HIP preflight, ensure binary & weights are ready, start server in background
  stop       Cleanly stop the running server and confirm port & GPU VRAM release
  status     Show server PID, endpoint health, GPU VRAM usage, and log location
  logs       Show server logs (-f / --follow to stream, -n LINES for count)
  check      Run Ubuntu + AMD/HIP preflight checks without starting the server
  help       Show this message

Start options:
  --profile NAME      default (DFlash2, 128K), mtp (no drafter, 128K), long (400K NVMe KV), x16 (16 streams, 8K)
  --no-drafter        Skip the unlicensed DFlash2 drafter and use built-in --mtp-drafts 3
  --host ADDR         Bind host (default: 127.0.0.1, env: HOST)
  --port PORT         Bind port (default: 8080, env: PORT)
  --name MODEL        Served OpenAI model name (default: qwen4-35b-a3b, env: NAME)
  --model-dir DIR     Directory for downloaded weights (default: ~/models, env: MODEL_DIR)
  --engine-dir DIR    Directory for TensorFold checkout/build (default: ~/src/tensorfold, env: ENGINE_DIR)
  --kv-dir DIR        SSD/NVMe directory for --profile long KV files (default: r9700/kv, env: KV_DIR)
  --foreground        Run server in the foreground instead of daemonizing

Examples:
  ./run.sh start
  ./run.sh start --no-drafter
  PORT=8081 MODEL_DIR=/nvme/models ./run.sh start --profile long --kv-dir /nvme/kv
  ./run.sh status
  ./run.sh logs -f
  ./run.sh stop
EOF
}

say()  { printf '[r9700] %s\n' "$*"; }
warn() { printf '[r9700] WARNING: %s\n' "$*" >&2; }
die()  { printf '[r9700] ERROR: %s\n' "$*" >&2; exit 1; }

probe_host_for() {
  case "$1" in
    0.0.0.0|::|"[::]"|"") printf '127.0.0.1' ;;
    *) printf '%s' "$1" ;;
  esac
}

pid_alive() {
  local p=$1
  [ -n "$p" ] && [[ "$p" =~ ^[0-9]+$ ]] && kill -0 "$p" 2>/dev/null
}

port_in_use() {
  local h=$1 p=$2
  python3 - "$h" "$p" <<'PY' >/dev/null 2>&1
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(0.5)
try:
    sys.exit(0 if s.connect_ex((host, port)) == 0 else 1)
finally:
    s.close()
PY
}

endpoint_ready() {
  local h=$1 p=$2
  curl -fsS --max-time 2 "http://$h:$p/v1/models" >/dev/null 2>&1
}

gpu_vram_summary() {
  local c used total used_mib total_mib found=0 best_line="" best_total=0
  for c in /sys/class/drm/card[0-9]*/device; do
    [ -r "$c/mem_info_vram_used" ] && [ -r "$c/mem_info_vram_total" ] || continue
    [ "$(cat "$c/vendor" 2>/dev/null || true)" = "0x1002" ] || continue
    used=$(cat "$c/mem_info_vram_used" 2>/dev/null || echo 0)
    total=$(cat "$c/mem_info_vram_total" 2>/dev/null || echo 0)
    if [ "$total" -gt "$best_total" ]; then
      best_total=$total
      used_mib=$((used / 1048576))
      total_mib=$((total / 1048576))
      best_line="$(basename "$(dirname "$c")"): ${used_mib} MiB / ${total_mib} MiB"
      found=1
    fi
  done
  if [ "$found" -eq 1 ]; then
    printf '%s\n' "$best_line"
  else
    printf 'unavailable\n'
  fi
}

find_libamdhip() {
  local cand
  if [ -n "${TENSORFOLD_HIP:-}" ] && [ -r "$TENSORFOLD_HIP" ]; then
    printf '%s\n' "$TENSORFOLD_HIP"
    return 0
  fi
  if command -v ldconfig >/dev/null 2>&1; then
    cand=$(ldconfig -p 2>/dev/null | awk '$1 == "libamdhip64.so" {print $NF; exit}')
    if [ -n "$cand" ] && [ -r "$cand" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  fi
  for cand in \
    /opt/rocm/lib/libamdhip64.so \
    /opt/rocm/core/lib/libamdhip64.so \
    /usr/lib/x86_64-linux-gnu/libamdhip64.so \
    /opt/rocm/lib/libamdhip64.so.* \
    /opt/rocm/core/lib/libamdhip64.so.*; do
    if [ -r "$cand" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

find_hipcc() {
  local cand
  for cand in \
    "${HIPCC:-}" \
    /opt/rocm/bin/hipcc \
    /opt/rocm/core/bin/hipcc \
    "$(command -v hipcc 2>/dev/null || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    printf '%s\n' "$cand"
    return 0
  done
  return 1
}

find_zig() {
  local want=$1 cand
  for cand in \
    "${ZIG:-}" \
    "$(command -v zig 2>/dev/null || true)" \
    "$HOME/opt/zig-$want/zig" \
    "$HOME/.local/bin/zig" \
    /usr/local/bin/zig; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    if [ "$("$cand" version 2>/dev/null || true)" = "$want" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

# Print "<ordinal> <gfx>" lines for each GPU agent in HIP order.
detect_amd_gpus() {
  if command -v rocminfo >/dev/null 2>&1; then
    rocminfo 2>/dev/null | awk '
      /^[[:space:]]*Name:[[:space:]]*gfx[0-9a-fA-F]+/ { cur_name = $2 }
      /^[[:space:]]*Device Type:[[:space:]]*GPU/ {
        if (cur_name != "") {
          printf "%d %s\n", idx++, cur_name
          cur_name = ""
        }
      }
    '
    return 0
  fi
  if command -v amd-smi >/dev/null 2>&1; then
    amd-smi static --asic 2>/dev/null | awk '
      /^GPU:[[:space:]]*[0-9]+/ { idx = $2 }
      /TARGET_GRAPHICS_VERSION:[[:space:]]*gfx[0-9a-fA-F]+/ { printf "%s %s\n", idx, $2 }
    '
    return 0
  fi
  return 1
}

resolve_ready_binary() {
  local bin want_patched have_patched caps
  if [ -n "$TENSORFOLD_BIN" ]; then
    [ -x "$TENSORFOLD_BIN" ] || die "TENSORFOLD_BIN is not executable: $TENSORFOLD_BIN"
    caps=$("$TENSORFOLD_BIN" capabilities --json 2>/dev/null || true)
    jq -e '.families.qwen4_exp // [] | index("exl3")' <<< "$caps" >/dev/null 2>&1 ||
      die "TENSORFOLD_BIN ($TENSORFOLD_BIN) does not advertise qwen4_exp EXL3 support"
    printf '%s\n' "$TENSORFOLD_BIN"
    return 0
  fi

  bin="$ENGINE_DIR/$(jq -er .engine.binary "$pins")"
  if [ -x "$bin" ] && [ -r "$(dirname "$bin")/../lib/libtfgrammar.so" ]; then
    if [ -e "$ENGINE_DIR/.git" ]; then
      want_patched=$(jq -er .engine.patched_tree "$pins")
      have_patched=$(git -C "$ENGINE_DIR" rev-parse 'HEAD^{tree}' 2>/dev/null || true)
      if [ "$have_patched" != "$want_patched" ]; then
        return 1
      fi
    fi
    caps=$("$bin" capabilities --json 2>/dev/null || true)
    if jq -e '.families.qwen4_exp // [] | index("exl3")' <<< "$caps" >/dev/null 2>&1; then
      printf '%s\n' "$bin"
      return 0
    fi
  fi
  return 1
}

weights_already_verified() {
  local need_drafter=$1
  local ckpt="$MODEL_DIR/$CHECKPOINT_SUBDIR"
  local ddir="$MODEL_DIR/$DRAFTER_SUBDIR"
  local ckpt_repo ckpt_rev ckpt_have dr_repo dr_rev dr_have
  ckpt_repo=$(jq -er .checkpoint.repo "$pins")
  ckpt_rev=$(jq -er .checkpoint.revision "$pins")
  ckpt_have="$ckpt_repo@$ckpt_rev $(jq -cS .checkpoint.files "$pins" | sha256sum | cut -d' ' -f1)"
  [ "$(cat "$ckpt.verified" 2>/dev/null || true)" = "$ckpt_have" ] || return 1
  python3 -I "$here/tools/verify_pins.py" "$pins" checkpoint "$ckpt" --sizes >/dev/null 2>&1 || return 1
  if [ "$need_drafter" -eq 1 ]; then
    dr_repo=$(jq -er .drafter.repo "$pins")
    dr_rev=$(jq -er .drafter.revision "$pins")
    dr_have="$dr_repo@$dr_rev $(jq -cS .drafter.files "$pins" | sha256sum | cut -d' ' -f1)"
    [ "$(cat "$ddir.verified" 2>/dev/null || true)" = "$dr_have" ] || return 1
    python3 -I "$here/tools/verify_pins.py" "$pins" drafter "$ddir" --sizes >/dev/null 2>&1 || return 1
  fi
  return 0
}

profile_needs_drafter() {
  if [ "$NO_DRAFTER" -eq 1 ]; then
    return 1
  fi
  case "$PROFILE" in
    default|long) return 0 ;;
    mtp|x16) return 1 ;;
    *) die "unknown profile '$PROFILE' (expected: default, mtp, long, x16)" ;;
  esac
}

run_preflight() {
  local mode=${1:-start} # check | start
  local issues=0 missing_apt=()
  local want_arch want_zig libhip hip_dir gpus target_ord detected_list need_build=1 need_drafter=0
  local df_dir avail_kb avail_gb need_gb kv_fs

  say "Running Ubuntu + AMD/HIP preflight checks..."

  if [ "$(uname -s) $(uname -m)" != "Linux x86_64" ]; then
    echo "  [FAIL] Host is $(uname -s) $(uname -m); this recipe requires Linux x86_64." >&2
    issues=$((issues + 1))
  else
    echo "  [OK]   OS/Arch: Linux x86_64 ($(uname -r))"
  fi

  for t in git jq curl python3; do
    if ! command -v "$t" >/dev/null 2>&1; then
      missing_apt+=("$t")
    fi
  done
  if [ "${#missing_apt[@]}" -gt 0 ]; then
    echo "  [FAIL] Missing base tools: ${missing_apt[*]}" >&2
    echo "         Fix on Ubuntu:" >&2
    echo "           sudo apt update && sudo apt install -y ${missing_apt[*]}" >&2
    issues=$((issues + 1))
  else
    echo "  [OK]   Base tools: git, jq, curl, python3"
  fi

  # Device node and group access checks
  if [ ! -e /dev/kfd ]; then
    echo "  [FAIL] /dev/kfd not found — the AMDGPU/ROCm kernel driver is not loaded." >&2
    echo "         Fix on Ubuntu: install ROCm/AMDGPU drivers and reboot (see README.md), or run: sudo modprobe amdgpu" >&2
    issues=$((issues + 1))
  elif [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
    echo "  [FAIL] No read/write permission on /dev/kfd (current groups: $(id -nG))." >&2
    echo "         Fix on Ubuntu:" >&2
    echo "           sudo usermod -aG render,video \"\$USER\"" >&2
    echo "         Then log out and log back in (or run 'newgrp render' in this shell)." >&2
    issues=$((issues + 1))
  else
    local render_ok=0 rnode
    for rnode in /dev/dri/renderD*; do
      if [ -r "$rnode" ] && [ -w "$rnode" ]; then
        render_ok=1
        break
      fi
    done
    if [ "$render_ok" -eq 0 ]; then
      echo "  [FAIL] No read/write permission on /dev/dri/renderD* (current groups: $(id -nG))." >&2
      echo "         Fix on Ubuntu:" >&2
      echo "           sudo usermod -aG render,video \"\$USER\"" >&2
      echo "         Then log out and log back in (or run 'newgrp render' in this shell)." >&2
      issues=$((issues + 1))
    else
      echo "  [OK]   GPU device access: /dev/kfd and /dev/dri/renderD* readable/writable"
    fi
  fi

  # HIP runtime library check (TensorFold dlopens libamdhip64.so or TENSORFOLD_HIP)
  libhip=$(find_libamdhip || true)
  if [ -z "$libhip" ]; then
    echo "  [FAIL] libamdhip64.so not found (ROCm HIP runtime missing or not on library path)." >&2
    echo "         Fix on Ubuntu: install ROCm (amdrocm-core / rocm-hip-runtime), then register /opt/rocm/lib:" >&2
    echo "           echo '/opt/rocm/lib' | sudo tee /etc/ld.so.conf.d/rocm.conf && sudo ldconfig" >&2
    echo "         Or set TENSORFOLD_HIP=/path/to/libamdhip64.so." >&2
    issues=$((issues + 1))
  else
    echo "  [OK]   HIP runtime: $libhip"
    if ! ldconfig -p 2>/dev/null | awk '$1 == "libamdhip64.so" {found=1} END{exit !found}'; then
      export TENSORFOLD_HIP="$libhip"
      hip_dir=$(dirname "$libhip")
      export LD_LIBRARY_PATH="${hip_dir}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      warn "libamdhip64.so is not in ldconfig cache; auto-exported TENSORFOLD_HIP=$libhip"
    fi
  fi

  # GPU architecture detection (gfx1201) + multi-GPU / Ryzen iGPU safety
  if [ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]; then
    warn "HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION is set. Native RDNA 4 (gfx1201) does not need this; unset it if HIP fails."
  fi

  want_arch=$( [ -f "$pins" ] && command -v jq >/dev/null 2>&1 && jq -er .engine.arch "$pins" || echo "gfx1201" )
  gpus=$(detect_amd_gpus || true)
  if [ -z "$gpus" ]; then
    warn "Could not enumerate AMD GPUs via rocminfo or amd-smi; skipping architecture check."
  else
    detected_list=$(printf '%s\n' "$gpus" | awk '{printf "%s%s(%s)", (NR>1?", ":""), $2, $1}')
    target_ord=$(printf '%s\n' "$gpus" | awk -v arch="$want_arch" '$2 == arch {print $1; exit}')
    if [ -z "$target_ord" ]; then
      echo "  [FAIL] No $want_arch GPU detected (found: $detected_list)." >&2
      echo "         This recipe's HIP kernels target RDNA 4 ($want_arch, e.g. Radeon AI PRO R9700)." >&2
      echo "         Inspect your GPUs with: rocminfo | grep -E 'Name:|Marketing Name:'" >&2
      issues=$((issues + 1))
    else
      echo "  [OK]   GPU detected: $want_arch at ordinal $target_ord (all GPUs: $detected_list)"
      if [ "$target_ord" != "0" ] && [ -z "${HIP_VISIBLE_DEVICES:-}" ] && [ -z "${ROCR_VISIBLE_DEVICES:-}" ]; then
        export HIP_VISIBLE_DEVICES="$target_ord"
        say "Auto-selected HIP_VISIBLE_DEVICES=$target_ord so the $want_arch card is device 0 (skipping iGPU at ordinal 0)."
      fi
    fi
  fi

  # Check if build toolchain is needed
  if { [ "$mode" = "start" ] || [ -n "$TENSORFOLD_BIN" ]; } && command -v jq >/dev/null 2>&1 && resolve_ready_binary >/dev/null 2>&1; then
    need_build=0
    echo "  [OK]   Engine binary already built and verified"
  fi

  if [ "$need_build" -eq 1 ]; then
    local hipcc_bin zig_bin
    hipcc_bin=$(find_hipcc || true)
    if [ -z "$hipcc_bin" ]; then
      echo "  [FAIL] hipcc not found (needed to compile HIP kernels)." >&2
      echo "         Fix on Ubuntu: install the ROCm HIP dev packages (provides /opt/rocm/bin/hipcc) or set HIPCC=/path/to/hipcc." >&2
      issues=$((issues + 1))
    else
      export HIPCC="$hipcc_bin"
      echo "  [OK]   HIP compiler: $hipcc_bin"
    fi

    if command -v jq >/dev/null 2>&1; then
      want_zig=$(jq -er .engine.zig "$pins")
      zig_bin=$(find_zig "$want_zig" || true)
      if [ -z "$zig_bin" ]; then
        local have_zig
        have_zig=$(command -v zig >/dev/null 2>&1 && zig version || echo "not found")
        echo "  [FAIL] Zig $want_zig required to build TensorFold (found: $have_zig)." >&2
        echo "         Install Zig $want_zig on Ubuntu x86_64:" >&2
        echo "           mkdir -p ~/opt && curl -fL https://ziglang.org/download/$want_zig/zig-x86_64-linux-$want_zig.tar.xz | tar -xJ -C ~/opt" >&2
        echo "           mv ~/opt/zig-x86_64-linux-$want_zig ~/opt/zig-$want_zig" >&2
        echo "           export PATH=\"\$HOME/opt/zig-$want_zig:\$PATH\"" >&2
        issues=$((issues + 1))
      else
        export ZIG="$zig_bin"
        echo "  [OK]   Zig: $zig_bin ($want_zig)"
      fi
    fi
  fi

  # Disk space check when weights are not yet present
  if profile_needs_drafter; then need_drafter=1; fi
  if [ "$SKIP_FETCH" -ne 1 ] && command -v jq >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
    if weights_already_verified "$need_drafter"; then
      echo "  [OK]   Model weights already verified in $MODEL_DIR"
    else
      df_dir="$MODEL_DIR"
      while [ ! -d "$df_dir" ] && [ "$df_dir" != "/" ]; do
        df_dir=$(dirname "$df_dir")
      done
      avail_kb=$(df -Pk "$df_dir" | awk 'NR==2 {print $4}')
      avail_gb=$((avail_kb / 1048576))
      need_gb=$(( need_drafter == 1 ? 65 : 64 ))
      if [ "$avail_gb" -lt "$need_gb" ]; then
        echo "  [FAIL] Low disk space on $df_dir: ${avail_gb} GiB free, need ~${need_gb} GiB for model weights." >&2
        echo "         Fix: point MODEL_DIR to an SSD/NVMe with >= ${need_gb} GiB free:" >&2
        echo "           MODEL_DIR=/path/to/ssd/models ./run.sh start" >&2
        issues=$((issues + 1))
      else
        echo "  [OK]   Disk space on $df_dir: ${avail_gb} GiB free (~${need_gb} GiB needed for first download)"
      fi
    fi
  fi

  # Long-context NVMe KV directory check
  if [ "$PROFILE" = "long" ]; then
    mkdir -p "$KV_DIR"
    kv_fs=$(stat -f -c %T "$KV_DIR" 2>/dev/null || echo "unknown")
    if [ "$kv_fs" = "tmpfs" ] || [ "$kv_fs" = "ramfs" ]; then
      echo "  [FAIL] KV_DIR ($KV_DIR) is on $kv_fs — long (400K) mode must spill KV caches to SSD/NVMe, not RAM." >&2
      echo "         Fix: pass --kv-dir /path/to/ssd/kv (or KV_DIR=/path/to/ssd/kv)." >&2
      issues=$((issues + 1))
    else
      echo "  [OK]   NVMe/SSD KV directory: $KV_DIR (fs: $kv_fs)"
    fi
  fi

  if [ "$issues" -gt 0 ]; then
    die "Preflight failed with $issues issue(s) above. Fix them and re-run ./run.sh $mode."
  fi
  say "Preflight passed."
}

print_ready_banner() {
  local pid=$1 host=$2 port=$3 name=$4 profile=$5 log=$6
  local p_host self=$0
  p_host=$(probe_host_for "$host")
  cat <<EOF

========================================================================
Qwen4-35B-A3B (R9700) is ready!
  PID:      $pid
  Profile:  $profile
  Endpoint: http://$host:$port/v1  (model: $name)
  VRAM:     $(gpu_vram_summary)
  Logs:     $log

Quick smoke test:
  curl -fsS http://$p_host:$port/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"$name","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16,"temperature":0}' | jq -r '.choices[0].message.content'

Manage server:
  $self status
  $self logs -f
  $self stop
========================================================================
EOF
}

cmd_start() {
  local need_drafter=0 bin ckpt_dir drafter_dir probe_host pid waited=0
  local -a serve_cmd

  # Idempotency check if already running
  if [ -f "$PID_FILE" ]; then
    pid=$(cat "$PID_FILE" 2>/dev/null || true)
    if pid_alive "$pid"; then
      local cur_host=$HOST cur_port=$PORT cur_name=$NAME cur_profile=$PROFILE cur_log=$LOG_FILE
      if [ -f "$ENV_FILE" ]; then
        # shellcheck disable=SC1090
        source "$ENV_FILE"
        cur_host=${RUN_HOST:-$cur_host}
        cur_port=${RUN_PORT:-$cur_port}
        cur_name=${RUN_NAME:-$cur_name}
        cur_profile=${RUN_PROFILE:-$cur_profile}
        cur_log=${RUN_LOG:-$cur_log}
      fi
      probe_host=$(probe_host_for "$cur_host")
      if endpoint_ready "$probe_host" "$cur_port"; then
        say "Server is already running and healthy (PID $pid)."
        print_ready_banner "$pid" "$cur_host" "$cur_port" "$cur_name" "$cur_profile" "$cur_log"
        return 0
      fi
      die "Server process (PID $pid) is still running but not healthy on http://$probe_host:$cur_port. Run './run.sh logs' or './run.sh stop' first."
    else
      rm -f "$PID_FILE" "$ENV_FILE"
    fi
  fi

  if [ "$SKIP_PREFLIGHT" -ne 1 ]; then
    run_preflight start
  fi

  probe_host=$(probe_host_for "$HOST")
  if port_in_use "$probe_host" "$PORT"; then
    die "Port $HOST:$PORT is already in use by another process. Stop it or run: PORT=$((PORT + 1)) ./run.sh start"
  fi

  # 1. Ensure TensorFold binary is ready
  bin=$(resolve_ready_binary || true)
  if [ -z "$bin" ]; then
    say "Building TensorFold HIP engine in $ENGINE_DIR (first run only)..."
    "$here/setup.sh" "$ENGINE_DIR"
    bin=$(resolve_ready_binary) || die "setup.sh finished but no valid binary found in $ENGINE_DIR"
  else
    say "Using TensorFold binary: $bin"
  fi

  # 2. Ensure model weights (and drafter if enabled) are downloaded & verified
  if profile_needs_drafter; then need_drafter=1; fi
  if [ "$SKIP_FETCH" -ne 1 ]; then
    if [ "$need_drafter" -eq 1 ]; then
      "$here/fetch.sh" "$MODEL_DIR"
    else
      "$here/fetch.sh" "$MODEL_DIR" --no-drafter
    fi
  fi

  [ -d "$MODEL_DIR" ] || die "MODEL_DIR does not exist: $MODEL_DIR"
  ckpt_dir=$(cd "$MODEL_DIR" && pwd -P)/$CHECKPOINT_SUBDIR
  [ -d "$ckpt_dir" ] || die "Checkpoint directory not found: $ckpt_dir"
  if [ "$need_drafter" -eq 1 ]; then
    drafter_dir=$(cd "$MODEL_DIR" && pwd -P)/$DRAFTER_SUBDIR
    [ -d "$drafter_dir" ] || die "Drafter directory not found: $drafter_dir"
  fi

  # 3. Assemble serve command for selected profile
  serve_cmd=(
    "$bin" serve "$ckpt_dir"
    --name "$NAME"
    --host "$HOST"
    --port "$PORT"
    --no-update-check
  )

  case "$PROFILE" in
    default)
      serve_cmd+=(
        --context 131072
        --parallel 1
        --policy "exl3_int8=on,hc_i8=on,head_screen=on"
        --vision
        --prompt-cache-gib 4
      )
      if [ "$need_drafter" -eq 1 ]; then
        serve_cmd+=(--drafter "$drafter_dir" --drafter-bits 4)
      else
        serve_cmd+=(--mtp-drafts 3)
      fi
      ;;
    mtp)
      serve_cmd+=(
        --context 131072
        --parallel 1
        --policy "exl3_int8=on,hc_i8=on,head_screen=on"
        --vision
        --prompt-cache-gib 4
        --mtp-drafts 3
      )
      ;;
    long)
      mkdir -p "$KV_DIR"
      local abs_kv_dir
      abs_kv_dir=$(cd "$KV_DIR" && pwd -P)
      serve_cmd+=(
        --context 409600
        --parallel 1
        --policy "exl3_int8=on,hc_i8=on,head_screen=on,kv=nvme,kv_dir=$abs_kv_dir"
        --vision
        --prompt-cache-gib 4
      )
      if [ "$need_drafter" -eq 1 ]; then
        serve_cmd+=(--drafter "$drafter_dir" --drafter-bits 4)
      else
        serve_cmd+=(--mtp-drafts 3)
      fi
      ;;
    x16)
      serve_cmd+=(
        --context 8192
        --parallel 16
        --policy "exl3_int8=on,hc_i8=on,head_screen=on"
        --vision
        --prompt-cache-gib 4
      )
      ;;
    *)
      die "Unknown profile '$PROFILE' (expected: default, mtp, long, x16)"
      ;;
  esac

  if [ "$FOREGROUND" -eq 1 ]; then
    say "Starting Qwen4-35B-A3B in foreground (profile=$PROFILE, http://$HOST:$PORT)..."
    exec "${serve_cmd[@]}"
  fi

  # 4. Launch cleanly in background (new session via setsid)
  mkdir -p "$STATE_DIR"
  if [ -f "$LOG_FILE" ]; then
    mv -f "$LOG_FILE" "$LOG_FILE.prev"
  fi

  say "Starting Qwen4-35B-A3B in background (profile=$PROFILE, http://$HOST:$PORT)..."
  setsid "${serve_cmd[@]}" </dev/null >"$LOG_FILE" 2>&1 &
  pid=$!

  printf '%s\n' "$pid" >"$PID_FILE"
  {
    printf 'RUN_HOST=%q\n' "$HOST"
    printf 'RUN_PORT=%q\n' "$PORT"
    printf 'RUN_NAME=%q\n' "$NAME"
    printf 'RUN_PROFILE=%q\n' "$PROFILE"
    printf 'RUN_LOG=%q\n' "$LOG_FILE"
    printf 'RUN_BIN=%q\n' "$bin"
  } >"$ENV_FILE"

  # 5. Wait for readiness (/v1/models) or fail immediately with logs
  say "Waiting for model to load and serve on http://$probe_host:$PORT/v1/models (timeout ${STARTUP_TIMEOUT}s)..."
  local deadline=$((SECONDS + STARTUP_TIMEOUT))
  local next_note=$((SECONDS + 10))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if ! pid_alive "$pid"; then
      rm -f "$PID_FILE" "$ENV_FILE"
      echo "[r9700] ERROR: Server (PID $pid) exited during startup. Last 30 lines of $LOG_FILE:" >&2
      echo "------------------------------------------------------------------------" >&2
      tail -n 30 "$LOG_FILE" >&2 || true
      echo "------------------------------------------------------------------------" >&2
      exit 1
    fi
    if endpoint_ready "$probe_host" "$PORT"; then
      print_ready_banner "$pid" "$HOST" "$PORT" "$NAME" "$PROFILE" "$LOG_FILE"
      return 0
    fi
    if [ "$SECONDS" -ge "$next_note" ]; then
      waited=$((SECONDS))
      say "Still loading weights... (${waited}s elapsed; VRAM: $(gpu_vram_summary))"
      next_note=$((SECONDS + 10))
    fi
    sleep 0.5
  done

  echo "[r9700] ERROR: Timed out after ${STARTUP_TIMEOUT}s waiting for http://$probe_host:$PORT/v1/models." >&2
  echo "[r9700] Last 30 lines of $LOG_FILE:" >&2
  echo "------------------------------------------------------------------------" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  echo "------------------------------------------------------------------------" >&2
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  sleep 1
  kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  rm -f "$PID_FILE" "$ENV_FILE"
  exit 1
}

cmd_stop() {
  local pid="" cur_host=$HOST cur_port=$PORT probe_host waited=0

  if [ -f "$ENV_FILE" ]; then
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    cur_host=${RUN_HOST:-$cur_host}
    cur_port=${RUN_PORT:-$cur_port}
  fi

  if [ ! -f "$PID_FILE" ]; then
    say "Server is not running (no PID file at $PID_FILE)."
    return 0
  fi

  pid=$(cat "$PID_FILE" 2>/dev/null || true)
  if ! pid_alive "$pid"; then
    say "Removing stale PID file ($pid is not running)."
    rm -f "$PID_FILE" "$ENV_FILE"
    return 0
  fi

  say "Stopping server (PID $pid)..."
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true

  while pid_alive "$pid" && [ "$waited" -lt 60 ]; do
    sleep 0.25
    waited=$((waited + 1))
  done

  if pid_alive "$pid"; then
    warn "Server did not exit after 15s on SIGTERM; sending SIGKILL to PID $pid..."
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    waited=0
    while pid_alive "$pid" && [ "$waited" -lt 20 ]; do
      sleep 0.25
      waited=$((waited + 1))
    done
  fi

  if pid_alive "$pid"; then
    die "Process $pid is still alive after SIGKILL."
  fi

  rm -f "$PID_FILE" "$ENV_FILE"

  # Brief settle for GPU memory release & socket close
  sleep 0.5
  probe_host=$(probe_host_for "$cur_host")
  if port_in_use "$probe_host" "$cur_port"; then
    warn "Port $cur_host:$cur_port still appears open (possibly held by another process)."
  else
    say "Port $cur_host:$cur_port released."
  fi
  say "Server stopped cleanly. GPU VRAM: $(gpu_vram_summary)"
}

cmd_status() {
  local pid="" cur_host=$HOST cur_port=$PORT cur_name=$NAME cur_profile=$PROFILE cur_log=$LOG_FILE probe_host

  if [ -f "$ENV_FILE" ]; then
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    cur_host=${RUN_HOST:-$cur_host}
    cur_port=${RUN_PORT:-$cur_port}
    cur_name=${RUN_NAME:-$cur_name}
    cur_profile=${RUN_PROFILE:-$cur_profile}
    cur_log=${RUN_LOG:-$cur_log}
  fi

  if [ ! -f "$PID_FILE" ]; then
    say "Status: STOPPED"
    say "VRAM:   $(gpu_vram_summary)"
    return 1
  fi

  pid=$(cat "$PID_FILE" 2>/dev/null || true)
  if ! pid_alive "$pid"; then
    say "Status: STOPPED (stale PID file for $pid; run './run.sh stop' to clean up)"
    say "VRAM:   $(gpu_vram_summary)"
    return 1
  fi

  probe_host=$(probe_host_for "$cur_host")
  local health="starting/unreachable" rc=1
  if endpoint_ready "$probe_host" "$cur_port"; then
    health="healthy"
    rc=0
  fi

  say "Status:   RUNNING ($health)"
  say "PID:      $pid"
  say "Profile:  $cur_profile"
  say "Endpoint: http://$cur_host:$cur_port/v1 (model: $cur_name)"
  say "VRAM:     $(gpu_vram_summary)"
  say "Logs:     $cur_log"
  return "$rc"
}

cmd_logs() {
  local follow=0 lines=50
  while [ $# -gt 0 ]; do
    case "$1" in
      -f|--follow) follow=1; shift ;;
      -n|--lines)
        [ $# -ge 2 ] || die "logs: --lines needs an integer"
        lines=$2; shift 2 ;;
      -h|--help)
        echo "Usage: ./run.sh logs [-f|--follow] [-n LINES]"
        return 0 ;;
      *) die "logs: unknown option '$1'" ;;
    esac
  done

  [ -f "$LOG_FILE" ] || die "No log file found at $LOG_FILE (has the server been started yet?)"
  if [ "$follow" -eq 1 ]; then
    exec tail -n "$lines" -f "$LOG_FILE"
  else
    tail -n "$lines" "$LOG_FILE"
  fi
}

main() {
  local sub=${1:-help}
  if [ $# -gt 0 ]; then shift; fi

  case "$sub" in
    start)
      while [ $# -gt 0 ]; do
        case "$1" in
          --profile)     [ $# -ge 2 ] || die "--profile needs a value"; PROFILE=$2; shift 2 ;;
          --no-drafter)  NO_DRAFTER=1; shift ;;
          --host)        [ $# -ge 2 ] || die "--host needs a value"; HOST=$2; shift 2 ;;
          --port)        [ $# -ge 2 ] || die "--port needs a value"; PORT=$2; shift 2 ;;
          --name)        [ $# -ge 2 ] || die "--name needs a value"; NAME=$2; shift 2 ;;
          --model-dir)   [ $# -ge 2 ] || die "--model-dir needs a value"; MODEL_DIR=$2; shift 2 ;;
          --engine-dir)  [ $# -ge 2 ] || die "--engine-dir needs a value"; ENGINE_DIR=$2; shift 2 ;;
          --kv-dir)      [ $# -ge 2 ] || die "--kv-dir needs a value"; KV_DIR=$2; shift 2 ;;
          --foreground)  FOREGROUND=1; shift ;;
          -h|--help)     usage; return 0 ;;
          *)             die "start: unknown option '$1' (run './run.sh help')" ;;
        esac
      done
      cmd_start
      ;;
    stop)
      cmd_stop "$@"
      ;;
    status)
      cmd_status "$@"
      ;;
    logs)
      cmd_logs "$@"
      ;;
    check)
      while [ $# -gt 0 ]; do
        case "$1" in
          --profile)     [ $# -ge 2 ] || die "--profile needs a value"; PROFILE=$2; shift 2 ;;
          --no-drafter)  NO_DRAFTER=1; shift ;;
          --model-dir)   [ $# -ge 2 ] || die "--model-dir needs a value"; MODEL_DIR=$2; shift 2 ;;
          --engine-dir)  [ $# -ge 2 ] || die "--engine-dir needs a value"; ENGINE_DIR=$2; shift 2 ;;
          --kv-dir)      [ $# -ge 2 ] || die "--kv-dir needs a value"; KV_DIR=$2; shift 2 ;;
          -h|--help)     usage; return 0 ;;
          *)             die "check: unknown option '$1'" ;;
        esac
      done
      run_preflight check
      ;;
    help|-h|--help)
      usage
      ;;
    *)
      echo "[r9700] Unknown command: $sub" >&2
      usage >&2
      exit 2
      ;;
  esac
}

main "$@"
