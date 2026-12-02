#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# One exclusive XDNA2 window: stop the combined CIRU/D3 service if it is the
# thing holding /dev/accel/accel0, run the given qualification phases under a
# single deadline, then put back exactly what was running.
#
#   tests/device_window.sh "kernels e2e bench" RUN_DIR CACHE_DIR [DEADLINE_S]
#
# WINDOW_COMMAND="python some/one_off.py" runs that instead of the phase list,
# under the same trap, so a single measurement never re-implements the restore.
#
# The restoration trap is armed *before* the stop, so an interrupted window
# still restarts the service. A failed stop, an unreleased device, or a failed
# endpoint check after restoration makes the script exit nonzero: at that point
# the hardware work is over until a human looks at it.

set -uo pipefail

PHASES=${1:-}
WINDOW_COMMAND=${WINDOW_COMMAND:-}
if [ -z "$PHASES" ] && [ -z "$WINDOW_COMMAND" ]; then
  echo "need a phase list or WINDOW_COMMAND" >&2
  exit 2
fi
RUN=${2:?run directory}
CACHE=${3:?cache directory}
DEADLINE=${4:-2700}

HERE=$(cd "$(dirname "$0")/.." && pwd)
SERVICE=inkling-combined.service
DEVICE=/dev/accel/accel0
LOG=$RUN/device-window.log
mkdir -p "$RUN"
: > "$LOG"

log() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }

was_active=0
systemctl is-active --quiet "$SERVICE" && was_active=1

restore() {
  local code=$?
  trap - EXIT INT TERM
  log "restore: service was active before: $was_active"
  if [ "$was_active" = 1 ]; then
    if ! sudo -n systemctl start "$SERVICE"; then
      log "restore: FAILED to start $SERVICE"
      code=1
    fi
    for _ in $(seq 1 120); do
      systemctl is-active --quiet "$SERVICE" && break
      sleep 2
    done
    log "restore: $(systemctl is-active "$SERVICE")"
    if curl -fsS --max-time 2 http://127.0.0.1:8081/health > /dev/null; then
      log "restore: ciru health ok"
    else
      log "restore: ciru health FAILED"
      code=1
    fi
    if curl -fsS --max-time 2 http://127.0.0.1:52625/v1/systemone/models > /dev/null; then
      log "restore: d3 models ok"
    else
      log "restore: d3 models FAILED"
      code=1
    fi
  else
    log "restore: $SERVICE was not active before, left alone"
  fi
  journalctl -k --since "-2h" 2>/dev/null | grep -i amdxdna | tail -20 | tee -a "$LOG"
  log "window done exit=$code"
  exit "$code"
}
trap restore EXIT INT TERM

log "host $(uname -r) device $(readlink -f /sys/class/accel/accel0 2>/dev/null)"
log "pci $(grep PCI_SLOT_NAME "$(readlink -f /sys/class/accel/accel0)"/device/uevent 2>/dev/null)"
log "service $SERVICE active=$was_active"
{ fuser -v "$DEVICE" || true; } 2>&1 | tee -a "$LOG"
log "users before: $({ fuser "$DEVICE" || true; } 2>&1 | tr '\n' ' ')"

if [ "$was_active" = 0 ] && { fuser "$DEVICE" > /dev/null 2>&1; }; then
  log "another workload holds $DEVICE while $SERVICE is inactive: stopping here"
  exit 1
fi

if [ "$was_active" = 1 ]; then
  sudo -n systemctl stop "$SERVICE" || { log "stop FAILED"; exit 1; }
fi
for _ in $(seq 1 60); do
  fuser "$DEVICE" > /dev/null 2>&1 || break
  sleep 2
done
if fuser "$DEVICE" > /dev/null 2>&1; then
  log "FAILED: $DEVICE still held: $({ fuser -v "$DEVICE"; } 2>&1 | tr '\n' ' ')"
  exit 1
fi
log "device free; running [${WINDOW_COMMAND:-$PHASES}] under ${DEADLINE}s"

cd "$HERE" || exit 1
LIBHRX_DIR=${LIBHRX_DIR:-$HOME/run/svg-npu/sdk/lib}
NPU_RUNTIME=hrx
PYTHON=${PYTHON:-$HOME/run/svg-npu/venv/bin/python}
export PHASES WINDOW_COMMAND CACHE RUN LIBHRX_DIR NPU_RUNTIME PYTHON
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}

timeout --kill-after=10s "${DEADLINE}s" bash -c '
  if [ -n "$WINDOW_COMMAND" ]; then
    echo "== command $WINDOW_COMMAND"
    eval "$WINDOW_COMMAND"
    exit $?
  fi
  for phase in $PHASES; do
    echo "== phase $phase"
    "$PYTHON" tests/qualify_npu.py --phase "$phase" --cache-dir "$CACHE" --run-dir "$RUN" || {
      echo "== phase $phase failed"; exit 1; }
  done
' 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
log "phases exit=$status"
exit "$status"
