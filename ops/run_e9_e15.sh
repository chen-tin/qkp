#!/bin/bash
# E9-E15 completion driver (replaces results/logs/rerun.sh, kept as a historical record).
#
# Differences from rerun.sh, from the 2026-11-28 audit (docs/e9_e15_audit_2026-11-28.md):
#   - refuses to start without QKP_ARCHIVE: raw caches/logs/checkpoints are gitignored
#     and the 2026-11-15/16 ones were lost with the GPU host;
#   - archives with a verified SHA-256 manifest after every stage, so an interrupted run
#     still leaves its completed points;
#   - training retrains time-capped checkpoints (experiments.common.training_complete);
#   - every stage's exit status goes to the driver log; failures do not stop later stages.
#
# Usage (GPU host, from the repo root):
#   QKP_ARCHIVE=/mnt/durable/qkp_e9_e15 nohup ops/run_e9_e15.sh &
# Optional: STAGES="train e9e11 e12 e13 e14 e15" (default: all, in that order).
set -u
cd "$(dirname "$0")/.."
: "${QKP_ARCHIVE:?set QKP_ARCHIVE to a durable directory before launching}"
mkdir -p "$QKP_ARCHIVE" || exit 1
export MPLBACKEND=Agg
PY=${PY:-.venv/bin/python}
RUN=$(date -u +%Y%m%dT%H%M%SZ)
L=results/logs/e9_e15_$RUN
mkdir -p "$L"
STAGES=${STAGES:-"train e9e11 e12 e13 e14 e15"}

stamp() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L/driver.log"; }
snapshot() {
  $PY -m experiments.archive_raw --dest "$QKP_ARCHIVE" --label "${RUN}_$1" >> "$L/driver.log" 2>&1
  stamp "archive after $1 exit $?"
}
stage() {  # stage <name> <command...>
  local name=$1; shift
  stamp "start $name: $*"
  "$@" > "$L/$name.log" 2>&1
  stamp "$name exit $?"
  snapshot "$name"
}

stamp "start run $RUN git $(git rev-parse HEAD) host $(hostname) stages: $STAGES"
for s in $STAGES; do
  case $s in
    train) stage train $PY -m training.train_everything ;;
    e9e11) stage e9e11 $PY -m experiments.run_nonstationary ;;
    e12)   stage e12 $PY -m experiments.run_all --only E12 ;;
    e13)   stage e13 $PY -m experiments.run_all --only E13 ;;
    e14)   stage e14 $PY -m experiments.run_all --only E14 ;;
    e15)   stage e15 $PY -m experiments.run_all --only E15 ;;
    *) stamp "unknown stage $s (skipped)" ;;
  esac
done
stage analyze $PY -m experiments.analyze_nonstationary
stamp "all stages done"
