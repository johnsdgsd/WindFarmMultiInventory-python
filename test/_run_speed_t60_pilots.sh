#!/usr/bin/env bash
# _run_speed_t60_pilots.sh — 串行跑 T60 加速臂（默认 6 workers，只用空闲核）。
# 用法: WORKERS=6 SECONDS=1800 RUN_TAG=pilot bash test/_run_speed_t60_pilots.sh [arm ...]
# 例:   WORKERS=10 SECONDS=7200 RUN_TAG=confirm bash test/_run_speed_t60_pilots.sh base e2_lift_prev
set -u
cd "$(dirname "$0")/.."
P="D:/WYJ/Anaconda/Anaconda3/envs/MyRL/python.exe"
WORKERS="${WORKERS:-6}"
SECONDS_PER_ARM="${SECONDS:-1800}"
RUN_TAG="${RUN_TAG:-pilot}"
ARMS=("$@")
if [ ${#ARMS[@]} -eq 0 ]; then
  ARMS=(base e1_lift_lp e2_lift_prev e3_lift_round e4_lp600 e5_lp1200 \
        b1_cap100 a2_scan20 a1_block10 c1_qperturb d1_fstart_prev)
fi
LOG="test/_run_speed_t60_${RUN_TAG}.log"
: > "$LOG"
for arm in "${ARMS[@]}"; do
  marker="test/_speed_done_${RUN_TAG}_${arm}"
  if [ -f "$marker" ]; then
    echo "[skip] $arm (marker $marker)" | tee -a "$LOG"
    continue
  fi
  cfg="test/_cfg_speed_t60_${arm}"
  if [ ! -d "$cfg" ]; then
    echo "[missing] $cfg" | tee -a "$LOG"
    continue
  fi
  tag="speed_${RUN_TAG}_${arm}"
  out="test/_${tag}.out"
  echo "[run] $arm workers=$WORKERS seconds=$SECONDS_PER_ARM tag=$tag $(date '+%F %T')" | tee -a "$LOG"
  "$P" test/_t_async_tier2.py --config-dir "$cfg" \
    --workers "$WORKERS" --seconds "$SECONDS_PER_ARM" --iters 100000 \
    --cut-selection julia --tag "$tag" > "$out" 2>&1
  rc=$?
  echo "[exit] $arm rc=$rc $(date '+%F %T')" | tee -a "$LOG"
  if [ $rc -eq 0 ]; then
    touch "$marker"
    d=$(ls -dt results/${tag}_* 2>/dev/null | head -1)
    if [ -n "$d" ]; then
      "$P" test/_t_speed_report.py "$d" 2>&1 | tee -a "$LOG"
    fi
  fi
done
echo "[done] $(date '+%F %T')" | tee -a "$LOG"
