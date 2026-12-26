#!/usr/bin/env bash
# Control experiments: why does pi0.5 fail after a mid-episode disturbance?
#
#   baseline   no perturbation (all tasks)                        reference
#   mid3/6/10  object 3, 6 or 10 cm, after the first sub-goal     how large must the shift be?
#   in         object to the far corner of its training region    interrupted, position familiar
#   out        equally far, but away from the region              interrupted, position unfamiliar
#   reset10    same 10 cm shift, before the first action          not interrupted, unfamiliar
#   noise      joint noise 0.03 rad, velocities zeroed            smallest arm disturbance
#   noise06/10 the same with 0.06 or 0.10 rad                     how large must the offset be?
#   stop       velocities zeroed only                             is the stop alone enough?
#   noise_vel  joint noise 0.03 rad, velocities kept              is the offset alone enough?
#   noise_late joint noise 0.03 rad, 30 steps later               does the timing matter?
#
# Usage: bash scripts/run_controls.sh [SEED] [N_EPISODES]
# Finished conditions are skipped, so the script can simply be restarted.
# Quick check first:  bash scripts/run_controls.sh 1000 1
# ONLY="baseline in" runs just these conditions and skips the report.
# EXTRA_ARGS is passed on to lerobot-eval for every condition, e.g.
#   EXTRA_ARGS="--policy.dtype=bfloat16" bash scripts/run_controls.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SEED="${1:-1000}"
N_EP="${2:-50}"
ROOT="outputs/controls_seed${SEED}_n${N_EP}"
OBJ="[0,1,2,4,6,7,8]"
ARM="[3,9]"
ALL="[0,1,2,3,4,5,6,7,8,9]"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
mkdir -p "$ROOT"
python scripts/record_environment.py "$ROOT"   # stops if ROOT was started on another setup

# run NAME TASK_IDS [VAR=VALUE ...]
run() {
  local name="$1" tasks="$2"; shift 2
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $name "* ]]; then return; fi
  local out="$ROOT/$name" n_tasks want have=0
  n_tasks=$(tr -cd ',' <<<"$tasks" | wc -c)
  want=$(( (n_tasks + 1) * N_EP ))
  [ -f "$out/summary.jsonl" ] && have=$(wc -l < "$out/summary.jsonl")
  if [ "$have" -ge "$want" ]; then echo "=== $name: done ($have episodes), skipped"; return; fi
  if [ -e "$out" ]; then mv "$out" "$out.partial_$(date +%Y%m%d_%H%M%S)"; fi
  echo "=== $name: $want episodes, started $(date +%H:%M)"
  env VLA_LOG_DIR="$out" VLA_PERTURB_SEED="$SEED" "$@" \
    python scripts/run_eval.py \
      --policy.path=lerobot/pi05_libero_finetuned \
      --env.type=libero --env.task=libero_10 --env.task_ids="$tasks" \
      --eval.batch_size=1 --eval.n_episodes="$N_EP" \
      --policy.n_action_steps=10 --policy.compile_model=false \
      --seed="$SEED" ${EXTRA_ARGS:-} \
      --output_dir="$out/lerobot" > "$ROOT/$name.log" 2>&1 \
    || { echo "FAILED: $name, last lines of $ROOT/$name.log:"; tail -n 20 "$ROOT/$name.log"; exit 1; }
  have=0; [ -f "$out/summary.jsonl" ] && have=$(wc -l < "$out/summary.jsonl")
  if [ "$have" -lt "$want" ]; then echo "FAILED: $name logged $have of $want episodes"; exit 1; fi
}

run baseline   "$ALL" VLA_PERTURB_MODE=none
run mid10      "$OBJ" VLA_PERTURB_MODE=object     VLA_PERTURB_MAG=0.10
run in         "$OBJ" VLA_PERTURB_MODE=object_in
run out        "$OBJ" VLA_PERTURB_MODE=object_out
run reset10    "$OBJ" VLA_PERTURB_MODE=object     VLA_PERTURB_MAG=0.10 VLA_PERTURB_TIMING=reset
run noise      "$ARM" VLA_PERTURB_MODE=robot      VLA_PERTURB_MAG=0.03
run stop       "$ARM" VLA_PERTURB_MODE=robot_stop
run noise_vel  "$ARM" VLA_PERTURB_MODE=robot      VLA_PERTURB_MAG=0.03 VLA_PERTURB_KEEP_VEL=1
run noise_late "$ARM" VLA_PERTURB_MODE=robot      VLA_PERTURB_MAG=0.03 VLA_PERTURB_DELAY=30
run mid3       "$OBJ" VLA_PERTURB_MODE=object     VLA_PERTURB_MAG=0.03
run mid6       "$OBJ" VLA_PERTURB_MODE=object     VLA_PERTURB_MAG=0.06
run noise06    "$ARM" VLA_PERTURB_MODE=robot      VLA_PERTURB_MAG=0.06
run noise10    "$ARM" VLA_PERTURB_MODE=robot      VLA_PERTURB_MAG=0.10

[ -z "${ONLY:-}" ] || exit 0
python analysis/analyze_controls.py "$ROOT" --out "reports/controls_seed${SEED}_n${N_EP}"
