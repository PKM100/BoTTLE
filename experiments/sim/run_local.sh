#!/usr/bin/env bash
# Local (macOS / Apple-silicon MPS) runner for the E4 follow-up settings. Resumable: skips finished tasks.
# Usage: caffeinate -i experiments/sim/run_local.sh
set -u
cd "$(dirname "$0")/../.."
PY=.simvenv/bin/python
OUT=experiments/data/sim_local
RENAME='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
export MUJOCO_GL=cgl

run() {  # name mode ms budget n task
  local dir="$OUT/$1/task$6"
  if [ -f "$dir/bottle_timing.json" ] && grep -q n_episodes "$dir/bottle_timing.json"; then return; fi
  rm -rf "$dir"
  $PY experiments/sim/bottle_libero_eval.py --bottle.mode="$2" --bottle.latency_ms="$3" --bottle.budget="$4" \
    --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d \
    --rename_map="$RENAME" --policy.n_action_steps=10 --policy.device=mps \
    --env.type=libero --env.task=libero_spatial "--env.task_ids=[$6]" \
    --eval.batch_size=1 --eval.n_episodes="$5" --eval.use_async_envs=false --output_dir="$dir" \
    > "$OUT/$1.task$6.log" 2>&1 && tail -1 "$OUT/$1.task$6.log" | sed "s/^/$1 $6 /"
}

mkdir -p "$OUT"
for t in 0 1 2 3 4 5 6 7 8 9; do run emulate-630ms-actbudget emulate 630 actions 5 $t; done
for t in 0 1 2 3 4 5 6 7 8 9; do run stock-replicate none 0 steps 10 $t; done
for t in 0 1 2 3 4 5 6 7 8 9; do run sweep-1500ms-actbudget emulate 1500 actions 5 $t; done
# dose-response under the action budget (n=10; the 630 ms rerun also checks determinism vs. the n=5 run)
for t in 0 1 2 3 4 5 6 7 8 9; do run actbudget-182ms emulate 182 actions 10 $t; done
for t in 0 1 2 3 4 5 6 7 8 9; do run actbudget-308ms emulate 308 actions 10 $t; done
for t in 0 1 2 3 4 5 6 7 8 9; do run actbudget-630ms emulate 630 actions 10 $t; done
echo ALL_DONE
