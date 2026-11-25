#!/bin/bash
# Held-out evaluation of a CaP policy on the held-out scene banks (the same 4 x 128 scenes the public ResiP weights were
# evaluated on): usage  cap/heldout.sh <task> <policy> <max_steps> <bank prefix, e.g. 91> <out dir> [extra cap.run args]
set -u
cd "$(dirname "$0")/.."; source cap/env.sh
task=$1; pol=$2; ms=$3; pre=$4; out=$5; shift 5
B=${CAP_HELDOUT_BANKS:-cap/banks/heldout}
mkdir -p "$out"
for k in 1 2 3 4; do s=${pre}0$k; f=$out/${pol}_${task}_s$s
  [ -f $f.json ] && continue
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 4000 ]; do sleep 30; done
  taskset -c 18-23 python -m cap.run $task $pol --n-envs 128 --max-steps $ms --bank $B/${task}_heldout_s$s.npz --seed $s --out $f.json "$@" > $f.log 2>&1
  echo "EV $pol $task s$s $(grep RESULT $f.log || echo FAILED) $(date '+%m-%d %H:%M')"
done
echo "HELDOUT DONE $pol $task"
