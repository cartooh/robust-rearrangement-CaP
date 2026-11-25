#!/bin/bash
# v1 against v2 (recovery / nudge) and the public ResiP weights on scene banks that no version was developed on:
# 8 x 128 fresh scenes per task (one_leg s9111-9118, mug_rack s9411-9418).   cap/improve_eval.sh <cpus>
cd "$(dirname "$0")/.."; source cap/env.sh
C=${CAP_CKPT:?set CAP_CKPT in cap/env.local.sh}; D=cap/results/improve; mkdir -p $D/bank
for k in 1 2 3 4 5 6 7 8; do for t in one_leg:91:700 mug_rack:94:400; do IFS=: read task pre ms <<< "$t"; s=${pre}1$k
  b=$D/bank/${task}_s$s.npz
  [ -f $b ] || python -m cap.make_bank $task 128 $s $b > /dev/null 2>&1
  for a in v2 v1 resip; do out=$D/${a}_${task}_s$s; [ -f $out.json ] && continue
    if [ $a = resip ]; then cmd="cap.ckpt_eval $task $C/rppo/${task}_low_actor_chkpt.pt"; need=6000; else cmd="cap.run $task ${task}_$a"; need=3500; fi
    while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt $need ]; do sleep 30; done
    taskset -c $1 python -m $cmd --n-envs 128 --max-steps $ms --bank $b --seed $s --out $out.json > $out.log 2>&1
    echo "EV $a $task s$s $(grep RESULT $out.log || echo FAILED) $(date '+%m-%d %H:%M')"
  done; done; done
echo IMPROVE DONE
