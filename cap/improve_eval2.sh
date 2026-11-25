#!/bin/bash
# one_leg v3 against v1 and the public ResiP weights on 8 x 128 scenes no version was developed on (s9121-9128).
#   cap/improve_eval2.sh <cpus> "<bank numbers in order>"
cd "$(dirname "$0")/.."; source cap/env.sh
C=${CAP_CKPT:?set CAP_CKPT in cap/env.local.sh}; D=cap/results/improve; task=one_leg
for k in $2; do s=912$k; b=$D/bank/${task}_s$s.npz
  [ -f $b ] || python -m cap.make_bank $task 128 $s $b > /dev/null 2>&1
  for a in v3 v1 resip; do out=$D/${a}_${task}_s$s; [ -f $out.json ] || [ -f $out.lock ] && continue; touch $out.lock
    if [ $a = resip ]; then cmd="cap.ckpt_eval $task $C/rppo/${task}_low_actor_chkpt.pt"; need=6000; else cmd="cap.run $task ${task}_$a"; need=3500; fi
    while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt $need ]; do sleep 30; done
    taskset -c $1 python -m $cmd --n-envs 128 --max-steps 700 --bank $b --seed $s --out $out.json > $out.log 2>&1
    rm -f $out.lock; echo "EV $a $task s$s $(grep RESULT $out.log || echo FAILED) $(date '+%m-%d %H:%M')"
  done; done
echo IMPROVE2 DONE
