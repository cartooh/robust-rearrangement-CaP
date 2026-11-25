#!/bin/bash
# The public ResiP weights on the held-out scene banks (4 x 128 scenes per task), the scenes cap/heldout.sh runs the CaP
# policies on.   cap/resip_heldout.sh <cpus>
cd "$(dirname "$0")/.."; source cap/env.sh
C=${CAP_CKPT:?set CAP_CKPT in cap/env.local.sh}; H=cap/banks/heldout; D=cap/results/heldout
for t in round_table:93:1500 lamp:92:1000 mug_rack:94:400 one_leg:91:700; do IFS=: read task pre ms <<< "$t"
  for k in 1 2 3 4; do s=${pre}0$k; f=$D/resip_${task}_s$s; [ -f $f.json ] && continue
    while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 6000 ]; do sleep 30; done
    taskset -c $1 python -m cap.ckpt_eval $task $C/rppo/${task}_low_actor_chkpt.pt --n-envs 128 --max-steps $ms --bank $H/${task}_heldout_s$s.npz --seed $s --out $f.json > $f.log 2>&1
    echo "EV resip $task s$s $(grep RESULT $f.log || echo FAILED) $(date '+%m-%d %H:%M')"
  done; done
echo RESIP HELDOUT DONE
