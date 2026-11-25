#!/bin/bash
# Observation noise only on the parts the task manipulates (not on the fixture or on parts that are never touched): the
# learned policies normalise every pose by its range in the training data, so noise on a body that never moves is blown up.
#   cap/noise_relevant.sh <cpus>
cd "$(dirname "$0")/.."; source cap/env.sh
HB=${CAP_HELDOUT_BANKS:-cap/banks/heldout}; C=${CAP_CKPT:?set CAP_CKPT in cap/env.local.sh}; D=cap/results/noise
for n in b1:1,0.5,0,0 w1:0,0,1,0.5 b2:2,1,0,0 w2:0,0,2,1 b0.5:0.5,0.25,0,0 w4:0,0,4,2; do
  for t in one_leg:9101:700:0,4:one_leg round_table:9301:1500:0,1,2:round_table lamp:9201:1000:0,1,2:lamp mug_rack:9401:400:0,1:mug_rack factory_peg_hole:9501:200:0,1:fph; do
    IFS=: read task seed ms bodies ck <<< "$t"
    if [ $task = factory_peg_hole ]; then bank=cap/results/peg/bank/factory_peg_hole_s$seed.npz; else bank=$HB/${task}_heldout_s$seed.npz; fi
    for a in resip cap; do out=$D/${a}_${task}_s${seed}_${n%:*}_rel; [ -f $out.json ] && continue
      if [ $a = resip ]; then cmd="cap.ckpt_eval $task $C/rppo/${ck}_low_actor_chkpt.pt"; need=6000
      else case $task in one_leg|round_table|lamp) ;; *) continue;; esac   # the other CaP policies do not read the fixture
        cmd="cap.run $task ${task}_v1"; need=3500; fi
      while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt $need ]; do sleep 30; done
      taskset -c $1 python -m $cmd --n-envs 128 --max-steps $ms --bank $bank --seed $seed --noise ${n#*:} --noise-bodies $bodies --out $out.json > $out.log 2>&1
      echo "EV $a $task ${n%:*} $(grep RESULT $out.log || echo FAILED) $(date '+%m-%d %H:%M')"
    done; done; done
echo REL DONE
