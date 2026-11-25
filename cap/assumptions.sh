#!/bin/bash
# Measuring the assumptions behind the CaP results: (1) randomness "med" on fresh scene banks, (2) observation noise on the part
# poses (held-out bank x01 of every task). CaP and the public ResiP weights run on identical scenes and noise levels.
#   cap/assumptions.sh list > jobs.txt      one job per line: <kind> <agent> <task> <seed> <tag> <noise or ->
#   cap/assumptions.sh run <cpus> < jobs    run the jobs read from stdin one after another
cd "$(dirname "$0")/.."; source cap/env.sh
HB=${CAP_HELDOUT_BANKS:-cap/banks/heldout}; C=${CAP_CKPT:?set CAP_CKPT in cap/env.local.sh}
steps() { case $1 in one_leg) echo 700;; round_table) echo 1500;; lamp) echo 1000;; mug_rack) echo 400;; factory_peg_hole) echo 200;; esac; }
pol() { case $1 in factory_peg_hole) echo factory_peg_hole_v0;; *) echo ${1}_v1;; esac; }
ck() { case $1 in factory_peg_hole) echo fph;; *) echo $1;; esac; }
if [ "$1" = list ]; then
  for t in one_leg:96 round_table:97 lamp:98 mug_rack:99; do for k in 1 2 3 4; do
    echo "med $2 ${t%:*} ${t#*:}0$k med -"; done; done
  for n in b2:2,1,0,0 w2:0,0,2,1 b1:1,0.5,0,0 w4:0,0,4,2 b0.5:0.5,0.25,0,0 w1:0,0,1,0.5; do
    for t in one_leg:91 round_table:93 lamp:92 mug_rack:94 factory_peg_hole:95; do
      echo "noise $2 ${t%:*} ${t#*:}01 ${n%:*} ${n#*:}"; done; done
  exit
fi
cpus=$2
while read kind agent task seed tag noise; do
  if [ $kind = med ]; then bank=cap/results/med/bank/${task}_med_s$seed.npz; rnd=med; out=cap/results/med/${agent}_${task}_s$seed
  else rnd=low; out=cap/results/noise/${agent}_${task}_s${seed}_$tag
    if [ $task = factory_peg_hole ]; then bank=cap/results/peg/bank/factory_peg_hole_s$seed.npz; else bank=$HB/${task}_heldout_s$seed.npz; fi; fi
  [ -f $out.json ] && continue
  if [ $agent = resip ]; then f=$C/rppo/$(ck $task)_${rnd}_actor_chkpt.pt; [ -f $f ] || continue; cmd="cap.ckpt_eval $task $f"; need=6000
  else cmd="cap.run $task $(pol $task)"; need=3500; fi
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt $need ]; do sleep 30; done
  na=""; [ "$noise" != - ] && na="--noise $noise"
  taskset -c $cpus python -m $cmd --n-envs 128 --max-steps $(steps $task) --bank $bank --seed $seed --randomness $rnd $na --out $out.json > $out.log 2>&1
  echo "EV $kind $agent $task s$seed $tag $(grep RESULT $out.log || echo FAILED) $(date '+%m-%d %H:%M')"
done
