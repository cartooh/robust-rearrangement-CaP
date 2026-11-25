#!/bin/bash
# Episodes with the full simulator state of every step (cap/record.py), one run of 128 scenes per task and method; the
# representative successes and failures under cap/examples/ are extracted from these runs.   cap/examples.sh <cpus>
cd "$(dirname "$0")/.."; source cap/env.sh
C=${CAP_CKPT:?set CAP_CKPT in cap/env.local.sh}; H=cap/banks/heldout; D=cap/results/examples; mkdir -p $D
run() { name=$1; shift; [ -f $D/$name.npz ] && return
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 6000 ]; do sleep 30; done
  taskset -c $CPUS python -m cap.record "$@" > $D/$name.log 2>&1; echo "EX $name $(grep RECORD $D/$name.log || echo FAILED) $(date '+%m-%d %H:%M')"; }
CPUS=$1
run peg_cap     factory_peg_hole cap/results/peg/bank/factory_peg_hole_s9501.npz 200 $D/peg_cap.npz --cap factory_peg_hole_v0 --seed 9501
run peg_resip   factory_peg_hole cap/results/peg/bank/factory_peg_hole_s9501.npz 200 $D/peg_resip.npz --ckpt $C/rppo/fph_low_actor_chkpt.pt --seed 9501
run peg_bc      factory_peg_hole cap/results/peg/bank/factory_peg_hole_s9501.npz 200 $D/peg_bc.npz --ckpt $C/bc/fph_low_actor_chkpt.pt --seed 9501
run mug_cap     mug_rack cap/results/improve/bank/mug_rack_s9411.npz 400 $D/mug_cap.npz --cap mug_rack_v2 --seed 9411
run mug_resip   mug_rack cap/results/improve/bank/mug_rack_s9411.npz 400 $D/mug_resip.npz --ckpt $C/rppo/mug_rack_low_actor_chkpt.pt --seed 9411
run one_leg_cap   one_leg cap/results/improve/bank/one_leg_s9121.npz 700 $D/one_leg_cap.npz --cap one_leg_v3 --seed 9121
run one_leg_resip one_leg cap/results/improve/bank/one_leg_s9121.npz 700 $D/one_leg_resip.npz --ckpt $C/rppo/one_leg_low_actor_chkpt.pt --seed 9121
run one_leg_cap_v1_w1 one_leg $H/one_leg_heldout_s9101.npz 700 $D/one_leg_cap_v1_w1.npz --cap one_leg_v1 --seed 9101 --noise 0,0,1,0.5 --noise-bodies 0,4
run lamp_cap    lamp $H/lamp_heldout_s9201.npz 1000 $D/lamp_cap.npz --cap lamp_v1 --seed 9201
run lamp_resip  lamp $H/lamp_heldout_s9201.npz 1000 $D/lamp_resip.npz --ckpt $C/rppo/lamp_low_actor_chkpt.pt --seed 9201
run rt_cap      round_table $H/round_table_heldout_s9301.npz 1500 $D/rt_cap.npz --cap round_table_v1 --seed 9301
run rt_resip    round_table $H/round_table_heldout_s9301.npz 1500 $D/rt_resip.npz --ckpt $C/rppo/round_table_low_actor_chkpt.pt --seed 9301
echo EXAMPLES DONE
