#!/bin/bash
# Rebuild the videos of this folder from the recorded episodes under cap/examples/ (bank row 0 of every run).
#   cap/media/make.sh frames      re-render the camera frames into cap/results/examples/frames/ (needs the simulator, a few minutes)
#   cap/media/make.sh [ja|en]     compose cap/media/<task>.mp4 (ja, default) or cap/media/<task>_en.mp4 from the frames
cd "$(dirname "$0")/../.."; source cap/env.sh
F=cap/results/examples/frames; mkdir -p $F
if [ "${1:-ja}" = frames ]; then
  export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}
  for f in cap/examples/{peg_cap,peg_resip,peg_bc,mug_cap,mug_resip,one_leg_cap,one_leg_resip,lamp_cap,lamp_resip,rt_cap,rt_resip}/row000_*.npz; do
    n=$(basename "$(dirname "$f")"); [ -f $F/$n.npz ] || python -m cap.render $f $F/$n.npz | grep RENDER
  done
else
  for t in one_leg round_table lamp mug_rack factory_peg_hole; do
    if [ "${1:-ja}" = en ]; then python cap/compose_video.py cap/media/$t.json cap/media/${t}_en.mp4 --lang en; else python cap/compose_video.py cap/media/$t.json cap/media/$t.mp4; fi
  done
fi
