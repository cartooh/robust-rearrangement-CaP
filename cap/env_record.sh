#!/bin/bash
# Write the software / hardware versions and the hashes of the public checkpoints the results were measured with.
#   cap/env_record.sh > cap/ENVIRONMENT.txt
cd "$(dirname "$0")/.."; source cap/env.sh > /dev/null 2>&1
echo "recorded: $(date -u '+%Y-%m-%d')"
echo "os: $(. /etc/os-release; echo $PRETTY_NAME), kernel $(uname -r)"
echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
python - <<'P' 2>/dev/null | grep -v -E "^(Importing|Setting|PyTorch version|Device count|/|Using|Emitting|Building|Allowing|ninja|Loading)"
import sys, importlib, importlib.metadata as md
print("python:", sys.version.split()[0])
for p in ["torch", "numpy", "scipy", "omegaconf", "gym", "diffusers", "isaacgym"]:
    try: print(f"{p}: {md.version(p)}")
    except Exception as e: print(f"{p}: not found as a distribution")
P
echo "repository base (upstream ResiP release): $(git merge-base HEAD upstream/main 2>/dev/null || git rev-list --max-parents=0 HEAD | tail -n 1)"
echo "furniture-bench submodule: $(git ls-tree HEAD furniture-bench | awk '{print $3}')"
echo "public checkpoints (sha256, file under \$CAP_CKPT):"
for f in bc/fph_low rppo/fph_low rppo/one_leg_low rppo/one_leg_med rppo/round_table_low rppo/round_table_med rppo/lamp_low rppo/lamp_med rppo/mug_rack_low; do
  echo "  $(sha256sum $CAP_CKPT/${f}_actor_chkpt.pt | cut -d' ' -f1)  ${f}_actor_chkpt.pt"; done
