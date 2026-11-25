# source cap/env.sh  -- paths for the CaP experiments. Run everything from the repository root.
# Machine-local settings (not in the repo) go into cap/env.local.sh (or the file named by CAP_LOCAL_ENV), e.g.
#   conda activate <env with IsaacGym and this repository installed>
#   export CAP_CKPT=<directory with the public checkpoints: bc/<task>_low_actor_chkpt.pt, rppo/<task>_low_actor_chkpt.pt, ...>
CAP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
_local="${CAP_LOCAL_ENV:-$CAP_ROOT/cap/env.local.sh}"
[ -f "$_local" ] && source "$_local"
unset _local
export PYTHONPATH="$CAP_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 WANDB_MODE=offline
export CAP_ROOT
