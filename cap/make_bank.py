"""Save the initial states of n freshly reset envs as a scene bank (cap/bank.py), so that different policies can be
started from identical scenes:  python -m cap.make_bank <task> <n> <seed> <out.npz> [randomness]"""
import sys
import isaacgym  # noqa: F401
from cap.runtime import make_env
from cap import bank as HB

task, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
env = make_env(task, n, randomness=sys.argv[5] if len(sys.argv) > 5 else "low", seed=seed)
env.reset()
HB.save(out, [HB.snapshot(env, e) for e in range(n)], dict(seed=seed, task=task))
print(f"saved {n} initial states of {task} (seed {seed}) to {out}")
