"""Pick the representative episodes kept in this folder from the recorded runs of cap/examples.sh (cap/results/examples/*.npz,
not in the repository): per run the scene of bank row 0, the first two successes and the first three failures.

  python cap/examples/select.py            # writes cap/examples/<run>/row<r>_<ok|fail>.npz and prints the index
"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from cap.record import extract

here = os.path.dirname(os.path.abspath(__file__))
for run in sorted(glob.glob(os.path.join(here, "..", "results", "examples", "*.npz"))):
    name = os.path.basename(run)[:-4]
    z = np.load(run, allow_pickle=True); ok = z["success"]
    pick = sorted(set([0] + np.flatnonzero(ok)[:2].tolist() + np.flatnonzero(~ok)[:3].tolist()))
    os.makedirs(os.path.join(here, name), exist_ok=True)
    print(f"{name}: {int(ok.sum())}/{len(ok)} succeeded, failures at rows {np.flatnonzero(~ok).tolist()}")
    for e in pick:
        extract(run, e, os.path.join(here, name, f"row{int(z['rows'][e]):03d}_{'ok' if ok[e] else 'fail'}.npz"))
