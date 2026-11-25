"""print a summary of a cap.run result json: success, final stages, stage durations, numeric notes."""
import json, sys, numpy as np
d = json.load(open(sys.argv[1])); n = d["n"]
print(f"{d['task']} {d['policy']} success {d['n_success']}/{n} max_steps {d['max_steps']} errors {d['n_policy_errors']}")
print("final stage (success, failure):", d["final_stage_counts"])
dur = {}
for log in d["stage_logs"]:
    for (t0, s), (t1, _) in zip(log, log[1:] + [[d["max_steps"], None]]):
        dur.setdefault(s, []).append(t1 - t0)
print("stage: n, median steps, max   |  " + "  ".join(f"{s}:{len(v)},{int(np.median(v))},{max(v)}" for s, v in dur.items()))
keys = sorted({k for x in d["notes"] for k in x})
for k in keys:
    try:
        v = np.array([x[k] for x in d["notes"] if k in x], dtype=float)
    except (ValueError, TypeError):
        vals = [str(x[k]) for x in d["notes"] if k in x]
        if len(set(vals)) <= 8:
            print(f"  {k}: " + ", ".join(f"{u}={vals.count(u)}" for u in sorted(set(vals))))
        continue
    if v.ndim == 1:
        print(f"  {k}: n={len(v)} mean={v.mean():.4f} sd={v.std():.4f} min={v.min():.4f} max={v.max():.4f}")
    else:
        print(f"  {k}: n={len(v)} mean={np.round(v.mean(0), 4)} sd={np.round(v.std(0), 4)} absmax={np.round(np.abs(v).max(0), 4)}")
if len(sys.argv) > 2:
    for i in map(int, sys.argv[2:]):
        print(i, "success" if d["success"][i] else "FAIL", d["stage_logs"][i], d["notes"][i])
