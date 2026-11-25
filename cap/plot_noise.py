"""Figure of cap/README.md: success rate against the size of the observation noise, per task, CaP and ResiP.

  python3 cap/plot_noise.py [out.png]        (run from the repository root; reads cap/results/ through cap/tables.py helpers)
"""
import sys, io, os, contextlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    import tables as T   # cap/tables.py (prints its tables on import)

COL = dict(cap="#2a78d6", resip="#eb6834"); NAME = dict(cap="CaP", resip="ResiP")
KIND = [("bias", "constant offset per episode (mm)", [("b0.5", 0.5), ("b1", 1), ("b2", 2)]),
        ("white", "independent jitter per step (mm)", [("w1", 1), ("w2", 2), ("w4", 4)])]
fig, axes = plt.subplots(2, 5, figsize=(15, 5.6), sharey=True, facecolor="#fcfcfb")
for j, t in enumerate(T.TASKS):
    for i, (kind, xlabel, levels) in enumerate(KIND):
        ax = axes[i, j]; ax.set_facecolor("#fcfcfb")
        for agent in ("cap", "resip"):
            xs, ys = [], []
            b = T.load(T.BASE[agent][t])
            if b is not None: xs.append(0); ys.append(100 * sum(b) / len(b))
            for tag, x in levels:
                r = T.load(f"noise/{agent}_{t}_s*_{tag}_rel.json") or T.load(f"noise/{agent}_{t}_s*_{tag}.json")
                if r is not None: xs.append(x); ys.append(100 * sum(r) / len(r))
            ax.plot(xs, ys, "-o", color=COL[agent], lw=2, ms=6, mec="#fcfcfb", mew=1.5, label=NAME[agent])
        ax.set_ylim(-4, 104); ax.set_xlim(-0.15, levels[-1][1] * 1.28); ax.set_xticks([0] + [x for _, x in levels])
        ax.grid(axis="y", color="#e4e4e0", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color("#b8b8b2")
        ax.tick_params(colors="#555", labelsize=9)
        if i == 0: ax.set_title(t, fontsize=11, color="#222", loc="left")
        ax.set_xlabel(xlabel, fontsize=8.5, color="#555")
        if j == 0: ax.set_ylabel("success rate (%)", fontsize=9.5, color="#555")
axes[0, 0].legend(frameon=False, fontsize=9, loc="lower left")
fig.suptitle("Success rate under observation noise on the part poses (128 scenes per point; rotation noise 0.5 deg per mm)",
             fontsize=11.5, color="#222", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "cap/figures/noise_trend.png", dpi=130, facecolor=fig.get_facecolor())
