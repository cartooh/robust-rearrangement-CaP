"""Rebuild every table of cap/README.md from the per-scene result files under cap/results/.   python3 cap/tables.py

Each comparison is paired: both methods ran on the same scene banks, so besides the success counts the script prints how many
scenes only one of the two solved and the exact two-sided sign test on those scenes.
"""
import json, glob, os, re
from math import comb

R = "cap/results"
TASKS = ["one_leg", "round_table", "lamp", "mug_rack", "factory_peg_hole"]


def load(pattern):
    """success flags of all files matching the pattern, in file-name (= scene bank) order; None if there is none"""
    fs = sorted(glob.glob(f"{R}/{pattern}"))
    return [int(x) for f in fs for x in json.load(open(f))["success"]] if fs else None


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def pct(x):
    return "-" if x is None else f"{sum(x)}/{len(x)} ({100 * sum(x) / len(x):.1f} %)"


def paired(a, b):
    if a is None or b is None or len(a) != len(b): return "-", "-"
    oa = sum(1 for x, y in zip(a, b) if x and not y); ob = sum(1 for x, y in zip(a, b) if y and not x)
    p = sign_p(oa, ob)
    return f"{oa} / {ob}", ("< 0.001" if p < 0.001 else f"{p:.3f}")


def table(title, head, rows):
    print(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows: print("| " + " | ".join(str(x) for x in r) + " |")


def row(label, a, b):
    d, p = paired(a, b)
    return [label, pct(a), pct(b), d, p]


HEAD = ["task", "CaP", "public ResiP", "only CaP / only ResiP", "sign test p"]
table("Low randomness, held-out scene banks (4 x 128 scenes)", HEAD,
      [row(f"{t} (CaP v1)", load(f"heldout/{t}_v1_{t}_s*.json"), load(f"heldout/resip_{t}_s*.json")) for t in TASKS[:4]]
      + [row("factory_peg_hole (CaP v0)", load("peg/cap_v0_s*.json"), load("peg/ckpt_rppo_s*.json"))])
print("\npeg-in-hole, public BC without the residual:", pct(load("peg/ckpt_bc_s*.json")))
table("Low randomness, fresh scene banks (8 x 128 scenes), improved policies", HEAD,
      [row("one_leg v3 (s9121-9128)", load("improve/v3_one_leg_s912*.json"), load("improve/resip_one_leg_s912*.json")),
       row("one_leg v1 (s9121-9128)", load("improve/v1_one_leg_s912*.json"), load("improve/resip_one_leg_s912*.json")),
       row("one_leg v2 (s9111-9118)", load("improve/v2_one_leg_s911*.json"), load("improve/resip_one_leg_s911*.json")),
       row("one_leg v1 (s9111-9118)", load("improve/v1_one_leg_s911*.json"), load("improve/resip_one_leg_s911*.json")),
       row("mug_rack v2 (s9411-9418)", load("improve/v2_mug_rack_s*.json"), load("improve/resip_mug_rack_s*.json")),
       row("mug_rack v1 (s9411-9418)", load("improve/v1_mug_rack_s*.json"), load("improve/resip_mug_rack_s*.json"))])
table("Between CaP versions on the same scenes", ["comparison", "newer", "older", "only newer / only older", "sign test p"],
      [row("one_leg v3 vs v1", load("improve/v3_one_leg_s912*.json"), load("improve/v1_one_leg_s912*.json")),
       row("one_leg v2 vs v1", load("improve/v2_one_leg_s911*.json"), load("improve/v1_one_leg_s911*.json")),
       row("mug_rack v2 vs v1", load("improve/v2_mug_rack_s*.json"), load("improve/v1_mug_rack_s*.json"))])
table("Medium randomness (4 x 128 fresh scenes), CaP v1 against the public ResiP weights trained for med", HEAD,
      [row(t, load(f"med/cap_{t}_s*.json"), load(f"med/resip_{t}_s*.json")) for t in TASKS[:4]])

LEVELS = [("b0.5", "bias 0.5 mm"), ("b1", "bias 1 mm"), ("b2", "bias 2 mm"), ("w1", "white 1 mm"), ("w2", "white 2 mm"), ("w4", "white 4 mm")]
BASE = dict(cap={t: f"heldout/{t}_v1_{t}_s9?01.json" for t in TASKS[:4]}, resip={t: f"heldout/resip_{t}_s9?01.json" for t in TASKS[:4]})
BASE["cap"]["factory_peg_hole"] = "peg/cap_v0_s9501.json"; BASE["resip"]["factory_peg_hole"] = "peg/ckpt_rppo_s9501.json"


def noise_rows(suffix, fallback):
    rows = []
    for t in TASKS:
        for agent, name in (("cap", "CaP"), ("resip", "ResiP")):
            cells = []
            for tag, _ in LEVELS:
                x = load(f"noise/{agent}_{t}_s*_{tag}{suffix}.json"); star = ""
                if x is None and fallback: x = load(f"noise/{agent}_{t}_s*_{tag}.json"); star = "*"
                cells.append("-" if x is None else f"{100 * sum(x) / len(x):.1f}{star}")
            b = load(BASE[agent][t])
            rows.append([t, name, "-" if b is None else f"{100 * sum(b) / len(b):.1f}"] + cells)
    return rows


NH = ["task", "method", "no noise"] + [n for _, n in LEVELS]
table("Observation noise on the bodies the task manipulates, success % of 128 scenes (* = noise on all bodies)", NH, noise_rows("_rel", True))
table("Observation noise on all bodies, success % of 128 scenes", NH, noise_rows("", False))
