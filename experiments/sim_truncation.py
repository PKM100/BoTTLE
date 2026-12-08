"""Is E4's deadline success loss just arithmetic? Predict it from stock episode lengths alone.

Under a sync hold of h physics steps per H-action chunk, a stock trajectory that succeeds after s
actions needs s + h * ceil(s / H) physics steps. If the stall does not change the trajectory, it
succeeds under the deadline iff that fits in the 280-step budget. Episodes share seeds across
settings, so stock episode i is compared with episode i of every other setting.

Input: experiments/data/libero_sim_episodes.txt, the notebook's export (one line per setting:
`<name> {"<task>": ["steps:success[:actions]", ..., "ms=<median>"], ...}`).
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "data" / "libero_sim_episodes.txt"
# follow-up settings run on an Apple M5 (MPS) with experiments/sim/run_local.sh, exported to the same format
LOCAL_DIR = ROOT / "experiments" / "data" / "sim_local"
LOCAL_DATA = ROOT / "experiments" / "data" / "libero_sim_episodes_local.txt"
OUT = ROOT / "experiments" / "results" / "sim_truncation.json"
H, FPS, BUDGET, ROBOSUITE_CAP = 10, 20, 280, 1000
LATENCY_MS = {"stock": 0, "pred-rtx-4090": 182, "pred-jetson-agx-thor": 308, "sweep-1500ms": 1500,
              "sweep-1500ms-actbudget": 1500, "emulate-630ms-actbudget": 630, "stock-replicate": 0,
              "actbudget-182ms": 182, "actbudget-308ms": 308, "actbudget-630ms": 630}


def export_local() -> None:
    """Convert sim_local/<setting>/task<i>/bottle_timing.json into export lines (LOCAL_DATA)."""
    if not LOCAL_DIR.exists():
        return
    lines = []
    for setting in sorted(d for d in LOCAL_DIR.iterdir() if d.is_dir()):
        tasks = {}
        for f in sorted(setting.glob("task*/bottle_timing.json")):
            j = json.loads(f.read_text())
            if not j.get("n_episodes"):
                continue
            eps = [f"{e['steps']}:{int(e['success'])}:{e['actions']}" for e in j["episodes"]]
            tasks[f.parent.name[4:]] = eps + [f"ms={j['infer_ms_median']:.0f}"]
        if tasks:
            lines.append(f"{setting.name} {json.dumps(tasks, sort_keys=True)}")
    LOCAL_DATA.write_text("\n".join(lines) + "\n")


def noise_floor(runs: dict) -> dict | None:
    """Episode-level agreement of a stock rerun (same seeds, different machine) with stock."""
    rep, stock = runs.get("stock-replicate"), runs["stock"]
    if not rep:
        return None
    n = agree = k = ks = only_stock = 0
    for t, run in rep.items():
        for i, e in enumerate(run["episodes"]):
            if t in stock and i < len(stock[t]["episodes"]):
                s = stock[t]["episodes"][i]["success"]
                n += 1
                agree += s == e["success"]
                k += e["success"]
                ks += s
                only_stock += s and not e["success"]
    return {"n": n, "episode_agreement": agree / n, "replicate_success": k / n, "stock_success": ks / n,
            "mismatch_stock_only": only_stock, "mismatch_replicate_only": n - agree - only_stock}


def deadline_correction(stock: dict, latencies: dict, budget: int = BUDGET) -> dict:
    """s_0 / s_l from Eq. (trunc) on stock successful lengths, for each named latency (ms)."""
    succ = [e["steps"] for t in stock.values() for e in t["episodes"] if e["success"]]
    n_all = sum(len(t["episodes"]) for t in stock.values())
    out = {}
    for name, ms in latencies.items():
        k = sum(fits(a, hold(ms), budget) for a in succ)
        out[name] = {"latency_ms": ms, "s_l": k / n_all, "s0_over_sl": (len(succ) / k) if k else math.inf}
    return out


def parse(text: str) -> dict:
    runs = {}
    for line in text.strip().splitlines():
        name, _, js = line.strip().partition(" ")
        if not js.startswith("{"):
            continue
        tasks = {}
        for t, eps in json.loads(js).items():
            ms = next((float(e[3:]) for e in eps if e.startswith("ms=")), None)
            rows = []
            for e in eps:
                if e.startswith("ms="):
                    continue
                f = e.split(":")
                rows.append({"steps": int(f[0]), "success": f[1] == "1",
                             "actions": int(f[2]) if len(f) > 2 else None})
            tasks[int(t)] = {"episodes": rows, "infer_ms": ms}
        runs[name] = tasks
    return runs


def hold(latency_ms: float) -> int:
    return math.ceil(latency_ms * FPS / 1e3 - 1e-9)


def fits(stock_steps: int, h: int, budget: int = BUDGET) -> bool:
    return stock_steps + h * math.ceil(stock_steps / H) <= budget


def implied_actions(steps: int, h: int) -> int:
    """Invert steps = a + h * ceil(a / H) for a successful episode (exact for fixed h)."""
    a = 0
    while a + h * math.ceil(a / H) < steps:
        a += 1
    return a


def latency_of(name: str, tasks: dict) -> float:
    if name in LATENCY_MS:
        return LATENCY_MS[name]
    return statistics.median(t["infer_ms"] for t in tasks.values() if t["infer_ms"] is not None)


def analyse(runs: dict) -> dict:
    stock = runs["stock"]
    out = {}
    for name, tasks in runs.items():
        if name == "stock":
            continue
        lat = latency_of(name, tasks)
        h = hold(lat)
        action_budget = "actbudget" in name
        n = agree = obs = pred = 0
        per_task = {}
        for t, run in tasks.items():
            if t not in stock:
                continue
            k_obs = k_pred = 0
            for i, e in enumerate(run["episodes"]):
                if i >= len(stock[t]["episodes"]):
                    break
                s = stock[t]["episodes"][i]
                p = s["success"] and fits(s["steps"], h, ROBOSUITE_CAP if action_budget else BUDGET)
                n += 1
                agree += p == e["success"]
                obs += e["success"]
                pred += p
                k_obs += e["success"]
                k_pred += p
            per_task[t] = (k_pred, k_obs)
        stock_k = sum(stock[t]["episodes"][i]["success"] for t in tasks if t in stock
                      for i in range(min(len(tasks[t]["episodes"]), len(stock[t]["episodes"]))))
        # successful episodes whose stock counterpart also succeeded: did the trajectory change?
        d = []
        for t, run in tasks.items():
            for i, e in enumerate(run["episodes"]):
                if t in stock and i < len(stock[t]["episodes"]) and e["success"] and stock[t]["episodes"][i]["success"]:
                    a = e["actions"] if e["actions"] is not None else implied_actions(e["steps"], h)
                    d.append(a / stock[t]["episodes"][i]["steps"])
        q = statistics.quantiles(d, n=10) if len(d) >= 2 else None
        out[name] = {"actions_ratio_median": statistics.median(d) if d else None, "n_both_success": len(d),
                     "actions_ratio_p10_p90": (q[0], q[-1]) if q else None,
                     "actions_ratio_range": (min(d), max(d)) if d else None,
                     "actions_within_10pct": sum(abs(x - 1) <= 0.10 for x in d) / len(d) if d else None,
                     "latency_ms": lat, "hold": h, "budget": "actions" if action_budget else "deadline",
                     "n": n, "stock": stock_k / n if n else None, "observed": obs / n if n else None,
                     "predicted": pred / n if n else None, "episode_agreement": agree / n if n else None,
                     "per_task_pred_obs": per_task}
    succ = sorted(e["steps"] for t in stock.values() for e in t["episodes"] if e["success"])
    out["_stock_success_steps"] = {"n": len(succ), "min": succ[0], "median": succ[len(succ) // 2], "max": succ[-1]} \
        if succ else None
    return out


PAIRS = {182: ("pred-rtx-4090", "actbudget-182ms"), 308: ("pred-jetson-agx-thor", "actbudget-308ms"),
         630: ("t4-measured", "actbudget-630ms"), 1500: ("sweep-1500ms", "sweep-1500ms-actbudget")}


def decompose(runs: dict) -> dict:
    """Split deadline loss into control loss (fails even with stock's action budget) and truncation.

    On matched seeds: s0 = stock success, sA = action-budget success (stalls, no deadline),
    sD = observed deadline success, and sD_hat = Eq. (trunc) applied to the action-budget run's own
    action counts. Control loss = s0 - sA; truncation loss = sA - sD_hat.
    """
    stock, out = runs["stock"], {}
    for ms, (dl_name, ab_name) in PAIRS.items():
        dl, ab = runs.get(dl_name), runs.get(ab_name)
        if not dl or not ab:
            continue
        h = hold(ms if dl_name != "t4-measured" else latency_of(dl_name, dl))
        n = s0 = sa = sd = sd_hat = agree = 0
        for t in ab:
            if t not in dl or t not in stock:
                continue
            m = min(len(ab[t]["episodes"]), len(dl[t]["episodes"]), len(stock[t]["episodes"]))
            for i in range(m):
                a, d, s = ab[t]["episodes"][i], dl[t]["episodes"][i], stock[t]["episodes"][i]
                p = a["success"] and fits(a["actions"], h)
                n += 1
                s0 += s["success"]
                sa += a["success"]
                sd += d["success"]
                sd_hat += p
                agree += p == d["success"]
        if n:
            out[ms] = {"n": n, "hold": h, "stock": s0 / n, "action_budget": sa / n, "deadline_observed": sd / n,
                       "deadline_pred_from_action_budget": sd_hat / n, "episode_agreement": agree / n,
                       "control_loss": (s0 - sa) / n, "truncation_loss": (sa - sd_hat) / n}
    return out


def e3_latencies() -> dict:
    import csv
    out = {}
    with (ROOT / "experiments" / "results" / "libero_cost.csv").open() as f:
        for row in csv.DictReader(f):
            if row["model"] == "smolvla" and row["suite"] == "spatial" and row["mode"] == "sync" and row["scenario"] == "robot":
                out[row["device"]] = float(row["latency_ms"])
    return out


AB_SETTINGS = ["actbudget-182ms", "actbudget-308ms", "actbudget-630ms", "sweep-1500ms-actbudget"]
TABLE = ROOT / "paper" / "tables" / "sim_actbudget.tex"


def same_machine(runs: dict, seed: int = 0) -> dict:
    """Action-budget settings vs. a stock run on the same machine (M5), episode-paired by seed.

    Isolates the effect of stalls on control: every setting has stock's 280-action budget, holds only add time.
    """
    import itertools
    import random

    ref, out = runs.get("stock-replicate"), {}
    if not ref:
        return out
    rng = random.Random(seed)
    for name in AB_SETTINGS:
        run = runs.get(name)
        if not run:
            continue
        d, both, ref_only, ab_only, n, k_ab, k_ref, ratios = [], 0, 0, 0, 0, 0, 0, []
        for t in sorted(run, key=int):
            if t not in ref:
                continue
            pairs = list(zip(ref[t]["episodes"], run[t]["episodes"]))
            for r, e in pairs:
                n += 1
                k_ab += e["success"]
                k_ref += r["success"]
                both += r["success"] and e["success"]
                ref_only += r["success"] and not e["success"]
                ab_only += e["success"] and not r["success"]
                if r["success"] and e["success"]:
                    ratios.append(e["actions"] / r["actions"])
            d.append(sum(e["success"] - r["success"] for r, e in pairs) / len(pairs))
        m = len(d)
        boot = sorted(sum(rng.choice(d) for _ in range(m)) / m for _ in range(10000))
        obs = abs(sum(d))
        p = sum(abs(sum(sg * x for sg, x in zip(signs, d))) >= obs - 1e-12
                for signs in itertools.product((1, -1), repeat=m)) / 2 ** m
        ratios.sort()
        q = statistics.quantiles(ratios, n=10) if len(ratios) > 1 else [float("nan")] * 9
        out[name] = {"latency_ms": LATENCY_MS[name], "hold": hold(LATENCY_MS[name]), "tasks": m, "n": n,
                     "stock": k_ref / n, "action_budget": k_ab / n, "delta": sum(d) / m,
                     "delta_ci95": [boot[250], boot[9749]], "p_signflip": p,
                     "flips_stock_only": ref_only, "flips_stall_only": ab_only,
                     "actions_ratio_median": statistics.median(ratios), "actions_ratio_p10_p90": [q[0], q[8]],
                     "actions_within_10pct": sum(abs(r - 1) <= 0.1 for r in ratios) / len(ratios),
                     "actions_exact": sum(r == 1 for r in ratios) / len(ratios), "n_both_success": both}
    return out


def write_table(sm: dict) -> None:
    rows = []
    for name, v in sm.items():
        lo, hi = v["delta_ci95"]
        rows.append(f"{v['latency_ms']:,.0f} & {v['hold']} & {v['tasks']} & {v['n']} & {100 * v['stock']:.0f}\\% & "
                    f"{100 * v['action_budget']:.0f}\\% & ${100 * v['delta']:+.0f}$ [${100 * lo:+.0f}$, ${100 * hi:+.0f}$] & "
                    f"{v['p_signflip']:.2f} & {v['flips_stock_only']}/{v['flips_stall_only']} & "
                    f"{v['actions_ratio_median']:.2f} [{v['actions_ratio_p10_p90'][0]:.2f}, {v['actions_ratio_p10_p90'][1]:.2f}] \\\\")
    TABLE.write_text("\\begin{tabular}{rrrrrrlrcl}\\toprule\n"
                     "Latency (ms) & Hold & Tasks & $n$ & Stock & Stalled & $\\Delta$ [95\\% CI] & $p$ & Flips & Actions/stock [p10, p90] \\\\\n"
                     "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def main() -> dict:
    export_local()
    runs = parse(DATA.read_text())
    if LOCAL_DATA.exists():
        runs.update(parse(LOCAL_DATA.read_text()))
    res = analyse({k: v for k, v in runs.items() if k != "stock-replicate"})
    res["_noise_floor"] = noise_floor(runs)
    res["_decomposition"] = decompose(runs)
    res["_e3_deadline_correction"] = deadline_correction(runs["stock"], {**e3_latencies(), "t4-measured-fp32": 632})
    res["_same_machine_action_budget"] = same_machine(runs)
    write_table(res["_same_machine_action_budget"])
    OUT.write_text(json.dumps(res, indent=2))
    for name, v in res["_same_machine_action_budget"].items():
        print(f"  same-machine {name:24s} n={v['n']:3d} stock {v['stock']:.2f} stalled {v['action_budget']:.2f} "
              f"delta {v['delta']:+.3f} {[round(x, 3) for x in v['delta_ci95']]} p={v['p_signflip']:.3f} "
              f"flips {v['flips_stock_only']}/{v['flips_stall_only']} ratio {v['actions_ratio_median']:.3f} "
              f"within10 {v['actions_within_10pct']:.2f} exact {v['actions_exact']:.2f}")
    print("stock successful episode lengths:", res["_stock_success_steps"])
    print("noise floor:", res["_noise_floor"])
    for ms, v in res["_decomposition"].items():
        print(f"  decomp {ms:5d} ms h={v['hold']:2d} n={v['n']:3d} stock {v['stock']:.2f} act-budget {v['action_budget']:.2f} "
              f"deadline obs {v['deadline_observed']:.2f} pred-from-AB {v['deadline_pred_from_action_budget']:.2f} "
              f"agree {v['episode_agreement']:.2f} | control loss {v['control_loss']:+.2f} truncation loss {v['truncation_loss']:+.2f}")
    for d, v in res["_e3_deadline_correction"].items():
        print(f"  E3 {d:24s} {v['latency_ms']:6.0f} ms  s_l {v['s_l']:.2f}  s0/s_l {v['s0_over_sl']:.2f}")
    for name, r in res.items():
        if name.startswith("_"):
            continue
        print(f"{name:26s} {r['budget']:8s} {r['latency_ms']:6.0f} ms h={r['hold']:2d} n={r['n']:3d} "
              f"stock {r['stock']:.2f} observed {r['observed']:.2f} predicted {r['predicted']:.2f} "
              f"episode agreement {r['episode_agreement']:.2f}  actions/stock {r['actions_ratio_median'] or float('nan'):.3f} (n={r['n_both_success']}) "
              f"p10-p90 {r['actions_ratio_p10_p90']} range {r['actions_ratio_range']} within10% {r['actions_within_10pct']}")
    return res


if __name__ == "__main__":
    main()
