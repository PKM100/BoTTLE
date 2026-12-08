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
OUT = ROOT / "experiments" / "results" / "sim_truncation.json"
H, FPS, BUDGET, ROBOSUITE_CAP = 10, 20, 280, 1000
LATENCY_MS = {"stock": 0, "pred-rtx-4090": 182, "pred-jetson-agx-thor": 308, "sweep-1500ms": 1500,
              "sweep-1500ms-actbudget": 1500, "emulate-630ms-actbudget": 630}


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
        out[name] = {"actions_ratio_median": statistics.median(d) if d else None, "n_both_success": len(d),
                     "latency_ms": lat, "hold": h, "budget": "actions" if action_budget else "deadline",
                     "n": n, "stock": stock_k / n if n else None, "observed": obs / n if n else None,
                     "predicted": pred / n if n else None, "episode_agreement": agree / n if n else None,
                     "per_task_pred_obs": per_task}
    succ = sorted(e["steps"] for t in stock.values() for e in t["episodes"] if e["success"])
    out["_stock_success_steps"] = {"n": len(succ), "min": succ[0], "median": succ[len(succ) // 2], "max": succ[-1]} \
        if succ else None
    return out


def main() -> dict:
    res = analyse(parse(DATA.read_text()))
    OUT.write_text(json.dumps(res, indent=2))
    print("stock successful episode lengths:", res.pop("_stock_success_steps"))
    for name, r in res.items():
        print(f"{name:26s} {r['budget']:8s} {r['latency_ms']:6.0f} ms h={r['hold']:2d} n={r['n']:3d} "
              f"stock {r['stock']:.2f} observed {r['observed']:.2f} predicted {r['predicted']:.2f} "
              f"episode agreement {r['episode_agreement']:.2f}  actions/stock {r['actions_ratio_median'] or float('nan'):.3f} (n={r['n_both_success']})")
    return res


if __name__ == "__main__":
    main()
