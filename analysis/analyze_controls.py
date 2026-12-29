#!/usr/bin/env python
"""Compare the control conditions written by scripts/run_controls.sh.

    python analysis/analyze_controls.py outputs/controls_seed1000_n50 [more seeds ...] --out reports/controls

Every comparison is paired: the same task, initial state and seed under two conditions.
Only episodes that reached the first sub-goal (and, for mid-episode conditions,
were actually perturbed) are used. Episodes in which the physics became unstable
after an object shift (an object moves more than 15 cm in one step) are excluded, and so are
episodes in which the shifted object landed in another object and was pushed away.
p-values are Holm-corrected over all comparisons.

Seeds share the 50 initial states of each task, so episodes from different seeds are
not independent. With several seeds, confidence intervals resample initial states (all
seeds of a state together) and p-values flip the sign of whole initial states. With one
seed these are Wilson intervals and exact McNemar tests.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

JUMP_THRESHOLD_M = 0.15
COLLISION_THRESHOLD_M = 0.01  # the object leaves its new place within 4 steps (0.2 s)
OBJECT_TASKS = [0, 1, 2, 4, 6, 7, 8]
ARM_TASKS = [3, 9]
CONDITIONS = ["baseline", "mid3", "mid6", "mid10", "in", "out", "reset10",
              "noise", "noise06", "noise10", "stop", "noise_vel", "noise_late"]
KEY = ["seed", "task_id", "init_state_id"]
# (a, b, tasks, question); the difference is success(a) - success(b)
COMPARISONS = [
    ("in", "out", OBJECT_TASKS, "same distance: familiar vs unfamiliar position"),
    ("baseline", "in", OBJECT_TASKS, "cost of the interruption alone (position familiar)"),
    ("baseline", "reset10", OBJECT_TASKS, "cost of the unfamiliar position alone (no interruption)"),
    ("reset10", "mid10", OBJECT_TASKS, "same 10 cm shift: at reset vs mid-episode"),
    ("baseline", "stop", ARM_TASKS, "cost of the sudden stop alone"),
    ("stop", "noise", ARM_TASKS, "cost of the 0.03 rad offset on top of the stop"),
    ("baseline", "noise_vel", ARM_TASKS, "cost of the 0.03 rad offset without the stop"),
    ("noise_late", "noise", ARM_TASKS, "same offset: 30 steps later vs right after the sub-goal"),
]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(n10: int, n01: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = n10 + n01
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(n10, n01) + 1)) / 2**n
    return min(1.0, 2 * tail)


def cluster_sums(df: pd.DataFrame, col: str) -> list[np.ndarray]:
    """Per task: one row (sum of col, number of episodes) per initial state."""
    g = df.groupby(["task_id", "init_state_id"])[col].agg(["sum", "size"]).astype(float)
    return [d.to_numpy() for _, d in g.groupby(level="task_id")]


def cluster_ci(df: pd.DataFrame, col: str, n_boot: int = 5000) -> tuple[float, float]:
    """95% bootstrap interval of the mean of col, resampling initial states within each task."""
    rng, total = np.random.default_rng(0), np.zeros((n_boot, 2))
    for c in cluster_sums(df, col):
        total += c[rng.integers(len(c), size=(n_boot, len(c)))].sum(axis=1)
    lo, hi = np.percentile(total[:, 0] / total[:, 1], [2.5, 97.5])
    return float(lo), float(hi)


def rate_ci(df: pd.DataFrame, col: str = "success") -> tuple[float, float]:
    """95% interval of a success rate: Wilson for one seed, resampled initial states for several."""
    k, n = int(df[col].sum()), len(df)
    if n == 0 or df["seed"].nunique() == 1:
        return wilson(k, n)
    if k in (0, n):  # the bootstrap has no spread here; count initial states instead of episodes
        states = len(df.groupby(["task_id", "init_state_id"]))
        return wilson(states if k else 0, states)
    return cluster_ci(df, col)


def sign_flip_p(df: pd.DataFrame, col: str, n_perm: int = 100_000) -> float:
    """Two-sided p-value: under no effect, the sign of each initial state's summed difference is random."""
    d = np.concatenate([c[:, 0] for c in cluster_sums(df, col)])
    d = d[d != 0]
    if not d.size:
        return 1.0
    rng, hits = np.random.default_rng(0), 0
    for _ in range(n_perm // 10_000):
        hits += int((np.abs(rng.choice([-1.0, 1.0], size=(10_000, d.size)) @ d) >= abs(d.sum()) - 1e-9).sum())
    return (hits + 1) / (n_perm // 10_000 * 10_000 + 1)


def holm(p: list[float]) -> list[float]:
    order, out, running = np.argsort(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def distance_outside(xy: list[float], region: list[float]) -> float:
    x0, y0, x1, y1 = region
    return math.hypot(max(x0 - xy[0], 0, xy[0] - x1), max(y0 - xy[1], 0, xy[1] - y1))


def is_unstable(run: Path, r: dict) -> bool:
    if not str(r.get("perturb_kind")).startswith("object_shift"):
        return False
    pos = np.load(run / r["episode_file"])["obj_pose"][:, :, :3]
    if not np.isfinite(pos).all():
        return True
    step = np.linalg.norm(np.diff(pos, axis=0), axis=2)
    ps = r["perturb_step"]
    if r.get("perturb_timing") != "reset":  # at reset the shift happens before the first logged step
        step[max(ps - 1, 0) : ps + 1] = 0.0  # the teleport itself is not a jump
    after = step[max(ps - 1, 0) :]
    return bool(after.size and after.max() > JUMP_THRESHOLD_M)


def is_collided(run: Path, r: dict) -> bool:
    if not r.get("perturb_to"):
        return False
    ep = np.load(run / r["episode_file"])
    k = [str(n) for n in ep["tracked_objects"]].index(r["perturb_target"])
    start = 0 if r.get("perturb_timing") == "reset" else r["perturb_step"] + 1
    xy = ep["obj_pose"][start : start + 4, k, :2]
    return bool(xy.size and np.linalg.norm(xy - np.array(r["perturb_to"]), axis=1).max() > COLLISION_THRESHOLD_M)


def seed_of(run: Path) -> int:
    f = run / "instrument_config.json"
    return int(json.loads(f.read_text()).get("perturb_seed", 0)) if f.exists() else 0


def load(run: Path) -> pd.DataFrame:
    rows, seed = [], seed_of(run)
    for line in (run / "summary.jsonl").read_text().splitlines():
        r = json.loads(line)
        init = r["initially_true"] or [False] * len(r["predicates"])
        region, to = r.get("perturb_region"), r.get("perturb_to")
        src = r.get("perturb_from")
        rows.append({
            "condition": run.name,
            "seed": seed,
            "task_id": r["task_id"],
            "init_state_id": r["init_state_id"],
            "success": bool(r["success"]),
            "n_steps": r["n_steps"],
            "reached_first": any(f is not None and not i for f, i in zip(r["first_true_step"], init)),
            "perturb_kind": r["perturb_kind"],
            "perturb_step": r["perturb_step"],
            "perturb_target": r["perturb_target"],
            "shift_m": math.dist(src, to) if src and to else np.nan,
            "outside_m": distance_outside(to, region) if region and to else np.nan,
            "unstable": is_unstable(run, r),
            "collided": is_collided(run, r),
        })
    df = pd.DataFrame(rows)
    if df.duplicated(["task_id", "init_state_id"]).any():
        raise SystemExit(f"{run}: the same episode was logged twice")
    skipped = df["perturb_kind"].isna() | df["perturb_kind"].astype(str).str.startswith("skipped")
    df["used"] = df["reached_first"] & ~df["unstable"] & ~df["collided"] & ((run.name == "baseline") | ~skipped)
    return df


def compare(eps: pd.DataFrame, a: str, b: str, tasks: list[int], n_boot: int = 5000) -> dict | None:
    use = eps[eps["used"] & eps["task_id"].isin(tasks)]
    m = use[use["condition"] == a].merge(use[use["condition"] == b], on=KEY, suffixes=("_a", "_b"))
    if m.empty:
        return None
    sa, sb = m["success_a"].to_numpy(float), m["success_b"].to_numpy(float)
    m["diff"] = diff = sa - sb
    lo, hi = cluster_ci(m, "diff", n_boot)
    n10, n01 = int(((sa == 1) & (sb == 0)).sum()), int(((sa == 0) & (sb == 1)).sum())
    return {"a": a, "b": b, "n_pairs": len(m), "success_a": sa.mean(), "success_b": sb.mean(),
            "diff": diff.mean(), "ci_lo": lo, "ci_hi": hi, "only_a": n10, "only_b": n01,
            "p": mcnemar_exact(n10, n01) if m["seed"].nunique() == 1 else sign_flip_p(m, "diff")}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", type=Path, nargs="+", help="one folder per seed")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    done = [{c for c in CONDITIONS if (root / c / "summary.jsonl").exists()} for root in args.roots]
    found = [c for c in CONDITIONS if all(c in d for d in done)]
    if not found:
        raise SystemExit(f"no condition is finished in all of {[str(r) for r in args.roots]}")
    if partial := sorted(set().union(*done) - set(found)):
        print(f"WARNING: left out, not finished for every seed: {partial}\n")
    eps = pd.concat([load(root / c) for root in args.roots for c in found], ignore_index=True)
    if eps.duplicated(["condition", *KEY]).any():
        raise SystemExit("two folders contain the same seed")
    seeds = sorted(eps["seed"].unique().tolist())
    eps.to_csv(args.out / "episodes.csv", index=False)

    rates = []
    for c in found:
        for label, tasks in (("object", OBJECT_TASKS), ("arm", ARM_TASKS)):
            d = eps[(eps["condition"] == c) & eps["task_id"].isin(tasks)]
            if d.empty:
                continue
            u = d[d["used"]]
            k, n = int(u["success"].sum()), len(u)
            lo, hi = rate_ci(u)
            rates.append({"condition": c, "tasks": label, "episodes": len(d), "used": n, "successes": k,
                          "rate": k / n if n else np.nan, "ci_lo": lo, "ci_hi": hi,
                          "n_excluded": int((d["unstable"] | d["collided"]).sum()),
                          "all_episodes_rate": d["success"].mean(), "unstable": int(d["unstable"].sum()),
                          "collided": int(d["collided"].sum()),
                          "shift_cm": 100 * u["shift_m"].mean(), "outside_cm": 100 * u["outside_m"].mean()})
    rates = pd.DataFrame(rates)
    rates.to_csv(args.out / "rates.csv", index=False)

    comps = []
    for a, b, tasks, question in COMPARISONS:
        if a in found and b in found and (c := compare(eps, a, b, tasks)):
            comps.append({**c, "question": question})
    comps = pd.DataFrame(comps)
    if not comps.empty:
        comps["p_holm"] = holm(comps["p"].tolist())
    comps.to_csv(args.out / "comparisons.csv", index=False)

    per_task = (eps[eps["used"]].groupby(["condition", "task_id"])["success"].agg(["sum", "size"])
                .apply(lambda r: f"{r['sum']}/{r['size']}", axis=1).unstack("task_id")
                .reindex(found).fillna("-"))
    per_task.columns = [f"T{t}" for t in per_task.columns]
    per_task.to_csv(args.out / "per_task.csv")

    md = ["# Control experiments", "", f"Seeds: {', '.join(map(str, seeds))}", "", "## Success rates", "",
          "| Condition | Tasks | Success | 95% CI | n used / run | Unstable or collided | Mean shift | Mean distance outside region |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rates.itertuples():
        cm = lambda v: "-" if np.isnan(v) else f"{v:.1f} cm"  # noqa: E731
        md.append(f"| {r.condition} | {r.tasks} | {pct(r.rate)} | {pct(r.ci_lo)} to {pct(r.ci_hi)} | "
                  f"{r.used} / {r.episodes} | {r.n_excluded} | {cm(r.shift_cm)} | {cm(r.outside_cm)} |")
    md += ["", "## Paired comparisons", "",
           "| Question | A | B | Pairs | Difference A - B (95% CI) | p (Holm) |", "|---|---|---|---|---|---|"]
    for c in comps.itertuples():
        md.append(f"| {c.question} | {c.a} {pct(c.success_a)} | {c.b} {pct(c.success_b)} | {c.n_pairs} | "
                  f"{100 * c.diff:+.1f} points ({100 * c.ci_lo:+.1f} to {100 * c.ci_hi:+.1f}) | {c.p_holm:.2g} |")
    if len(seeds) > 1:
        md += ["", "## Per seed", "", "| Condition | Tasks | " + " | ".join(map(str, seeds)) + " |",
               "|---" * (len(seeds) + 2) + "|"]
        for r in rates.itertuples():
            d = eps[(eps["condition"] == r.condition) & eps["used"]
                    & eps["task_id"].isin(OBJECT_TASKS if r.tasks == "object" else ARM_TASKS)]
            by_seed = d.groupby("seed")["success"].mean()
            md.append(f"| {r.condition} | {r.tasks} | " + " | ".join(pct(by_seed[s]) for s in seeds) + " |")
    md += ["", "## Per task (successes / used episodes)", "",
           "| Condition | " + " | ".join(per_task.columns) + " |", "|---" * (len(per_task.columns) + 1) + "|"]
    md += [f"| {i} | " + " | ".join(row) + " |" for i, row in zip(per_task.index, per_task.to_numpy())]
    (args.out / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
