#!/usr/bin/env python
"""How far does each undisturbed episode get?

    python analysis/analyze_stages.py outputs/controls_seed*_n50/baseline --out reports/baseline

Give one folder per seed. Writes into --out:

    episodes.csv            one row per episode
    per_task.csv            success and stage outcome per task, all seeds together
    per_run.csv             overall numbers per seed and for all seeds
    fig_stage_outcome.png   share of episodes with no, some or all sub-goals reached

Confidence intervals resample initial states when there are several seeds, because seeds
share the 50 initial states of each task (see analyze_controls.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_controls import KEY, rate_ci, seed_of

# Ordinal ramp (one hue, light -> dark) for "how far did the episode get".
STAGE_COLORS = {"none": "#9ec5f4", "partial": "#3987e5", "complete": "#184f95"}
STAGE_LABELS = {"none": "No sub-goal reached", "partial": "Some sub-goals reached", "complete": "Task completed"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#1f1f1e", "#5f5e5a", "#e4e3df"


def load(run: Path) -> pd.DataFrame:
    rows = []
    for line in (run / "summary.jsonl").read_text().splitlines():
        r = json.loads(line)
        init = r["initially_true"] or [False] * len(r["predicates"])
        first = [f for f, i in zip(r["first_true_step"], init) if f is not None and not i]
        rows.append({
            "seed": seed_of(run), "task_id": r["task_id"], "task": r["task_description"],
            "init_state_id": r["init_state_id"], "success": bool(r["success"]),
            "n_steps": r["n_steps"], "success_step": r["success_step"],
            "n_subgoals": sum(not i for i in init), "n_reached": len(first),
            "first_subgoal_step": min(first) if first else None,
            "stage": "complete" if r["success"] else "partial" if first else "none",
        })
    return pd.DataFrame(rows)


def rate_row(d: pd.DataFrame) -> dict:
    lo, hi = rate_ci(d)
    return {"n": len(d), "successes": int(d["success"].sum()), "success_rate": d["success"].mean(),
            "ci_lo": lo, "ci_hi": hi, "failed_before_first": int((d["stage"] == "none").sum()),
            "failed_after_first": int((d["stage"] == "partial").sum())}


def fig_stage_outcome(df: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    share = pd.crosstab(df["task_id"], df["stage"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    x, bottom = np.arange(len(share)), np.zeros(len(share))
    for key, color in STAGE_COLORS.items():
        v = share[key].to_numpy() if key in share else np.zeros(len(share))
        ax.bar(x, v, bottom=bottom, width=0.6, color=color, edgecolor="white", linewidth=2, label=STAGE_LABELS[key])
        bottom += v
    ax.set_xticks(x, [f"T{t}" for t in share.index])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of episodes (%)", color=TEXT_PRIMARY, fontsize=9)
    ax.set_title(f"How far each episode got, no disturbance ({len(df) // len(share)} episodes per task)",
                 color=TEXT_PRIMARY, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12), labelcolor=TEXT_SECONDARY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "fig_stage_outcome.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/baseline"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([load(r) for r in args.runs], ignore_index=True)
    if df.duplicated(KEY).any():
        raise SystemExit("the same episode appears twice")
    df.drop(columns="task").to_csv(args.out / "episodes.csv", index=False)

    tasks = pd.DataFrame([{"task_id": t, "task": g["task"].iloc[0], **rate_row(g),
                           "median_success_step": g.loc[g["success"], "success_step"].median()}
                          for t, g in df.groupby("task_id")])
    runs = pd.DataFrame([{"seed": s, **rate_row(g)} for s, g in df.groupby("seed")] + [{"seed": "all", **rate_row(df)}])
    tasks.to_csv(args.out / "per_task.csv", index=False)
    runs.to_csv(args.out / "per_run.csv", index=False)
    fig_stage_outcome(df, args.out)
    print(runs.round(3).to_string(index=False), "\n")
    print(tasks.drop(columns="task").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
