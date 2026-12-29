#!/usr/bin/env python
"""Heuristic failure-mode labels for failed episodes of instrumented runs.

    python analysis/failure_modes.py outputs/controls_seed*_n50/baseline --out reports/baseline
    python analysis/failure_modes.py outputs/controls_seed*_n50/{mid3,mid6,mid10,in,out,reset10,noise,noise06,noise10,stop,noise_vel,noise_late} --out reports/controls

Labels are computed from logged trajectories and are NOT mutually exclusive.
All criteria are deliberately simple so they can be checked against videos:

* stall          end-effector path length over the last 150 steps < 0.15 m
* regression     a sub-goal that became true is false again at the end
* carried_not_placed
                 an object of an unfinished sub-goal was lifted > 5 cm at some
                 point after the first sub-goal, but the sub-goal is still false
* repeated_grasp >= 5 gripper close commands after the first sub-goal
* no_subgoal     the episode never completed any sub-goal
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_controls import load, seed_of

STALL_WINDOW, STALL_PATH_M = 150, 0.15
LIFT_M = 0.05
REPEATED_CLOSES = 5


def label(run: Path, r: dict) -> dict:
    e = np.load(run / r["episode_file"])
    P, eef, act, O = e["predicates"], e["eef_pos"], e["actions"], e["obj_pose"]
    objs = list(e["tracked_objects"])
    init = np.array(r["initially_true"] or [False] * P.shape[1])
    reached = [j for j in range(P.shape[1]) if P[:, j].any() and not init[j]]
    t1 = min(int(np.flatnonzero(P[:, j])[0]) for j in reached) if reached else None
    seg = slice(t1 if t1 is not None else 0, None)

    last = eef[-STALL_WINDOW:]
    path = float(np.sum(np.linalg.norm(np.diff(last, axis=0), axis=1)))
    g = act[seg, -1]
    closes = int(np.sum((g[1:] > 0) & (g[:-1] <= 0)))
    regression = any(P[:, j].any() and not P[-1, j] and not init[j] for j in range(P.shape[1]))
    carried = False
    if t1 is not None and O.size:
        for j, name in enumerate(r["predicates"]):
            if P[-1, j]:
                continue
            for k, o in enumerate(objs):
                if f" {o} " in f" {name.strip('()')} ":
                    z = O[seg, k, 2]
                    if z.size and z.max() - z[0] > LIFT_M:
                        carried = True
    return {
        "condition": run.name, "seed": seed_of(run), "task_id": r["task_id"], "init_state_id": r["init_state_id"],
        "first_subgoal_step": t1, "eef_path_last150_m": round(path, 3), "closes_after_first": closes,
        "stall": path < STALL_PATH_M, "regression": regression, "carried_not_placed": carried,
        "repeated_grasp": closes >= REPEATED_CLOSES, "no_subgoal": t1 is None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("reports/baseline"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in args.runs:
        used = load(run).set_index(["task_id", "init_state_id"])["used"]  # same exclusions as analyze_controls.py
        for r in map(json.loads, (run / "summary.jsonl").read_text().splitlines()):
            if not r["success"] and (run.name == "baseline" or used[(r["task_id"], r["init_state_id"])]):
                rows.append(label(run, r))
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "failure_modes.csv", index=False)
    flags = ["stall", "regression", "carried_not_placed", "repeated_grasp", "no_subgoal"]
    df["other"] = ~df[flags].any(axis=1)
    table = df.groupby("condition")[flags + ["other"]].sum()
    table.insert(0, "failed", df.groupby("condition").size())
    print(table.to_string())
    print("\nper task")
    print(df.groupby("task_id")[flags + ["other"]].sum().to_string())


if __name__ == "__main__":
    main()
