"""Offline tests of the control conditions (no LeRobot, LIBERO or GPU needed)."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

import test_instrument as fake  # noqa: E402

REGION = (0.475, -0.025, 0.525, 0.025)  # 5 x 5 cm around obj_b


def _run(tmp_path, episodes=2, **cfg):
    class Env(fake.FakeLiberoEnv):  # fresh class, so that patches do not pile up
        def reset(self, seed=None, **kwargs):
            out = super().reset(seed=seed, **kwargs)
            self._env.env.parsed_problem.update(
                regions={"table_obj_b_region": {"ranges": [REGION]}},
                initial_state=[["on", "obj_b", "table_obj_b_region"]],
            )
            self._env.env.sim.data.qpos[16:18] = [0.49, 0.01]
            self._env.env.sim.data.qvel[:7] = 1.0
            return out

    fake._install_fake_lerobot()
    sys.modules["lerobot.envs.libero"].LiberoEnv = Env
    import vlalh.instrument as ins

    importlib.reload(ins)
    ins.patch_libero(ins.InstrumentConfig(log_dir=tmp_path, perturb_delay=2, perturb_seed=1, **cfg))
    env, vel = Env(), []
    for _ in range(episodes):
        env.reset(seed=0)
        for _ in range(40):
            _, _, term, _, _ = env.step(np.zeros(7, np.float32))
            if env._vla_record.perturbed:
                vel.append(env._env.env.sim.data.qvel[:7].copy())
            if term:
                break
    env.close()
    return [json.loads(line) for line in (tmp_path / "summary.jsonl").read_text().splitlines()], vel


def test_in_and_out_are_matched_in_distance(tmp_path):
    from analyze_controls import distance_outside

    inside = _run(tmp_path / "in", perturb_mode="object_in")[0][0]
    outside = _run(tmp_path / "out", perturb_mode="object_out")[0][0]
    assert inside["perturb_kind"] == "object_shift_in" and outside["perturb_kind"] == "object_shift_out"
    np.testing.assert_allclose(inside["perturb_vector"], [-v for v in outside["perturb_vector"]], atol=1e-9)
    assert distance_outside(inside["perturb_to"], inside["perturb_region"]) == 0
    assert distance_outside(outside["perturb_to"], outside["perturb_region"]) > 0.005
    assert inside["perturb_step"] == outside["perturb_step"] == 9


def test_reset_shift_uses_the_same_vector_as_the_mid_episode_shift(tmp_path):
    mid = _run(tmp_path / "mid", perturb_mode="object", perturb_mag=0.1)[0]
    res = _run(tmp_path / "res", perturb_mode="object", perturb_mag=0.1, perturb_timing="reset")[0]
    for a, b in zip(mid, res):
        np.testing.assert_allclose(a["perturb_vector"], b["perturb_vector"])
        assert a["perturb_target"] == b["perturb_target"] == "obj_b"
        assert (a["perturb_step"], b["perturb_step"]) == (9, 0)


@pytest.mark.parametrize("cfg,moves,stops,kind", [
    ({"perturb_mode": "robot", "perturb_mag": 0.03}, True, True, "joint_noise"),
    ({"perturb_mode": "robot", "perturb_mag": 0.03, "perturb_keep_vel": True}, True, False, "joint_noise"),
    ({"perturb_mode": "robot_stop"}, False, True, "joint_stop"),
])
def test_arm_conditions(tmp_path, cfg, moves, stops, kind):
    rows, vel = _run(tmp_path, **cfg)
    assert rows[0]["perturb_kind"] == kind
    assert bool(np.any(rows[0]["perturb_vector"])) is moves
    assert bool(np.all(vel[0] == 0)) is stops


def test_statistics():
    import analyze_controls as ac

    assert ac.mcnemar_exact(0, 0) == 1.0
    assert ac.mcnemar_exact(5, 0) == pytest.approx(2 / 32)
    assert ac.mcnemar_exact(8, 2) == pytest.approx(2 * (1 + 10 + 45) / 1024)
    assert ac.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def _write_condition(root, name, tasks, rate, rng, seed=0):
    run = root / name
    (run / "episodes").mkdir(parents=True)
    (run / "instrument_config.json").write_text(json.dumps({"perturb_seed": seed}))
    kind = None if name == "baseline" else "object_shift_xy" if tasks[0] == 0 else "joint_noise"
    with open(run / "summary.jsonl", "w") as f:
        for t in tasks:
            for i in range(50):
                ep = f"episodes/task{t:02d}_init{i:03d}.npz"
                np.savez(run / ep, obj_pose=np.zeros((20, 1, 7), np.float32))
                f.write(json.dumps({
                    "task_id": t, "init_state_id": i, "success": bool(rng.random() < rate), "n_steps": 20,
                    "predicates": ["a", "b"], "initially_true": [False, False], "first_true_step": [5, None],
                    "perturb_kind": kind, "perturb_step": 10 if kind else None, "perturb_target": "x",
                    "perturb_timing": "after_first", "episode_file": ep}) + "\n")


def test_analysis_recovers_planted_effects(tmp_path, monkeypatch):
    import analyze_controls as ac
    import pandas as pd

    rng = np.random.default_rng(0)
    for name, rate in {"baseline": 0.93, "in": 0.93, "out": 0.70}.items():
        _write_condition(tmp_path / "runs", name, ac.OBJECT_TASKS, rate, rng)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "runs"), "--out", str(tmp_path / "rep")])
    ac.main()
    c = pd.read_csv(tmp_path / "rep" / "comparisons.csv").set_index(["a", "b"])
    assert c.loc[("in", "out"), "p_holm"] < 0.001 and c.loc[("in", "out"), "ci_lo"] > 0.1
    assert c.loc[("baseline", "in"), "ci_lo"] < 0.02
    assert c.loc[("in", "out"), "n_pairs"] == 350


def test_collision_is_detected(tmp_path):
    import analyze_controls as ac

    (tmp_path / "episodes").mkdir()
    for push, expected in ((0.0, False), (0.05, True)):
        pose = np.zeros((20, 2, 7), np.float32)
        pose[11:, 1, 0] = 0.1
        pose[12:, 1, 0] += push
        np.savez(tmp_path / "episodes/a.npz", obj_pose=pose, tracked_objects=np.array(["x", "y"]))
        r = {"perturb_to": [0.1, 0.0], "perturb_target": "y", "perturb_step": 10,
             "perturb_timing": "after_first", "episode_file": "episodes/a.npz"}
        assert ac.is_collided(tmp_path, r) is expected


def _analyse(tmp_path, monkeypatch, seeds, rates):
    import analyze_controls as ac
    import pandas as pd

    roots = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        roots.append(str(tmp_path / f"s{seed}"))
        for name, rate in rates.items():
            _write_condition(tmp_path / f"s{seed}", name, ac.OBJECT_TASKS, rate, rng, seed)
    monkeypatch.setattr(sys, "argv", ["x", *roots, "--out", str(tmp_path / "rep")])
    ac.main()
    return pd.read_csv(tmp_path / "rep" / "comparisons.csv").set_index(["a", "b"])


def test_several_seeds_are_paired_within_seed(tmp_path, monkeypatch):
    c = _analyse(tmp_path, monkeypatch, [1, 2, 3], {"baseline": 0.93, "in": 0.93, "out": 0.80})
    assert c.loc[("in", "out"), "n_pairs"] == 1050
    assert c.loc[("in", "out"), "p_holm"] < 0.001 and c.loc[("in", "out"), "ci_lo"] > 0.05
    assert c.loc[("baseline", "in"), "ci_lo"] < 0 < c.loc[("baseline", "in"), "ci_hi"]


def test_repeating_the_same_outcomes_adds_no_evidence():
    import analyze_controls as ac
    import pandas as pd

    rng = np.random.default_rng(0)
    one = pd.DataFrame({"task_id": np.repeat([0, 1], 50), "init_state_id": np.tile(np.arange(50), 2),
                        "diff": rng.choice([-1, 0, 1], 100, p=[0.1, 0.7, 0.2])})
    three = pd.concat([one] * 3)
    assert ac.cluster_ci(three, "diff") == pytest.approx(ac.cluster_ci(one, "diff"))
    assert ac.sign_flip_p(three, "diff") == pytest.approx(ac.sign_flip_p(one, "diff"))
    n10, n01 = int((one["diff"] == 1).sum()), int((one["diff"] == -1).sum())
    assert ac.sign_flip_p(one, "diff") == pytest.approx(ac.mcnemar_exact(n10, n01), abs=0.01)


def test_run_folder_cannot_mix_setups(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from record_environment import check

    f = tmp_path / "environment.json"
    check(f, {"gpu": "A"})
    check(f, {"gpu": "A"})
    with pytest.raises(SystemExit):
        check(f, {"gpu": "B"})


def test_rate_ci_counts_initial_states_not_episodes():
    import pandas as pd
    from analyze_controls import rate_ci, wilson

    df = pd.DataFrame([{"seed": s, "task_id": 0, "init_state_id": i, "success": True}
                       for s in (1, 2, 3) for i in range(10)])
    assert rate_ci(df[df["seed"] == 1]) == wilson(10, 10)
    assert rate_ci(df) == wilson(10, 10)  # three seeds of the same states add no independent evidence
    df.loc[df["init_state_id"] < 5, "success"] = False
    lo, hi = rate_ci(df)
    assert lo < 0.3 and hi > 0.7
