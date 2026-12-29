# Technical report: stage-level failure analysis and world-model failure prediction for π0.5 on LIBERO-10

← [Overview](../README.md)

## Abstract

Released VLA checkpoints are close to saturation on LIBERO (LeRobot reports
96% for π0.5 on LIBERO-10), so an aggregate success rate says little about
long-horizon robustness. I instrument the LIBERO environment to log every
BDDL sub-goal at every step and evaluate π0.5 on LIBERO-10 without disturbance
and under 12 disturbance conditions (3 seeds, 50 initial states per task, 9,600
episodes). **46 of 55 undisturbed failures occur after the first sub-goal.**
Moving the next target object by 10 cm after the first sub-goal lowers success
from 96.2% to 64.6%. Control conditions show that **the interruption itself costs
little** (+1.2 points, CI −0.8 to +3.1): what matters is whether the object leaves its
initial placement region (12.1 points at equal distance), and the same 10 cm shift
does the same damage before the first action. For the arm, a joint offset of
0.03 rad costs about 32 points and a sudden stop none. A small action-conditioned
dynamics model, trained only on successful undisturbed episodes, predicts failure
2 s after an arm offset with AUROC 0.85 (stall heuristic 0.74), but after an object
shift only with 0.66 (stall heuristic 0.61). All results are from simulation, and the
monitor uses privileged state.

## 1. Research questions

| | Question | Section |
|---|---|---|
| RQ1 | Where in a multi-step task does π0.5 fail? | [4.1](#41-rq1-where-do-failures-happen) |
| RQ2 | How does success depend on the size of a disturbance after the first sub-goal? | [4.2](#42-rq2-how-large-must-a-disturbance-be) |
| RQ3 | Which part of the disturbance causes the failures? | [4.3](#43-rq3-what-causes-the-failures) |
| RQ4 | Can a world model's prediction error tell early that an episode will fail? | [4.4](#44-rq4-early-failure-prediction-with-a-world-model) |

## 2. Setup

| Item | Value |
|---|---|
| Policy | `lerobot/pi05_libero_finetuned` (π0.5 fine-tuned on LIBERO), executing 10 actions per predicted chunk |
| Benchmark | LIBERO-10 (Long), 10 tasks, LeRobot's fixed initial states, max 520 control steps at 20 Hz |
| Episodes | 50 initial states per task and condition, seeds 1000, 2000 and 3000: 3,200 per seed, 9,600 in total |
| Hardware and software | one machine for all episodes (RTX 5080, WSL2), LeRobot 0.6.1, versions pinned in `requirements-controls.txt` |
| Success | LIBERO's own check: all goal predicates true at the same step |

**Tasks and sub-goals** (from the BDDL goal of each task; "at reset" = already
true at the start and therefore not counted as a completed sub-goal):

| ID | Instruction | Sub-goals |
|---|---|---|
| T0 | put both the alphabet soup and the tomato sauce in the basket | soup in basket · sauce in basket |
| T1 | put both the cream cheese box and the butter in the basket | cheese in basket · butter in basket |
| T2 | turn on the stove and put the moka pot on it | stove on · pot on stove |
| T3 | put the black bowl in the bottom drawer of the cabinet and close it | bowl in drawer · drawer closed |
| T4 | put the white mug on the left plate and the yellow-white mug on the right plate | mug 1 on plate 1 · mug 2 on plate 2 |
| T5 | pick up the book and place it in the back compartment of the caddy | book in caddy (single sub-goal) |
| T6 | put the white mug on the plate and the chocolate pudding to the right of the plate | mug on plate · pudding right of plate |
| T7 | put both the alphabet soup and the cream cheese box in the basket | soup in basket · cheese in basket |
| T8 | put both moka pots on the stove | pot 1 on stove · pot 2 on stove · (stove on: true at reset) |
| T9 | put the yellow and white mug in the microwave and close it | mug in microwave · door closed |

## 3. Method

### 3.1 Sub-goal logging

`vlalh/instrument.py` wraps LeRobot's `LiberoEnv` (`reset`, `step`, `close`)
so that the unmodified `lerobot-eval` loop can be used. At every step it
evaluates each goal predicate with LIBERO's own `_eval_predicate` and records
the end-effector pose, gripper and joint positions, the poses of all movable
goal objects, and the executed action. *First sub-goal* = the first step at
which a predicate that was false at reset becomes true.

### 3.2 Disturbances

Unless noted, the disturbance is applied directly in the MuJoCo state five steps
after the first sub-goal is completed (and only if the task is not yet finished).
Object conditions use the tasks whose next sub-goal involves a movable object
(T0 T1 T2 T4 T6 T7 T8), arm conditions those whose next sub-goal is closing a door
or drawer (T3 T9). T5 has a single sub-goal and is never disturbed.

| Condition | What happens | Purpose |
|---|---|---|
| `baseline` | nothing (all 10 tasks) | reference |
| `mid3` `mid6` `mid10` | next object moved 3, 6 or 10 cm in a random horizontal direction | size of the shift |
| `in` | next object moved to the far corner of its LIBERO initial placement region | interruption, usual position |
| `out` | moved equally far in the opposite direction, out of the region | interruption, unusual position |
| `reset10` | the 10 cm shift, but before the first action | unusual position, no interruption |
| `noise` `noise06` `noise10` | Gaussian offset (std 0.03, 0.06, 0.10 rad) on all 7 arm joints, joint velocities set to zero | size of the offset |
| `stop` | joint velocities set to zero only | stop without offset |
| `noise_vel` | 0.03 rad offset, velocities kept | offset without stop |
| `noise_late` | `noise`, 30 steps (1.5 s) later | timing |

Moved objects keep their height and orientation, and their velocity is set to zero.
The policy keeps running unchanged and sees the new state from the next observation
onwards.

*Exclusions.* An episode counts only if the first sub-goal was reached and, for
disturbed conditions, the disturbance was applied. Shifted-object episodes are
excluded if an object moves more than 15 cm in one step (solver instability) or if
the shifted object is pushed more than 1 cm from its new place within 4 steps (it
landed in another object).

*Statistics.* All seeds use the same 50 initial states per task, so episodes are not
independent across seeds. Confidence intervals resample initial states within each
task (bootstrap, 5,000 resamples). Comparisons are paired by task, initial state and
seed; p-values come from a permutation test that flips the sign of whole initial states
and are Holm-corrected over the eight comparisons in 4.3.

### 3.3 World model and failure score

*Model.* A 2×256 MLP predicts Δs = s<sub>t+10</sub> − s<sub>t</sub> from the
state s<sub>t</sub>, the next 10 executed actions and a task one-hot
(`vlalh/world_model.py`). s = end-effector position (3), gripper (2), arm joints
(7), positions of up to four goal objects (12, zero-padded and masked).

*Data split.* By initial state, over all seeds: **training** on successful undisturbed
episodes with id 0–29 (869 episodes, 104k samples), **calibration** of the residual
scales on successful undisturbed episodes with id 30–34 (146 episodes), **testing** on
id 35–49 only. The model has therefore seen no episode from a test initial state under
any seed, and never a disturbed episode.

*Score.* Normalised squared prediction error, averaged over all predictions
that are complete by the decision time τ = p + W (p = disturbance step,
W = 20, 40, 80 steps = 1, 2, 4 s). This is the predict-observe-compare logic of
residual-based anomaly detection (as with the innovation of a Kalman filter).

*Comparisons.* (a) the same score with a linear (ridge) dynamics model,
(b) a stall heuristic: −(end-effector path length between p and τ),
(c) the disturbance magnitude, an oracle that exists only in simulation.

*Metric.* AUROC for "episode ends in failure" on `mid3/6/10` and
`noise/06/10`, 95% bootstrap CI (1,000 resamples of initial states). Episodes that
already ended before τ are excluded.

### 3.4 Design choices

| Choice | Reason |
|---|---|
| π0.5 on LIBERO-10 | Strong, openly available VLA with a LeRobot checkpoint; LIBERO-10 is the longest LIBERO suite |
| Disturb right after the first sub-goal | Tests whether the policy can continue a task it has already started; `reset10` checks whether being mid-task matters |
| Train the world model on successes only | The model should describe *normal* progress; any deviation is then a candidate warning, without needing failure labels |
| AUROC | Threshold-free, robust to the class imbalance (18% failures after object shifts, 42% after arm offsets) |
| Stall heuristic as baseline | Almost half of the undisturbed failures are stalls (4.1), so any learned monitor must beat this trivial rule |

## 4. Results

### 4.1 RQ1: where do failures happen?

π0.5 completes **1,445/1,500 episodes (96.3%, 95% CI 95.1–97.5)**: 484, 481 and 480
of 500 for the three seeds.

![stage outcome](fig1_where_failures.png)

* **46 of 55 failures occur after the first sub-goal**; the other 9 (5 of them T0)
  never complete a sub-goal.
* Failures concentrate in **T8 (125/150, 83.3%)**. In 24 of its 25 failures the first
  sub-goal was reached, usually at step ≈ 170–210, as in successful episodes, which
  need about 200 further steps for the second pot.
* Failures repeat: the 55 failures come from 37 different initial states.

Failure modes (`analysis/failure_modes.py`, heuristic and not mutually exclusive):

| Mode | Criterion | Count (of 55) |
|---|---|---|
| Stall | end-effector moves < 15 cm in the last 150 steps | 26 |
| Repeated grasping | ≥ 5 gripper-close commands after the first sub-goal (whole episode if none) | 12 |
| Carried but not placed | target object lifted > 5 cm, sub-goal still false | 10 |
| No sub-goal | nothing completed | 9 |
| Regression | a completed sub-goal is undone | 4 |
| None of these | | 11 |

### 4.2 RQ2: how large must a disturbance be?

Success after the disturbance, and without disturbance on the same tasks after the
first sub-goal:

| Disturbance | Tasks | none | small | medium | large |
|---|---|---|---|---|---|
| Object shift 3 / 6 / 10 cm | T0 T1 T2 T4 T6 T7 T8 | 96.2% [94.6, 97.5] | 93.8% [92.3, 95.2] | 86.3% [84.1, 88.2] | 64.6% [61.5, 67.7] |
| Arm joint offset 0.03 / 0.06 / 0.10 rad | T3 T9 | 98.0% [96.0, 99.7] | 66.6% [60.4, 72.2] | 59.8% [53.4, 66.0] | 51.0% [45.0, 56.9] |

![success vs disturbance size](fig2_disturbance.png)

* Sensitivity to a 10 cm shift depends on the task: the basket tasks T7 and T1 still
  succeed 125/149 and 112/131, while T2 (pot onto stove) falls to 40/102 and T8 to
  66/149.
* The two kinds of disturbance differ in units and tasks and should not be compared.

### 4.3 RQ3: what causes the failures?

![control conditions](fig3_why.png)

| Question | A | B | Pairs | A − B in points (95% CI) | p (Holm) |
|---|---|---|---|---|---|
| Interruption alone, usual position | `baseline` 96.2% | `in` 95.1% | 1033 | +1.2 (−0.8 to +3.1) | 0.84 |
| Same distance: inside vs outside the region | `in` 95.1% | `out` 83.0% | 1011 | **+12.1** (+8.7 to +15.4) | < 0.001 |
| Unusual position alone, no interruption | `baseline` 96.0% | `reset10` 65.4% | 919 | **+30.6** (+27.1 to +34.0) | < 0.001 |
| 10 cm shift: before the first action vs mid-task | `reset10` 65.5% | `mid10` 64.9% | 912 | +0.5 (−2.8 to +3.8) | 1 |
| Sudden stop alone | `baseline` 98.3% | `stop` 98.6% | 290 | −0.3 (−2.4 to +1.4) | 1 |
| 0.03 rad offset on top of the stop | `stop` 98.6% | `noise` 66.6% | 290 | **+32.1** (+26.5 to +38.1) | < 0.001 |
| 0.03 rad offset without the stop | `baseline` 99.0% | `noise_vel` 63.9% | 291 | **+35.1** (+29.3 to +41.3) | < 0.001 |
| Offset 1.5 s later vs right after the sub-goal | `noise_late` 87.6% | `noise` 66.3% | 291 | **+21.3** (+15.5 to +26.9) | < 0.001 |

* **Object:** being interrupted mid-task has no measurable cost as long as the object
  stays where the task normally starts, and a 10 cm shift is equally harmful at reset.
  The failures follow the object's position, not the interruption.
* The cost of leaving the region is uneven: `in` minus `out` is largest for T8
  (125/147 vs 91/150) and T2 (147/150 vs 108/138) and small for T6 and T7.
* **Arm:** the joint offset causes the failures, not the loss of velocity. In 123 of the
  242 failures with a 0.03 rad offset (`noise`, `noise_vel`, `noise_late`) the first
  sub-goal is no longer true at the end; none of the undisturbed T3 and T9 failures
  shows this. This fits an arm that is still close to the object it has just placed, but it
  does not prove it.
* Success rates per seed and task: `reports/controls/REPORT.md`.

### 4.4 RQ4: early failure prediction with a world model

Held-out prediction quality (R², successful undisturbed test episodes): MLP 0.97 for
both robot and object motion; linear model 0.83 (robot) and 0.56 (objects).

AUROC at **τ = 2 s after the disturbance**, test initial states only:

| Setting | n (failures) | WM, MLP | WM, linear | Stall heuristic | Magnitude (oracle) | MLP − stall |
|---|---|---|---|---|---|---|
| Object shift | 885 (160) | 0.66 [0.61, 0.73] | 0.64 [0.58, 0.70] | 0.61 [0.54, 0.67] | **0.71** [0.68, 0.75] | +0.06 [−0.02, +0.13] |
| Arm joint offset | 258 (108) | **0.85** [0.80, 0.89] | 0.81 [0.76, 0.86] | 0.74 [0.67, 0.82] | 0.62 [0.55, 0.69] | +0.10 [+0.06, +0.16] |
| Undisturbed, 2 s after the first sub-goal | 398 (16) | 0.63 [0.42, 0.80] | 0.72 [0.55, 0.86] | 0.65 [0.46, 0.81] | – | −0.02 [−0.22, +0.17] |

![auroc vs time](../reports/part2/fig_auroc_vs_time.png)

* **Arm offsets:** the world model predicts failure well and better than the stall
  heuristic at 1, 2 and 4 s; the advantage shrinks from 0.15 to 0.05.
* **Object shifts:** the signal is weak. It beats the stall heuristic at 1 s
  (+0.07 [+0.02, +0.12]), not clearly at 2 s, and is worse at 4 s (−0.08
  [−0.15, −0.01]). The shift distance alone is at least as informative. Per task it is at
  chance level for T2 (0.51) and T8 (0.49), which have half of the failures.
* **No disturbance:** too few failures for a conclusion.
* The model measures "not evolving like a successful episode". It predicts failure of the
  episode, not whether the policy can recover from an interruption.

![residual distribution](../reports/part2/fig_residual_distribution.png)

## 5. Validity checks

| Check | Result |
|---|---|
| Are the logs complete and consistent? | All 9,600 episodes have an intact log, and the recorded success agrees with the sub-goal log in every one. One interrupted condition (seed 3000, `reset10`) was restarted from scratch. |
| Do the exclusions drive the result? | Without the instability and collision rules: `in` − `out` = +12.7, `baseline` − `in` = +1.4, `baseline` − `reset10` = +34.4, `reset10` − `mid10` = +0.6 points. The conclusions are the same. Both rules together remove 11.6% of `mid10` and 11.3% of `reset10`. |
| Do the seeds agree? | The order of the main contrasts is the same in all three seeds; the largest spread is 72.7 / 62.0 / 64.9% for `noise`, with about 100 episodes per seed. |
| Is a fixed seed reproducible? | Not across machines: GPU and renderer change the sampled trajectories slightly. All conditions were therefore run on one machine. |
| Does the monitor depend on its random seed? | Hardly: a second training seed gives 0.65 (object) and 0.85 (arm) at 2 s. |
| Is the score just identifying the task or the size? | AUROC within each task × magnitude stratum at 2 s: arm 0.84 (MLP) vs 0.74 (stall); object 0.62 vs 0.63. For object shifts the model adds nothing over the stall rule here. |
| Train/test leakage | Training, calibration and test use different initial states. If disturbed episodes from training initial states are included in the test, object shift rises from 0.66 to 0.70, so such a split would look too good. |

An earlier single-seed run on another machine (baseline 94.0%) is replaced by this
data set; its files are in the git history.

## 6. Limitations

* One policy, simulation only. Arm results come from two tasks.
* "Unusual position" and "harder position" are not separated: outside the region an
  object can also be closer to an edge or an obstacle. This needs a second controller
  (scripted or teleoperated) on the same positions.
* The initial placement region comes from the LIBERO task files. The training
  demonstrations were not checked position by position.
* Sub-goal progress and the world model use privileged simulator state
  (predicates, exact object positions), which a real robot does not have.
* LIBERO-10 tasks have two (at most three) sub-goals, short compared to
  industrial assembly sequences.
* Detection only: whether acting on the warning improves success is untested.
* No correction for multiple comparisons across the AUROC table.

## 7. Next steps

1. Run a scripted controller or teleoperation on the same out-of-region positions, to
   separate "unfamiliar" from "harder".
2. On a warning, bring the object or arm back to a usual state and measure the gain
   against a random-trigger control. Repeating the instruction alone is unlikely to help
   if the policy cannot handle the position.
3. Visual world model: predict in image-feature space (e.g. DINO or SigLIP
   embeddings) so the monitor needs no privileged state.
4. A second policy (e.g. OpenVLA-OFT) and longer task chains.

## 8. Reproduce

Needs LeRobot 0.6.x, because 0.7 moved the LIBERO wrapper. One seed takes about
18 hours on an RTX 5080. The script can be restarted; finished conditions are skipped.

```bash
pip install "lerobot[pi,libero]==0.6.1" pandas matplotlib scikit-learn pytest
python -m pytest tests -q
bash scripts/run_controls.sh 1000 1     # quick check, one episode per task and condition
for s in 1000 2000 3000; do bash scripts/run_controls.sh $s 50; done

python analysis/analyze_controls.py outputs/controls_seed*_n50 --out reports/controls
python analysis/analyze_stages.py outputs/controls_seed*_n50/baseline --out reports/baseline
python analysis/failure_modes.py  outputs/controls_seed*_n50/baseline --out reports/baseline
python analysis/failure_modes.py  outputs/controls_seed*_n50/{mid3,mid6,mid10,in,out,reset10,noise,noise06,noise10,stop,noise_vel,noise_late} \
    --out reports/controls
python analysis/part2_failure_monitor.py --baseline outputs/controls_seed*_n50/baseline \
    --perturbed outputs/controls_seed*_n50/{mid3,mid6,mid10,noise,noise06,noise10} --out reports/part2
python analysis/make_readme_figures.py
MUJOCO_GL=egl python scripts/render_episodes.py && bash scripts/shrink_gifs.sh   # needs ffmpeg
```

`scripts/colab_run.sh` runs the same conditions on Google Colab.

## References

* K. Black et al., π0: A Vision-Language-Action Flow Model for General Robot Control (2024); Physical Intelligence, π0.5 (2025)
* B. Liu et al., LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning, arXiv:2306.03310
* *In-depth Robustness Analysis of Vision-Language-Action Models* (LIBERO-plus), arXiv:2510.13626
* LeRobot: https://github.com/huggingface/lerobot
