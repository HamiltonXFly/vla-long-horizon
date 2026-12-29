# vla-long-horizon

Where does a VLA policy fail on multi-step tasks, why, and can a small world model notice it early?

I ran π0.5 (`lerobot/pi05_libero_finetuned`) on the 10 tasks of LIBERO-10, undisturbed and under 12 kinds of disturbance, and logged which sub-goals were satisfied at every step, not only the final success. All numbers come from one set of 9,600 simulated episodes: 13 conditions, 3 seeds, 50 initial states per task.

**Short answer:** π0.5 copes well with being interrupted. It fails when the next object ends up outside the area where it normally starts, or when the arm joints are slightly off at a critical moment.

## Without disturbance, most failures come after step 1

1,445 of 1,500 episodes succeed (96%). 46 of the 55 failures happen after the first sub-goal was already completed, and almost half of all failures are on the task with two moka pots.

![Failed episodes per task](docs/fig1_where_failures.png)

What these failures look like (number = failures with this pattern; a failure can have several or none):

| | | |
|:---:|:---:|:---:|
| <img src="docs/behaviors/success.gif" width="224"><br>success, for comparison | <img src="docs/behaviors/stall.gif" width="224"><br>stops moving (26) | <img src="docs/behaviors/repeated_grasp.gif" width="224"><br>grasps again and again (12) |
| <img src="docs/behaviors/carried_not_placed.gif" width="224"><br>lifts the 2nd object, never places it (10) | <img src="docs/behaviors/no_subgoal.gif" width="224"><br>never completes step 1 (9) | <img src="docs/behaviors/regression.gif" width="224"><br>undoes step 1 (4) |

## How large must a disturbance be?

Right after the first sub-goal, I either moved the object needed for the next step or offset the arm joints. A 3 cm shift costs little and 10 cm costs a third of the episodes. For the arm, the smallest offset I tried (0.03 rad, about 2° per joint) already does.

![Success vs disturbance size](docs/fig2_disturbance.png)

| | succeeds | fails |
|---|:---:|:---:|
| tomato sauce moved 10 cm | <img src="docs/behaviors/object_shift_succeeds.gif" width="224"> | <img src="docs/behaviors/object_shift_failed.gif" width="224"> |
| arm offset after the mug is in the microwave | <img src="docs/behaviors/arm_offset_succeeds.gif" width="224"> | <img src="docs/behaviors/arm_offset_failed.gif" width="224"> |

## Why does it fail?

A disturbance changes several things at once, so I tested them separately.

![Success under the control conditions](docs/fig3_why.png)

- **The interruption is not the problem.** Moving the object mid-task but inside its usual start area costs about 1 point, which is within noise. A 10 cm shift does the same damage before the first action as in the middle of the task.
- **Leaving the start area is.** Moving the object equally far, but out of that area, costs 12 points more.
- **For the arm it is the joint offset, not the sudden stop.** Stopping the arm changes nothing. The same offset 1.5 s later costs far less.

This does not show whether the policy is unfamiliar with the new positions or whether they are simply harder to reach. That would need a second controller tested on the same positions.

## Early warning with a world model

An MLP trained on successful undisturbed runs only predicts the next state from the current state and the next 10 actions. A large prediction error means the episode is going off track. I compared it, 2 seconds after the disturbance, with a simple "robot stopped moving" rule, on initial states the model had never seen:

![AUROC world model vs stall rule](docs/fig4_early_warning.png)

- **Arm offset:** the warning works (AUROC 0.85) and beats the simple rule (0.74).
- **Object moved:** it is weak (0.66) and not clearly better than the simple rule (0.61). Knowing only how far the object was moved predicts failure at least as well (0.71).
- **No disturbance:** inconclusive, with 16 failures in the test set (0.63, CI 0.42 to 0.80).

## Notes

- Seeds share the same 50 initial states per task, so all confidence intervals treat episodes with the same initial state as one group.
- Episodes in which the moved object hit another object or the physics became unstable are excluded (12% of the 10 cm shifts). Keeping them does not change the conclusions.
- The arm results come from two tasks only.
- The GIFs replay the logged actions; they are not new runs. Three of the ten drift from the log, by up to 8 mm, with the same outcome (`docs/behaviors/episodes.json`).
- The world model uses exact object positions from the simulator, which a real robot would not have.
- One model, simulation only. I have not yet tested acting on the warning.

Method, all numbers with confidence intervals and how to reproduce: [docs/TECHNICAL.md](docs/TECHNICAL.md). Built on [LeRobot](https://github.com/huggingface/lerobot) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
