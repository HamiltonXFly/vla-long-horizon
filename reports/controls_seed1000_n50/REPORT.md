# Control experiments

## Success rates

| Condition | Tasks | Success | 95% CI | n used / run | Unstable or collided | Mean shift | Mean distance outside region |
|---|---|---|---|---|---|---|---|
| baseline | object | 96.3% | 93.7% to 97.8% | 348 / 350 | 0 | - | - |
| baseline | arm | 99.0% | 94.6% to 99.8% | 100 / 100 | 0 | - | - |
| mid10 | object | 65.7% | 60.3% to 70.7% | 315 / 350 | 35 | 10.0 cm | 7.1 cm |
| in | object | 95.7% | 93.0% to 97.4% | 348 / 350 | 0 | 5.7 cm | 0.0 cm |
| out | object | 82.6% | 78.2% to 86.3% | 339 / 350 | 10 | 5.5 cm | 4.3 cm |
| reset10 | object | 66.7% | 61.3% to 71.7% | 312 / 350 | 36 | 10.0 cm | 7.0 cm |
| noise | arm | 72.7% | 63.2% to 80.5% | 99 / 100 | 0 | - | - |
| stop | arm | 99.0% | 94.5% to 99.8% | 99 / 100 | 0 | - | - |
| noise_vel | arm | 66.7% | 56.9% to 75.2% | 99 / 100 | 0 | - | - |
| noise_late | arm | 88.9% | 81.2% to 93.7% | 99 / 100 | 0 | - | - |

## Paired comparisons

| Question | A | B | Pairs | Difference A - B (95% CI) | p (Holm) |
|---|---|---|---|---|---|
| same distance: familiar vs unfamiliar position | in 95.8% | out 82.8% | 337 | +13.1 points (+8.9 to +17.5) | 6.3e-08 |
| cost of the interruption alone (position familiar) | baseline 96.2% | in 95.7% | 346 | +0.6 points (-2.3 to +3.5) | 1 |
| cost of the unfamiliar position alone (no interruption) | baseline 95.8% | reset10 66.9% | 311 | +28.9 points (+23.5 to +34.4) | 6.5e-20 |
| same 10 cm shift: at reset vs mid-episode | reset10 66.6% | mid10 66.2% | 311 | +0.3 points (-5.5 to +6.1) | 1 |
| cost of the sudden stop alone | baseline 99.0% | stop 99.0% | 99 | +0.0 points (+0.0 to +0.0) | 1 |
| cost of the 0.03 rad offset on top of the stop | stop 99.0% | noise 72.4% | 98 | +26.5 points (+18.4 to +34.7) | 1.5e-07 |
| cost of the 0.03 rad offset without the stop | baseline 99.0% | noise_vel 66.7% | 99 | +32.3 points (+22.2 to +41.4) | 2.9e-08 |
| same offset: 30 steps later vs right after the sub-goal | noise_late 88.8% | noise 72.4% | 98 | +16.3 points (+7.1 to +25.5) | 0.0034 |

## Per task (successes / used episodes)

| Condition | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 48/48 | 50/50 | 47/50 | 49/50 | 48/50 | 50/50 | 49/50 | 49/50 | 44/50 | 50/50 |
| mid10 | 24/46 | 40/45 | 15/32 | - | 31/42 | - | 34/50 | 43/50 | 20/50 | - |
| in | 49/50 | 49/50 | 49/50 | - | 46/50 | - | 45/48 | 50/50 | 45/50 | - |
| out | 40/46 | 45/50 | 35/46 | - | 40/49 | - | 43/49 | 48/49 | 29/50 | - |
| reset10 | 28/46 | 38/45 | 14/32 | - | 28/43 | - | 33/50 | 43/49 | 24/47 | - |
| noise | - | - | - | 35/50 | - | - | - | - | - | 37/49 |
| stop | - | - | - | 49/50 | - | - | - | - | - | 49/49 |
| noise_vel | - | - | - | 34/50 | - | - | - | - | - | 32/49 |
| noise_late | - | - | - | 42/50 | - | - | - | - | - | 46/49 |
