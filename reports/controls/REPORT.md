# Control experiments

Seeds: 1000, 2000, 3000

## Success rates

| Condition | Tasks | Success | 95% CI | n used / run | Unstable or collided | Mean shift | Mean distance outside region |
|---|---|---|---|---|---|---|---|
| baseline | object | 96.2% | 94.6% to 97.5% | 1043 / 1050 | 0 | - | - |
| baseline | arm | 98.0% | 96.0% to 99.7% | 298 / 300 | 0 | - | - |
| mid3 | object | 93.8% | 92.3% to 95.2% | 1041 / 1050 | 6 | 3.0 cm | 1.0 cm |
| mid6 | object | 86.3% | 84.1% to 88.2% | 997 / 1050 | 47 | 6.0 cm | 3.2 cm |
| mid10 | object | 64.6% | 61.5% to 67.7% | 926 / 1050 | 122 | 10.0 cm | 7.1 cm |
| in | object | 94.9% | 93.3% to 96.3% | 1039 / 1050 | 3 | 5.5 cm | 0.0 cm |
| out | object | 82.9% | 79.8% to 85.8% | 1020 / 1050 | 24 | 5.5 cm | 4.3 cm |
| reset10 | object | 65.4% | 62.3% to 68.4% | 924 / 1050 | 119 | 10.0 cm | 6.9 cm |
| noise | arm | 66.6% | 60.4% to 72.2% | 296 / 300 | 0 | - | - |
| noise06 | arm | 59.8% | 53.4% to 66.0% | 296 / 300 | 0 | - | - |
| noise10 | arm | 51.0% | 45.0% to 56.9% | 292 / 300 | 0 | - | - |
| stop | arm | 98.6% | 97.2% to 99.7% | 291 / 300 | 0 | - | - |
| noise_vel | arm | 63.5% | 57.2% to 69.3% | 293 / 300 | 0 | - | - |
| noise_late | arm | 87.8% | 83.1% to 91.9% | 295 / 300 | 0 | - | - |

## Paired comparisons

| Question | A | B | Pairs | Difference A - B (95% CI) | p (Holm) |
|---|---|---|---|---|---|
| same distance: familiar vs unfamiliar position | in 95.1% | out 83.0% | 1011 | +12.1 points (+8.7 to +15.4) | 8e-05 |
| cost of the interruption alone (position familiar) | baseline 96.2% | in 95.1% | 1033 | +1.2 points (-0.8 to +3.1) | 0.84 |
| cost of the unfamiliar position alone (no interruption) | baseline 96.0% | reset10 65.4% | 919 | +30.6 points (+27.1 to +34.0) | 8e-05 |
| same 10 cm shift: at reset vs mid-episode | reset10 65.5% | mid10 64.9% | 912 | +0.5 points (-2.8 to +3.8) | 1 |
| cost of the sudden stop alone | baseline 98.3% | stop 98.6% | 290 | -0.3 points (-2.4 to +1.4) | 1 |
| cost of the 0.03 rad offset on top of the stop | stop 98.6% | noise 66.6% | 290 | +32.1 points (+26.5 to +38.1) | 8e-05 |
| cost of the 0.03 rad offset without the stop | baseline 99.0% | noise_vel 63.9% | 291 | +35.1 points (+29.3 to +41.3) | 8e-05 |
| same offset: 30 steps later vs right after the sub-goal | noise_late 87.6% | noise 66.3% | 291 | +21.3 points (+15.5 to +26.9) | 8e-05 |

## Per seed

| Condition | Tasks | 1000 | 2000 | 3000 |
|---|---|---|---|---|
| baseline | object | 96.3% | 96.0% | 96.3% |
| baseline | arm | 99.0% | 98.0% | 97.0% |
| mid3 | object | 94.2% | 93.4% | 93.7% |
| mid6 | object | 86.2% | 87.4% | 85.2% |
| mid10 | object | 65.7% | 62.5% | 65.5% |
| in | object | 95.7% | 94.5% | 94.5% |
| out | object | 82.6% | 84.3% | 81.9% |
| reset10 | object | 66.7% | 62.0% | 67.4% |
| noise | arm | 72.7% | 62.0% | 64.9% |
| noise06 | arm | 58.0% | 58.6% | 62.9% |
| noise10 | arm | 53.5% | 48.0% | 51.6% |
| stop | arm | 99.0% | 99.0% | 97.9% |
| noise_vel | arm | 66.7% | 63.3% | 60.4% |
| noise_late | arm | 88.9% | 89.8% | 84.7% |

## Per task (successes / used episodes)

| Condition | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 144/145 | 150/150 | 146/150 | 148/150 | 146/150 | 150/150 | 145/149 | 147/150 | 125/149 | 144/148 |
| mid3 | 143/149 | 145/149 | 135/148 | - | 146/148 | - | 143/147 | 147/150 | 117/150 | - |
| mid6 | 124/142 | 134/146 | 106/133 | - | 128/139 | - | 128/140 | 143/150 | 97/147 | - |
| mid10 | 86/132 | 112/131 | 40/102 | - | 82/125 | - | 87/138 | 125/149 | 66/149 | - |
| in | 143/146 | 147/149 | 147/150 | - | 139/150 | - | 136/147 | 149/150 | 125/147 | - |
| out | 125/142 | 127/149 | 108/138 | - | 119/146 | - | 132/146 | 144/149 | 91/150 | - |
| reset10 | 85/131 | 107/131 | 47/102 | - | 79/126 | - | 91/142 | 127/149 | 68/143 | - |
| noise | - | - | - | 93/150 | - | - | - | - | - | 104/146 |
| noise06 | - | - | - | 85/150 | - | - | - | - | - | 92/146 |
| noise10 | - | - | - | 76/150 | - | - | - | - | - | 73/142 |
| stop | - | - | - | 147/150 | - | - | - | - | - | 140/141 |
| noise_vel | - | - | - | 89/150 | - | - | - | - | - | 97/143 |
| noise_late | - | - | - | 124/150 | - | - | - | - | - | 135/145 |
