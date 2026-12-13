# Experiments

[Method](method.md) explains the models and metrics used here.

## Main results

| | Split | Nods found | Shakes found | False alarms / min | Macro-F1 | Window accuracy |
|---|---|---:|---:|---:|---:|---:|
| Paper's method | Validation | 67/330 (20%) | 23/94 (24%) | 14.0 | 0.316 | 64.6% |
| | Test | 31/181 (17%) | 45/118 (38%) | 13.2 | 0.298 | 55.3% |
| Simpler variant | Validation | 277/330 (84%) | 67/94 (71%) | 15.9 | 0.667 | 82.8% |
| | Test | 147/181 (81%) | 62/118 (53%) | 11.0 | 0.643 | 82.9% |
| **Final system** | Validation | 226/330 (68%) | 61/94 (65%) | 7.3 | 0.692 | 84.8% |
| | Test | 91/181 (50%) | 40/118 (34%) | 3.7 | 0.607 | 84.2% |

Always answering "no gesture" gives 79.8% accuracy on validation and 79.9% on test.

The final system had the best macro-F1 on validation, so it is the reported result. On test, the simpler variant has the higher macro-F1. We do not switch to it, because choosing a system by its test result would make that result unreliable.

The two systems make different trade-offs on test:

| | Simpler variant | Final system |
|---|---:|---:|
| Nod windows: precision / recall | 0.53 / 0.54 | 0.68 / 0.38 |
| Shake windows: precision / recall | 0.75 / 0.37 | 0.80 / 0.28 |

Nods and shakes are rarely confused with each other. The final system called one test shake a nod and no nod a shake. Nearly all errors are missed gestures or false alarms.

## What each change adds

Each numbered row adds one change to the row above it.

| | Macro-F1, validation | Macro-F1, test | Nods found, test | Shakes found, test | False alarms / min, test |
|---|---:|---:|---:|---:|---:|
| 1. Paper's method | 0.316 | 0.298 | 17% | 38% | 13.2 |
| 2. + tolerate short tracking gaps | 0.328 | 0.312 | 8% | 10% | 9.6 |
| 3. + learned emissions | 0.413 | 0.390 | 22% | 28% | 10.4 |
| 4. + background HMM | 0.484 | 0.415 | 30% | 25% | 7.6 |
| 5. + YuNet eye positions | 0.577 | 0.593 | 71% | 56% | 15.9 |
| 6. + optical flow (simpler variant) | 0.667 | 0.643 | 81% | 53% | 11.0 |
| 7. + small and large symbols | 0.676 | 0.638 | 82% | 47% | 10.5 |
| 8. + temporal smoothing (final system) | 0.693 | 0.607 | 50% | 34% | 3.7 |
| Paper's models with optical flow | 0.347 | 0.350 | 60% | 29% | 19.0 |
| Row 6 with smoothing only | 0.686 | 0.607 | 55% | 34% | 4.9 |

This table was made before the small correction to the background training data described in [Method](method.md#evaluation). The main results above include it.

- **Tracking and models are both needed.** Optical flow with the paper's models reaches 0.350 on test. The improved models with the eye detector reach 0.415. Together they reach 0.643.
- **Fixed emissions are too strict for natural conversation.** They rule out 61% of the nod and 77% of the shake training windows. In the learned Nod model, the "down" state produces a sideways symbol 27% of the time.
- **Small and large symbols did not help on test.** Macro-F1 rose by 0.009 on validation and fell by 0.005 on test.
- **Smoothing trades missed gestures for fewer false alarms.** On test, false alarms drop from about 11 to 4 per minute, but fewer gestures are found.

## Early pilot experiments

Before the full evaluation, the paper's method was tested on a few recordings with the eye detector. These experiments showed that tracking gaps and the fixed emissions were the main problems.

| Command | What it does | Result |
|---|---|---|
| `pilot` | Tracks and plots one recording | Nods and shakes are visible as vertical and horizontal waves |
| `diagnose-nod` | Shows the tracker and its symbols on one nod | A small tracking error turns an upward step into "right" |
| `encode` | Writes the pilot movement as symbols | – |
| `baseline` | Trains on two recordings and tests on two | 27 of 66 gestures could be scored, and 8 were correct |
| `compare` | Adds position smoothing and rejects windows without movement | 14 of 73 gestures could be scored, and at most 8 were correct |
| `sliding` | Scores overlapping windows instead of one per gesture | 46 of 73 gestures could be scored, and 29 were found |

Run them with `python -m src <command> "$CCDB_ROOT"`, except `encode`, which takes no folder. In the `compare` and `sliding` experiments, some conversation partners appear in more than one split, so these numbers are only indicative.

## Future work: prompted gestures

A comparison with the paper's 85% needs the same kind of data: short clips of people answering yes/no questions with a nod or shake. `python -m src prompted trials.csv` is prepared for this, but no clips have been recorded and it has not been run on real data.

The file `trials.csv` lists one clip per row, with paths relative to the file:

```csv
participant,split,gesture,video,gesture_center_s
A01,train,Nod,clips/A01_nod_01.mp4,0.90
A02,validation,Background,clips/A02_background_01.mp4,
A03,test,Shake,clips/A03_shake_01.mp4,
```

Each participant may appear in only one split. Every split needs nods and shakes, and validation also needs clips without a gesture. Only training clips need the time of the gesture.
