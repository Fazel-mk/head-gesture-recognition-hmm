# Method

This page describes the data, the trackers, the models and the evaluation. The results are in [Experiments](experiments.md).

## Data

The experiments use CCDb videos of two-person conversations with the CCDb-HG head gesture labels. CCDb-HG marks six gestures: Nod, Shake, Tilt, Turn, Up/down and Waggle. Nod and Shake are the targets. The other four count as "no gesture", together with unlabelled movement inside the annotated range.

Of the 115 CCDb-HG recordings, 97 have a matching video. Another 8 have file names with the two participants in reversed order, so their camera view is uncertain and they are left out. The remaining 10 have no matching video. If a recording exists in both CCDb releases, the CCDb+ version is used.

`python -m src explore "$CCDB_ROOT"` prints the recordings, splits and label statistics.

### Splits

| | Recordings | Participants | Nods | Shakes |
|---|---:|---:|---:|---:|
| Training | 42 | 13 | 936 | 336 |
| Validation | 10 | 5 | 330 | 94 |
| Test | 29 | 4 | 181 | 118 |
| Not used | 16 | 10 | 425 | 154 |

No participant appears in more than one split, not even as the conversation partner. The 16 unused recordings pair a training participant with a validation participant. The lists are in [configs/experiments.json](../configs/experiments.json).

This is stricter than the split supplied with CCDb-HG, so the results cannot be compared directly with work that uses the supplied one. The test videos were also recorded at 60 fps instead of 30 fps.

### Timing

CCDb-HG labels use 30 frames per second. For 60 fps videos, the reader takes every second frame and checks the frame count against the CCDb-HG metadata. The models work at 20 steps per second, as in the paper.

## Tracking

**Optical flow** ([landmark_tracking.py](../src/landmark_tracking.py)) is the tracker of the final system. YuNet finds both eyes in each frame. Corner points around the eyes, brows and nose bridge are then followed to the next frame with Lucas–Kanade optical flow, and the median shift is the head movement. The irises are masked out so that eye movement does not count. A point is kept only if tracking it forward and back returns to within half a pixel of where it started.

**The eye-detector baseline** ([feature_extraction.py](../src/feature_extraction.py)) follows the paper. It detects the face and both eyes separately in every frame and uses the point midway between the eyes. The paper trained its own detectors; this project uses the Haar cascades that come with OpenCV.

The table shows how often each tracker returns a measurement. It does not show how accurate the measurement is, because the true eye positions are unknown.

| | Eye detector | Optical flow |
|---|---:|---:|
| Training | 81.2% | 95.9% |
| Validation | 79.5% | 99.6% |
| Test | 53.4% | 96.5% |

On the test videos the eye detector works for two participants (88% and 94%) and almost never for the other two (9% and 1%).

## Symbols

Movement is divided by the distance between the eyes, so that it does not depend on how large the face appears. Each step then becomes one of the paper's five symbols. If the movement is below a cutoff, the symbol is "still". Otherwise the larger axis decides between left, right, up and down.

The final system splits each direction into a small and a large version, which gives nine symbols. A step without a measurement is marked as missing.

## Models

[soft_hmm.py](../src/soft_hmm.py) implements discrete HMMs with scaled forward–backward scoring and Baum–Welch training.

**Nod and Shake** have three states each, as in the paper: up, still and down for Nod; left, still and right for Shake. Training starts from the paper's transition values.

**Emissions** are the probabilities of each symbol in each state. The paper fixes them, so an "up" state can only produce "up", and a single sideways step makes a nod impossible. Here they are learned from the data.

**The paper's emission matrices are swapped in print.** The nod matrix describes left and right, and the shake matrix describes up and down. The code follows the paper's text instead.

**Missing steps** are ignored in the likelihood, so a short tracking gap does not discard the window.

**The background HMM** is a third model, trained on all movement that is not a nod or shake. It replaces the paper's fixed likelihood cutoff: the class with the highest score wins, after adding one offset each for Nod and Shake.

**Temporal smoothing** averages the scores over neighbouring windows, which needs up to 0.4 seconds of look-ahead.

## Evaluation

The evaluation scores one window of 16 steps (0.8 seconds) every 0.2 seconds. The label at the centre of the window is the correct answer. A window with too many missing steps is answered with "no gesture".

| Metric | Meaning |
|---|---|
| Nods and shakes found | Share of labelled gestures that were recognized. The windows inside a gesture vote, and "no gesture" votes are ignored. |
| False alarms per minute | Uninterrupted runs of "nod" or "shake" answers where there is none, per minute without a nod or shake |
| Macro-F1 | Mean of the F1 scores for Nod, Shake and "no gesture" |
| Window accuracy | Share of windows with the correct answer |

All settings were chosen by macro-F1 on the validation participants. The final system uses a "still" cutoff of 0.015 and a "large" cutoff of 0.02 eye distances per step, five background states, and smoothing over five windows.

**The test recordings were scored twice.** After the first scoring, we found that 64 of the 25,686 background training windows reached into unlabelled frames. We removed them, refitted the background models and scored the test recordings again with all settings unchanged. The reported results are from the second scoring. Macro-F1 changed by at most 0.0005, and the test event and false-alarm results did not change.

## Saved models

`python -m src evaluate-saved` reproduces the results of the final system and the simpler variant from the models in `results/soft_hmm/`. It checks that the model files are unchanged and that all confusion matrices match the saved ones. It needs the tracks created by `track` and `features`, and it does not write any files.
