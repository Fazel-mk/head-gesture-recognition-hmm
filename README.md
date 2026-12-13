# Head nod and shake recognition with HMMs

This project finds head nods and shakes in videos of natural conversations. It rebuilds the hidden Markov model (HMM) detector of [Tan and Rong (2003)](#references) and extends it with optical-flow tracking, learned symbol probabilities and a third HMM for all other movement. The HMMs are written from scratch in NumPy.

Course project for *Head Gesture Recognition Using Hidden Markov Models* at Bielefeld University, winter semester 2026/27.

## Results

Tested on four participants who were not used for training or tuning:

| | Paper's method | Simpler variant | **Final system** |
|---|---:|---:|---:|
| Nods found (of 181) | 31 (17%) | 147 (81%) | **91 (50%)** |
| Shakes found (of 118) | 45 (38%) | 62 (53%) | **40 (34%)** |
| False alarms per minute | 13.2 | 11.0 | **3.7** |
| Macro-F1 | 0.298 | 0.643 | **0.607** |
| Window accuracy | 55.3% | 82.9% | **84.2%** |

- **Paper's method** is our reimplementation, run on the same videos.
- **Final system** was chosen on separate validation participants, before looking at the test results. It is cautious: it raises far fewer false alarms but misses many gestures.
- **Simpler variant** leaves out the last two additions, amplitude symbols and temporal smoothing. It finds more gestures but raises three times as many false alarms.

About 80% of the windows contain no nod or shake, so always answering "no gesture" already gives 79.9% accuracy. Macro-F1 is more informative because it weights nods, shakes and "no gesture" equally; always answering "no gesture" scores 0.296 there.

Tan and Rong report 85% on short clips of people answering yes/no questions. Natural conversation is a different task, so that number is not directly comparable.

[Experiments](docs/experiments.md) has the full comparison, including the validation results.

## How it works

1. **Track the head.** YuNet locates the eyes, and optical flow measures how the area between them moves from frame to frame.
2. **Turn movement into symbols.** Each step becomes left, right, up, down or still. The final system also separates small from large movements.
3. **Score short windows.** Three HMMs, for nods, shakes and other movement, score a 0.8-second window every 0.2 seconds.
4. **Decide.** The scores are averaged over neighbouring windows, and the best-scoring class wins.

[Method](docs/method.md) describes the data, the models and the evaluation in detail.

## Setup

You need Python 3.10 or later and `ffprobe` from FFmpeg.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
```

## Data

> [!IMPORTANT]
> This repository contains no videos, images, tracks or annotations. The CCDb licence allows academic research only and forbids sharing the data.

Request **CCDb** from [Cardiff University](https://ccdb.cs.cf.ac.uk) and get the **CCDb-HG** gesture annotations from [their authors](#references). Put both in one folder:

```text
dataset-root/
  data/CCDb/CCDb+/
  data/CCDb/CCDb-original/
  CCDb-HG/
```

Keep the original 60 fps videos. The code handles the frame rate itself, so do not run the conversion script that comes with CCDb-HG.

## Usage

```bash
export CCDB_ROOT=/path/to/dataset-root

# 1. Extract head movement (optical flow), then the eye-detector baseline
.venv/bin/python -m src track "$CCDB_ROOT" --workers 4
.venv/bin/python -m src features "$CCDB_ROOT" development --workers 4
.venv/bin/python -m src features "$CCDB_ROOT" test --workers 4

# 2. Reproduce the final system and the simpler variant from the saved models
.venv/bin/python -m src evaluate-saved
```

`python -m src soft` trains and compares all variants again. It overwrites the saved models that `evaluate-saved` needs; `git checkout results/soft_hmm` restores them.

## Repository layout

```text
src/
  landmark_tracking.py   Optical-flow tracker
  soft_hmm.py            HMM scoring and Baum–Welch training
  soft_experiment.py     Training, comparison and evaluation
  ...                    Data loading, eye-detector baseline and pilot experiments
docs/                    Method and experiments in detail
tests/                   Unit tests
configs/                 Participants and recordings used in each experiment
models/                  YuNet face detector
results/soft_hmm/        Saved models and their scores
```

## References

This project uses data from the Cardiff Conversational Database (CCDb).

- **CCDb:** A. J. Aubrey, D. Marshall, P. L. Rosin, J. Vandeventer, D. W. Cunningham and C. Wallraven. Cardiff Conversation Database (CCDb): A Database of Natural Dyadic Conversations. V & L Net Workshop on Language for Vision, CVPR 2013.
- **CCDb-HG:** P. Vuillecard, A. Farkhondeh, M. Villamizar and J.-M. Odobez. [CCDb-HG: Novel Annotations and Gaze-Aware Representations for Head Gesture Recognition](https://publications.idiap.ch/attachments/papers/2024/Vuillecard_FG_2024.pdf). IEEE FG 2024.
- **Original method:** W. Tan and G. Rong. [A real-time head nod and shake detector using HMMs](<https://doi.org/10.1016/S0957-4174(03)00088-5>). Expert Systems with Applications 25, 2003.
- **Between-eyes tracking:** S. Kawato and J. Ohya. Real-time detection of nodding and head-shaking by directly detecting and tracking the "between-eyes". IEEE FG 2000.
- **YuNet:** W. Wu, H. Peng and S. Yu. YuNet: A tiny millisecond-level face detector. Machine Intelligence Research 20(5), 2023.
- **HMMs:** L. R. Rabiner. A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE 77(2), 1989.

## License

The code is available under the [MIT License](LICENSE). The YuNet model has its own [MIT License](models/LICENSE). CCDb and CCDb-HG remain under their own terms.
