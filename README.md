# FuseCue

**MULAT: Fusing Eye, Mouth, and Head-Pose Cues in a Multi-Head Deep Learning Classifier for Driver Drowsiness Detection**

Research code for a CMSC 190 Special Problem (BS Computer Science), Institute of Computer Science, University of the Philippines Los Baños.

- **Author:** Edgar Alan Emmanuel B. Tiamzon III
- **Adviser:** Jamlech Iram N. Gojo Cruz

> **Status:** work in progress. The repository scaffold, configuration system and dataset manifest schema are in place. Landmark feature extraction, the classifiers, the evaluation and the demo application are not implemented yet (see [Implementation status](#implementation-status)).

---

## Abstract

Driver drowsiness contributes to road crashes but is difficult to identify afterward. Camera-based systems commonly rely on eye, mouth, and head-pose cues, yet are often evaluated on limited participants and restricted recording conditions. This study proposes MULAT, a multi-head deep learning classifier for alert-versus-drowsy detection under challenging visual conditions. Eye, mouth, and head-pose features are extracted from MediaPipe Face Landmarker landmarks over 60-second windows, with per-cue detection rates giving the share of frames passing validity checks. The network uses cue-specific heads and a fused head; masked loss enables learning from differently annotated datasets, while mask-aware fusion excludes low-detection cues. Each model will be trained without augmentation and with augmentation, where separate groups of the training videos receive occlusion, low-light, or motion-blur transformations, keeping the number of training videos the same. MULAT will be compared with a single-head neural network and XGBoost on unseen UTA-RLDD drivers under original and stress-test conditions. YawDD supports camera-position evaluation, and NTHU-DDD provides natural occlusion and low-light evaluation. Accuracy, precision, recall, F1 score, and per-cue detection rates will be reported, and the best model on validation data will be deployed in a demo application.

**Index Terms:** driver drowsiness detection, deep learning, facial landmarks, multi-cue fusion, multi-head classifier, data augmentation, MediaPipe

---

## Objectives

1. Build a landmark-based feature extraction pipeline that computes eye, mouth, and head-pose indicators and the detection rate of each cue over fixed time windows from driver video.
2. Train a multi-head deep learning classifier and two baseline models, a single-head neural network and XGBoost, on these features, each with and without training augmentation that simulates challenging in-cabin conditions.
3. Evaluate the trained classifier against the baseline models on unseen drivers under the original test condition and under simulated and real challenging in-cabin conditions.
4. Develop a demo application using an existing machine learning interface framework that runs the best-performing model on driver videos or a webcam feed.

## Method overview

| Stage | What happens |
|---|---|
| Subject-wise split | All videos of a participant stay in one set. UTA-RLDD's five folds are used in five rounds: one fold is the test set, the next fold is the validation set, and the remaining three are the training set. |
| Training augmentation | Applied **only to training videos**, before landmark extraction. In the with-augmentation condition the training videos are divided into four groups: original, occlusion, low light, and motion blur. Each video is used once, so both training conditions use the same number of videos. |
| Landmark extraction | MediaPipe Face Landmarker (478 3-D landmarks plus the facial transformation matrix for head pitch, yaw, and roll). |
| Features | Computed per 60-second window with 50% overlap (initial setting, confirmed in a pilot run). |
| Models | MULAT (proposed multi-head classifier), a single-head neural network, and XGBoost. |
| Evaluation | Original test videos, stress-test copies (occlusion, low light, motion blur), NTHU-DDD natural conditions, and YawDD mirror vs. dashboard cameras. |
| Demo | The model with the highest validation performance, deployed with an open-source ML interface framework (Gradio or Streamlit). |

### Features per window

| Branch | Feature | Definition | Unit |
|---|---|---|---|
| Eye | PERCLOS | Share of the window's frames with the eyes at least 80% closed | % |
| Eye | Blink rate | Number of blinks per minute | count/min |
| Eye | Mean blink duration | Average length of a blink in the window | s |
| Eye | Mean EAR | Average eye aspect ratio over the window's frames | ratio |
| Mouth | Mean MAR | Average mouth aspect ratio over the window's frames | ratio |
| Mouth | Yawn count | Number of yawns in the window (mouth held open above a set MAR level for a set time) | count per window |
| Head pose | Pitch, yaw, roll | Mean head angles relative to the driver's own first-minute baseline | degrees |
| Head pose | Nod count | Number of downward head movements in the window, measured from the same baseline | count per window |
| Each branch | Detection rate (DR) | Share of the window's frames in which the cue passed the validity checks | % |

Thresholds are used only to compute features such as PERCLOS, yawns, and nods, never to assign labels.

Key definitions (MediaPipe landmark indices in brackets):

- **EAR** = (‖p2 − p6‖ + ‖p3 − p5‖) / (2‖p1 − p4‖). Right eye: 33, 160, 158, 133, 153, 144. Left eye: 362, 385, 387, 263, 373, 380.
- **MAR** = (‖p2 − p8‖ + ‖p3 − p7‖ + ‖p4 − p6‖) / (2‖p1 − p5‖) on the inner lips. Corners 78 and 308; vertical pairs 81–178, 13–14, 311–402.
- **Eye closure** = (EAR_open − EAR_t) / (EAR_open − EAR_closed), where EAR_open and EAR_closed are the driver's 95th and 2nd percentile EAR over the first minute. PERCLOS = (100 / N_e) Σ c_t, with c_t = 1 when closure ≥ 0.8.
- **Head angle** Δθ_t = θ_t − θ_base, where θ_base is the median angle over the first 60 seconds.
- **Detection rate** DR_c = (100 / N) Σ v_ct. A cue is valid in a frame only if (1) a face is detected, (2) all of the cue's landmarks lie inside the image, (3) the cue's value is within a plausible range, and (4) for the eye cue, head yaw relative to the baseline is within ±θ_max.

### MULAT classifier

- One small fully connected encoder (branch) per cue, each feeding its own head: the eye head (eye state), mouth head (yawn), and head-pose head (nodding).
- **Mask-aware fusion:** each branch output h_c is multiplied by a mask r_c (0 when the cue's detection rate is below a threshold τ, otherwise 1) before the fused head predicts alert or drowsy. Whole cues are also switched off at random during training.
- **Masked loss:** L = Σ_k λ_k · [Σ_i m_ik · BCE(p_ik, y_ik)] / Σ_i m_ik, so each head learns only from samples that carry its label (fused head: UTA-RLDD and NTHU-DDD; mouth head: YawDD and NTHU-DDD; eye and head-pose heads: NTHU-DDD).

## Datasets

| Dataset | Role in this study |
|---|---|
| UTA-RLDD | Primary dataset. Trains and tests the fused head and the single-head network. Alert vs. drowsy; low-vigilant videos are excluded from the main task. |
| YawDD | Trains the mouth head; compares detection rate and mouth-head performance between the mirror-mounted and dashboard-mounted cameras. |
| NTHU-DDD | Trains the eye and head-pose heads; natural-occlusion test (glasses, sunglasses, night-time infrared). |

The datasets are **not** included in this repository. Request each one from its owners, follow its licence, and place it under `data/raw/` as described in [`data/raw/README.md`](data/raw/README.md).

### Augmentation and stress-test conditions (proposed starting parameters)

| Condition | How it is simulated | Starting parameters |
|---|---|---|
| Occlusion | Opaque rectangle over the eye or mouth region for a run of consecutive frames | Patch covers 10–30% of the face box |
| Low light | Brightness and contrast reduced | Brightness 30–70% of the original; contrast 50–80% |
| Motion blur | Linear blur in a random direction | Blur length 5–15 pixels |
| Camera placement | Not simulated; real YawDD recordings from two camera positions | Under the front mirror and on the dash |

## Evaluation

Every model is evaluated after training without and with augmentation, on the same held-out participants. Results are reported as the mean and standard deviation across the five rounds.

| Test condition | Models |
|---|---|
| Original (unmodified) test videos (reference) | All three |
| Stress test: occlusion, low light, motion blur | All three |
| Natural conditions: NTHU-DDD glasses, sunglasses, and night-time videos | All three |
| Camera position: YawDD mirror vs. dashboard camera (mouth head and detection rate) | MULAT only |

Metrics: accuracy, precision, recall, F1 score, and per-cue detection rate.

---

## Repository layout

```
FuseCue/
├── configs/
│   ├── default.yaml              # global settings (paths, splitting, augmentation, extraction)
│   └── datasets/                 # one YAML per dataset (uta_rldd, yawdd, nthu_ddd, synthetic_fixture)
├── data/                         # NOT versioned: raw/, manifests/, splits/, augmented/, processed/
├── docs/                         # environment records
├── models/                       # NOT versioned: MediaPipe face_landmarker.task (see models/README.md)
├── results/                      # NOT versioned: generated reports and figures
├── scripts/
│   ├── download_model.py         # downloads/verifies the MediaPipe model and records its SHA-256
│   └── freeze_env.py             # writes requirements-lock.txt and docs/environment.json
├── src/fusecue/                  # Python package
│   ├── config.py                 # YAML config loading and overrides
│   ├── data/                     # manifest schema and dataset adapters
│   └── utils/                    # I/O, logging, video helpers
├── pyproject.toml
├── requirements.txt
└── requirements-lock.txt
```

## Setup

Tested with Python 3.11 on Windows (see `docs/environment.json`).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Download `face_landmarker.task` from the official [MediaPipe Face Landmarker guide](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) and place it at `models/mediapipe/face_landmarker.task` (details in [`models/README.md`](models/README.md)).

Optional environment variables (copy `.env.example` to `.env`): `FUSECUE_DATA_ROOT` and `FUSECUE_FACE_LANDMARKER_MODEL`.

## Implementation status

| Component | Status |
|---|---|
| Repository scaffold, configs, environment records | Done |
| Manifest schema and config-driven dataset adapters | In progress |
| Subject-wise splitting | Planned |
| Training augmentation (occlusion, low light, motion blur) | Planned |
| Landmark extraction and feature computation | Planned |
| MULAT, single-head network, and XGBoost training | Planned |
| Robustness evaluation | Planned |
| Demo application | Planned |

## Citation

If you use this work, please cite the manuscript:

> E. A. E. B. Tiamzon III, "MULAT: Fusing Eye, Mouth, and Head-Pose Cues in a Multi-Head Deep Learning Classifier for Driver Drowsiness Detection," Special Problem, Institute of Computer Science, University of the Philippines Los Baños, 2026.
