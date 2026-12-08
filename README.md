<div align="center">

# Real-Time Fight Detection in CCTV Using Human Keypoints and Deep Learning Models

**9-Dimensional Physics Interaction Kinematics + 2-Layer BiGRU for Real-Time Surveillance**

[![English](https://img.shields.io/badge/README-English-blue?style=for-the-badge)](README.md)
[![ภาษาไทย](https://img.shields.io/badge/README-ภาษาไทย-orange?style=for-the-badge)](README.th.md)
[![Live UI Demo](https://img.shields.io/badge/Live_UI_Demo-Vercel-ef4444?style=for-the-badge&logo=vercel)](https://fight-detection-dashboard.vercel.app/)
[![Production App](https://img.shields.io/badge/Production_Dashboard-Next.js_%2B_FastAPI-10b981?style=for-the-badge&logo=github)](https://github.com/jirachotpi/fight-detection-dashboard)

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow_/_Keras-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch_2.x-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLO11--Pose-00FFFF?logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV_4.9-5C3EE8?logo=opencv&logoColor=white)

<br />
<br />

<img src="docs/assets/live_demo.gif" alt="Real-Time Fight Detection Live Demo" width="95%" />
<p><em>Real-time GPU inference (YOLO11-Pose + ByteTrack + 2-Layer BiGRU): 17-keypoint tracking → instant fight detection alert → automatic forensic snapshot & MP4 evidence playback.</em></p>

</div>

---

## Executive Summary

Conventional video-based violence detection models relying on raw RGB frames (e.g., 3D-CNNs or Video Transformers) impose heavy GPU overhead and suffer from severe sensitivity to illumination changes and background clutter.

This project introduces a **privacy-preserving, pose-based sequential Deep Learning pipeline** that:
1. Extracts **17 COCO skeletal keypoints** via **YOLO11-Pose** coupled with **ByteTrack** multi-person tracking and spatial proximity candidate selection ($D_{\text{thresh}} \approx 2.5 \times H_{\text{person}}$).
2. Transforms interacting torso centroids into **9 physics-based interaction features** over a sliding temporal window of **$T = 64$ frames** (2.13s at 30 FPS).
3. Classifies violent vs. normal behavior using a lightweight **2-Layer Bidirectional GRU (BiGRU)** (108,481 parameters, 1.37 MB), optionally followed by a **causal Moving Average filter ($W = 7$, $\tau = 0.50$)** applied to the window scores of each tracked pair.

### Headline Performance (86,025 Test Windows, Video-Level Split)

Window-level results on the held-out test set (threshold $\tau = 0.50$). The moving average is computed **inside each tracked pair only**: *causal* uses the current and previous windows (what a live system can do); *centered* also uses later windows (offline review only).

| Model Configuration | Features | Params | Accuracy | Fight F1 | Recall | Precision | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2-Layer BiGRU (raw window score)** | 9 Physics | 108,481 | **95.67%** | **0.8285** | 0.8450 | 0.8126 | **0.9807** |
| **2-Layer BiGRU + causal Moving Avg ($W=7$)** | 9 Physics | 108,481 | **96.79%** | **0.8702** | 0.8691 | 0.8714 | — |
| 2-Layer BiGRU + centered Moving Avg ($W=7$, offline) | 9 Physics | 108,481 | 97.00% | 0.8768 | 0.8632 | 0.8909 | — |
| 2-Layer BiLSTM (raw window score) | 9 Physics | 141,889 | 95.08% | 0.8062 | 0.8273 | 0.7862 | 0.9763 |
| 2-Layer BiLSTM + causal Moving Avg ($W=7$) | 9 Physics | 141,889 | 96.41% | 0.8549 | 0.8539 | 0.8559 | — |

> **Correction (Dec 2026):** earlier versions of this README reported 97.35% / F1 0.8914 for "BiGRU + Moving Avg (W=7)". That figure smoothed the whole flattened test set, mixing windows of different videos and pairs and using future windows, so it overstated the result. The leak-free numbers above replace it ([`scripts/pair_smoothing.py`](scripts/pair_smoothing.py), [`reports/ablation_study_BEST_NOW2/dim5_postprocessing.json`](reports/ablation_study_BEST_NOW2/dim5_postprocessing.json)).

> **Full-Stack Production Platform:**  
> Companion repository [**fight-detection-dashboard**](https://github.com/jirachotpi/fight-detection-dashboard) implements the Three-Tier Hybrid Edge-Cloud system (FastAPI, Redis Pub/Sub, MongoDB, Cloudflare Zero-Trust Tunnel, Next.js 16 Dashboard, 8–10s auto MP4 evidence clipping, and Multimodal Multilingual CLIP video search).

---

## End-to-End Processing Pipeline

<div align="center">
  <img src="docs/assets/pipeline_overview_en.png" alt="End-to-End Fight Detection Pipeline" width="95%" />
  <p><em>End-to-end research and deployment workflow: Video Ingestion → YOLO11-Pose & ByteTrack → Candidate Selection → 9 Physics Feature Engineering → 2-Layer BiGRU & Temporal Smoothing → Hybrid Edge-Cloud Dashboard.</em></p>
</div>

### 1. Datasets & Leakage-Free Video-Level Split
Compiled from **4 public sources** totaling **2,432 video clips** (941 Fight / 1,491 Normal). Counts are the clips listed in `data/processed/candidates_old_data/candidate_pairs.json`, the input of the main BiGRU's dataset:

| Source | Clips available locally | Clips used | Classes used |
| :--- | :---: | :---: | :--- |
| **UBI-Fights** | 1,000 (216 fight / 784 normal) | **781** | 202 fight + 579 normal |
| **CCTV-Fights** (`CCTV_DATA` + `NON_CCTV_DATA`) | 1,000 | **739** | fight only |
| **RWF-2000** | 2,000 (1,000 fight / 1,000 non-fight) | **342** | normal only |
| **Kranok-NV** | 3,683 (683 violent / 3,000 normal) | **570** | normal only |
| **Total** | | **2,432** | 941 fight + 1,491 normal |

About 1,928 of these clips contain a candidate pair visible together for at least 64 frames; the rest add no windows. Fight clips come only from UBI-Fights and CCTV-Fights, while most normal clips come from RWF-2000 and Kranok-NV (see Known Limitations). Splitting is done **per video**, so windows from one video never appear in two splits. Train is undersampled to 50/50; validation and test keep the natural imbalance:

| Dataset Split | Normal Sequences | Fight Sequences | Total Sequences ($T=64$) | Fight Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **Train Set** (Balanced Undersampling) | 64,572 | 64,572 | **129,144** | 50.00% |
| **Validation Set** (Real-World Imbalanced) | 125,040 | 10,438 | **135,478** | 7.70% |
| **Test Set** (Unseen Benchmark) | 75,383 | 10,642 | **86,025** | 12.37% |
| **Total** | **264,995** | **85,652** | **350,647** | **24.43%** |

### 2. 9-Dimensional Physics Interaction Features
For each candidate pair $(A, B)$ with torso centroids $C_{a,t}, C_{b,t}$ (averaged over COCO shoulders & hips $\{5, 6, 11, 12\}$):
* **Individual Kinematics (6 dims):** Velocities ($v_a, v_b$), accelerations ($a_a, a_b$), and movement direction angles ($d_a, d_b = \text{atan2}(\Delta y, \Delta x)$).
* **Interpersonal Interaction (3 dims):** Euclidean torso distance ($dist$), frame-to-frame distance change ($\Delta dist$), and mutual approach velocity ($approach\_vel = -\Delta dist / \Delta t$).
* Keypoint coordinates are divided by frame width/height (0–1) before the features are computed; the features are **not** further standardized (angles stay in radians). Tensor shape `(N, 64, 9)`.

### 3. Sequential Neural Architecture (`2-Layer BiGRU`)
`BiGRU(64 units × 2, return_sequences=True)` → `BatchNorm + Dropout(0.4)` → `BiGRU(64 units × 2)` → `BatchNorm + Dropout(0.4)` → `Dense(32, ReLU)` → `Dense(1, Sigmoid)` — 108,481 parameters (as stored in `models/fight_detection_final_BiGRU.keras`).

---

## Experimental Evaluation

### 1. Benchmark vs. Traditional Joint Angles
To evaluate whether interpersonal kinematics outperform single-person pose geometry in CCTV scenes, we compared our **9 Physics Features** with the **16 Joint Angles** method of Kwan-Loo et al. Both use the same YOLO11-Pose keypoints from our own videos, but **the test sets differ**: the physics-feature rows use 2,432 videos (`candidates_old_data`, 86,025 test windows), while the joint-angle rows use 2,868 videos (`candidates_old_V3`, 162,198 test samples) with a differently ordered video list, so the two splits share only a small part of their test videos, so the rows below are indicative rather than a strict head-to-head:

| Rank | Model & Method | Feature Set | Dim | Accuracy | Fight F1 | Recall | Precision |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Proposed: 2-Layer BiGRU + causal Moving Avg ($W=7$)** | **9 Physics Features** | **9** | **96.79%** | **0.8702** | **0.8691** | **0.8714** |
| 2 | **Proposed: 2-Layer BiGRU (raw)** | **9 Physics Features** | **9** | **95.67%** | **0.8285** | **0.8450** | **0.8126** |
| 3 | **Proposed: 2-Layer BiLSTM (Baseline)** | **9 Physics Features** | **9** | **95.08%** | **0.8062** | **0.8273** | **0.7862** |
| 4 | Controlled: 2-Layer BiGRU | 16 Joint Angles | 16 | 63.39% | 0.5313 | 0.6482 | 0.4502 |
| 5 | Baseline: Frame Dense DNN (Kwan-Loo et al.) | 16 Joint Angles | 16 | 67.25% | 0.3518 | 0.2776 | 0.4801 |
| 6 | Baseline: LSTM-DNN (Kwan-Loo Variant) | 16 Joint Angles | 16 | 58.47% | 0.4301 | 0.4896 | 0.3835 |
| 7 | Baseline: Seq Flatten DNN | 16 Joint Angles | 16 | 55.28% | 0.4624 | 0.6007 | 0.3758 |

#### Literature Replication Validation on Kranok-NV
To verify that our implementation of Kwan-Loo et al. faithfully followed the original paper before testing on complex CCTV footage, we validated our reproduction directly on the **Kranok-NV** dataset (**99.81% video-level accuracy** vs. 98.81% reported (+1.00 pt), and **98.11% frame-level accuracy** vs. 98.28% reported (−0.17 pt)):

<div align="center">
  <img src="docs/assets/kwanloo_reproduction_comparison.png" alt="Replication Validation on Kranok-NV Dataset" width="88%" />
  <p><em>Replication validation of Kwan-Loo et al. on the Kranok-NV dataset (Video-Level and Frame-Level evaluation).</em></p>
</div>

---

### 2. Primary Model Comparison: 2-Layer BiGRU vs. 2-Layer BiLSTM

<div align="center">
  <img src="docs/assets/benchmark_bigru_vs_bilstm.png" alt="2-Layer BiGRU vs 2-Layer BiLSTM Comparison" width="85%" />
</div>

<div align="center">
  <img src="docs/assets/roc_curve_BiGRU.png" alt="ROC Curve 2-Layer BiGRU" width="48%" />
  <img src="docs/assets/roc_curve_BiLSTM.png" alt="ROC Curve 2-Layer BiLSTM" width="48%" />
</div>

* On the 86,025 test windows (raw score, $\tau = 0.50$), **2-Layer BiGRU** gets TP = 8,992, TN = 73,309, FP = 2,074, FN = 1,650 (**AUC = 0.9807**); **2-Layer BiLSTM** gets TP = 8,804, TN = 72,989, FP = 2,394, FN = 1,838 (**AUC = 0.9763**). The BiGRU has **~24% fewer parameters** (108,481 vs. 141,889).
* The two final models were not trained under an identical schedule, so part of the gap may come from training rather than the cell type.

---

### 3. Five-Axis Master Ablation Study

Axes 1–4 retrain every variant for a short, fixed budget of **8 epochs**, so they are compared with the same 8-epoch 2-layer BiGRU reference (**F1 0.7167**, $T=64$), not with the fully trained model above.

| Axis | Experimental Scope | Key Finding |
| :--- | :--- | :--- |
| **1. LOO Feature Ablation** | Leave-one-out removal across all 9 physics features | Movement directions ($d_a, d_b$) and velocities ($v_a, v_b$) matter most; removing $d_a$ drops F1 to **0.3138** (vs. 0.7167 reference). |
| **2. Architecture Ablation** | 10 alternatives (BiLSTM, Wide/Narrow/1-/3-Layer BiGRU, 1D-CNN, Transformer, UniRNN, MLP) | Under the same budget, **Wide BiGRU-128 (F1 0.7887)** and **3-Layer BiGRU (0.7237)** score slightly above the 2-layer reference (0.7167); the 2-layer model was kept for its size/speed. The non-temporal Dense MLP drops to **0.3828 F1**, so temporal modeling clearly matters. |
| **3. Temporal Window ($T$)** | $T \in \{8, 16, 32, 48, 64\}$ frames | Short windows ($T=8$, 0.27s) yield only **0.5197 F1**; **$T=64$ frames (2.13s)** gives the best F1 (0.7167). |
| **4. Regularization** | BatchNorm & Dropout ablation | Removing BatchNorm drops F1 to **0.6588**; with Dropout 0.0 the 8-epoch run collapses toward predicting "fight" (30.91% accuracy, recall 0.98). |
| **5. Temporal Smoothing** | Raw vs. Moving Average ($W \in \{3,5,7\}$, causal & centered) & Consecutive-K — all inside each tracked pair | **Causal Moving Average ($W=7$)** raises F1 from **0.8285 → 0.8702** (accuracy 95.67% → 96.79%). Consecutive-K hurts recall badly because most fight tracks are only ~2 windows long. |

<div align="center">
  <img src="docs/assets/feature_importance_drop.png" alt="Leave-One-Out Feature Importance Drop" width="48%" />
  <img src="docs/assets/architecture_comparison.png" alt="Neural Architecture Ablation" width="48%" />
</div>
<div align="center">
  <img src="docs/assets/temporal_window_curve.png" alt="Temporal Window Sensitivity Curve" width="48%" />
  <img src="docs/assets/threshold_tradeoff.png" alt="Decision Threshold Trade-off" width="48%" />
</div>

---

## Real-Time Latency & Throughput

Measured by the author on **AMD Ryzen 5 5600 (6C/12T) + 16 GB DDR4 + NVIDIA GeForce RTX 5060 (8 GB GDDR7)**. The feature and BiGRU rows come from [`scripts/benchmark_latency.py`](scripts/benchmark_latency.py); the YOLO, end-to-end and network rows are the author's measurements and their logs are not included in this repository:

| System Component | Measured Performance |
| :--- | :---: |
| Pose Estimation (`YOLO11-Pose`) | **8–12 ms / frame** (GPU) |
| Kinematic Feature Extractor (`9 Physics Features`) | **0.077 ms / candidate pair** |
| Sequential Inference (`2-Layer BiGRU`) | **1.5 ms** (GPU) / **21.6 ms** (CPU) |
| **End-to-End Pipeline Throughput** | **46–100+ FPS** (exceeds 30 FPS real-time standard) |
| Hybrid Cloud Alert Latency (`Cloudflare Tunnel` / `WebSocket`) | ≤ 45 ms RTT / ≤ 25 ms WebSocket push |

---

## Known Limitations

* **Window-level metrics.** All accuracy/F1 numbers are per 64-frame pair window. The live pipeline (alerts per video or per event) has not been evaluated on a labelled set.
* **Dataset rebuild.** `scripts/step4_feature_engineering_v2_NEWDATA.py` keeps fight windows only if `avg_dist <= 400` and `max_vel >= 1.5`, thresholds written for pixel coordinates. On the 0–1 coordinates stored by step 2 this would drop every fight window, The script also reads each video's keypoint file from a `path` field that none of the pairs in `candidate_pairs.json` have, so run as written it skips every video. The dataset in `data/processed/datasets_final/FULL_DATA_step4_v2_olddata_NEW` was therefore produced by an earlier variant of the script that is not preserved exactly. The saved `.npy` files are the reference for all reported results.
* **Source and class are linked.** Every fight clip comes from UBI-Fights or CCTV-Fights, and RWF-2000 and Kranok-NV contribute only normal clips. The model may partly learn differences between the sources (camera, framing, resolution) instead of fighting itself. Adding the unused fight clips of RWF-2000 and Kranok-NV would remove this shortcut.
* **Missing poses in training data.** When YOLO found no pose in a person crop, step 2 stored all-zero keypoints, so the centroid jumps to (0, 0) for that frame. Such jumps appear in 61–69% of test windows (both classes). `step6_inference.py` skips frames without a pose instead, so live inputs are cleaner than the training inputs.
* **Different selection of pairs.** Training used the pairs chosen by step 3; `step6_inference.py` scores every pair of people standing within 2.5 × person height of each other, which can include harder pairs than the test set.

---

## Repository Structure

```text
fight-detection-ml-pipeline/
├── docs/assets/                        # Publication-grade evaluation plots & pipeline diagram
├── models/
│   └── fight_detection_final_BiGRU.keras   # Primary 2-Layer BiGRU model (108,481 params, 1.37 MB)
├── scripts/
│   ├── step2_extract_keypoints_yolo.py     # YOLO11-Pose 17-keypoint extraction
│   ├── step3_candidate_selection_yolo2.py  # ByteTrack & spatial proximity pair selection
│   ├── step4_feature_engineering_v3_advanced.py # 9 Physics Interaction Features pipeline
│   ├── step5_train_final.py                # 2-Layer BiGRU training with EarlyStopping
│   ├── step6_inference.py                  # Video/webcam inference (same features as training) + causal W=7 filter
│   ├── pair_smoothing.py                   # Leak-free per-pair smoothing used in evaluation
│   ├── benchmark_latency.py                # Component-level GPU/CPU latency benchmark
│   ├── ablation_best_now2/                 # 5-Axis Master Ablation Study scripts
│   ├── ablation_bilstm/                    # Comparative BiLSTM ablation scripts
│   └── kwanloo_reproduction/               # Kwan-Loo et al. replication & controlled benchmark
├── reports/                            # Structured ablation & benchmark evaluation logs
├── requirements.txt                    # Python dependencies
├── README.md                           # English documentation
└── README.th.md                        # Thai documentation
```

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/jirachotpi/fight-detection-ml-pipeline.git
cd fight-detection-ml-pipeline

# 2. Create virtual environment & install dependencies
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

# 3. Run inference on an MP4 clip (or --video 0 for a webcam)
python scripts/step6_inference.py --video path/to/video.mp4 --model models/fight_detection_final_BiGRU.keras
#    --smooth 7      causal moving average over the last 7 window scores of a pair (1 = off)
#    --no-show       no preview window;  --output result.mp4  annotated video
```

`yolo11n-pose.pt` is downloaded automatically by Ultralytics on first run. The `.keras` model in `models/` is the one evaluated above.

---

## Author & Copyright

**Jirachot Pimpalia**  
- GitHub: [@jirachotpi](https://github.com/jirachotpi)
- Live Interactive Dashboard Demo: [fight-detection-dashboard.vercel.app](https://fight-detection-dashboard.vercel.app/)
- Companion Production App Repo: [fight-detection-dashboard](https://github.com/jirachotpi/fight-detection-dashboard)

> **Copyright © 2026 Jirachot Pimpalia. All rights reserved.**  
> This repository is publicly shared strictly for **portfolio showcase, technical evaluation, and academic review purposes**. Unauthorized copying, commercial use, or redistribution without explicit permission is prohibited.
