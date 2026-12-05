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
3. Classifies violent vs. normal behavior using a lightweight **2-Layer Bidirectional GRU (BiGRU)** (~85,281 parameters, 1.31 MB) stabilized by a **Moving Average filter ($W = 7$, $\tau = 0.50$)**.

### Headline Performance (86,025 Leakage-Free Real-World Test Sequences)

| Model Configuration | Features | Params | Accuracy | Fight F1 | Recall | Precision | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Proposed: 2-Layer BiGRU + Moving Avg ($W=7$)** | **9 Physics** | **~85,281** | **97.35%** | **0.8914** | **0.8777** | **0.9055** | **0.9805** |
| **2-Layer BiLSTM + Moving Avg ($W=7$)** | 9 Physics | ~141,889 | 97.04% | 0.8788 | 0.8674 | 0.8905 | 0.9763 |
| **2-Layer BiGRU (Baseline — Unsmoothed)** | 9 Physics | ~85,281 | 95.88% | 0.8337 | 0.8400 | 0.8300 | 0.9805 |
| **2-Layer BiLSTM (Baseline — Unsmoothed)** | 9 Physics | ~141,889 | 95.08% | 0.8062 | 0.8273 | 0.7862 | 0.9763 |

> **Full-Stack Production Platform:**  
> Companion repository [**fight-detection-dashboard**](https://github.com/jirachotpi/fight-detection-dashboard) implements the Three-Tier Hybrid Edge-Cloud system (FastAPI, Redis Pub/Sub, MongoDB, Cloudflare Zero-Trust Tunnel, Next.js 16 Dashboard, 8–10s auto MP4 evidence clipping, and Multimodal Multilingual CLIP video search).

---

## End-to-End Processing Pipeline

<div align="center">
  <img src="docs/assets/pipeline_overview_en.png" alt="End-to-End Fight Detection Pipeline" width="95%" />
  <p><em>End-to-end research and deployment workflow: Video Ingestion → YOLO11-Pose & ByteTrack → Candidate Selection → 9 Physics Feature Engineering → 2-Layer BiGRU & Temporal Smoothing → Hybrid Edge-Cloud Dashboard.</em></p>
</div>

### 1. Datasets & Leakage-Free Video-Level Split
Compiled from **4 surveillance benchmarks** totaling **2,432 videos** (941 Fight / 1,491 Normal at 720p–1080p, 25–30 FPS): **UBI-Fights** (1,000 clips), **CCTV-Fights** (1,000 clips), **RWF-2000** (400 clips), and **Kranok-NV** (32 clips). Strict **video-level hold-out splitting** prevents any frame overlap across splits:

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
* Standardized via training-set Z-score normalization into tensors of shape `(N, 64, 9)`.

### 3. Sequential Neural Architecture (`2-Layer BiGRU`)
`SpatialDropout1D(0.2)` → `BiGRU(64 units × 2, return_sequences=True)` → `BatchNorm + Dropout(0.4)` → `BiGRU(32 units × 2)` → `BatchNorm + Dropout(0.4)` → `Dense(16, ReLU) + Dropout(0.3)` → `Dense(1, Sigmoid)`.

---

## Experimental Evaluation

### 1. Controlled Benchmark vs. Traditional Joint Angles (86,025 Test Sequences)
To evaluate whether interpersonal kinematics outperform static single-person pose geometry in real CCTV scenes, we benchmarked our **9 Physics Features** against the **16 Joint Angles** method of Kwan-Loo et al. under identical YOLO11-Pose keypoints and identical test splits:

| Rank | Model & Method | Feature Set | Dim | Accuracy | Fight F1 | Recall | Precision |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Proposed: 2-Layer BiGRU + Moving Avg ($W=7$)** | **9 Physics Features** | **9** | **97.35%** | **0.8914** | **0.8777** | **0.9055** |
| 2 | **Proposed: 2-Layer BiGRU (Baseline)** | **9 Physics Features** | **9** | **95.88%** | **0.8337** | **0.8400** | **0.8300** |
| 3 | **Proposed: 2-Layer BiLSTM (Baseline)** | **9 Physics Features** | **9** | **95.08%** | **0.8062** | **0.8273** | **0.7862** |
| 4 | Controlled: 2-Layer BiGRU | 16 Joint Angles | 16 | 63.39% | 0.5313 | 0.6482 | 0.4502 |
| 5 | Baseline: Frame Dense DNN (Kwan-Loo et al.) | 16 Joint Angles | 16 | 67.25% | 0.3518 | 0.2776 | 0.4801 |
| 6 | Baseline: LSTM-DNN (Kwan-Loo Variant) | 16 Joint Angles | 16 | 58.47% | 0.4301 | 0.4896 | 0.3835 |
| 7 | Baseline: Seq Flatten DNN | 16 Joint Angles | 16 | 55.28% | 0.4624 | 0.6007 | 0.3758 |

#### Literature Replication Validation on Kranok-NV
To verify that our implementation of Kwan-Loo et al. faithfully followed the original paper before testing on complex CCTV footage, we validated our reproduction directly on the **Kranok-NV** dataset (achieving **99.81% Video-Level Accuracy** vs. 98.81% reported, and **98.11% Frame-Level Accuracy** vs. 98.28% reported — within 0.06–0.17% of the original paper):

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

* On the 86,025 test set, **2-Layer BiGRU** achieves TP = 8,907, TN = 73,562, FP = 1,821, FN = 1,735 (**AUC = 0.9805**), outperforming **2-Layer BiLSTM** (**AUC = 0.9763**) while requiring **40% fewer parameters** (~85,281 vs. ~141,889).

---

### 3. Five-Axis Master Ablation Study

| Axis | Experimental Scope | Key Scientific Finding |
| :--- | :--- | :--- |
| **1. LOO Feature Ablation** | Leave-one-out removal across all 9 physics features | Movement directions ($d_a, d_b$) and velocities ($v_a, v_b$) are most critical; removing $d_a$ causes F1 to drop by **51.99% points** (to 0.3138). |
| **2. Architecture Ablation** | 11 architectures (BiGRU, BiLSTM, Wide/3-Layer, 1D-CNN, Transformer, UniRNN, MLP) | **2-Layer BiGRU (0.8337 F1)** ranks #1; non-temporal Dense MLP drops to **0.3753 F1**, proving temporal modeling is essential. |
| **3. Temporal Window ($T$)** | $T \in \{8, 16, 32, 48, 64\}$ frames | Short windows ($T=8$, 0.27s) yield only **0.5197 F1**; **$T=64$ frames (2.13s)** captures the full strike-and-recoil cycle. |
| **4. Regularization** | BatchNorm & Dropout ablation | Removing BatchNorm drops F1 to **0.6588**; removing Dropout (`0.0`) causes severe overfitting (30.91% test accuracy). |
| **5. Temporal Smoothing** | Raw vs. Moving Average ($W \in \{3,5,7\}$) & Consecutive-K | **Moving Average ($W=7$)** suppresses single-frame flicker, raising Accuracy to **97.35%** and Fight F1 to **0.8914** (+6.3% gain). |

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

Benchmarked on **AMD Ryzen 5 5600 (6C/12T) + 16 GB DDR4 + NVIDIA GeForce RTX 5060 (8 GB GDDR7)**:

| System Component | Measured Performance |
| :--- | :---: |
| Pose Estimation (`YOLO11-Pose`) | **8–12 ms / frame** (GPU) |
| Kinematic Feature Extractor (`9 Physics Features`) | **0.077 ms / candidate pair** |
| Sequential Inference (`2-Layer BiGRU`) | **1.5 ms** (GPU) / **21.6 ms** (CPU) |
| **End-to-End Pipeline Throughput** | **46–100+ FPS** (exceeds 30 FPS real-time standard) |
| Hybrid Cloud Alert Latency (`Cloudflare Tunnel` / `WebSocket`) | ≤ 45 ms RTT / ≤ 25 ms WebSocket push |

---

## Repository Structure

```text
fight-detection-ml-pipeline/
├── docs/assets/                        # Publication-grade evaluation plots & pipeline diagram
├── models/
│   └── fight_detection_final_BiGRU.keras   # Primary 2-Layer BiGRU model (~85K params, 1.31 MB)
├── scripts/
│   ├── step2_extract_keypoints_yolo.py     # YOLO11-Pose 17-keypoint extraction
│   ├── step3_candidate_selection_yolo2.py  # ByteTrack & spatial proximity pair selection
│   ├── step4_feature_engineering_v3_advanced.py # 9 Physics Interaction Features pipeline
│   ├── step5_train_final.py                # 2-Layer BiGRU training with EarlyStopping
│   ├── step6_inference.py                  # Real-time inference & Moving Average (W=7) filter
│   ├── benchmark_latency.py                # Component-level GPU/CPU latency benchmark
│   ├── ablation_best_now2/                 # 5-Axis Master Ablation Study scripts
│   ├── ablation_bilstm/                    # Comparative BiLSTM ablation scripts
│   └── kwanloo_reproduction/               # Kwan-Loo et al. replication & controlled benchmark
├── reports/                            # Structured ablation & benchmark evaluation logs
├── utils/                              # Kinematic & geometry helper modules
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

# 3. Run real-time inference on a video stream or MP4 clip
python scripts/step6_inference.py --source path/to/video.mp4 --model models/fight_detection_final_BiGRU.keras
```

---

## Author & Copyright

**Jirachot Pimpalia**  
- GitHub: [@jirachotpi](https://github.com/jirachotpi)
- Live Interactive Dashboard Demo: [fight-detection-dashboard.vercel.app](https://fight-detection-dashboard.vercel.app/)
- Companion Production App Repo: [fight-detection-dashboard](https://github.com/jirachotpi/fight-detection-dashboard)

> **Copyright © 2026 Jirachot Pimpalia. All rights reserved.**  
> This repository is publicly shared strictly for **portfolio showcase, technical evaluation, and academic review purposes**. Unauthorized copying, commercial use, or redistribution without explicit permission is prohibited.
