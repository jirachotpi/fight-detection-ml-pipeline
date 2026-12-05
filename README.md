<div align="center">

# Real-Time CCTV Fight Detection — Deep Learning & ML Pipeline

**Physics-Informed Pose Kinematics + Lightweight 2-Layer BiGRU for Real-Time Violence Detection**

[![English](https://img.shields.io/badge/README-English-blue?style=for-the-badge)](README.md)
[![ภาษาไทย](https://img.shields.io/badge/README-ภาษาไทย-orange?style=for-the-badge)](README.th.md)
[![Live UI Demo](https://img.shields.io/badge/Live_UI_Demo-Vercel-ef4444?style=for-the-badge&logo=vercel)](https://fight-detection-dashboard.vercel.app/)
[![Production App](https://img.shields.io/badge/Production_Dashboard-Next.js_%2B_FastAPI-10b981?style=for-the-badge&logo=github)](https://github.com/jirachotpi/fight-detection-dashboard)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow_/_Keras-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLO11--Pose-00FFFF?logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)

</div>

---

## Executive Summary

Most video-based violence detection systems rely on heavy 3D-CNNs or Vision Transformers processing raw RGB frames, which suffer from high GPU memory overhead, background/lighting bias, and poor real-time scalability on edge hardware.

This repository presents a **privacy-preserving, pose-based Deep Learning pipeline** that extracts **17 COCO human keypoints** via **YOLO11-Pose + ByteTrack**, engineers **9-dimensional kinematic interaction features** per candidate pair, and classifies temporal sequences ($T = 64$ frames) with an ultra-lightweight **2-Layer BiGRU** (~85K parameters, 1.31 MB).

### Key Results (86,025 Leakage-Free Test Sequences)

| Metric | Raw 2-Layer BiGRU | BiGRU + Moving Avg ($W=7$) |
| :--- | :---: | :---: |
| **Accuracy** | 95.88% | **97.35%** |
| **Fight F1-Score** | 0.8337 | **0.8914** |
| **Fight Recall** | 84.00% | **87.77%** |
| **Fight Precision** | 83.00% | **90.55%** |
| **AUC-ROC** | **0.9805** | **0.9805** |
| **Model Size / Params** | 1.31 MB (~85,281 params) | 1.31 MB (~85,281 params) |
| **End-to-End Throughput** | **46–100+ FPS** (RTX 5060) | **46–100+ FPS** (RTX 5060) |

> **Looking for the Full-Stack Production Application?**  
> See the companion repository: [**fight-detection-dashboard**](https://github.com/jirachotpi/fight-detection-dashboard) — featuring Next.js Live Multi-Camera Dashboard, FastAPI, Redis Pub/Sub, MongoDB, automated 8–10s MP4 evidence clipping, hot-swappable AI models, and Multilingual CLIP semantic video search.

---

## System Pipeline & Architecture

<div align="center">
  <img src="docs/assets/pipeline_overview.png" alt="End-to-End Processing Pipeline" width="95%" />
  <p><em>End-to-end 6-stage pipeline from raw CCTV frames to temporal smoothing and real-time alert generation.</em></p>
</div>

### 9-Dimensional Physics Interaction Features
Instead of feeding raw coordinates or static single-person joint angles, the pipeline models **interpersonal physical dynamics** between every candidate pair $(A, B)$:

| Category | Features (9 Dimensions) | Engineering Intuition |
| :--- | :--- | :--- |
| **Individual Kinematics (6)** | $v_A, a_A, d_A, v_B, a_B, d_B$ | Captures explosive limb/body velocity, sudden acceleration spikes, and rapid directional changes of each subject. |
| **Interpersonal Interaction (3)** | $\text{dist}_{AB}, \Delta\text{dist}_{AB}, v_{\text{approach}}$ | Captures close-quarters convergence, rapid distance collapse, and high-speed mutual approach indicative of physical confrontation. |

* **Feature extraction latency:** **0.077 ms per candidate pair**
* **Privacy by Design:** Only numeric skeleton kinematics are processed by the classifier—invariant to clothing, skin tone, lighting, and camera background.

---

## Experimental Results & 5-Axis Ablation Study

Evaluated on **350,647 total sequences** with a strict **video-level split** (preventing temporal data leakage) yielding **86,025 unseen test sequences** (75,383 Normal / 10,642 Fight).

### 1. BiGRU vs. BiLSTM & ROC Performance

<div align="center">
  <img src="docs/assets/benchmark_bigru_vs_bilstm.png" alt="BiGRU vs BiLSTM Benchmark" width="48%" />
  <img src="docs/assets/roc_curve_BiGRU.png" alt="ROC Curve BiGRU" width="48%" />
</div>

* **2-Layer BiGRU** outperforms **2-Layer BiLSTM** across every metric (**+2.75% F1**, **+4.38% Precision**, **0.9805 vs. 0.9763 AUC**) while using **~40% fewer parameters** (~85K vs. ~142K).

### 2. Controlled Benchmark & Literature Replication (Kwan-Loo et al.)

<div align="center">
  <img src="docs/assets/kwanloo_reproduction_comparison.png" alt="Kwan-Loo Replication Comparison" width="85%" />
</div>

* Replicated the joint-angle baseline from Kwan-Loo et al. and evaluated it under identical controlled conditions on our 86,025-sample test set, confirming that **interpersonal physics features** significantly outperform single-person joint angles in crowded CCTV scenes.

### 3. Five-Axis Master Ablation Study

| Axis | Investigation | Key Finding |
| :--- | :--- | :--- |
| **1. Feature Ablation (LOO & Group)** | Removing each feature/group individually | Motion direction ($d_A, d_B$) is the most critical signal (removing $d_A$ drops F1 by **-0.5199**). All 9 features together achieve peak performance. |
| **2. Architecture Ablation** | BiGRU vs. BiLSTM, UniGRU, UniLSTM, 1D-CNN, Transformer, Dense MLP | **2-Layer BiGRU (0.8337 F1)** leads all tested architectures with the best accuracy-to-latency ratio. |
| **3. Temporal Window ($T$)** | $T \in \{16, 32, 48, 64, 96\}$ frames | **$T = 64$ frames (~2.13s)** provides the optimal balance between temporal context and real-time responsiveness. |
| **4. Regularization** | SpatialDropout1D + L2 + Feature Scaling | Prevents overfitting on noisy CCTV pose sequences and stabilizes validation convergence. |
| **5. Temporal Smoothing** | Raw predictions vs. Moving Average ($W=7$) | Moving Average ($W=7$) eliminates transient false alarms, boosting Accuracy to **97.35%** and F1 to **0.8914** (+6.3% F1 gain). |

<div align="center">
  <img src="docs/assets/feature_importance_drop.png" alt="Feature Importance Drop" width="48%" />
  <img src="docs/assets/architecture_comparison.png" alt="Architecture Comparison" width="48%" />
</div>
<div align="center">
  <img src="docs/assets/temporal_window_curve.png" alt="Temporal Window Curve" width="48%" />
  <img src="docs/assets/threshold_tradeoff.png" alt="Threshold Tradeoff" width="48%" />
</div>

---

## Real-Time Inference Latency

Measured on consumer edge hardware (**AMD Ryzen 5 5600 + NVIDIA GeForce RTX 5060 8GB GDDR7**):

| Pipeline Stage | Latency |
| :--- | :---: |
| Pose Estimation (`YOLO11n-Pose`) | 8–12 ms / frame (GPU) |
| 9 Physics Feature Extraction | **0.077 ms** / candidate pair |
| Temporal Classifier (`2-Layer BiGRU`) | **1.5 ms** (GPU) / 21.6 ms (CPU) |
| **End-to-End Throughput** | **46–100+ FPS** (>30 FPS real-time target) |

---

## Repository Structure

```text
fight-detection-ml-pipeline/
├── docs/assets/                        # Curated architecture & evaluation figures
├── models/
│   └── fight_detection_final_BiGRU.keras   # Best trained 2-Layer BiGRU model (1.31 MB)
├── scripts/
│   ├── step2_extract_keypoints_yolo.py     # Stage 1: YOLO11-Pose 17-keypoint extraction
│   ├── step3_candidate_selection_yolo2.py  # Stage 2: ByteTrack multi-person pair selection
│   ├── step4_feature_engineering_v3_advanced.py # Stage 3: 9-dim kinematic feature extraction
│   ├── step5_train_final.py                # Stage 4: 2-Layer BiGRU training pipeline
│   ├── step6_inference.py                  # Stage 5: Real-time inference & temporal smoothing
│   ├── benchmark_latency.py                # Component-level latency profiling
│   ├── ablation_best_now2/                 # 5-Axis Master Ablation Study scripts
│   ├── ablation_bilstm/                    # BiLSTM ablation study scripts
│   └── kwanloo_reproduction/               # Controlled literature benchmark scripts
├── reports/
│   ├── ablation_study_BEST_NOW2/           # Master ablation tables & JSON logs
│   ├── ablation_study_bilstm/              # BiLSTM ablation results
│   ├── benchmark_kwanloo_joint_angles/     # Controlled benchmark results
│   └── feature_comparison_kwanloo_vs_proposed.md
├── utils/                                  # Shared geometry & data helper utilities
├── requirements.txt                        # Python dependencies
├── README.md                               # English documentation (this file)
└── README.th.md                            # Thai documentation
```

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/jirachotpi/fight-detection-ml-pipeline.git
cd fight-detection-ml-pipeline

# 2. Create a virtual environment and install dependencies
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

# 3. Run real-time inference on a video file (YOLO11n-Pose downloads automatically)
python scripts/step6_inference.py --source path/to/video.mp4 --model models/fight_detection_final_BiGRU.keras
```

---

## Author & Copyright

**Jirachot Pimpalia**  
- GitHub: [@jirachotpi](https://github.com/jirachotpi)
- Companion Production App: [fight-detection-dashboard](https://github.com/jirachotpi/fight-detection-dashboard)

> **Copyright © 2026 Jirachot Pimpalia. All rights reserved.**  
> This repository is publicly shared strictly for **portfolio showcase, technical evaluation, and academic review purposes**. Unauthorized copying, commercial use, or redistribution without explicit permission is prohibited.
