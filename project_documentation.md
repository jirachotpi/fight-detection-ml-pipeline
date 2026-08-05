# 🥊 Fight Detection Project — เอกสารโปรเจคฉบับสมบูรณ์

> **สร้างเมื่อ**: 27 กรกฎาคม 2026  
> **ที่อยู่โปรเจค**: `D:\fight_detection_project`

---

## 📋 สารบัญ

1. [ภาพรวมโปรเจค](#-ภาพรวมโปรเจค)
2. [สถาปัตยกรรมระบบ](#-สถาปัตยกรรมระบบ)
3. [โครงสร้างไดเรกทอรี](#-โครงสร้างไดเรกทอรี)
4. [Pipeline ทั้ง 6 ขั้นตอน](#-pipeline-ทั้ง-6-ขั้นตอน)
5. [รายละเอียดสคริปต์ทุกไฟล์](#-รายละเอียดสคริปต์ทุกไฟล์)
6. [สคริปต์เก่า (Legacy)](#-สคริปต์เก่า-legacy)
7. [ชุดข้อมูล (Datasets)](#-ชุดข้อมูล-datasets)
8. [โมเดลที่ใช้](#-โมเดลที่ใช้)
9. [Feature Engineering](#-feature-engineering)
10. [สคริปต์ยูทิลิตี้](#-สคริปต์ยูทิลิตี้)
11. [ผลลัพธ์และ Reports](#-ผลลัพธ์และ-reports)
12. [Dependencies](#-dependencies)

---

## 🎯 ภาพรวมโปรเจค

โปรเจคนี้เป็นระบบ **ตรวจจับการทะเลาะวิวาท (Fight Detection)** จากวิดีโอแบบ **end-to-end** โดยใช้แนวทาง:

1. **YOLO Pose Estimation** — ดึง keypoints ท่าทางของคน 17 จุด (COCO format) จากวิดีโอ
2. **Candidate Pair Selection** — เลือกคู่คนที่มีแนวโน้มจะกำลังทะเลาะ (proximity + interaction scoring)
3. **Physics-based Feature Engineering** — คำนวณ 9-13 features ฟิสิกส์จาก centroids (ความเร็ว, ความเร่ง, ทิศทาง, ระยะทาง)
4. **Temporal Deep Learning Classification** — ใช้โมเดล BiGRU / BiLSTM / Transformer จำแนก fight vs nonfight จาก sliding windows 64 เฟรม

```mermaid
flowchart LR
    A["📹 Video Input"] --> B["Step 2\nYOLO Pose\nEstimation"]
    B --> C["Step 3\nCandidate\nPair Selection"]
    C --> D["Step 3b\nFilter\nTop Pairs"]
    D --> E["Step 4\nFeature\nEngineering"]
    E --> F["Step 5\nModel\nTraining"]
    F --> G["Step 6\nReal-time\nInference"]
```

---

## 🏗️ สถาปัตยกรรมระบบ

```mermaid
graph TD
    subgraph Input
        V["Video Frames"]
    end
    
    subgraph "Pose Estimation"
        PE["YOLO11n-pose / YOLOv8n-pose"]
        KP["17 COCO Keypoints per person\n(x, y, conf) × 17 = 51 values"]
        BB["Bounding Boxes"]
        TID["Track IDs (ByteTrack)"]
    end
    
    subgraph "Pair Selection"
        CENT["Body Centroid\n(shoulders 5,6 + hips 11,12)"]
        PROX["Proximity Score\n(Euclidean distance)"]
        RANK["Top-K Pair Filtering"]
    end
    
    subgraph "Feature Extraction"
        F1["Velocity (v_a, v_b)"]
        F2["Acceleration (a_a, a_b)"]
        F3["Direction (d_a, d_b)"]
        F4["Inter-person Distance"]
        F5["Distance Change Rate"]
        F6["Approach Velocity"]
        WIN["Sliding Window\n64 frames, stride 32"]
    end
    
    subgraph "Classification"
        MODEL["BiGRU / BiLSTM / Transformer"]
        PRED["Fight prob > 0.50\n→ FIGHT DETECTED"]
    end
    
    V --> PE
    PE --> KP & BB & TID
    KP --> CENT
    CENT & BB --> PROX
    PROX --> RANK
    RANK --> F1 & F2 & F3 & F4 & F5 & F6
    F1 & F2 & F3 & F4 & F5 & F6 --> WIN
    WIN --> MODEL --> PRED
```

---

## 📁 โครงสร้างไดเรกทอรี

```
D:\fight_detection_project\
├── 📁 .vscode/
│   └── settings.json                    # Python env: venv + pip
│
├── 📁 data/
│   ├── 📁 annotations/                  # Frame-level annotations (1,000 CSV files)
│   │   ├── F_*.csv (216 files)          # Fight annotations (binary per frame)
│   │   └── N_*.csv (784 files)          # Normal annotations (binary per frame)
│   ├── 📁 processed/                    # ข้อมูลที่ประมวลผลแล้ว (20 subdirs)
│   │   ├── 📁 keypoints*/              # PKL keypoints per track
│   │   ├── 📁 candidates*/             # Candidate pair JSONs
│   │   ├── 📁 datasets_final/          # Train/Val/Test .npy arrays
│   │   ├── 📁 features/               # Feature sequences
│   │   └── 📁 tracks/                  # Tracking data
│   ├── 📁 dataCCTVandNONCCTV/
│   │   ├── 📁 step1_trackingCSV/       # Tracking CSVs (frame,track_id,x1,y1,x2,y2,conf)
│   │   └── 📁 step2_keypointsCSV/      # Keypoint CSVs (17 COCO keypoints)
│   ├── 📁 dataKranokcsvkeypointandtacking/
│   │   ├── 📁 Step1_trackinganddetectCSV/  # Normal(1000) + Violent(1000)
│   │   └── 📁 Step2_KeypointsCSV/          # Normal(1000) + Violent(1000)
│   ├── 📁 dataRWF-2000/
│   │   ├── 📁 step1_tracking/          # Tracking CSVs (train/val × Fight/NonFight)
│   │   └── 📁 step2_pose/             # Pose CSVs (train/val × Fight/NonFight)
│   ├── 📁 raw_videos/                  # 1,000 raw videos
│   │   ├── 📁 fight/                   # 216 MP4 (F_*.mp4)
│   │   └── 📁 normal/                 # 784 MP4 (N_*.mp4)
│   ├── 📁 debug_videos/               # 3 debug MP4 files
│   ├── 📁 logs/                        # Analysis PNGs + quality CSVs
│   │   ├── landmark_quality_report.csv # 9.6M keypoint instances analyzed
│   │   └── track_quality_report.csv    # 69,483 tracks evaluated
│   └── 📁 visualizations/             # 1 keypoint visualization video
│
├── 📁 models/
│   ├── fight_detection_final_BiGRU.keras           # ⭐ โมเดลหลัก
│   ├── fight_detection_final_BiLSTM.keras
│   ├── fight_detection_final_Transformer.keras     # 4.03 MB
│   ├── fight_detection_BiGRU.keras
│   ├── fight_detection_BiLSTM.keras
│   ├── fight_detection_transformer.keras
│   ├── training_history.png
│   └── ... (17 .keras models + 4 timestamped dirs)
│
├── 📁 reports/                          # 41 subdirs + 4 files
│   ├── 📁 Final_BiGRU_*/              # 20+ BiGRU training reports
│   ├── 📁 Final_BiLSTM_*/             # 10+ BiLSTM training reports
│   ├── 📁 Final_Transformer_*/        # Transformer reports
│   ├── 📁 benchmark_results_no_skip/  # Benchmark results
│   ├── demo_result_final.mp4          # Demo output
│   └── demo_result_yolo.mp4           # YOLO demo output
│
├── 📁 scripts/                          # 30 files + 2 subdirs
│   ├── step2_extract_keypoints_yolo.py  # Step 2: Keypoint extraction
│   ├── step3_candidate_selection_yolo.py # Step 3: Pair selection
│   ├── step3_candidate_selection_yolo2.py # Step 3 v2
│   ├── step3b_filter_top_pairs_new.py   # Step 3b: Filter
│   ├── step3b_visualize_candidates.py   # Step 3b: Visualize
│   ├── step4_feature_engineering_*.py   # Step 4: Features (7 versions)
│   ├── step5_train_*.py                 # Step 5: Training (6 versions)
│   ├── step6_inference.py               # Step 6: Inference
│   ├── benchmark_5_videos_no_skip.py    # Benchmarking
│   ├── test_inference_video.py          # Single video test
│   ├── convert_*.py | check_*.py | rename_*.py  # Utilities
│   ├── 📁 old/                         # 13 legacy scripts
│   └── 📁 scripts/                     # 2 files (app.py, duplicate)
│
├── 📁 utils/                            # (ว่าง)
├── test_videos.csv                      # 68 test videos (40 F_ + 28 N_)
├── yolo11n-pose.pt                      # 6.25 MB — YOLO11 Pose
├── yolov8n-pose.pt                      # 6.83 MB — YOLOv8 Pose
└── yolov8n.pt                           # 6.55 MB — YOLOv8 Detection
```

---

## 🔄 Pipeline ทั้ง 6 ขั้นตอน

### Step 2: Extract Keypoints (YOLO Pose Estimation)

| รายการ | รายละเอียด |
|---|---|
| **ไฟล์** | [step2_extract_keypoints_yolo.py](file:///D:/fight_detection_project/scripts/step2_extract_keypoints_yolo.py) (368 บรรทัด, 13.1 KB) |
| **วัตถุประสงค์** | ดึง keypoints ท่าทาง 17 จุด (COCO) จากวิดีโอโดย crop bounding box แล้วรัน YOLO Pose แล้วแปลง coordinates กลับเป็น global normalized (0.0-1.0) |
| **โมเดล** | `yolo11n-pose.pt` (GPU/CPU auto-detect) |
| **Input** | วิดีโอจาก `data/raw_videos/` + tracking CSV จาก `data/processed/tracks/` |
| **Output** | `data/processed/keypoints_UBI/{video}_track_{id}.pkl` |

**Key Functions:**
- `setup_directories()` — สร้างโฟลเดอร์ output
- `is_video_fully_processed()` — ตรวจสอบว่าประมวลผลแล้วหรือยัง (resume support)
- `find_video_file()` — ค้นหาวิดีโอใน subdirectories
- `extract_keypoints_for_video()` — loop เฟรม → crop bbox (padding 10%) → YOLO pose → normalize → save PKL
- `process_all_videos()` — batch processing ตาม `PROCESS_MODE`

**PKL Output Format:**
```python
[
    {
        'frame': int,
        'keypoints': [51 floats],  # 17 joints × (x, y, conf)
        'bbox': [x, y, w, h],
        'type': 'person'
    },
    ...
]
```

**17 COCO Keypoints:**
```
0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear,
5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow,
9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip,
13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle
```

**Parameters:**
- `PROCESS_MODE = "normal"` (options: `"all"`, `"fight"`, `"normal"`)
- `min_track_length = 30` frames
- Bounding box padding: `0.1` (10%)

---

### Step 3: Candidate Pair Selection

| รายการ | รายละเอียด |
|---|---|
| **ไฟล์ v1** | [step3_candidate_selection_yolo.py](file:///D:/fight_detection_project/scripts/step3_candidate_selection_yolo.py) (186 บรรทัด, 6.9 KB) |
| **ไฟล์ v2** | [step3_candidate_selection_yolo2.py](file:///D:/fight_detection_project/scripts/step3_candidate_selection_yolo2.py) (197 บรรทัด, 7.7 KB) |
| **วัตถุประสงค์** | จับคู่คนที่อยู่ใกล้กันและมีการ overlap เวลา ≥ 30 เฟรม |
| **Input** | PKL จาก `data/processed/keypoints_YOLO_DATA/` |
| **Output** | `candidate_pairs.json` |

**Key Functions:**
- `check_scale_type()` — auto-detect pixel vs normalized coordinates
- `parse_video_info()` — แยกชื่อวิดีโอ + track ID จากชื่อไฟล์
- `calculate_centroid()` — คำนวณ body centroid จาก joints 5,6 (shoulders) + 11,12 (hips) ที่มี conf > 0.3
- `get_temporal_overlap()` — หาเฟรมที่ overlapping กัน
- `process_candidates()` — group by video → pairwise distance → filter

**เกณฑ์:**
- Minimum overlapping frames: **30**
- Distance limit: **400 pixels** (pixel scale) หรือ **0.5** (normalized)
- กรอง self-pairs (distance == 0.0)

**v2 ปรับปรุง:**
- ใช้ regex (`re.search`) สำหรับ filename parsing ที่ยืดหยุ่นกว่า
- ใช้ `rglob` ค้นหา recursive
- รองรับ dict key variations (`frame_id` vs `frame`)

---

### Step 3b: Filter Top Pairs

| รายการ | รายละเอียด |
|---|---|
| **ไฟล์** | [step3b_filter_top_pairs_new.py](file:///D:/fight_detection_project/scripts/step3b_filter_top_pairs_new.py) (98 บรรทัด, 4.0 KB) |
| **วัตถุประสงค์** | กรองเหลือ Top-K คู่ที่ใกล้ที่สุดต่อวิดีโอ |
| **Input** | `candidate_pairs.json` จาก step 3 |
| **Output** | `candidate_pairs_filtered.json` + summary CSV |

**Key Logic:**
1. กรอง ghost ID pairs (`avg_distance ≤ 0.0001`)
2. เรียงตาม `avg_distance` จากน้อยไปมาก
3. เก็บ Top-K ต่อวิดีโอ (default **K=5**)
4. สร้าง summary CSV report

**ไฟล์เสริม:** [step3b_visualize_candidates.py](file:///D:/fight_detection_project/scripts/step3b_visualize_candidates.py) (173 บรรทัด, 6.7 KB)
- สุ่ม sample คู่ (max 20) → วาด 2D skeleton diagram (Person 1 สีฟ้า, Person 2 สีแดง)
- วาด 12 limb connections, กรอง joints ที่ conf > 0.2
- บันทึก PNG images

---

### Step 4: Feature Engineering

> [!IMPORTANT]
> มี **7 เวอร์ชัน** ของ step 4 เนื่องจากมีการทดลองปรับปรุง features และรองรับข้อมูลหลายรูปแบบ

#### เวอร์ชันหลัก: Physics-based Features (9 features/frame)

| # | Feature | สูตร |
|---|---|---|
| 1 | `velocity_a` | ความเร็วของคน A (Euclidean distance ระหว่างเฟรม) |
| 2 | `acceleration_a` | ความเร่งของคน A (Δvelocity) |
| 3 | `direction_a` | ทิศทางการเคลื่อนที่ของคน A (arctan2) |
| 4 | `velocity_b` | ความเร็วของคน B |
| 5 | `acceleration_b` | ความเร่งของคน B |
| 6 | `direction_b` | ทิศทางการเคลื่อนที่ของคน B |
| 7 | `distance` | ระยะห่างระหว่าง centroids ของ A และ B |
| 8 | `distance_change` | อัตราการเปลี่ยนแปลงระยะห่าง |
| 9 | `approach_velocity` | ความเร็วในการเข้าหากัน |

#### เวอร์ชัน Advanced (v3): 13 features/frame

| # | Feature เพิ่ม | คำอธิบาย |
|---|---|---|
| 10 | `wrist_to_head_A2B` | ระยะข้อมือ A → หัว B (ต่อย) |
| 11 | `wrist_to_head_B2A` | ระยะข้อมือ B → หัว A |
| 12 | `ankle_to_hip_A2B` | ระยะข้อเท้า A → สะโพก B (เตะ) |
| 13 | `ankle_to_hip_B2A` | ระยะข้อเท้า B → สะโพก A |

#### Sliding Window

```
Video frames:  [1][2][3]...[62][63][64][65][66]...[96][97]...
                |--------- Window 1 ---------|
                                |--------- Window 2 ---------|
                
Window Size = 64 frames
Stride = 32 frames (50% overlap)
Output Shape = (num_windows, 64, 9)  หรือ  (num_windows, 64, 13)
```

#### ตารางเปรียบเทียบ Step 4 ทุกเวอร์ชัน

| ไฟล์ | ขนาด | Features | Active Filter | Video-Split | Input Source |
|---|---|---|---|---|---|
| [step4_feature_engineering_2.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_2.py) | 10.6 KB | 9 | ❌ | ❌ (random) | `candidates/` |
| [step4_feature_engineering_v2_fixed.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_fixed.py) | 7.0 KB | 9 | ❌ | ✅ | `candidates_old_V3/` |
| [step4_feature_engineering_v2_NEWDATA.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_NEWDATA.py) | 10.3 KB | 9 | ✅ | ✅ | `candidates_old_data/` |
| [step4_feature_engineering_v2_fixed_new_data.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_fixed_new_data.py) | 9.2 KB | 9 | ❌ | ✅ | `candidates_LEATEST_V2/` |
| [step4_feature_engineering_v2_fixed_old_data.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_fixed_old_data.py) | 18.7 KB | 9 | ✅ | ✅ | `candidates_OLD_DATA_2/` |
| [step4_feature_engineering_v2_new_fixed.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_new_fixed.py) | 10.4 KB | 9 | ✅ | ✅ | `candidates_LEATEST_V2/` |
| [step4_feature_engineering_v3_advanced.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v3_advanced.py) | 10.8 KB | **13** | ❌ | ✅ | `candidates_LEATEST/` |

> [!NOTE]
> **Active Fight Filter** (`is_active_fight`): กรองหน้าต่างจากวิดีโอ fight ที่คนยืนนิ่ง (`max_vel < 1.5`) หรืออยู่ห่างกัน (`avg_dist > 400`) ออกไป
>
> **Video-Level Split**: แยก train/val/test ตามชื่อวิดีโอ (ไม่ใช่ random window) เพื่อป้องกัน data leakage

**Augmentation (เฉพาะ training set):**
- Gaussian noise (σ = 0.02)
- Temporal linear re-interpolation (1D)

**Data Split:** 80% train / 10% val / 10% test (stratified)

---

### Step 5: Model Training

#### 5.1 สถาปัตยกรรม BiGRU (โมเดลหลัก ⭐)

```
Input (64, 9) 
  → SpatialDropout1D(0.2)
  → Bidirectional GRU(128, return_sequences=True, L2=0.001) 
  → Dropout(0.3) 
  → Bidirectional GRU(64, L2=0.001) 
  → Dropout(0.3) 
  → Dense(32, ReLU) 
  → Dense(1, Sigmoid)
```

#### 5.2 สถาปัตยกรรม BiLSTM

```
Input (64, 9) 
  → SpatialDropout1D(0.2)
  → Bidirectional LSTM(128, return_sequences=True, L2=0.001) 
  → Dropout(0.4) 
  → Bidirectional LSTM(64, L2=0.001) 
  → Dropout(0.3) 
  → Dense(32, ReLU) 
  → Dense(1, Sigmoid)
```

#### 5.3 สถาปัตยกรรม Transformer

```
Input (64, 9)
  → Dense Projection
  → Conv1D(kernel=3)
  → TransformerEncoder × 4 blocks
      ├── LayerNorm → MultiHeadAttention(4 heads, head_size=64) → Residual
      └── LayerNorm → Conv1D Feed-Forward(ff_dim=64) → Residual
  → GlobalAveragePooling1D
  → Dense(64, ReLU) → Dropout(0.25)
  → Dense(1, Sigmoid)
```

#### ตารางเปรียบเทียบ Step 5 ทุกเวอร์ชัน

| ไฟล์ | ขนาด | Model Type | จุดเด่น | Input Dataset |
|---|---|---|---|---|
| [step5_train_model.py](file:///D:/fight_detection_project/scripts/step5_train_model.py) | 7.7 KB | BiGRU/BiLSTM | พื้นฐาน, single .npy, batch=64 | `FULL_DATA_step4_v2_olddata_NEW/` |
| [step5_train_final.py](file:///D:/fight_detection_project/scripts/step5_train_final.py) | 10.2 KB | BiGRU/BiLSTM/Transformer | ROC curve + AUC, confusion matrix | `best_new/` |
| [step5_train_final2.py](file:///D:/fight_detection_project/scripts/step5_train_final2.py) | 10.7 KB | BiGRU/BiLSTM | SpatialDropout1D + L2(0.001) | `FULL_DATA_step4_v2_olddata_NEW6/` |
| [step5_train_final3.py](file:///D:/fight_detection_project/scripts/step5_train_final3.py) | 11.1 KB | BiGRU | Reduced hidden units (64→32→16) | `FULL_DATA_step4_v2_olddata_NEW/` |
| [step5_train_final4_mix.py](file:///D:/fight_detection_project/scripts/step5_train_final4_mix.py) | 11.1 KB | BiGRU | **Auto class_weight** (balanced), L2(0.0001) | `best_new/` |
| [step5_train_transformer.py](file:///D:/fight_detection_project/scripts/step5_train_transformer.py) | 7.9 KB | Transformer | 4 attention blocks, 4 heads | `features/` |

**Training Parameters (ค่าหลัก):**

| Parameter | ค่า |
|---|---|
| Batch Size | 32 (หรือ 64 ใน step5_train_model) |
| Epochs | 50-100 |
| Learning Rate | 0.0005 (หรือ 0.001 ใน model/transformer) |
| Optimizer | Adam |
| Loss | Binary Crossentropy |
| EarlyStopping | patience = 15 |
| ReduceLROnPlateau | patience = 3, min_lr = 1e-6 |
| Class Weighting | ✅ (computed or balanced) |

**Output ต่อการฝึก:**
- `.keras` model file → `models/`
- Training history plot (accuracy + loss) → `reports/`
- ROC curve + AUC score → `reports/`
- Confusion matrix heatmap → `reports/`
- Classification report (text) → `reports/`

---

### Step 6: Real-time Inference

| รายการ | รายละเอียด |
|---|---|
| **ไฟล์** | [step6_inference.py](file:///D:/fight_detection_project/scripts/step6_inference.py) (291 บรรทัด, 13.4 KB) |
| **คลาสหลัก** | `FightDetector` |
| **Input** | วิดีโอ (ไฟล์ หรือ webcam) |
| **Output** | วิดีโอพร้อม overlay + OpenCV window แสดงผล real-time |

**Inference Pipeline ต่อเฟรม:**

```mermaid
flowchart TD
    A["🎬 อ่านเฟรมวิดีโอ"] --> B["🤖 YOLO Pose Tracking\n(yolov8n-pose.pt + ByteTrack)"]
    B --> C["📍 คำนวณ Body Centroid\nต่อ track ID"]
    C --> D["📦 สะสมใน deque buffer\n(maxlen=64 per track)"]
    D --> E{"Buffer ครบ\n64 frames?"}
    E -- ไม่ --> F["⏳ แสดง WAITING\n(กรอบสีเหลือง)"]
    F --> A
    E -- ใช่ --> G["🧮 compute_physics_features()\n9 features × 64 frames"]
    G --> H["🧠 Keras Model Predict\ntensor shape: (1, 64, 9)"]
    H --> I{"prob > 0.50?"}
    I -- ใช่ --> J["🚨 FIGHT DETECTED\n(กรอบสีแดง + เส้นเชื่อม)"]
    I -- ไม่ --> K["✅ NORMAL\n(กรอบสีเขียว)"]
    J --> A
    K --> A
```

**Configuration:**

| Parameter | ค่า |
|---|---|
| `SEQUENCE_LENGTH` | 64 |
| `NUM_FEATURES` | 9 |
| `CONF_THRESHOLD` | 0.50 |
| `SKIP_FRAME` | 1 (ไม่ skip) |

**Visual Indicators:**
- 🟢 **สีเขียว** — Normal (ไม่มีการทะเลาะ)
- 🔴 **สีแดง** — Fight Detected (มีการทะเลาะ + เส้นเชื่อมระหว่างคู่)
- 🟡 **สีเหลือง** — Waiting (ยังสะสม buffer ไม่ครบ 64 เฟรม)

**Command Line:**
```bash
python step6_inference.py --video input.mp4 --model models/fight_detection_final_Transformer.keras --output output_result.mp4
```

---

## 📜 รายละเอียดสคริปต์ทุกไฟล์

### Pipeline Scripts

| # | ไฟล์ | บรรทัด | ขนาด | คำอธิบาย |
|---|---|---|---|---|
| 2 | [step2_extract_keypoints_yolo.py](file:///D:/fight_detection_project/scripts/step2_extract_keypoints_yolo.py) | 368 | 13.1 KB | ดึง keypoints 17 จุดจากวิดีโอด้วย YOLO Pose + normalize + save PKL |
| 3 | [step3_candidate_selection_yolo.py](file:///D:/fight_detection_project/scripts/step3_candidate_selection_yolo.py) | 186 | 6.9 KB | จับคู่คนใกล้กัน (proximity + temporal overlap ≥ 30 frames) |
| 3' | [step3_candidate_selection_yolo2.py](file:///D:/fight_detection_project/scripts/step3_candidate_selection_yolo2.py) | 197 | 7.7 KB | v2: regex parsing + rglob + robust dict keys |
| 3b | [step3b_filter_top_pairs_new.py](file:///D:/fight_detection_project/scripts/step3b_filter_top_pairs_new.py) | 98 | 4.0 KB | กรอง Top-K คู่ใกล้ที่สุด + กำจัด ghost IDs |
| 3b' | [step3b_visualize_candidates.py](file:///D:/fight_detection_project/scripts/step3b_visualize_candidates.py) | 173 | 6.7 KB | วาด 2D skeleton diagram (12 limbs, 17 joints) |
| 4 | [step4_feature_engineering_2.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_2.py) | 285 | 10.6 KB | 9 features + augmentation + random split |
| 4a | [step4_feature_engineering_v2_fixed.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_fixed.py) | 167 | 7.0 KB | 9 features + video-level split (clean) |
| 4b | [step4_feature_engineering_v2_NEWDATA.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_NEWDATA.py) | 238 | 10.3 KB | 9 features + active fight filter + video split |
| 4c | [step4_feature_engineering_v2_fixed_new_data.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_fixed_new_data.py) | 208 | 9.2 KB | merge multi-track fragments + parse_keypoints |
| 4d | [step4_feature_engineering_v2_fixed_old_data.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_fixed_old_data.py) | 434 | 18.7 KB | ครอบคลุมที่สุด: active filter + rglob + class ratio report |
| 4e | [step4_feature_engineering_v2_new_fixed.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_new_fixed.py) | 238 | 10.4 KB | folder-based label + F_/N_ prefix rules |
| 4f | [step4_feature_engineering_v3_advanced.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v3_advanced.py) | 241 | 10.8 KB | **13 features**: +wrist-to-head, +ankle-to-hip |
| 5 | [step5_train_final.py](file:///D:/fight_detection_project/scripts/step5_train_final.py) | 242 | 10.2 KB | BiGRU/BiLSTM/Transformer + ROC + AUC |
| 5a | [step5_train_final2.py](file:///D:/fight_detection_project/scripts/step5_train_final2.py) | 258 | 10.7 KB | +SpatialDropout1D + L2(0.001) + param count |
| 5b | [step5_train_final3.py](file:///D:/fight_detection_project/scripts/step5_train_final3.py) | 259 | 11.1 KB | Reduced hidden + fast LR decay |
| 5c | [step5_train_final4_mix.py](file:///D:/fight_detection_project/scripts/step5_train_final4_mix.py) | 266 | 11.1 KB | Auto class_weight (balanced) + L2(0.0001) |
| 5d | [step5_train_model.py](file:///D:/fight_detection_project/scripts/step5_train_model.py) | 227 | 7.7 KB | Basic: single .npy + BatchNorm + Dropout(0.3) |
| 5e | [step5_train_transformer.py](file:///D:/fight_detection_project/scripts/step5_train_transformer.py) | 203 | 7.9 KB | Transformer: 4 blocks × 4 heads |
| 6 | [step6_inference.py](file:///D:/fight_detection_project/scripts/step6_inference.py) | 291 | 13.4 KB | FightDetector class + real-time overlay + argparse |

### Utility Scripts

| ไฟล์ | ขนาด | คำอธิบาย |
|---|---|---|
| [benchmark_5_videos_no_skip.py](file:///D:/fight_detection_project/scripts/benchmark_5_videos_no_skip.py) | 9.9 KB | Benchmark BiGRU vs BiLSTM บน 5 วิดีโอ (FPS, latency, confidence) + dashboard overlay + CSV report |
| [test_inference_video.py](file:///D:/fight_detection_project/scripts/test_inference_video.py) | 6.7 KB | Single video inference: YOLO + ByteTrack + centroid + 9 features + BiGRU → annotated MP4 |
| [check_balance.py](file:///D:/fight_detection_project/scripts/check_balance.py) | 0.8 KB | ตรวจสมดุล Normal/Fight ใน y_train/y_val/y_test.npy |
| [check_data_step4.py](file:///D:/fight_detection_project/scripts/check_data_step4.py) | 3.0 KB | ตรวจ tensor shapes, class distributions, raw feature values |
| [check_labels.py](file:///D:/fight_detection_project/scripts/check_labels.py) | 2.5 KB | ตรวจ automated labeling rules (keyword matching) กับ candidate pairs |
| [check_pkl.py](file:///D:/fight_detection_project/scripts/check_pkl.py) | 2.2 KB | ตรวจ PKL: frame count, coordinate bounds [0,1], conf values, bbox |
| [convert_all_datasets.py](file:///D:/fight_detection_project/scripts/convert_all_datasets.py) | 7.0 KB | แปลง CSV → PKL (multi-source: CCTV, Kranok, RWF) + auto-normalize + min 10 frames |
| [convert_old_to_new_format.py](file:///D:/fight_detection_project/scripts/convert_old_to_new_format.py) | 4.1 KB | แปลง legacy multi-person PKL → single-track YOLO-style PKL + bbox-relative normalization |
| [rename_keypoints.py](file:///D:/fight_detection_project/scripts/rename_keypoints.py) | 3.7 KB | Batch rename PKL files (เพิ่ม prefix fight_/normal_) + CSV log |
| [rename_shadowbox.py](file:///D:/fight_detection_project/scripts/rename_shadowbox.py) | 2.8 KB | แก้ไข mislabeled shadowbox files (N → normal_UBI) |
| [undo_rename.py](file:///D:/fight_detection_project/scripts/undo_rename.py) | 3.3 KB | ย้อนกลับการ rename (อ่าน CSV log → reverse LIFO) |

---

## 📦 สคริปต์เก่า (Legacy)

โฟลเดอร์ `scripts/old/` มี **13 สคริปต์เวอร์ชันเก่า**:

| ไฟล์ | ขนาด | คำอธิบาย |
|---|---|---|
| `analyze_keypoint_quality.py` | 16.5 KB | วิเคราะห์คุณภาพ keypoints (confidence, missing %, tracking continuity) |
| `check_keypoints.py` | 573 B | ตรวจ shape/value ของ keypoint arrays |
| `filter_poor_tracks.py` | 4.4 KB | กรอง tracks คุณภาพต่ำ (low confidence, fragmented) |
| `step1_analysis.py` | 13.9 KB | วิเคราะห์ video metadata + detection stats |
| `step1_detect_track.py` | 15.2 KB | Legacy Step 1: detection + ByteTrack |
| `step1_video_visualizer.py` | 18.1 KB | Visualizer สำหรับตรวจ tracking results |
| `step2_extract_keypoints.py` | 19.8 KB | Legacy pose estimation keypoint extraction |
| `step3_candidate_selection.py` | 12.1 KB | Legacy pair selection (spatial proximity) |
| `step3b_filter_top_pairs.py` | 7.2 KB | Legacy pair filtering |
| `step4_feature_engineering.py` | 13.9 KB | Early feature engineering |
| `step5_dataset_construction.py` | 13.6 KB | Legacy dataset partitioning + .npy export |
| `step6_model_training.py` | 9.1 KB | Early model training |
| `visualize_keypoints_tracking.py` | 19.6 KB | วาด keypoints + skeleton lines |

โฟลเดอร์ `scripts/scripts/`:
- `app.py` — ไฟล์ว่าง (placeholder)
- `step3_candidate_selection_yolo2.py` — สำเนาซ้ำ

---

## 📊 ชุดข้อมูล (Datasets)

### สรุปแหล่งข้อมูล

| ชุดข้อมูล | Fight | Normal | รวม | รูปแบบ | ที่เก็บ |
|---|---|---|---|---|---|
| **UBI Fights** (หลัก) | 216 | 784 | 1,000 | MP4 | `data/raw_videos/` |
| **CCTV + Non-CCTV** | — | — | — | CSV (tracking + keypoints) | `data/dataCCTVandNONCCTV/` |
| **Kranok** | 1,000 | 1,000 | 2,000 | CSV (tracking + keypoints) | `data/dataKranokcsvkeypointandtacking/` |
| **RWF-2000** | — | — | 2,000 | CSV (tracking + pose) | `data/dataRWF-2000/` |

### Annotation Format

**Frame-level annotations** (1,000 CSV files ใน `data/annotations/`):
```
0
0
1
1
1
0
```
แต่ละบรรทัด = 1 เฟรม, `1` = fight, `0` = normal

### test_videos.csv

68 วิดีโอทดสอบ (40 Fight `F_*` + 28 Normal `N_*`):
```csv
video
F_0_1_0_0_0
F_112_0_0_0_0
N_115_0_0_1_0
N_12_0_0_1_0
...
```

### Data Quality Logs

| ไฟล์ | รายละเอียด |
|---|---|
| `data/logs/landmark_quality_report.csv` | สถิติ confidence ของ 9.6 ล้าน keypoint instances (nose mean=0.907, ankle mean=0.338) |
| `data/logs/track_quality_report.csv` | คุณภาพ 69,483 tracks (success rate, high quality rate, visibility) |

---

## 🤖 โมเดลที่ใช้

### YOLO Pose Models

| ไฟล์ | ขนาด | การใช้งาน |
|---|---|---|
| `yolo11n-pose.pt` | 6.25 MB | Keypoint extraction (step 2) |
| `yolov8n-pose.pt` | 6.83 MB | Inference tracking (step 6) |
| `yolov8n.pt` | 6.55 MB | Object detection only |

### Trained Fight Detection Models

| ไฟล์ | ขนาด | สถาปัตยกรรม | หมายเหตุ |
|---|---|---|---|
| `fight_detection_final_BiGRU.keras` | 1.37 MB | BiGRU | ⭐ **โมเดลหลักที่ใช้ inference** |
| `fight_detection_final_BiLSTM.keras` | 1.06 MB | BiLSTM | ทางเลือก |
| `fight_detection_final_Transformer.keras` | 4.03 MB | Transformer | ใหญ่ที่สุด |

### Best Training Runs

| รายงาน | โมเดล | หมายเหตุ |
|---|---|---|
| `Final_BiGRU_20260122_032854_BEST` | BiGRU | Best แรก |
| `Final_BiGRU_20260304_151446_BEST_NOW` | BiGRU | Best ช่วงกลาง |
| `Final_BiGRU_20260306_022203_BEST_NOW2` | BiGRU | Best ปรับปรุง |
| `Final_BiGRU_20260312_011611_best_leatest` | BiGRU | Best ล่าสุด |
| `Final_BiGRU_20260312_212244_recall89` | BiGRU | Recall 89% |
| `Final_BiLSTM_20260122_001218_BEST` | BiLSTM | Best BiLSTM #1 |
| `Final_BiLSTM_20260122_034513_BEST2` | BiLSTM | Best BiLSTM #2 |

---

## 🧮 Feature Engineering

### Centroid Calculation

```python
def get_centroid(keypoints):
    # ใช้ joints: 5(left_shoulder), 6(right_shoulder), 11(left_hip), 12(right_hip)
    # กรอง confidence > 0.3
    centroid_x = mean(valid_x_coords)
    centroid_y = mean(valid_y_coords)
    return (centroid_x, centroid_y)
```

### 9 Physics Features (per frame)

```python
def compute_features(centroids_a, centroids_b):
    # centroids_a/b shape: (64, 2)  → (x, y) per frame
    
    v_a = euclidean_dist(cent_a[t], cent_a[t-1])      # velocity A
    a_a = v_a[t] - v_a[t-1]                            # acceleration A
    d_a = arctan2(Δy_a, Δx_a)                          # direction A
    
    v_b = euclidean_dist(cent_b[t], cent_b[t-1])      # velocity B
    a_b = v_b[t] - v_b[t-1]                            # acceleration B
    d_b = arctan2(Δy_b, Δx_b)                          # direction B
    
    dist = euclidean_dist(cent_a[t], cent_b[t])        # inter-person distance
    dist_change = dist[t] - dist[t-1]                   # distance change rate
    approach_vel = -dist_change                          # approach velocity
    
    return features  # shape: (64, 9)
```

### Label Assignment

```python
def get_label_from_name(video_name, file_path):
    # FIGHT_KEYWORDS: 'fight', 'violent', 'violence', 'f_'
    # NORMAL_KEYWORDS: 'normal', 'nonfight', 'n_'
    # + ตรวจสอบ folder path: '/fight/', '/normal/', '/violence/'
    return 1  # fight   หรือ   0  # normal
```

---

## 🔧 สคริปต์ยูทิลิตี้

### Data Conversion Pipeline

```mermaid
flowchart TD
    A["CSV files\n(CCTV, Kranok, RWF)"] --> B["convert_all_datasets.py"]
    B --> C["Auto-detect resolution\nNormalize to [0, 1]"]
    C --> D["Group by track_id\nFilter tracks < 10 frames"]
    D --> E["per-track .pkl files"]
    
    F["Legacy multi-person .pkl"] --> G["convert_old_to_new_format.py"]
    G --> H["Split by track_id\nBbox-relative normalization"]
    H --> E
```

### Data Validation Tools

| เครื่องมือ | ตรวจสอบอะไร |
|---|---|
| `check_balance.py` | สมดุล Normal/Fight ใน train/val/test |
| `check_data_step4.py` | tensor shapes, class distribution, raw feature values |
| `check_labels.py` | keyword-based labeling rules ตรงกับ candidate pairs |
| `check_pkl.py` | PKL structure: frame count, coords ∈ [0,1], confidence, bbox |

### Benchmark

[benchmark_5_videos_no_skip.py](file:///D:/fight_detection_project/scripts/benchmark_5_videos_no_skip.py) ทำ:
1. ตรวจ GPU availability (PyTorch CUDA + TensorFlow)
2. รัน inference ทุกเฟรม (ไม่ skip) ด้วย BiGRU + BiLSTM
3. Rolling 64-frame buffer per track → direct tensor inference
4. วัด FPS, latency (ms), confidence ต่อเฟรม
5. Dashboard overlay บนวิดีโอ + per-frame CSV log
6. เปรียบเทียบผล → `final_batch_comparison_report.csv`

---

## 📈 ผลลัพธ์และ Reports

### โครงสร้างรายงาน (แต่ละ training run)

```
reports/Final_BiGRU_20260312_011611_best_leatest/
├── training_history.png         # Loss + Accuracy curves
├── roc_curve.png               # ROC curve + AUC score
├── confusion_matrix.png        # Heatmap confusion matrix
└── evaluation_report.txt       # Classification report + metrics
```

### สถิติการฝึก

| โมเดล | จำนวนครั้งที่ฝึก | ช่วงเวลา |
|---|---|---|
| BiGRU | 20+ ครั้ง | 2026-01-21 → 2026-03-12 |
| BiLSTM | 10+ ครั้ง | 2026-01-21 → 2026-03-08 |
| Transformer | 2 ครั้ง | 2026-01-22 |

### Demo Videos

| ไฟล์ | คำอธิบาย |
|---|---|
| `reports/demo_result_final.mp4` (7.1 MB) | ผลลัพธ์ inference สุดท้าย |
| `reports/demo_result_yolo.mp4` (8.6 MB) | แสดง YOLO detection overlay |

---

## 📦 Dependencies

| Library | เวอร์ชัน | การใช้งาน |
|---|---|---|
| **ultralytics** | — | YOLO Pose estimation + ByteTrack |
| **tensorflow** | — | Keras: BiGRU, BiLSTM, Transformer models |
| **opencv-python** (cv2) | — | อ่าน/เขียนวิดีโอ, วาดภาพ, OpenCV window |
| **numpy** | — | Tensor operations, .npy files |
| **pandas** | — | DataFrame, CSV processing |
| **scikit-learn** | — | StandardScaler, train_test_split, classification_report, metrics |
| **matplotlib** | — | Training history plots, skeleton visualization |
| **seaborn** | — | Confusion matrix heatmaps |
| **scipy** | — | `interp1d` for temporal interpolation |
| **tqdm** | — | Progress bars |
| **torch** (PyTorch) | — | CUDA GPU check for YOLO |
| **psutil** | — | System resource monitoring |
| **pickle** | built-in | Serialize/deserialize intermediate data |

---

> [!TIP]
> **สรุปสั้น**: โปรเจคนี้ใช้ **YOLO Pose → Physics-based Features (9 ค่า: velocity, acceleration, direction, distance) → BiGRU (64-frame sliding window)** เป็น pipeline หลักในการตรวจจับการทะเลาะจากวิดีโอ มีการทดลองฝึกโมเดลมากกว่า 30 ครั้ง โดย BiGRU ให้ผลดีที่สุด
