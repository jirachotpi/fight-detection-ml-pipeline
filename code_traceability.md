# 🔍 Code Traceability — ใช้โค้ดไหนในแต่ละขั้นตอน

> ตรวจสอบย้อนกลับว่าโมเดลที่ดีที่สุด (`best_leatest`) ถูกสร้างขึ้นจากโค้ดและข้อมูลอะไรบ้าง

---

## 📍 แผนภาพ Data Flow ทั้ง Pipeline

```mermaid
flowchart TD
    subgraph "Step 2: Keypoint Extraction"
        S2_CODE["📄 step2_extract_keypoints_yolo.py"]
        S2_MODEL["🤖 yolo11n-pose.pt"]
        S2_IN["📁 data/raw_videos/\nfight/ (216) + normal/ (784)"]
        S2_OUT["📁 data/processed/keypoints_YOLO_DATA/\n*.pkl (per track)"]
    end

    subgraph "Step 3: Candidate Selection"
        S3_CODE["📄 step3_candidate_selection_yolo.py"]
        S3_OUT["📁 data/processed/candidates_old_V3/\ncandidate_pairs.json"]
    end

    subgraph "Step 4: Feature Engineering"
        S4_CODE["📄 step4_feature_engineering_v2_fixed.py"]
        S4_OUT["📁 datasets_final/FULL_DATA_step4_v2_olddata_NEW7/\n→ copy/rename → best_new/"]
    end

    subgraph "Step 5: Training"
        S5_CODE["📄 step5_train_final4_mix.py"]
        S5_MODEL["🏆 models/fight_detection_final_BiGRU.keras"]
        S5_REPORT["📊 reports/Final_BiGRU_20260312_*/"]
    end

    subgraph "Step 6: Inference"
        S6_CODE["📄 step6_inference.py\n📄 test_inference_video.py"]
        S6_YOLO["🤖 yolov8n-pose.pt (inference)\n🤖 yolo11n-pose.pt (test)"]
        S6_OUT["🎬 output_result.mp4"]
    end

    S2_IN --> S2_CODE
    S2_MODEL --> S2_CODE
    S2_CODE --> S2_OUT

    S2_OUT --> S3_CODE
    S3_CODE --> S3_OUT

    S3_OUT --> S4_CODE
    S2_OUT --> S4_CODE
    S4_CODE --> S4_OUT

    S4_OUT --> S5_CODE
    S5_CODE --> S5_MODEL
    S5_CODE --> S5_REPORT

    S5_MODEL --> S6_CODE
    S6_YOLO --> S6_CODE
    S6_CODE --> S6_OUT
```

---

## 🏆 โมเดลที่ดีที่สุด: `Final_BiGRU_20260312_011611_best_leatest`

| ผลลัพธ์ | ค่า |
|---|---|
| Accuracy | 95.96% |
| F1 (Fight) | 0.87 |
| AUC-ROC | 0.9923 |
| Fight Recall | 0.95 |

---

## Step 2: Keypoint Extraction

| รายการ | ค่า |
|---|---|
| **โค้ดที่ใช้** | [step2_extract_keypoints_yolo.py](file:///D:/fight_detection_project/scripts/step2_extract_keypoints_yolo.py) |
| **YOLO Model** | `yolo11n-pose.pt` (6.25 MB) |
| **Device** | GPU (CUDA) ถ้ามี, ไม่งั้น CPU |
| **Input** | `data/raw_videos/fight/` (216 MP4) + `data/raw_videos/normal/` (784 MP4) |
| **Output** | `data/processed/keypoints_YOLO_DATA/*.pkl` |
| **PROCESS_MODE** | `"normal"` (options: `"all"`, `"fight"`, `"normal"`) |
| **min_track_length** | 30 frames |
| **BBox Padding** | 10% |

**สิ่งที่ทำ:**
1. อ่าน tracking CSV → crop bounding box (padding 10%)
2. รัน YOLO11n-pose บน crop → ได้ 17 keypoints
3. แปลง local crop coords → global normalized (0.0-1.0)
4. บันทึกเป็น PKL per track: `{frame, keypoints[51], bbox, type}`

---

## Step 3: Candidate Pair Selection

| รายการ | ค่า |
|---|---|
| **โค้ดที่ใช้** | [step3_candidate_selection_yolo.py](file:///D:/fight_detection_project/scripts/step3_candidate_selection_yolo.py) |
| **Input** | `data/processed/keypoints_YOLO_DATA/*.pkl` |
| **Output** | `data/processed/candidates_old_V3/candidate_pairs.json` |
| **Min Overlap** | 30 frames |
| **Distance Limit** | 400 px (pixel) หรือ 0.5 (normalized) |

**สิ่งที่ทำ:**
1. Group PKL files by video name
2. คำนวณ body centroid (joints 5,6,11,12, conf > 0.3)
3. หา temporal overlap ระหว่าง tracks
4. คำนวณ avg Euclidean distance
5. กรอง self-pairs + distance limit → output JSON

> [!NOTE]
> ไม่มีหลักฐานว่าใช้ `step3b_filter_top_pairs_new.py` เพิ่มเติม เนื่องจาก step4 ที่ใช้ชี้ไปที่ `candidates_old_V3/candidate_pairs.json` โดยตรง (ไม่ใช่ `_filtered.json`)

---

## Step 4: Feature Engineering

| รายการ | ค่า |
|---|---|
| **โค้ดที่ใช้** | [step4_feature_engineering_v2_fixed.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_fixed.py) |
| **Input Candidates** | `data/processed/candidates_old_V3/candidate_pairs.json` |
| **Input Keypoints** | `data/processed/keypoints_YOLO_DATA/` |
| **Output** | `data/processed/datasets_final/FULL_DATA_step4_v2_olddata_NEW7/` |
| **→ จากนั้น copy/rename เป็น** | `data/processed/datasets_final/best_new/` |
| **SEQUENCE_LENGTH** | 64 frames |
| **STRIDE** | 32 frames |
| **Features** | 9 physics features per frame |
| **Augmentation** | ✅ Gaussian noise (σ=0.02) — เฉพาะ training |
| **Balancing** | ✅ Class undersampling — เฉพาะ training |
| **Split** | Video-level split (ป้องกัน data leakage) |

**9 Physics Features:**
```python
[velocity_a, acceleration_a, direction_a,
 velocity_b, acceleration_b, direction_b,
 distance, distance_change, approach_velocity]
```

**Dataset Shape:**
```
best_new/X_train.npy : (132,260 × 64 × 9) — 609 MB
best_new/y_train.npy : Fight=66,130 | Normal=66,130 (balanced)
```

> [!IMPORTANT]
> `best_new` มี shape (132,260, 64, 9) ใกล้เคียงกับ `NEW7` (133,244, 64, 9) มากที่สุด — น่าจะเป็นเวอร์ชันที่ re-balanced จาก `NEW7` ซึ่งสร้างโดย `step4_feature_engineering_v2_fixed.py`

---

## Step 5: Model Training

| รายการ | ค่า |
|---|---|
| **โค้ดที่ใช้ (best_leatest)** | [step5_train_final.py](file:///D:/fight_detection_project/scripts/step5_train_final.py) หรือ [step5_train_final4_mix.py](file:///D:/fight_detection_project/scripts/step5_train_final4_mix.py) |
| **โค้ดที่ใช้ (recall89)** | [step5_train_final4_mix.py](file:///D:/fight_detection_project/scripts/step5_train_final4_mix.py) ✅ (มี `Input Dataset: best_new` + `Total Parameters: 61,729` ในรายงาน) |
| **Input** | `data/processed/datasets_final/best_new/` |
| **Output Model** | `models/fight_detection_final_BiGRU_{timestamp}.keras` |
| **Output Report** | `reports/Final_BiGRU_{timestamp}/` |

**Training Config:**

| Parameter | step5_train_final.py | step5_train_final4_mix.py |
|---|---|---|
| MODEL_TYPE | `'BiGRU'` | `'BiGRU'` |
| BATCH_SIZE | 32 | 32 |
| EPOCHS | 100 | 100 |
| LEARNING_RATE | 0.0005 | 0.0005 |
| L2 Regularization | ❌ ไม่มี | ✅ `l2(0.0001)` |
| SpatialDropout1D | ❌ ไม่มี | ✅ `0.2` |
| Class Weight | ❌ ไม่มี | ✅ `compute_class_weight('balanced')` |
| EarlyStopping | patience=15 | patience=15 |
| ReduceLROnPlateau | patience=3 | patience=3 |

**BiGRU Architecture (step5_train_final4_mix.py):**
```
Input(64, 9)
  → SpatialDropout1D(0.2)
  → Bidirectional(GRU(64, return_sequences=True, L2=0.0001))
  → Dropout(0.3)
  → Bidirectional(GRU(32, L2=0.0001))
  → Dropout(0.3)
  → Dense(16, relu, L2=0.0001)
  → Dropout(0.3)
  → Dense(1, sigmoid)

Total Parameters: 61,729
```

> [!TIP]
> **รายงาน `recall89`** ระบุชัดว่า:
> - `Input Dataset: best_new`
> - `Total Parameters: 61,729`
> - ตรงกับ architecture ใน `step5_train_final4_mix.py` (GRU 64→32, Dense 16)
> 
> **รายงาน `best_leatest`** ไม่มี dataset/params info → น่าจะใช้ `step5_train_final.py` (ไม่มีบรรทัด Input Dataset ในรายงาน) ซึ่งมี architecture GRU(128→64) ที่ใหญ่กว่า

---

## Step 6: Inference (ใช้โมเดลจริง)

### สคริปต์หลัก: [step6_inference.py](file:///D:/fight_detection_project/scripts/step6_inference.py)

| รายการ | ค่า |
|---|---|
| **Fight Model** | `models/fight_detection_final_Transformer.keras` (default) |
| **YOLO Model** | `yolov8n-pose.pt` |
| **SEQUENCE_LENGTH** | 64 |
| **NUM_FEATURES** | 9 |
| **CONF_THRESHOLD** | 0.50 |

```bash
# เปลี่ยนเป็นใช้ BiGRU (โมเดลที่ดีที่สุด):
python scripts/step6_inference.py --video input.mp4 --model models/fight_detection_final_BiGRU.keras
```

### สคริปต์ทดสอบ: [test_inference_video.py](file:///D:/fight_detection_project/scripts/test_inference_video.py)

| รายการ | ค่า |
|---|---|
| **Fight Model** | `models/fight_detection_final_BiGRU.keras` ✅ |
| **YOLO Model** | `yolo11n-pose.pt` |
| **Tracker** | ByteTrack (`bytetrack.yaml`) |
| **SEQUENCE_LENGTH** | 64 |
| **Features** | 9 physics features (centroid-based) |

> [!WARNING]
> **ข้อสังเกต**: `step6_inference.py` ตั้ง default model เป็น **Transformer** ไม่ใช่ BiGRU
> หากต้องการใช้โมเดลที่ดีที่สุด ต้องระบุ `--model models/fight_detection_final_BiGRU.keras`
> 
> ส่วน `test_inference_video.py` ตั้ง default เป็น **BiGRU** ซึ่งถูกต้องแล้ว

---

## 📋 สรุป: ใช้โค้ดไหนทำอะไร

| ขั้นตอน | ไฟล์โค้ด | YOLO Model | Input | Output |
|---|---|---|---|---|
| **Step 2** | [step2_extract_keypoints_yolo.py](file:///D:/fight_detection_project/scripts/step2_extract_keypoints_yolo.py) | `yolo11n-pose.pt` | `raw_videos/` (1000 MP4) | `keypoints_YOLO_DATA/*.pkl` |
| **Step 3** | [step3_candidate_selection_yolo.py](file:///D:/fight_detection_project/scripts/step3_candidate_selection_yolo.py) | — | `keypoints_YOLO_DATA/` | `candidates_old_V3/candidate_pairs.json` |
| **Step 4** | [step4_feature_engineering_v2_fixed.py](file:///D:/fight_detection_project/scripts/step4_feature_engineering_v2_fixed.py) | — | candidates + keypoints | `best_new/` (X/y .npy) |
| **Step 5** | [step5_train_final4_mix.py](file:///D:/fight_detection_project/scripts/step5_train_final4_mix.py) | — | `best_new/` | `fight_detection_final_BiGRU.keras` |
| **Step 6** | [step6_inference.py](file:///D:/fight_detection_project/scripts/step6_inference.py) | `yolov8n-pose.pt` | วิดีโอ + BiGRU model | `output_result.mp4` |
| **ทดสอบ** | [test_inference_video.py](file:///D:/fight_detection_project/scripts/test_inference_video.py) | `yolo11n-pose.pt` | วิดีโอ + BiGRU model | annotated MP4 |
| **Benchmark** | [benchmark_5_videos_no_skip.py](file:///D:/fight_detection_project/scripts/benchmark_5_videos_no_skip.py) | `yolo11n-pose.pt` | 5 test videos + BiGRU/BiLSTM | CSV report + dashboard |
