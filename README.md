# 🧠 Fight Detection — ML Pipeline & Research Repository

โปรเจควิจัยและพัฒนาโมเดล AI สำหรับการตรวจจับพฤติกรรมทะเลาะวิวาทจากวิดีโอ CCTV (Fight Detection System)

---

## 📌 สรุปโมเดลที่ดีที่สุด (Best Model)

| หัวข้อ | รายละเอียด |
|---|---|
| **โมเดลที่ดีที่สุด** | `fight_detection_final_BiGRU_20260312_011611_leatest.keras` |
| **สถาปัตยกรรม** | **BiGRU** (Bidirectional GRU + SpatialDropout1D + L2 Regularization) |
| **Accuracy** | **95.96%** |
| **AUC-ROC** | **0.9923** |
| **Fight Recall** | **95.00%** |
| **จำนวนพารามิเตอร์** | ~33,000 parameters (ขนาดไฟล์เพียง 1.31 MB) |

---

## 🏗️ โครงสร้างกระบวนการ 6 ขั้นตอน (6-Step Pipeline)

```
[1. Input Video] 
      ↓
[2. YOLO Pose Estimation] → สกัด Keypoints ร่างกาย 17 จุด
      ↓
[3. Pair Selection & Tracker] →ByteTrack สกัดจับคู่บุคคลที่อาจทะเลาะกัน
      ↓
[4. Feature Engineering] → คำนวณ 9 Physics Features (ความเร็ว, ความเร่ง, ระยะห่าง ฯลฯ)
      ↓
[5. Model Training] → BiGRU / BiLSTM / Transformer (Sequence Length = 64)
      ↓
[6. Real-time Inference] → ทายผลพฤติกรรม (Fight vs Normal)
```

---

## 📁 โครงสร้างโปรเจค

```
fight_detection_project/
├── scripts/                    # โค้ดกระบวนการ Step 1 ถึง Step 6
│   ├── step2_extract_keypoints_yolo.py
│   ├── step3_candidate_selection_yolo2.py
│   ├── step3b_filter_top_pairs_new.py
│   ├── step4_feature_engineering_v3_advanced.py
│   ├── step5_train_final.py    # สคริปต์เทรน BiGRU ล่าสุด
│   └── step6_inference.py      # Core Detection Engine
│
├── models/                     # ไฟล์โมเดล AI ทั้งหมด (.keras)
│   ├── fight_detection_final_BiGRU_20260312_011611_leatest.keras ⭐
│   ├── fight_detection_final_BiLSTM.keras
│   └── fight_detection_final_Transformer.keras
│
├── reports/                    # รายงานผลการทดลองแบบละเอียด
├── code_traceability.md        # เอกสารตรวจสอบที่มาของโค้ดและโมเดล
├── experiment_comparison.md    # ตารางเปรียบเทียบผลการทดลองทั้งหมด
├── project_documentation.md    # เอกสารอธิบายการทำงานของระบบ
└── deploy_plan.md              # แผนการ Deploy ใช้งานจริง
```

---

## 🚀 วิธีการทดสอบและใช้งาน

### 1. ทดสอบ Inference กับวิดีโอ
```bash
python scripts/test_inference_video.py \
  --video data/debug_videos/sample_test.mp4 \
  --model models/fight_detection_final_BiGRU_20260312_011611_leatest.keras
```

### 2. เทรนโมเดลใหม่
```bash
python scripts/step5_train_final.py
```
