<div align="center">

# ระบบตรวจจับเหตุการณ์ทะเลาะวิวาทจากกล้องวงจรปิดแบบเรียลไทม์โดยใช้ Keypoints ของมนุษย์และโมเดลการเรียนรู้เชิงลึก

**คุณลักษณะจลนศาสตร์เชิงปฏิสัมพันธ์ 9 มิติ ร่วมกับโครงข่ายประสาทเทียมลำดับเวลา 2-Layer BiGRU**

[![English](https://img.shields.io/badge/README-English-blue?style=for-the-badge)](README.md)
[![ภาษาไทย](https://img.shields.io/badge/README-ภาษาไทย-orange?style=for-the-badge)](README.th.md)
[![Live UI Demo](https://img.shields.io/badge/ทดลองเล่นหน้าเว็บ-Live_Demo-ef4444?style=for-the-badge&logo=vercel)](https://fight-detection-dashboard.vercel.app/)
[![Production App](https://img.shields.io/badge/ระบบเว็บและแดชบอร์ด-Next.js_%2B_FastAPI-10b981?style=for-the-badge&logo=github)](https://github.com/jirachotpi/fight-detection-dashboard)

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow_/_Keras-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch_2.x-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLO11--Pose-00FFFF?logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV_4.9-5C3EE8?logo=opencv&logoColor=white)

<br />
<br />

<img src="docs/assets/live_demo.gif" alt="ตัวอย่างการทำงานจริงแบบเรียลไทม์" width="95%" />
<p><em>ตัวอย่างการประมวลผลจริงบน GPU (YOLO11-Pose + ByteTrack + 2-Layer BiGRU): ติดตามโครงร่าง 17 ข้อต่อ → แจ้งเตือนทันทีเมื่อเกิดการปะทะ → บันทึกภาพและคลิปหลักฐาน MP4 อัตโนมัติ</em></p>

</div>

---

## บทสรุปผู้บริหาร (Executive Summary)

ระบบตรวจจับความรุนแรงแบบดั้งเดิมที่ประมวลผลจากภาพวิดีโอดิบ (Raw RGB Video) มักสิ้นเปลืองทรัพยากรการคำนวณสูงและอ่อนไหวต่อแสงเงาหรือความซับซ้อนของฉากหลัง โครงงานนี้จึงนำเสนอระบบตรวจจับเหตุการณ์ทะเลาะวิวาทจากกล้องวงจรปิดแบบเรียลไทม์บนฐานโครงร่างมนุษย์ (Pose-Based) ที่รักษาความเป็นส่วนตัวของข้อมูล (Privacy by Design):

1. สกัดพิกัดข้อต่อร่างกายมาตรฐาน COCO **17 จุด** ด้วย **YOLO11-Pose** ร่วมกับการติดตามบุคคลต่อเนื่องด้วย **ByteTrack** และคัดกรองคู่บุคคลที่มีปฏิสัมพันธ์ใกล้ชิด ($D_{\text{thresh}} \approx 2.5 \times H_{\text{person}}$)
2. แปลงจุดศูนย์กลางลำตัวของคู่บุคคลให้เป็น **ฟีเจอร์จลนศาสตร์เชิงปฏิสัมพันธ์ 9 มิติ (9 Physics Interaction Features)** ภายใต้หน้าต่างเวลาเลื่อน **$T = 64$ เฟรม** (2.13 วินาที ที่ 30 FPS)
3. จำแนกพฤติกรรมด้วยแบบจำลอง **2-Layer Bidirectional GRU (BiGRU)** ขนาดกะทัดรัด (108,481 พารามิเตอร์, 1.37 MB) และเลือกใช้ **ตัวกรองค่าเฉลี่ยเคลื่อนที่แบบย้อนหลัง (causal Moving Average, $W = 7$ หน้าต่าง, $\tau = 0.50$)** กับคะแนนของคู่บุคคลแต่ละคู่ได้

### สรุปผลการประเมินประสิทธิภาพ (ชุดทดสอบ 86,025 หน้าต่างเวลา แบ่งระดับวิดีโอ)

ผลระดับหน้าต่างเวลา (threshold $\tau = 0.50$) ค่าเฉลี่ยเคลื่อนที่คำนวณ **ภายในคู่บุคคลเดียวกันเท่านั้น**: *causal* ใช้หน้าต่างปัจจุบันกับก่อนหน้า (ใช้แบบเรียลไทม์ได้จริง) ส่วน *centered* ใช้หน้าต่างถัดไปด้วย (ใช้ได้เฉพาะวิเคราะห์ย้อนหลัง)

| รูปแบบโมเดล | ฟีเจอร์ | พารามิเตอร์ | Accuracy | Fight F1 | Recall | Precision | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2-Layer BiGRU (คะแนนดิบ)** | 9 Physics | 108,481 | **95.67%** | **0.8285** | 0.8450 | 0.8126 | **0.9807** |
| **2-Layer BiGRU + causal Moving Avg ($W=7$)** | 9 Physics | 108,481 | **96.79%** | **0.8702** | 0.8691 | 0.8714 | — |
| 2-Layer BiGRU + centered Moving Avg ($W=7$, ย้อนหลัง) | 9 Physics | 108,481 | 97.00% | 0.8768 | 0.8632 | 0.8909 | — |
| 2-Layer BiLSTM (คะแนนดิบ) | 9 Physics | 141,889 | 95.08% | 0.8062 | 0.8273 | 0.7862 | 0.9763 |
| 2-Layer BiLSTM + causal Moving Avg ($W=7$) | 9 Physics | 141,889 | 96.41% | 0.8549 | 0.8539 | 0.8559 | — |

> **แก้ไขตัวเลข (ธ.ค. 2026):** README เวอร์ชันก่อนรายงาน 97.35% / F1 0.8914 สำหรับ "BiGRU + Moving Avg (W=7)" ซึ่งคำนวณค่าเฉลี่ยข้ามทั้งชุดทดสอบ ทำให้ปนข้อมูลต่างวิดีโอ/ต่างคู่และใช้ข้อมูลในอนาคต ตัวเลขจึงสูงเกินจริง ตารางด้านบนเป็นตัวเลขที่แก้แล้ว ([`scripts/pair_smoothing.py`](scripts/pair_smoothing.py))

> **ระบบแพลตฟอร์มเฝ้าระวังระดับใช้งานจริง (Full-Stack Production Platform):**  
> ดูได้ที่ Repository คู่ขนาน [**fight-detection-dashboard**](https://github.com/jirachotpi/fight-detection-dashboard) (สถาปัตยกรรมไฮบริด 3 ระดับด้วย FastAPI, Redis Pub/Sub, MongoDB, Cloudflare Zero-Trust Tunnel, Next.js 16 Dashboard, ระบบตัดคลิปหลักฐาน MP4 8–10 วินาทีอัตโนมัติ และระบบค้นหาวิดีโอด้วยภาษาธรรมชาติผ่าน Multimodal Multilingual CLIP)

---

## ผังภาพรวมกระบวนการประมวลผลและชุดข้อมูล

<div align="center">
  <img src="docs/assets/pipeline_overview.png" alt="ผังภาพรวมกระบวนการประมวลผลของระบบ" width="95%" />
  <p><em>ผังภาพรวมกระบวนการประมวลผลตั้งแต่การรับภาพจากกล้องวงจรปิด การตรวจจับและสกัดข้อต่อ การคัดกรองคู่บุคคล การสกัดฟีเจอร์ 9 มิติ จนถึงการฝึกโมเดลและเชื่อมต่อแดชบอร์ด</em></p>
</div>

### การจัดสรรชุดข้อมูลแบบป้องกันข้อมูลรั่วไหล (Video-Level Hold-Out Split)
รวบรวมวิดีโอจาก **4 แหล่ง** รวม **2,432 คลิป** (Fight 941 คลิป / Normal 1,491 คลิป) นับจากรายชื่อคลิปใน `data/processed/candidates_old_data/candidate_pairs.json` ซึ่งใช้สร้างชุดข้อมูลของโมเดล BiGRU หลัก:

| แหล่งข้อมูล | คลิปต้นฉบับที่มีในเครื่อง | คลิปที่ใช้ | ประเภทที่ใช้ |
| :--- | :---: | :---: | :--- |
| **UBI-Fights** | 1,000 (ต่อสู้ 216 / ปกติ 784) | **781** | ต่อสู้ 202 + ปกติ 579 |
| **CCTV-Fights** (`CCTV_DATA` + `NON_CCTV_DATA`) | 1,000 | **739** | ต่อสู้อย่างเดียว |
| **RWF-2000** | 2,000 (ต่อสู้ 1,000 / ไม่ต่อสู้ 1,000) | **342** | ปกติอย่างเดียว |
| **Kranok-NV** | 3,683 (รุนแรง 683 / ปกติ 3,000) | **570** | ปกติอย่างเดียว |
| **รวม** | | **2,432** | ต่อสู้ 941 + ปกติ 1,491 |

ในจำนวนนี้ประมาณ 1,928 คลิปมีคู่บุคคลที่อยู่ด้วยกันอย่างน้อย 64 เฟรม คลิปที่เหลือไม่ได้ให้หน้าต่างข้อมูล คลิปต่อสู้มาจาก UBI-Fights และ CCTV-Fights เท่านั้น ส่วนคลิปปกติส่วนใหญ่มาจาก RWF-2000 และ Kranok-NV (ดูข้อจำกัดที่ทราบ) แบ่งข้อมูลในระดับคลิปวิดีโอต้นฉบับก่อนสกัดหน้าต่างเวลาขนาด 64 เฟรม ได้ทั้งสิ้น **350,647 ลำดับเวลา** ชุดฝึกปรับสมดุลเป็น 50/50 ส่วนชุดตรวจสอบและชุดทดสอบคงสัดส่วนจริงไว้ (พิกัดข้อต่อถูกหารด้วยความกว้าง/สูงของภาพให้อยู่ในช่วง 0–1 และไม่ได้ทำ Z-score เพิ่ม):

| ชุดข้อมูล (Split) | เหตุการณ์ปกติ (Normal) | ทะเลาะวิวาท (Fight) | รวมทั้งหมด ($T=64$) | สัดส่วนคลาส Fight |
| :--- | :---: | :---: | :---: | :---: |
| **ชุดฝึก (Train Set)** | 64,572 | 64,572 | **129,144** | 50.00% |
| **ชุดตรวจสอบ (Validation Set)** | 125,040 | 10,438 | **135,478** | 7.70% |
| **ชุดทดสอบมาตรฐาน (Test Set)** | 75,383 | 10,642 | **86,025** | 12.37% |
| **รวมทั้งหมด (Total)** | **264,995** | **85,652** | **350,647** | **24.43%** |

---

## ผลการทดลองเปรียบเทียบและการศึกษาการตัดทอนองค์ประกอบ 5 มิติ

### 1. การเปรียบเทียบกับวิธีมุมข้อต่อ (Joint Angles)
เปรียบเทียบ **9 Physics Features** ที่นำเสนอ กับ **16 Joint Angles** ของ Kwan-Loo และคณะ โดยใช้พิกัด YOLO11-Pose จากวิดีโอของเราเอง แต่ **ชุดทดสอบไม่ใช่ชุดเดียวกัน**: แถวฟีเจอร์ฟิสิกส์ใช้ 2,432 วิดีโอ (`candidates_old_data`, ทดสอบ 86,025 หน้าต่าง) ส่วนแถวมุมข้อต่อใช้ 2,868 วิดีโอ (`candidates_old_V3`, ทดสอบ 162,198 ตัวอย่าง) และเรียงรายชื่อวิดีโอต่างกัน วิดีโอทดสอบของสองฝั่งจึงซ้ำกันเพียงส่วนน้อย ตารางนี้จึงใช้ดูแนวโน้ม ไม่ใช่การเทียบแบบควบคุมตัวแปรทุกอย่าง:

| อันดับ | แนวทางและสถาปัตยกรรมโมเดล | ฟีเจอร์ที่ใช้ | มิติ | Accuracy | Fight F1 | Recall | Precision |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Proposed: 2-Layer BiGRU + causal Moving Avg ($W=7$)** | **9 Physics Features** | **9** | **96.79%** | **0.8702** | **0.8691** | **0.8714** |
| 2 | **Proposed: 2-Layer BiGRU (คะแนนดิบ)** | **9 Physics Features** | **9** | **95.67%** | **0.8285** | **0.8450** | **0.8126** |
| 3 | **Proposed: 2-Layer BiLSTM (Baseline)** | **9 Physics Features** | **9** | **95.08%** | **0.8062** | **0.8273** | **0.7862** |
| 4 | Controlled: 2-Layer BiGRU | 16 Joint Angles | 16 | 63.39% | 0.5313 | 0.6482 | 0.4502 |
| 5 | Baseline: Frame Dense DNN (Kwan-Loo et al.) | 16 Joint Angles | 16 | 67.25% | 0.3518 | 0.2776 | 0.4801 |
| 6 | Baseline: LSTM-DNN (Kwan-Loo Variant) | 16 Joint Angles | 16 | 58.47% | 0.4301 | 0.4896 | 0.3835 |
| 7 | Baseline: Seq Flatten DNN | 16 Joint Angles | 16 | 55.28% | 0.4624 | 0.6007 | 0.3758 |

#### การจำลองผลงานวิจัยเดิมเพื่อยืนยันความถูกต้องบนชุดข้อมูล Kranok-NV (Replication Validation)
ผู้วิจัยได้ทดสอบจำลองโมเดลของ Kwan-Loo และคณะ บนชุดข้อมูล **Kranok-NV** ตามเปเปอร์ต้นฉบับ ได้ความถูกต้องระดับวิดีโอ **99.81%** (เปเปอร์เดิม 98.81%, ต่าง +1.00) และระดับเฟรม **98.11%** (เปเปอร์เดิม 98.28%, ต่าง −0.17) ก่อนนำไปทดสอบบนกล้องวงจรปิดจริง:

<div align="center">
  <img src="docs/assets/kwanloo_reproduction_comparison.png" alt="ผลการจำลองงานวิจัยของ Kwan-Loo บนชุดข้อมูล Kranok-NV" width="88%" />
  <p><em>ผลการเปรียบเทียบการจำลองแบบจำลองของ Kwan-Loo และคณะ บนชุดข้อมูล Kranok-NV ทั้งระดับวิดีโอและระดับเฟรม</em></p>
</div>

---

### 2. การเปรียบเทียบโมเดลหลัก: 2-Layer BiGRU และ 2-Layer BiLSTM

<div align="center">
  <img src="docs/assets/benchmark_bigru_vs_bilstm.png" alt="เปรียบเทียบประสิทธิภาพ BiGRU และ BiLSTM" width="85%" />
</div>

<div align="center">
  <img src="docs/assets/roc_curve_BiGRU.png" alt="ROC Curve 2-Layer BiGRU" width="48%" />
  <img src="docs/assets/roc_curve_BiLSTM.png" alt="ROC Curve 2-Layer BiLSTM" width="48%" />
</div>

* บนชุดทดสอบ 86,025 หน้าต่าง (คะแนนดิบ, $\tau = 0.50$) **BiGRU** ได้ TP 8,992 / TN 73,309 / FP 2,074 / FN 1,650 (**AUC 0.9807**) ส่วน **BiLSTM** ได้ TP 8,804 / TN 72,989 / FP 2,394 / FN 1,838 (**AUC 0.9763**) โดย BiGRU ใช้พารามิเตอร์น้อยกว่า **~24%** (108,481 เทียบ 141,889)
* โมเดลทั้งสองไม่ได้เทรนด้วยตารางเดียวกันทุกอย่าง ส่วนต่างบางส่วนจึงอาจมาจากการเทรน ไม่ใช่ชนิดของเซลล์อย่างเดียว

---

### 3. การศึกษาการตัดทอนองค์ประกอบ 5 มิติ (5-Axis Master Ablation Study)

มิติที่ 1–4 เทรนทุกตัวแปรใหม่แบบสั้นเท่ากันที่ **8 epochs** จึงเทียบกับ BiGRU 2 ชั้นที่เทรน 8 epochs เหมือนกัน (**F1 0.7167**, $T=64$) ไม่ใช่กับโมเดลตัวจริงที่เทรนเต็ม

* **มิติที่ 1 (LOO Feature Ablation):** ทิศทางการเคลื่อนที่ ($d_a, d_b$) และความเร็ว ($v_a, v_b$) สำคัญที่สุด การตัด $d_a$ ออกทำให้ F1 เหลือ **0.3138** (จาก 0.7167)
* **มิติที่ 2 (Architecture Ablation):** เปรียบเทียบ 10 สถาปัตยกรรมทางเลือกภายใต้งบเทรนเท่ากัน **Wide BiGRU-128 (0.7887)** และ **BiGRU 3 ชั้น (0.7237)** ได้ F1 สูงกว่า BiGRU 2 ชั้น (0.7167) เล็กน้อย แต่เลือก 2 ชั้นเพราะเล็กและเร็วกว่า ส่วน Dense MLP (ไม่คำนึงถึงเวลา) ได้เพียง 0.3828 F1
* **มิติที่ 3 (Temporal Window $T$):** ทดสอบ $T \in \{8, 16, 32, 48, 64\}$ เฟรม ที่ $T=8$ (0.27s) ได้เพียง 0.5197 F1 และดีที่สุดที่ **$T=64$ เฟรม (2.13s) = 0.7167 F1**
* **มิติที่ 4 (Regularization):** หากตัด BatchNorm ออก F1 ลดเหลือ 0.6588 และหากไม่ใช้ Dropout (`0.0`) การเทรน 8 epochs จะล้มจนทายว่า "ทะเลาะ" เกือบทั้งหมด (ความถูกต้อง 30.91%, recall 0.98)
* **มิติที่ 5 (Temporal Smoothing):** คำนวณภายในคู่บุคคลเดียวกัน **causal Moving Average ($W=7$)** ยก F1 จาก **0.8285 → 0.8702** (ความถูกต้อง 95.67% → 96.79%) ส่วน Consecutive-K ทำให้ recall ตกมาก เพราะคู่ที่ทะเลาะส่วนใหญ่มีแค่ราว 2 หน้าต่าง

<div align="center">
  <img src="docs/assets/feature_importance_drop.png" alt="Leave-One-Out Feature Importance Drop" width="48%" />
  <img src="docs/assets/architecture_comparison.png" alt="Neural Architecture Ablation" width="48%" />
</div>
<div align="center">
  <img src="docs/assets/temporal_window_curve.png" alt="Temporal Window Sensitivity Curve" width="48%" />
  <img src="docs/assets/threshold_tradeoff.png" alt="Decision Threshold Trade-off" width="48%" />
</div>

---

## ประสิทธิภาพความเร็วในการทำงานจริง (Latency & Throughput)

ผู้พัฒนาวัดบน **AMD Ryzen 5 5600 (6C/12T) + DDR4 16 GB + NVIDIA GeForce RTX 5060 (8 GB GDDR7)** แถวฟีเจอร์และ BiGRU มาจาก [`scripts/benchmark_latency.py`](scripts/benchmark_latency.py) ส่วนแถว YOLO, ความเร็วรวม และเครือข่าย เป็นค่าที่ผู้พัฒนาวัดเอง ยังไม่มี log อยู่ใน repo นี้:

| โมดูลการประมวลผล | ประสิทธิภาพที่วัดได้จริง |
| :--- | :---: |
| ขั้นตอนสกัดข้อต่อ (`YOLO11-Pose`) | **8–12 มิลลิวินาที / เฟรม** (GPU) |
| ขั้นตอนสกัดฟีเจอร์จลนศาสตร์ (`9 Physics Extractor`) | **0.077 มิลลิวินาที / คู่บุคคล** |
| ขั้นตอนทำนายผลลำดับเวลา (`2-Layer BiGRU Inference`) | **1.5 มิลลิวินาที** (GPU) / **21.6 มิลลิวินาที** (CPU) |
| **อัตราความเร็วรวมทั้งระบบ (End-to-End Throughput)** | **46–100+ เฟรมต่อวินาที** (สูงกว่ามาตรฐาน 30 FPS) |
| ความหน่วงเครือข่ายระบบไฮบริด (`Cloudflare Tunnel` / `WebSocket`) | RTT ≤ 45 ms / แจ้งเตือนถึงหน้าเว็บ ≤ 25 ms |

---

## ข้อจำกัดที่ทราบ (Known Limitations)

* **ตัวเลขทั้งหมดเป็นระดับหน้าต่าง** (คู่บุคคล 64 เฟรม) ยังไม่ได้วัดผลการแจ้งเตือนของระบบจริงระดับวิดีโอ/เหตุการณ์บนชุดข้อมูลที่มีเฉลย
* **การสร้างชุดข้อมูลซ้ำ:** `scripts/step4_feature_engineering_v2_NEWDATA.py` กรองหน้าต่าง Fight ด้วยเกณฑ์ `avg_dist <= 400` และ `max_vel >= 1.5` ซึ่งเป็นหน่วยพิกเซล แต่พิกัดที่ step 2 เก็บอยู่ในช่วง 0–1 ถ้ารันตามที่เขียนไว้จะตัดหน้าต่าง Fight ทิ้งทั้งหมด นอกจากนี้สคริปต์อ่านไฟล์ keypoint ของแต่ละวิดีโอจากช่อง `path` ซึ่งไม่มีอยู่ในคู่บุคคลใดเลยใน `candidate_pairs.json` ถ้ารันตามที่เขียนไว้จะข้ามทุกวิดีโอ แปลว่าชุดข้อมูลที่ใช้จริงสร้างจากสคริปต์เวอร์ชันก่อนหน้าที่ไม่ได้เก็บไว้ ไฟล์ `.npy` ที่บันทึกไว้จึงเป็นข้อมูลอ้างอิงของผลทั้งหมด
* **แหล่งข้อมูลผูกกับประเภทคลิป:** คลิปต่อสู้ทั้งหมดมาจาก UBI-Fights หรือ CCTV-Fights ส่วน RWF-2000 และ Kranok-NV ให้เฉพาะคลิปปกติ โมเดลจึงอาจเรียนรู้ความต่างของแหล่งข้อมูล (กล้อง มุมภาพ ความละเอียด) แทนท่าทางการต่อสู้บางส่วน ถ้าเพิ่มคลิปต่อสู้ของ RWF-2000 และ Kranok-NV ที่ยังไม่ได้ใช้จะตัดปัญหานี้ได้
* **เฟรมที่หาโครงร่างไม่เจอในข้อมูลเทรน:** step 2 เก็บพิกัดเป็นศูนย์ทั้งหมด ทำให้จุดกลางลำตัวกระโดดไปที่ (0, 0) พบใน 61–69% ของหน้าต่างทดสอบ (ทั้งสองคลาส) ส่วน `step6_inference.py` ข้ามเฟรมเหล่านั้น ข้อมูลตอนใช้งานจริงจึงสะอาดกว่าตอนเทรน
* **การเลือกคู่บุคคลต่างกัน:** ตอนเทรนใช้คู่ที่ step 3 เลือก ส่วน `step6_inference.py` ประเมินทุกคู่ที่ยืนห่างกันไม่เกิน 2.5 เท่าของความสูงคน ซึ่งอาจมีคู่ที่ยากกว่าชุดทดสอบ

---

## ผู้พัฒนาและลิขสิทธิ์ (Author & Copyright)

**จิรโชติ พิมพาเลีย (Jirachot Pimpalia)**  
- GitHub: [@jirachotpi](https://github.com/jirachotpi)
- ทดลองใช้งานหน้าเว็บแดชบอร์ด: [fight-detection-dashboard.vercel.app](https://fight-detection-dashboard.vercel.app/)
- Repository ระบบเว็บแอปพลิเคชัน: [fight-detection-dashboard](https://github.com/jirachotpi/fight-detection-dashboard)

> **Copyright © 2026 Jirachot Pimpalia. All rights reserved.**  
> Repository นี้เผยแพร่เพื่อใช้ในการ **นำเสนอผลงาน (Portfolio), การประเมินทักษะทางเทคนิค และการตรวจสอบทางวิชาการเท่านั้น** ไม่อนุญาตให้นำไปคัดลอก ใช้ในเชิงพาณิชย์ หรือเผยแพร่ต่อโดยไม่ได้รับอนุญาตเป็นลายลักษณ์อักษร
