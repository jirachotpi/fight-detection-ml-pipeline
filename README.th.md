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
3. จำแนกพฤติกรรมด้วยแบบจำลอง **2-Layer Bidirectional GRU (BiGRU)** ขนาดกะทัดรัด (~85,281 พารามิเตอร์, 1.31 MB) เสริมความเสถียรด้วย **ตัวกรองค่าเฉลี่ยเคลื่อนที่ (Moving Average Filter ขนาด $W = 7$ เฟรม, $\tau = 0.50$)**

### สรุปผลการประเมินประสิทธิภาพ (บนชุดทดสอบมาตรฐาน 86,025 ตัวอย่าง)

| รูปแบบโมเดล | ฟีเจอร์ | พารามิเตอร์ | Accuracy | Fight F1 | Recall | Precision | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Proposed: 2-Layer BiGRU + Moving Avg ($W=7$)** | **9 Physics** | **~85,281** | **97.35%** | **0.8914** | **0.8777** | **0.9055** | **0.9805** |
| **2-Layer BiLSTM + Moving Avg ($W=7$)** | 9 Physics | ~141,889 | 97.04% | 0.8788 | 0.8674 | 0.8905 | 0.9763 |
| **2-Layer BiGRU (Baseline — ไม่ผ่านตัวกรอง)** | 9 Physics | ~85,281 | 95.88% | 0.8337 | 0.8400 | 0.8300 | 0.9805 |
| **2-Layer BiLSTM (Baseline — ไม่ผ่านตัวกรอง)** | 9 Physics | ~141,889 | 95.08% | 0.8062 | 0.8273 | 0.7862 | 0.9763 |

> **ระบบแพลตฟอร์มเฝ้าระวังระดับใช้งานจริง (Full-Stack Production Platform):**  
> ดูได้ที่ Repository คู่ขนาน [**fight-detection-dashboard**](https://github.com/jirachotpi/fight-detection-dashboard) (สถาปัตยกรรมไฮบริด 3 ระดับด้วย FastAPI, Redis Pub/Sub, MongoDB, Cloudflare Zero-Trust Tunnel, Next.js 16 Dashboard, ระบบตัดคลิปหลักฐาน MP4 8–10 วินาทีอัตโนมัติ และระบบค้นหาวิดีโอด้วยภาษาธรรมชาติผ่าน Multimodal Multilingual CLIP)

---

## ผังภาพรวมกระบวนการประมวลผลและชุดข้อมูล

<div align="center">
  <img src="docs/assets/pipeline_overview.png" alt="ผังภาพรวมกระบวนการประมวลผลของระบบ" width="95%" />
  <p><em>ผังภาพรวมกระบวนการประมวลผลตั้งแต่การรับภาพจากกล้องวงจรปิด การตรวจจับและสกัดข้อต่อ การคัดกรองคู่บุคคล การสกัดฟีเจอร์ 9 มิติ จนถึงการฝึกโมเดลและเชื่อมต่อแดชบอร์ด</em></p>
</div>

### การจัดสรรชุดข้อมูลแบบป้องกันข้อมูลรั่วไหล (Video-Level Hold-Out Split)
รวบรวมวิดีโอกล้องวงจรปิดมาตรฐาน **4 แหล่ง** รวม **2,432 คลิป** (Fight 941 คลิป / Normal 1,491 คลิป ความละเอียด 720p–1080p ที่ 25–30 FPS) ได้แก่ **UBI-Fights** (1,000 คลิป), **CCTV-Fights** (1,000 คลิป), **RWF-2000** (400 คลิป) และ **Kranok-NV** (32 คลิป) แบ่งข้อมูลในระดับคลิปวิดีโอต้นฉบับก่อนสกัดหน้าต่างเวลาขนาด 64 เฟรม ได้ทั้งสิ้น **350,647 ลำดับเวลา**:

| ชุดข้อมูล (Split) | เหตุการณ์ปกติ (Normal) | ทะเลาะวิวาท (Fight) | รวมทั้งหมด ($T=64$) | สัดส่วนคลาส Fight |
| :--- | :---: | :---: | :---: | :---: |
| **ชุดฝึก (Train Set)** | 64,572 | 64,572 | **129,144** | 50.00% |
| **ชุดตรวจสอบ (Validation Set)** | 125,040 | 10,438 | **135,478** | 7.70% |
| **ชุดทดสอบมาตรฐาน (Test Set)** | 75,383 | 10,642 | **86,025** | 12.37% |
| **รวมทั้งหมด (Total)** | **264,995** | **85,652** | **350,647** | **24.43%** |

---

## ผลการทดลองเปรียบเทียบและการศึกษาการตัดทอนองค์ประกอบ 5 มิติ

### 1. การเปรียบเทียบเชิงประจักษ์แบบควบคุมตัวแปร (Controlled Benchmark บนชุดทดสอบ 86,025 ตัวอย่าง)
เปรียบเทียบ **9 Physics Features** ที่นำเสนอ กับ **16 Joint Angles** ของ Kwan-Loo และคณะ ภายใต้พิกัด YOLO11-Pose และชุดทดสอบเดียวกัน:

| อันดับ | แนวทางและสถาปัตยกรรมโมเดล | ฟีเจอร์ที่ใช้ | มิติ | Accuracy | Fight F1 | Recall | Precision |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Proposed: 2-Layer BiGRU + Moving Avg ($W=7$)** | **9 Physics Features** | **9** | **97.35%** | **0.8914** | **0.8777** | **0.9055** |
| 2 | **Proposed: 2-Layer BiGRU (Baseline)** | **9 Physics Features** | **9** | **95.88%** | **0.8337** | **0.8400** | **0.8300** |
| 3 | **Proposed: 2-Layer BiLSTM (Baseline)** | **9 Physics Features** | **9** | **95.08%** | **0.8062** | **0.8273** | **0.7862** |
| 4 | Controlled: 2-Layer BiGRU | 16 Joint Angles | 16 | 63.39% | 0.5313 | 0.6482 | 0.4502 |
| 5 | Baseline: Frame Dense DNN (Kwan-Loo et al.) | 16 Joint Angles | 16 | 67.25% | 0.3518 | 0.2776 | 0.4801 |
| 6 | Baseline: LSTM-DNN (Kwan-Loo Variant) | 16 Joint Angles | 16 | 58.47% | 0.4301 | 0.4896 | 0.3835 |
| 7 | Baseline: Seq Flatten DNN | 16 Joint Angles | 16 | 55.28% | 0.4624 | 0.6007 | 0.3758 |

#### การจำลองผลงานวิจัยเดิมเพื่อยืนยันความถูกต้องบนชุดข้อมูล Kranok-NV (Replication Validation)
ผู้วิจัยได้ทดสอบจำลองโมเดลของ Kwan-Loo และคณะ บนชุดข้อมูล **Kranok-NV** ตามเปเปอร์ต้นฉบับ ได้ความถูกต้องระดับวิดีโอ **99.81%** (เทียบเปเปอร์เดิม 98.81%) และระดับเฟรม **98.11%** (เทียบเปเปอร์เดิม 98.28% คลาดเคลื่อนเพียง 0.17%) ยืนยันความถูกต้องของการจำลองก่อนนำไปทดสอบบนกล้องวงจรปิดจริง:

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

---

### 3. การศึกษาการตัดทอนองค์ประกอบ 5 มิติ (5-Axis Master Ablation Study)

* **มิติที่ 1 (LOO Feature Ablation):** ทิศทางการเคลื่อนที่ ($d_a, d_b$) และความเร็ว ($v_a, v_b$) สำคัญที่สุด การตัด $d_a$ ออกทำให้ F1-Score ลดลงถึง **51.99%** (เหลือ 0.3138)
* **มิติที่ 2 (Architecture Ablation):** เปรียบเทียบ 11 สถาปัตยกรรม พบว่า **2-Layer BiGRU (0.8337 F1)** สูงสุด ขณะที่ Dense MLP (ไม่คำนึงถึงเวลา) ได้เพียง 0.3753 F1
* **มิติที่ 3 (Temporal Window $T$):** ทดสอบ $T \in \{8, 16, 32, 48, 64\}$ เฟรม ที่ $T=8$ (0.27s) ได้เพียง 0.5197 F1 และเพิ่มเป็น **0.8337 F1** ที่ **$T=64$ เฟรม (2.13s)**
* **มิติที่ 4 (Regularization):** หากตัด BatchNorm ออก F1 ลดเหลือ 0.6588 และหากไม่ใช้ Dropout (`0.0`) จะเกิด Overfitting รุนแรงจนความถูกต้องเหลือ 30.91%
* **มิติที่ 5 (Temporal Smoothing):** ตัวกรอง **Moving Average ($W=7$ เฟรม)** ยกระดับความถูกต้องเป็น **97.35%** และดัน Fight F1 ขึ้นเป็น **0.8914** (+6.3%)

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

ทดสอบบน **AMD Ryzen 5 5600 (6C/12T) + DDR4 16 GB + NVIDIA GeForce RTX 5060 (8 GB GDDR7)**:

| โมดูลการประมวลผล | ประสิทธิภาพที่วัดได้จริง |
| :--- | :---: |
| ขั้นตอนสกัดข้อต่อ (`YOLO11-Pose`) | **8–12 มิลลิวินาที / เฟรม** (GPU) |
| ขั้นตอนสกัดฟีเจอร์จลนศาสตร์ (`9 Physics Extractor`) | **0.077 มิลลิวินาที / คู่บุคคล** |
| ขั้นตอนทำนายผลลำดับเวลา (`2-Layer BiGRU Inference`) | **1.5 มิลลิวินาที** (GPU) / **21.6 มิลลิวินาที** (CPU) |
| **อัตราความเร็วรวมทั้งระบบ (End-to-End Throughput)** | **46–100+ เฟรมต่อวินาที** (สูงกว่ามาตรฐาน 30 FPS) |
| ความหน่วงเครือข่ายระบบไฮบริด (`Cloudflare Tunnel` / `WebSocket`) | RTT ≤ 45 ms / แจ้งเตือนถึงหน้าเว็บ ≤ 25 ms |

---

## ผู้พัฒนาและลิขสิทธิ์ (Author & Copyright)

**จิรโชติ พิมพาเลีย (Jirachot Pimpalia)**  
- GitHub: [@jirachotpi](https://github.com/jirachotpi)
- ทดลองใช้งานหน้าเว็บแดชบอร์ด: [fight-detection-dashboard.vercel.app](https://fight-detection-dashboard.vercel.app/)
- Repository ระบบเว็บแอปพลิเคชัน: [fight-detection-dashboard](https://github.com/jirachotpi/fight-detection-dashboard)

> **Copyright © 2026 Jirachot Pimpalia. All rights reserved.**  
> Repository นี้เผยแพร่เพื่อใช้ในการ **นำเสนอผลงาน (Portfolio), การประเมินทักษะทางเทคนิค และการตรวจสอบทางวิชาการเท่านั้น** ไม่อนุญาตให้นำไปคัดลอก ใช้ในเชิงพาณิชย์ หรือเผยแพร่ต่อโดยไม่ได้รับอนุญาตเป็นลายลักษณ์อักษร
