<div align="center">

# ระบบตรวจจับเหตุการณ์ทะเลาะวิวาทจากกล้องวงจรปิดแบบเรียลไทม์ (Deep Learning & ML Pipeline)

**การผสานคุณลักษณะเชิงจลนศาสตร์ 9 มิติจากโครงร่างมนุษย์ ร่วมกับโครงข่ายประสาทเทียม 2-Layer BiGRU**

[![English](https://img.shields.io/badge/README-English-blue?style=for-the-badge)](README.md)
[![ภาษาไทย](https://img.shields.io/badge/README-ภาษาไทย-orange?style=for-the-badge)](README.th.md)
[![Live UI Demo](https://img.shields.io/badge/ทดลองเล่นหน้าเว็บ-Live_Demo-ef4444?style=for-the-badge&logo=vercel)](https://fight-detection-dashboard.vercel.app/)
[![Production App](https://img.shields.io/badge/ระบบเว็บและแดชบอร์ด-Next.js_%2B_FastAPI-10b981?style=for-the-badge&logo=github)](https://github.com/jirachotpi/fight-detection-dashboard)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow_/_Keras-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLO11--Pose-00FFFF?logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)

</div>

---

## ภาพรวมโครงงาน (Executive Summary)

ระบบตรวจจับความรุนแรงจากวิดีโอแบบดั้งเดิมมักใช้โครงข่ายประสาทเทียมขนาดใหญ่ (เช่น 3D-CNN หรือ Video Transformer) ประมวลผลจากพิกเซลภาพดิบโดยตรง ซึ่งใช้ทรัพยากร GPU สูง อ่อนไหวต่อแสงและฉากหลัง และประมวลผลแบบเรียลไทม์บนเครื่อง Edge ได้ยาก

Repository นี้นำเสนอ **ไปป์ไลน์ Deep Learning บนฐานโครงร่างมนุษย์ (Pose-Based)** ที่รักษาความเป็นส่วนตัว (Privacy by Design) โดยใช้ **YOLO11-Pose + ByteTrack** สกัดจุดข้อต่อร่างกาย 17 จุด แล้วคำนวณ **คุณลักษณะเชิงจลนศาสตร์และปฏิสัมพันธ์ 9 มิติ (9 Physics Interaction Features)** สำหรับคู่บุคคล ก่อนจำแนกพฤติกรรมตามลำดับเวลา ($T = 64$ เฟรม) ด้วยแบบจำลอง **2-Layer BiGRU** ขนาดกะทัดรัด (~85,281 พารามิเตอร์, ขนาดไฟล์เพียง 1.31 MB)

### สรุปผลลัพธ์สำคัญ (บนชุดทดสอบ 86,025 ลำดับ ที่แยกข้อมูลระดับวิดีโอ)

| ตัวชี้วัด (Metric) | โมเดล 2-Layer BiGRU (ดิบ) | BiGRU + Moving Average ($W=7$) |
| :--- | :---: | :---: |
| **ความถูกต้อง (Accuracy)** | 95.88% | **97.35%** |
| **Fight F1-Score** | 0.8337 | **0.8914** |
| **ความไว (Fight Recall)** | 84.00% | **87.77%** |
| **ความแม่นยำ (Fight Precision)** | 83.00% | **90.55%** |
| **AUC-ROC** | **0.9805** | **0.9805** |
| **ขนาดโมเดล / พารามิเตอร์** | 1.31 MB (~85,281 params) | 1.31 MB (~85,281 params) |
| **ความเร็วประมวลผลรวม (Throughput)** | **46–100+ FPS** (RTX 5060) | **46–100+ FPS** (RTX 5060) |

> **ต้องการดูระบบเว็บแอปพลิเคชันและแดชบอร์ดใช้งานจริง?**  
> ดูได้ที่ Repository คู่ขนาน: [**fight-detection-dashboard**](https://github.com/jirachotpi/fight-detection-dashboard) — ประกอบด้วยหน้าเว็บ Next.js Multi-Camera Dashboard, FastAPI, Redis Pub/Sub, MongoDB, ระบบตัดคลิปหลักฐาน MP4 8–10 วินาทีอัตโนมัติ, ระบบสลับโมเดล Hot-Swap และระบบค้นหาวิดีโอด้วยภาษาธรรมชาติ (Multilingual CLIP)

---

## กระบวนการประมวลผลและฟีเจอร์ฟิสิกส์ 9 มิติ

<div align="center">
  <img src="docs/assets/pipeline_overview.png" alt="End-to-End Processing Pipeline" width="95%" />
  <p><em>ผังภาพรวมกระบวนการประมวลผล 6 ขั้นตอน ตั้งแต่รับภาพจากกล้องวงจรปิดจนถึงการกรองสัญญาณและแจ้งเตือนแบบเรียลไทม์</em></p>
</div>

### คุณลักษณะเชิงจลนศาสตร์และปฏิสัมพันธ์ 9 มิติ (9 Physics Interaction Features)

| กลุ่มคุณลักษณะ | ตัวแปร (9 มิติ) | แนวคิดเชิงวิศวกรรม |
| :--- | :--- | :--- |
| **จลนศาสตร์รายบุคคล (6 มิติ)** | $v_A, a_A, d_A, v_B, a_B, d_B$ | จับความเร็ว ความเร่งกระชาก และทิศทางการเคลื่อนที่ที่เปลี่ยนแปลงฉับพลันของแต่ละบุคคล |
| **ปฏิสัมพันธ์ระหว่างคู่บุคคล (3 มิติ)** | $\text{dist}_{AB}, \Delta\text{dist}_{AB}, v_{\text{approach}}$ | จับระยะห่างสัมพัทธ์ อัตราการลดลงของระยะห่าง และความเร็วในการพุ่งเข้าปะทะกัน |

* **เวลาในการสกัดฟีเจอร์:** เพียง **0.077 มิลลิวินาทีต่อคู่บุคคล**
* **ความเป็นส่วนตัว (Privacy by Design):** วิเคราะห์เฉพาะตัวเลขเชิงจลนศาสตร์ ไม่พึ่งพาข้อมูลใบหน้า สีเสื้อผ้า หรือฉากหลัง

---

## ผลการทดลองและการศึกษาการตัดทอนองค์ประกอบ 5 มิติ (5-Axis Ablation Study)

ประเมินผลจากชุดข้อมูลทั้งหมด **350,647 ลำดับเวลา** โดยแบ่งชุดข้อมูลระดับวิดีโอเพื่อป้องกัน Data Leakage ได้ชุดทดสอบที่โมเดลไม่เคยเห็นมาก่อนจำนวน **86,025 ตัวอย่าง** (Normal: 75,383 / Fight: 10,642)

### 1. การเปรียบเทียบ BiGRU และ BiLSTM

<div align="center">
  <img src="docs/assets/benchmark_bigru_vs_bilstm.png" alt="BiGRU vs BiLSTM Benchmark" width="48%" />
  <img src="docs/assets/roc_curve_BiGRU.png" alt="ROC Curve BiGRU" width="48%" />
</div>

* **2-Layer BiGRU** ทำผลงานเหนือกว่า **2-Layer BiLSTM** ในทุกตัวชี้วัด (**F1 สูงกว่า +2.75%**, **Precision สูงกว่า +4.38%**, **AUC 0.9805 vs. 0.9763**) โดยใช้พารามิเตอร์น้อยกว่าประมาณ **40%** (~85K เทียบกับ ~142K)

### 2. การจำลองและเปรียบเทียบงานวิจัยเดิมแบบควบคุมตัวแปร (Kwan-Loo et al.)

<div align="center">
  <img src="docs/assets/kwanloo_reproduction_comparison.png" alt="Kwan-Loo Replication Comparison" width="85%" />
</div>

* จำลองวิธีมุมข้อต่อ (Joint Angles) ของ Kwan-Loo และคณะ ภายใต้ชุดข้อมูลทดสอบเดียวกัน ยืนยันว่าฟีเจอร์ปฏิสัมพันธ์เชิงฟิสิกส์ 9 มิติให้ประสิทธิภาพเหนือกว่าการวิเคราะห์มุมข้อต่อเดี่ยวอย่างมีนัยสำคัญ

### 3. สรุปผลการตัดทอนองค์ประกอบ 5 มิติ (5-Axis Master Ablation)

| มิติการทดลอง | สิ่งที่ทดสอบ | ข้อค้นพบสำคัญ |
| :--- | :--- | :--- |
| **1. Feature Ablation** | ตัดออกทีละฟีเจอร์ (LOO) และตัดรายกลุ่ม | ทิศทางการเคลื่อนที่ ($d_A, d_B$) มีความสำคัญสูงสุด (ตัด $d_A$ ทำให้ F1 ตกลง **-0.5199**) |
| **2. Architecture Ablation** | เปรียบเทียบ BiGRU, BiLSTM, UniGRU, 1D-CNN, Transformer, MLP | **2-Layer BiGRU (F1 = 0.8337)** ให้สมดุลความแม่นยำและความเร็วดีที่สุด |
| **3. Temporal Window ($T$)** | ทดสอบ $T \in \{16, 32, 48, 64, 96\}$ เฟรม | **$T = 64$ เฟรม (~2.13 วินาที)** ให้ความแม่นยำและเวลาตอบสนองเหมาะสมที่สุด |
| **4. Regularization** | SpatialDropout1D + L2 + StandardScaler | ลด Overfitting จากจุดข้อต่อที่มีสัญญาณรบกวนในกล้อง CCTV จริง |
| **5. Temporal Smoothing** | เทียบสัญญาณดิบกับ Moving Average ($W=7$) | ลดสัญญาณเตือนหลอก ดัน Accuracy ขึ้นเป็น **97.35%** และ F1 เป็น **0.8914** (+6.3%) |

<div align="center">
  <img src="docs/assets/feature_importance_drop.png" alt="Feature Importance Drop" width="48%" />
  <img src="docs/assets/architecture_comparison.png" alt="Architecture Comparison" width="48%" />
</div>
<div align="center">
  <img src="docs/assets/temporal_window_curve.png" alt="Temporal Window Curve" width="48%" />
  <img src="docs/assets/threshold_tradeoff.png" alt="Threshold Tradeoff" width="48%" />
</div>

---

## ประสิทธิภาพความเร็วในการทำงานจริง (Latency)

ทดสอบบนเครื่อง Edge ระดับทั่วไป (**AMD Ryzen 5 5600 + NVIDIA GeForce RTX 5060 8GB GDDR7**):

| ขั้นตอนการทำงาน | เวลาที่ใช้ |
| :--- | :---: |
| สกัดจุดข้อต่อ (`YOLO11n-Pose`) | 8–12 ms / เฟรม (GPU) |
| สกัดฟีเจอร์ฟิสิกส์ 9 มิติ | **0.077 ms** / คู่บุคคล |
| ทำนายผลลำดับเวลา (`2-Layer BiGRU`) | **1.5 ms** (GPU) / 21.6 ms (CPU) |
| **ความเร็วรวมทั้งระบบ (Throughput)** | **46–100+ FPS** (สูงกว่าเกณฑ์เรียลไทม์ 30 FPS) |

---

## วิธีเริ่มต้นใช้งาน (Quick Start)

```bash
# 1. โคลน Repository
git clone https://github.com/jirachotpi/fight-detection-ml-pipeline.git
cd fight-detection-ml-pipeline

# 2. สร้าง Virtual Environment และติดตั้งไลบรารี
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

# 3. ทดสอบรัน Inference บนไฟล์วิดีโอ
python scripts/step6_inference.py --source path/to/video.mp4 --model models/fight_detection_final_BiGRU.keras
```

---

## ผู้พัฒนาและลิขสิทธิ์ (Author & Copyright)

**จิรโชติ พิมพาเลีย (Jirachot Pimpalia)**  
- GitHub: [@jirachotpi](https://github.com/jirachotpi)
- ระบบเว็บแอปพลิเคชันคู่ขนาน: [fight-detection-dashboard](https://github.com/jirachotpi/fight-detection-dashboard)

> **Copyright © 2026 Jirachot Pimpalia. All rights reserved.**  
> Repository นี้เผยแพร่เพื่อใช้ในการ **นำเสนอผลงาน (Portfolio), การประเมินทักษะทางเทคนิค และการตรวจสอบทางวิชาการเท่านั้น** ไม่อนุญาตให้นำไปคัดลอก ใช้ในเชิงพาณิชย์ หรือเผยแพร่ต่อโดยไม่ได้รับอนุญาตเป็นลายลักษณ์อักษร
