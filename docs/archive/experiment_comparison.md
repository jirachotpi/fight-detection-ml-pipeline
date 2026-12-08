> **เอกสารเก่า (เก็บไว้อ้างอิง):** เขียนก่อนการแก้ไขเดือน ธ.ค. 2026 ตัวเลขและรายละเอียดบางส่วนไม่ตรงกับระบบปัจจุบันแล้ว ข้อมูลที่ถูกต้องดูที่ README.md

# 📊 รายงานเปรียบเทียบผลการทดลอง — Fight Detection

> **สร้างเมื่อ**: 27 กรกฎาคม 2026

---

## 🏆 Ranking รวมทุกโมเดล (เรียงตาม F1-Score ของ Fight class)

| อันดับ | โมเดล | วันที่ | Accuracy | F1 (Fight) | AUC-ROC | Precision (Fight) | Recall (Fight) | Test Size | หมายเหตุ |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 🥇 1 | **BiGRU** | 2026-01-22 | 92.66% | **0.9313** | — | 0.89 | **0.98** | 2,481 | `BEST` (ข้อมูลชุดเล็ก) |
| 🥈 2 | BiLSTM | 2026-01-22 | 91.94% | 0.9238 | — | 0.89 | 0.96 | 2,481 | `BEST2` |
| 🥉 3 | BiLSTM | 2026-01-22 | 91.70% | 0.9209 | — | 0.89 | 0.95 | 2,481 | `BEST` |
| 4 | BiGRU | 2026-01-22 | 91.05% | 0.9154 | — | 0.88 | 0.95 | 2,481 | |
| 5 | BiGRU | 2026-01-21 | 90.89% | 0.9143 | — | 0.88 | 0.96 | 2,481 | |
| 6 | BiLSTM | 2026-01-22 | 90.77% | 0.9119 | — | 0.91 | 0.91 | 2,481 | |
| 7 | BiLSTM | 2026-01-21 | 90.53% | 0.9084 | — | 0.90 | 0.92 | 2,481 | |
| 8 | BiGRU | 2026-01-21 | 90.53% | 0.9098 | — | 0.87 | 0.95 | 2,481 | |
| 9 | Transformer | 2026-01-22 | 90.45% | 0.9074 | — | 0.92 | 0.89 | 2,481 | |
| 10 | Transformer | 2026-01-22 | 89.72% | 0.9014 | — | 0.89 | 0.91 | 2,481 | |

> [!NOTE]
> รายงานข้างบน (อันดับ 1-10) ใช้ **ข้อมูลชุดเล็ก** (2,481 samples) ซึ่งอาจไม่สะท้อนความสามารถจริงในข้อมูลจริง

---

## 📈 Ranking โมเดลที่ฝึกกับข้อมูลชุดใหญ่ (60,000-86,000 samples)

| อันดับ | โมเดล | วันที่ | Accuracy | F1 (Fight) | AUC-ROC | Precision (Fight) | Recall (Fight) | Test Size | หมายเหตุ |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 🥇 1 | **BiGRU** | 2026-03-12 03:17 | **95.96%** | **0.87** | **0.9923** | 0.80 | **0.95** | 67,820 | ⭐ `best_leatest` |
| 🥈 2 | BiGRU | 2026-03-04 15:14 | 95.82% | 0.86 | 0.9922 | 0.79 | 0.95 | 67,820 | `BEST_NOW` |
| 🥉 3 | BiGRU | 2026-03-12 22:21 | 95.79% | 0.86 | 0.9885 | 0.82 | **0.89** | 67,820 | `recall89` |
| 4 | BiGRU | 2026-03-06 02:22 | 95.88% | 0.83 | 0.9805 | 0.83 | 0.84 | 86,025 | `BEST_NOW2` |
| 5 | BiGRU | 2026-03-08 23:33 | 95.70% | 0.83 | 0.9860 | 0.83 | 0.83 | 67,820 | |
| 6 | BiGRU | 2026-03-08 19:41 | 95.62% | 0.82 | 0.9858 | 0.82 | 0.82 | 67,820 | |
| 7 | BiGRU | 2026-03-04 23:02 | 95.64% | 0.82 | 0.9840 | 0.84 | 0.81 | 67,820 | |
| 8 | BiGRU | 2026-03-08 17:43 | 95.49% | 0.82 | 0.9824 | 0.81 | 0.82 | 67,820 | |
| 9 | BiGRU | 2026-03-08 04:30 | 95.46% | 0.82 | 0.9810 | 0.80 | 0.83 | 67,820 | |
| 10 | BiGRU | 2026-03-04 20:21 | 95.59% | 0.81 | 0.9811 | 0.85 | 0.78 | 67,820 | |
| 11 | BiGRU | 2026-03-07 14:58 | 95.36% | 0.81 | 0.9794 | 0.80 | 0.82 | 67,820 | |
| 12 | BiGRU | 2026-03-07 12:49 | 95.24% | 0.80 | 0.9764 | 0.79 | 0.80 | 67,820 | |
| 13 | BiGRU | 2026-03-05 19:54 | 95.15% | 0.80 | 0.9777 | 0.78 | 0.82 | 67,820 | |
| 14 | BiGRU | 2026-03-06 04:36 | 95.04% | 0.79 | 0.9749 | 0.78 | 0.80 | 67,820 | |
| 15 | BiGRU | 2026-03-05 06:27 | 95.37% | 0.79 | 0.9721 | 0.84 | 0.74 | 67,820 | |
| 16 | BiGRU | 2026-03-05 03:36 | 94.55% | 0.76 | 0.9728 | 0.74 | 0.78 | 67,820 | |
| 17 | BiGRU | 2026-03-04 02:02 | 93.94% | 0.72 | 0.9568 | 0.73 | 0.72 | 86,025 | |
| 18 | BiGRU | 2026-03-04 01:58 | 93.79% | 0.71 | 0.9550 | 0.72 | 0.70 | 86,025 | |
| — | BiLSTM | 2026-03-08 20:22 | 95.60% | 0.82 | 0.9858 | 0.82 | 0.82 | 67,820 | Best BiLSTM ชุดใหญ่ |
| — | BiLSTM | 2026-03-04 02:05 | 93.48% | 0.69 | 0.9487 | 0.71 | 0.67 | 86,025 | |

---

## 🏅 โมเดลที่ดีที่สุด

### ⭐ อันดับ 1: `Final_BiGRU_20260312_011611_best_leatest`

| Metric | ค่า |
|---|---|
| **Model** | BiGRU |
| **Date** | 2026-03-12 03:17 |
| **Accuracy** | **95.96%** |
| **F1-Score (Fight)** | **0.87** |
| **AUC-ROC** | **0.9923** ✨ |
| **Fight Precision** | 0.80 |
| **Fight Recall** | **0.95** |
| **Normal Precision** | 0.99 |
| **Normal Recall** | 0.96 |
| **Test Samples** | 67,820 |

```
              precision    recall  f1-score   support
      Normal       0.99      0.96      0.98     58360
       Fight       0.80      0.95      0.87      9460
    accuracy                           0.96     67820
```

![Confusion Matrix](file:///D:/fight_detection_project/reports/Final_BiGRU_20260312_011611_best_leatest/confusion_matrix.png)

![Training History](file:///D:/fight_detection_project/reports/Final_BiGRU_20260312_011611_best_leatest/training_history.png)

![ROC Curve](file:///D:/fight_detection_project/reports/Final_BiGRU_20260312_011611_best_leatest/roc_curve.png)

---

### อันดับ 2: `Final_BiGRU_20260304_151446_BEST_NOW`

| Metric | ค่า |
|---|---|
| **Accuracy** | 95.82% |
| **F1-Score (Fight)** | 0.86 |
| **AUC-ROC** | 0.9922 |
| **Fight Recall** | 0.95 |

![Confusion Matrix](file:///D:/fight_detection_project/reports/Final_BiGRU_20260304_151446_BEST_NOW/confusion_matrix.png)

![Training History](file:///D:/fight_detection_project/reports/Final_BiGRU_20260304_151446_BEST_NOW/training_history.png)

---

### อันดับ 3: `Final_BiGRU_20260312_212244_recall89`

| Metric | ค่า |
|---|---|
| **Accuracy** | 95.79% |
| **F1-Score (Fight)** | 0.86 |
| **AUC-ROC** | 0.9885 |
| **Fight Precision** | **0.82** (สูงกว่า #1 และ #2) |
| **Fight Recall** | 0.89 (ต่ำกว่า #1) |
| **Parameters** | 61,729 |

![Confusion Matrix](file:///D:/fight_detection_project/reports/Final_BiGRU_20260312_212244_recall89/confusion_matrix.png)

![Training History](file:///D:/fight_detection_project/reports/Final_BiGRU_20260312_212244_recall89/training_history.png)

---

## 📊 เปรียบเทียบ BiGRU vs BiLSTM vs Transformer

### ข้อมูลชุดเล็ก (2,481 samples)

| โมเดล | Best Accuracy | Best F1 (Fight) | Best Recall (Fight) |
|---|:---:|:---:|:---:|
| **BiGRU** | **92.66%** | **0.9313** | **0.98** |
| BiLSTM | 91.94% | 0.9238 | 0.96 |
| Transformer | 90.45% | 0.9074 | 0.89 |

### ข้อมูลชุดใหญ่ (67,820 samples)

| โมเดล | Best Accuracy | Best F1 (Fight) | Best AUC-ROC | Best Recall (Fight) |
|---|:---:|:---:|:---:|:---:|
| **BiGRU** | **95.96%** | **0.87** | **0.9923** | **0.95** |
| BiLSTM | 95.60% | 0.82 | 0.9858 | 0.82 |
| Transformer | — | — | — | — |

> [!IMPORTANT]
> **BiGRU ชนะทุกด้าน** ทั้งในข้อมูลชุดเล็กและชุดใหญ่
> - ดีกว่า BiLSTM ทุก metric
> - ดีกว่า Transformer อย่างชัดเจน
> - มี AUC-ROC สูงถึง 0.9923 (เกือบสมบูรณ์แบบ)

---

## 📈 พัฒนาการตามเวลา (BiGRU — ข้อมูลชุดใหญ่)

```mermaid
xychart-beta
    title "BiGRU F1-Score (Fight) Over Time"
    x-axis ["Mar 4a", "Mar 4b", "Mar 4c", "Mar 5a", "Mar 5b", "Mar 5c", "Mar 6a", "Mar 6b", "Mar 7a", "Mar 7b", "Mar 8a", "Mar 8b", "Mar 8c", "Mar 8d", "Mar 12a", "Mar 12b"]
    y-axis "F1-Score" 0.65 --> 0.90
    bar [0.71, 0.72, 0.86, 0.76, 0.79, 0.80, 0.83, 0.79, 0.80, 0.81, 0.82, 0.82, 0.82, 0.83, 0.87, 0.86]
```

**สรุปพัฒนาการ:**
1. **มี.ค. 4 (ต้น)**: เริ่มต้น F1 = 0.71-0.72 (ข้อมูล 86K samples, ยังไม่ปรับจูน)
2. **มี.ค. 4 (BEST_NOW)**: กระโดดขึ้น F1 = 0.86 (เปลี่ยนเป็นข้อมูล 68K + video-level split)
3. **มี.ค. 5-8**: ค่อยๆ ปรับ F1 = 0.76-0.83 (ทดลอง hyperparameters ต่างๆ)
4. **มี.ค. 12 (best_leatest)**: ⭐ จุดสูงสุด F1 = **0.87**, AUC = **0.9923**

---

## 🔍 วิเคราะห์ Trade-off: Precision vs Recall

| โมเดล | Fight Precision | Fight Recall | สไตล์ |
|---|:---:|:---:|---|
| `best_leatest` (Mar 12) | 0.80 | **0.95** | **High Recall** — จับ fight ได้เกือบหมด แต่มี false alarm บ้าง |
| `recall89` (Mar 12) | **0.82** | 0.89 | **Balanced** — สมดุลระหว่าง precision และ recall |
| `BEST_NOW` (Mar 4) | 0.79 | **0.95** | **High Recall** — คล้าย best_leatest |
| `BEST_NOW2` (Mar 6) | **0.83** | 0.84 | **High Precision** — false alarm น้อย แต่พลาดบ้าง |

> [!TIP]
> **แนะนำ:**
> - ถ้าต้องการ **ไม่พลาด fight** (เช่น ระบบ CCTV ที่ต้องแจ้งเตือนทุกกรณี) → ใช้ `best_leatest` (Recall 95%)
> - ถ้าต้องการ **ลด false alarm** (เช่น แจ้งเตือนเฉพาะที่มั่นใจ) → ใช้ `recall89` (Precision 82%) หรือ `BEST_NOW2` (Precision 83%)

---

## 🎯 สรุปและข้อแนะนำ

### โมเดลที่ดีที่สุดคือ: `Final_BiGRU_20260312_011611_best_leatest` ⭐

| | ค่า |
|---|---|
| **Accuracy** | 95.96% |
| **AUC-ROC** | 0.9923 (สูงสุด) |
| **Fight F1** | 0.87 (สูงสุด) |
| **Fight Recall** | 0.95 (ตรวจจับ fight ได้ 95%) |
| **สถาปัตยกรรม** | BiGRU |
| **ไฟล์โมเดล** | `models/fight_detection_final_BiGRU_20260312_011611_leatest.keras` |
| **ข้อมูลที่ใช้ฝึก** | ~67,820 samples (video-level split) |

> [!CAUTION]
> ข้อสังเกต: **Fight Precision ยังค่อนข้างต่ำ (0.80)** หมายความว่าจากทุก 100 ครั้งที่ทำนายว่า fight มี 20 ครั้งที่เป็น false positive อาจปรับปรุงได้โดย:
> 1. เพิ่มข้อมูล fight ที่หลากหลายมากขึ้น
> 2. ปรับ threshold จาก 0.50 เป็น 0.60-0.70
> 3. ใช้ ensemble (BiGRU + BiLSTM) เพื่อลด false positive
