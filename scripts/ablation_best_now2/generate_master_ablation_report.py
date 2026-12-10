# scripts/ablation_best_now2/generate_master_ablation_report.py
# =====================================================
# Compiles Master Ablation Study Report across all 5 Dimensions for BEST_NOW2:
# 1. Feature Component Ablation (LOO & Functional Groups)
# 2. Neural Architecture Ablation (Cell Types, Depth, Width, Paradigms)
# 3. Temporal Window Length Ablation (T=8 to 64)
# 4. Regularization Ablation (BatchNorm, Dropout Sensitivity)
# 5. Inference Post-Processing Ablation (Thresholds & Smoothing)
# Dataset: FULL_DATA_step4_v2_olddata_NEW (86,025 test samples)
# =====================================================

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

OUTPUT_DIR = "reports/ablation_study_BEST_NOW2"
REPORT_MD_PATH = os.path.join(OUTPUT_DIR, "ablation_best_now2_master_report.md")

BASELINE_METRICS = {
    "name": "BEST_NOW2 (Full Proposed 9 Physics + 2-Layer BiGRU)",
    "accuracy": 0.9588,
    "f1": 0.8337,
    "recall": 0.8400,
    "precision": 0.8300,
    "auc_roc": 0.9805
}

def eight_epoch_reference(dim3):
    """Dimensions 1, 2 and 4 retrain every variant for only 8 epochs, so they must be
    compared with the 2-layer BiGRU trained the same way (dimension 3, T = 64), not with
    the fully trained model in BASELINE_METRICS."""
    for row in dim3 or []:
        if row.get("window_length") == 64:
            return row
    raise SystemExit("dim3_temporal_window.json has no T = 64 row to use as the 8-epoch reference")

def load_json_safe(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def plot_feature_importance(loo_data, ref_f1, save_path):
    if not loo_data:
        return
    names = [x['variant'].replace('w_o_', 'w/o ') for x in loo_data]
    f1_drops = [(ref_f1 - x['f1']) * 100 for x in loo_data]
    
    sorted_indices = np.argsort(f1_drops)[::-1]
    sorted_names = [names[i] for i in sorted_indices]
    sorted_drops = [f1_drops[i] for i in sorted_indices]
    
    plt.figure(figsize=(10, 6))
    colors = ['crimson' if d > 0 else 'seagreen' for d in sorted_drops[::-1]]
    bars = plt.barh(sorted_names[::-1], sorted_drops[::-1], color=colors, alpha=0.85)
    plt.axvline(0, color='black', lw=0.8)
    plt.xlabel(f'F1 drop vs. 8-epoch 2-layer BiGRU reference (F1 {ref_f1:.4f}), % points')
    plt.title('BEST_NOW2 Leave-One-Out: F1 change when a feature is removed (all runs 8 epochs)')
    plt.grid(True, linestyle='--', alpha=0.6, axis='x')
    
    for bar in bars:
        w = bar.get_width()
        x = w + 0.3 if w >= 0 else w - 0.3
        plt.text(x, bar.get_y() + bar.get_height()/2, f"{-w:+.2f}",
                 va='center', ha='left' if w >= 0 else 'right', fontsize=9)
        
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'feature_importance_drop.png'))
    plt.close()

def plot_architecture_bar(arch_data, ref_f1, save_path):
    if not arch_data:
        return
    names = [x['architecture'].replace('Arch_', '') for x in arch_data]
    f1s = [x['f1'] for x in arch_data]
    
    names = ['2-Layer BiGRU (8-epoch ref)'] + names
    f1s = [ref_f1] + f1s
    
    plt.figure(figsize=(11, 5))
    bars = plt.bar(names, f1s, color='royalblue', alpha=0.85)
    bars[0].set_color('forestgreen')
    plt.ylabel('F1-Score (Fight)')
    plt.title('BEST_NOW2 Architecture Ablation: every model trained for 8 epochs (T = 64)')
    plt.xticks(rotation=35, ha='right')
    plt.ylim(0, 1.0)
    plt.grid(True, linestyle='--', alpha=0.6, axis='y')
    
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.4f}", ha='center', fontsize=8)
        
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'architecture_comparison.png'))
    plt.close()

def plot_window_length(win_data, save_path):
    if not win_data:
        return
    ts = [x['window_length'] for x in win_data]
    f1s = [x['f1'] for x in win_data]
    accs = [x['accuracy'] for x in win_data]
    
    plt.figure(figsize=(8, 5))
    plt.plot(ts, f1s, 'b-o', lw=2, label='F1-Score')
    plt.plot(ts, accs, 'g--s', lw=2, label='Accuracy')
    plt.xlabel('Window Length (T frames)')
    plt.ylabel('Score')
    plt.title('BEST_NOW2 Temporal Window Length Sensitivity (Sequence Duration vs Performance)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'temporal_window_curve.png'))
    plt.close()

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    dim1 = load_json_safe("dim1_features.json")
    dim2 = load_json_safe("dim2_architectures.json")
    dim3 = load_json_safe("dim3_temporal_window.json")
    dim4 = load_json_safe("dim4_regularization.json")
    dim5 = load_json_safe("dim5_postprocessing.json")
    ref = eight_epoch_reference(dim3)
    ref_row = (f"**{ref['accuracy']*100:.2f}%** | **{ref['f1']:.4f}** | **0.0000** | "
               f"**{ref['recall']:.4f}** | **{ref['precision']:.4f}** | **{ref['auc_roc']:.4f}**")
    
    md = []
    md.append("# 📑 รายงานผลการศึกษาการตัดทอนองค์ประกอบของโมเดล BEST_NOW2 (Ablation Study Report)")
    md.append("## การตรวจจับพฤติกรรมวิวาทด้วย 9 Physics Interaction Features และ BiGRU (ชุดข้อมูล 86,025 ตัวอย่าง)\n")
    md.append("> **มาตรฐานอ้างอิง (Baseline):** โมเดล `BEST_NOW2` (Final_BiGRU_20260306_022203)\n")
    md.append(f"> **ผลลัพธ์โมเดลหลัก:** Accuracy = **{BASELINE_METRICS['accuracy']*100:.2f}%** | F1 (Fight) = **{BASELINE_METRICS['f1']:.4f}** | Recall = **{BASELINE_METRICS['recall']:.4f}** | Precision = **{BASELINE_METRICS['precision']:.4f}** | AUC-ROC = **{BASELINE_METRICS['auc_roc']:.4f}**\n")
    md.append(f"> **ชุดข้อมูลทดสอบ (Test Set):** 86,025 ตัวอย่าง (Normal: 75,383, Fight: 10,642)\n")
    md.append(f"> **ค่าอ้างอิงของมิติที่ 1–4:** ทุกตัวแปรในมิติที่ 1–4 เทรนใหม่แค่ **8 epochs** จึงเทียบ ($\\Delta$ F1) กับ BiGRU 2 ชั้นที่เทรน 8 epochs เท่ากัน "
              f"(T = 64, F1 = **{ref['f1']:.4f}**, Accuracy = {ref['accuracy']*100:.2f}%) ไม่ได้เทียบกับโมเดลหลักที่เทรนเต็ม (F1 {BASELINE_METRICS['f1']:.4f}) "
              f"เพราะจะทำให้ทุกตัวแปรดูแย่กว่าความจริง ผลแต่ละแถวมาจากการเทรนครั้งเดียว ส่วนต่างเล็ก ๆ (ราว ±0.03) จึงอาจเป็นแค่ความแปรปรวนของการเทรน\n")
    md.append("---\n")
    
    # -------------------------------------------------------------
    # DIMENSION 1
    # -------------------------------------------------------------
    md.append("## 🧪 1. มิติที่ 1: การตัดทอนระดับฟีเจอร์ฟิสิกส์ (Feature Component Ablation)\n")
    if dim1:
        # 1.1 LOO
        md.append("### 1.1 Leave-One-Out (LOO) Analysis: ฟีเจอร์ใดมีความสำคัญที่สุด?")
        md.append("การทดสอบตัดออกทีละ 1 ฟีเจอร์ เพื่อดูการลดลงของประสิทธิภาพ (Delta F1):\n")
        md.append("| ฟีเจอร์ที่ตัดออก (Removed Feature) | ฟีเจอร์ที่เหลือ | มิติ | Accuracy | F1 (Fight) | $\\Delta$ F1 | Recall | Precision | AUC-ROC |")
        md.append("|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        md.append(f"| **None (ค่าอ้างอิง 8 epochs)** | **All 9 Features** | **9** | {ref_row} |")
        
        for item in dim1.get("leave_one_out", []):
            d_f1 = item['f1'] - ref['f1']
            md.append(f"| {item['variant']} | {len(item['features'])} feats | {item['dim']} | {item['accuracy']*100:.2f}% | {item['f1']:.4f} | {d_f1:+.4f} | {item['recall']:.4f} | {item['precision']:.4f} | {item['auc_roc']:.4f} |")
            
        plot_feature_importance(dim1.get("leave_one_out", []), ref['f1'], OUTPUT_DIR)
        md.append("\n![Feature Importance](feature_importance_drop.png)\n")
        
        # 1.2 Functional Groups
        md.append("### 1.2 Functional Group Ablation: การตัดทอนตามกลุ่มกายภาพ\n")
        md.append("| กลุ่มตัวแปร (Functional Group) | มิติ | Accuracy | F1 (Fight) | $\\Delta$ F1 | Recall | Precision | AUC-ROC | บทสรุปทางวิชาการ |")
        md.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|")
        for item in dim1.get("functional_groups", []):
            d_f1 = item['f1'] - ref['f1']
            md.append(f"| **{item['variant']}** | {item['dim']} | {item['accuracy']*100:.2f}% | {item['f1']:.4f} | {d_f1:+.4f} | {item['recall']:.4f} | {item['precision']:.4f} | {item['auc_roc']:.4f} | ประเมินความสัมพันธ์ของกลุ่มฟีเจอร์ |")
            
        # 1.3 Cumulative
        md.append("\n### 1.3 Cumulative Forward Addition: การเติบโตของประสิทธิภาพเมื่อเพิ่มฟีเจอร์ทีละขั้น\n")
        md.append("| ขั้นตอน (Step) | ฟีเจอร์ที่รวม | มิติ | Accuracy | F1 (Fight) | Recall | Precision | AUC-ROC |")
        md.append("|---|---|:---:|:---:|:---:|:---:|:---:|:---:|")
        for item in dim1.get("cumulative_forward", []):
            feats_str = ", ".join(item['features'])
            md.append(f"| {item['variant']} | {feats_str} | {item['dim']} | {item['accuracy']*100:.2f}% | {item['f1']:.4f} | {item['recall']:.4f} | {item['precision']:.4f} | {item['auc_roc']:.4f} |")
    
    md.append("\n---\n")
    
    # -------------------------------------------------------------
    # DIMENSION 2
    # -------------------------------------------------------------
    md.append("## 🏛️ 2. มิติที่ 2: สถาปัตยกรรมโครงข่ายประสาทเทียม (Neural Architecture Ablation)\n")
    if dim2:
        md.append("| สถาปัตยกรรม (Architecture) | พารามิเตอร์ (Params) | Accuracy | F1 (Fight) | $\\Delta$ F1 | Recall | Precision | AUC-ROC | การวิเคราะห์ |")
        md.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|")
        md.append(f"| **2-Layer BiGRU (ค่าอ้างอิง 8 epochs)** | **85,281** | {ref_row} | โครงสร้างที่ใช้ในโมเดลหลัก |")
        
        for item in dim2:
            d_f1 = item['f1'] - ref['f1']
            note = "F1 สูงกว่าค่าอ้างอิง" if d_f1 > 0 else "สถาปัตยกรรมทางเลือก"
            md.append(f"| {item['architecture']} | {item['parameters']:,} | {item['accuracy']*100:.2f}% | {item['f1']:.4f} | {d_f1:+.4f} | {item['recall']:.4f} | {item['precision']:.4f} | {item['auc_roc']:.4f} | {note} |")
            
        plot_architecture_bar(dim2, ref['f1'], OUTPUT_DIR)
        md.append("\n![Architecture Comparison](architecture_comparison.png)\n")
        
    md.append("\n---\n")
    
    # -------------------------------------------------------------
    # DIMENSION 3 & 4
    # -------------------------------------------------------------
    md.append("## ⏱️ 3. มิติที่ 3: ขนาดหน้าต่างเวลา (Temporal Window Length Ablation)\n")
    if dim3:
        md.append("| ความยาวหน้าต่าง (T) | ระยะเวลาจริง (@30fps) | Accuracy | F1 (Fight) | Recall | Precision | AUC-ROC |")
        md.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        for item in dim3:
            md.append(f"| **T = {item['window_length']} เฟรม** | {item['duration_seconds']:.2f} วินาที | {item['accuracy']*100:.2f}% | {item['f1']:.4f} | {item['recall']:.4f} | {item['precision']:.4f} | {item['auc_roc']:.4f} |")
            
        plot_window_length(dim3, OUTPUT_DIR)
        md.append("\n![Window Length Curve](temporal_window_curve.png)\n")
        
    md.append("\n## ⚙️ 4. มิติที่ 4: กลไกควบคุมการเรียนรู้ (Regularization & Normalization)\n")
    if dim4:
        md.append("| โครงแบบ Regularization | Accuracy | F1 (Fight) | $\\Delta$ F1 | Recall | Precision | AUC-ROC |")
        md.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|")
        md.append(f"| **BN + Dropout 0.4 (ค่าอ้างอิง 8 epochs)** | {ref_row} |")
        for item in dim4:
            d_f1 = item['f1'] - ref['f1']
            md.append(f"| {item['experiment']} | {item['accuracy']*100:.2f}% | {item['f1']:.4f} | {d_f1:+.4f} | {item['recall']:.4f} | {item['precision']:.4f} | {item['auc_roc']:.4f} |")

    md.append("\n---\n")

    # -------------------------------------------------------------
    # DIMENSION 5
    # -------------------------------------------------------------
    md.append("## 🎯 5. มิติที่ 5: การประมวลผลผลลัพธ์และการปรับเกณฑ์ (Inference Post-Processing)\n")
    if dim5:
        md.append("### 5.1 การวิเคราะห์ผลกระทบของ Decision Threshold ($\\tau$)")
        md.append("| Threshold ($\\tau$) | Accuracy | F1 (Fight) | Recall (Fight) | Precision (Fight) | จุดเด่นการใช้งาน |")
        md.append("|:---:|:---:|:---:|:---:|:---:|---|")
        for item in dim5.get("threshold_sweep", []):
            base_flag = " **(Default)**" if abs(item['threshold'] - 0.50) < 1e-4 else ""
            md.append(f"| $\\tau$ = {item['threshold']:.2f}{base_flag} | {item['accuracy']*100:.2f}% | {item['f1']:.4f} | {item['recall']:.4f} | {item['precision']:.4f} | วิเคราะห์ผลตอบสนอง |")
            
        md.append("\n![Threshold Tradeoff](threshold_tradeoff.png)\n")
        
        md.append("### 5.2 การกรองสัญญาณเวลาต่อเนื่อง (Temporal Smoothing Filters)")
        md.append("ทุกฟิลเตอร์คำนวณ **ภายในลำดับหน้าต่างของคู่บุคคลเดียวกันเท่านั้น** (ไม่ข้ามวิดีโอ/คู่) "
                  "**causal** = ใช้หน้าต่างปัจจุบันและก่อนหน้า (ใช้งานแบบเรียลไทม์ได้จริง), "
                  "**centered** = ใช้หน้าต่างถัดไปด้วย (ใช้ได้เฉพาะการวิเคราะห์ย้อนหลัง). "
                  "ตัวเลขเดิม 97.35% / F1 0.8914 มาจากการเฉลี่ยข้ามทั้งชุดทดสอบ ซึ่งปนข้อมูลต่างคู่และใช้อนาคต จึงสูงเกินจริงและถูกแทนที่แล้ว\n")
        md.append("| ฟิลเตอร์กรองสัญญาณ (Filter Strategy) | Accuracy | F1 (Fight) | Recall | Precision |")
        md.append("|---|:---:|:---:|:---:|:---:|")
        for item in dim5.get("temporal_smoothing", []):
            md.append(f"| **{item['strategy']}** | {item['accuracy']*100:.2f}% | {item['f1']:.4f} | {item['recall']:.4f} | {item['precision']:.4f} |")

    md.append("\n---\n")
    md.append("## 🏁 สรุปภาพรวมและข้อค้นพบทางวิชาการของโมเดล BEST_NOW2\n")
    md.append("1. **ฟีเจอร์ที่มีน้ำหนักสูงสุด:** ทิศทางการเคลื่อนที่ ($d_a, d_b$) สำคัญที่สุด ตัด $d_a$ ออกแล้ว F1 ลดจาก 0.7167 เหลือ 0.3138 และตัดกลุ่มทิศทางทั้งกลุ่มออกเหลือ 0.2202 "
              "ฟีเจอร์ตัวอื่นเปลี่ยน F1 ไม่เกินราว 0.1 และการตัด $v_a$ หรือ `approach_vel` ออกได้ F1 สูงขึ้นเล็กน้อยในการเทรนครั้งเดียวนี้\n")
    md.append("2. **สถาปัตยกรรม:** เมื่อเทรน 8 epochs เท่ากัน Wide BiGRU-128 (0.7887) และ BiGRU 3 ชั้น (0.7237) ได้ F1 สูงกว่า BiGRU 2 ชั้น (0.7167) "
              "แต่ Wide BiGRU ใหญ่กว่าราว 5 เท่า (421,761 เทียบกับ 85,281 พารามิเตอร์) จึงเลือก BiGRU 2 ชั้นเพราะเล็กและเร็วกว่า ไม่ใช่เพราะแม่นที่สุด "
              "Dense MLP ที่ไม่ดูลำดับเวลาได้ต่ำสุด (0.3828) ยืนยันว่าการดูลำดับเวลาจำเป็น\n")
    md.append("3. **ความยาวหน้าต่างเวลา:** หน้าต่าง 64 เฟรม (~2.13 วินาที) ได้ F1 สูงสุดในบรรดา T ที่ทดสอบ\n")

    report_content = "\n".join(md)
    with open(REPORT_MD_PATH, 'w', encoding='utf-8') as f:
        f.write(report_content)
        
    print(f"\n🎉 Master Ablation Report for BEST_NOW2 compiled successfully at: {REPORT_MD_PATH}")

if __name__ == "__main__":
    main()
