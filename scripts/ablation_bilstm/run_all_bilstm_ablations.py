# scripts/ablation_bilstm/run_all_bilstm_ablations.py
# =====================================================
# Master Runner for Comprehensive 5-Axis Ablation Study (BiLSTM)
# Dataset: FULL_DATA_step4_v2_olddata_NEW (86,025 test samples)
# Sequentially executes:
# 1. Baseline Training & Evaluation: BEST_NOW2_BiLSTM
# 2. Dimension 1: Feature Component Ablation (LOO & Groups)
# 3. Dimension 2: Neural Architecture Ablation
# 4. Dimension 3 & 4: Temporal Windowing & Regularization
# 5. Dimension 5: Inference Post-Processing & Threshold Sweep
# 6. Master Report Compilation & Multi-Chart Plotting
# =====================================================

import os
import sys
import subprocess
import time
from datetime import datetime

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

def run_step(step_name, script_path):
    print("\n" + "=" * 75)
    print(f" 🚀 STARTING: {step_name} [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")
    print(f" Script: {script_path}")
    print("=" * 75)
    
    t0 = time.time()
    ret = subprocess.run([sys.executable, script_path], check=False)
    elapsed = time.time() - t0
    
    if ret.returncode == 0:
        print(f"✅ {step_name} COMPLETED in {elapsed/60.0:.2f} minutes!")
    else:
        print(f"❌ {step_name} FAILED with exit code {ret.returncode} (Elapsed: {elapsed/60.0:.2f} min)")
    return ret.returncode

def main():
    print("=" * 75)
    print(" 🔬 MASTER ABLATION STUDY RUNNER FOR BEST_NOW2_BiLSTM (86K DATASET)")
    print(f" Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 75)
    
    total_start = time.time()
    
    # 0. Baseline Training (Train if not already exists or to ensure fresh evaluation)
    model_path = "models/fight_detection_final_BiLSTM_BEST_NOW2.keras"
    if not os.path.exists(model_path):
        code0 = run_step("BASELINE: Training BEST_NOW2_BiLSTM Model", "scripts/train_bilstm_best_now2.py")
        if code0 != 0:
            print("Stopping due to failure in Baseline Training")
            return
    else:
        print(f"ℹ️ Found existing baseline model at {model_path}. Proceeding with ablation suite...")
        
    # 1. Dimension 1: Features
    code1 = run_step("DIMENSION 1: BiLSTM Feature Component Ablation", "scripts/ablation_bilstm/step5_ablation_features_bilstm.py")
    if code1 != 0:
        print("Stopping due to failure in Dimension 1")
        return
        
    # 2. Dimension 2: Architectures
    code2 = run_step("DIMENSION 2: BiLSTM Architecture & Modeling Ablation", "scripts/ablation_bilstm/step5_ablation_architectures_bilstm.py")
    if code2 != 0:
        print("Stopping due to failure in Dimension 2")
        return
        
    # 3. Dimension 3 & 4: Windowing & Regularization
    code3 = run_step("DIMENSIONS 3 & 4: BiLSTM Temporal Windowing & Regularization", "scripts/ablation_bilstm/step5_ablation_temporal_regularization_bilstm.py")
    if code3 != 0:
        print("Stopping due to failure in Dimensions 3 & 4")
        return
        
    # 4. Dimension 5: Post-Processing & Thresholding
    code5 = run_step("DIMENSION 5: BiLSTM Inference Post-Processing & Thresholding", "scripts/ablation_bilstm/step6_ablation_postprocessing_bilstm.py")
    if code5 != 0:
        print("Stopping due to failure in Dimension 5")
        return
        
    # 5. Master Report Compilation
    code_rep = run_step("MASTER REPORT: BiLSTM Compilation & Plotting", "scripts/ablation_bilstm/generate_master_ablation_report_bilstm.py")
    if code_rep != 0:
        print("Stopping due to failure in Report Generation")
        return
        
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 75)
    print(" 🏆 ALL 5 DIMENSIONS OF BiLSTM ABLATION STUDY COMPLETED SUCCESSFULLY!")
    print(f" Total Execution Time: {total_elapsed/60.0:.2f} minutes")
    print(" Output Directory: reports/ablation_study_bilstm")
    print(" Report Path: reports/ablation_study_bilstm/ablation_bilstm_master_report.md")
    print("=" * 75)

if __name__ == "__main__":
    main()
