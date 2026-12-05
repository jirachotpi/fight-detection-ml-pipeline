# scripts/ablation_best_now2/run_all_ablations.py
# =====================================================
# Master Runner for Comprehensive 5-Axis Ablation Study (BEST_NOW2)
# Dataset: FULL_DATA_step4_v2_olddata_NEW (86,025 test samples)
# Sequentially executes:
# 1. Dimension 1: Feature Component Ablation
# 2. Dimension 2: Neural Architecture Ablation
# 3. Dimension 3 & 4: Temporal Windowing & Regularization
# 4. Dimension 5: Inference Post-Processing & Threshold Sweep
# 5. Master Report Compilation & Plotting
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
    print("\n" + "=" * 70)
    print(f" 🚀 STARTING: {step_name} [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")
    print(f" Script: {script_path}")
    print("=" * 70)
    
    t0 = time.time()
    ret = subprocess.run([sys.executable, script_path], check=False)
    elapsed = time.time() - t0
    
    if ret.returncode == 0:
        print(f"✅ {step_name} COMPLETED in {elapsed/60.0:.2f} minutes!")
    else:
        print(f"❌ {step_name} FAILED with exit code {ret.returncode} (Elapsed: {elapsed/60.0:.2f} min)")
    return ret.returncode

def main():
    print("=" * 70)
    print(" 🔬 MASTER ABLATION STUDY RUNNER FOR BEST_NOW2 (86K DATASET)")
    print(f" Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    total_start = time.time()
    
    # 1. Dimension 1: Features
    code1 = run_step("DIMENSION 1: Feature Component Ablation", "scripts/ablation_best_now2/step5_ablation_features.py")
    if code1 != 0:
        print("Stopping due to failure in Dimension 1")
        return
        
    # 2. Dimension 2: Architectures
    code2 = run_step("DIMENSION 2: Neural Architecture Ablation", "scripts/ablation_best_now2/step5_ablation_architectures.py")
    if code2 != 0:
        print("Stopping due to failure in Dimension 2")
        return
        
    # 3. Dimension 3 & 4: Windowing & Regularization
    code3 = run_step("DIMENSIONS 3 & 4: Temporal Windowing & Regularization", "scripts/ablation_best_now2/step5_ablation_temporal_regularization.py")
    if code3 != 0:
        print("Stopping due to failure in Dimensions 3 & 4")
        return
        
    # 4. Dimension 5: Post-Processing & Thresholding
    code5 = run_step("DIMENSION 5: Inference Post-Processing & Thresholding", "scripts/ablation_best_now2/step6_ablation_postprocessing.py")
    if code5 != 0:
        print("Stopping due to failure in Dimension 5")
        return
        
    # 5. Master Report Compilation
    code_rep = run_step("MASTER REPORT: Compilation & Plotting", "scripts/ablation_best_now2/generate_master_ablation_report.py")
    if code_rep != 0:
        print("Stopping due to failure in Report Generation")
        return
        
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 70)
    print(" 🏆 ALL 5 DIMENSIONS OF BEST_NOW2 ABLATION STUDY COMPLETED!")
    print(f" Total Execution Time: {total_elapsed/60.0:.2f} minutes")
    print(" Output Directory: reports/ablation_study_BEST_NOW2")
    print(" Report Path: reports/ablation_study_BEST_NOW2/ablation_best_now2_master_report.md")
    print("=" * 70)

if __name__ == "__main__":
    main()
