# scripts/ablation/run_all_ablations.py
# =====================================================
# Master Runner for Comprehensive 5-Axis Ablation Study
# Sequentially executes:
# 1. Dimension 1: Feature Component Ablation
# 2. Dimension 2: Neural Architecture Ablation
# 3. Dimension 3 & 4: Temporal Windowing & Regularization
# 4. Master Report Compilation & Plotting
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
    print(" 🔬 MASTER ABLATION STUDY RUNNER (5-DIMENSIONAL SYSTEM EVALUATION)")
    print(f" Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    total_start = time.time()
    
    # 1. Dimension 1: Features
    run_step("DIMENSION 1: Feature Component Ablation", "scripts/ablation/step5_ablation_features.py")
    
    # 2. Dimension 2: Architectures
    run_step("DIMENSION 2: Neural Architecture Ablation", "scripts/ablation/step5_ablation_architectures.py")
    
    # 3. Dimension 3 & 4: Windowing & Regularization
    run_step("DIMENSIONS 3 & 4: Temporal Windowing & Regularization", "scripts/ablation/step5_ablation_temporal_regularization.py")
    
    # 4. Master Report Compilation
    run_step("MASTER REPORT: Compilation & Plotting", "scripts/ablation/generate_master_ablation_report.py")
    
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 70)
    print(f" 🎉 ALL ABLATION STUDY EXPERIMENTS FULLY COMPLETED!")
    print(f" Total Duration: {total_elapsed/60.0:.2f} minutes")
    print(" Report: reports/master_ablation_study/ablation_master_report.md")
    print("=" * 70)

if __name__ == "__main__":
    main()
