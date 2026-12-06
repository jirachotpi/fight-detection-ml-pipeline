# scripts/kwanloo_reproduction/run_reproduction_pipeline.py
# ==============================================================================
# Master Pipeline for Kwan-Loo et al. (IEEE Access 2022) Reproduction Study
# ==============================================================================

import os
import sys
import time
import subprocess

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

EXTRACTION_FILE = "data/processed/kranok_kwanloo_extracted/kranok_per_frame_angles.pkl"

def run_cmd(cmd, desc):
    print("\n" + "=" * 75)
    print(f" 🚀 {desc}")
    print(f" Command: {cmd}")
    print("=" * 75)
    t0 = time.time()
    ret = subprocess.run(cmd, shell=True)
    duration = time.time() - t0
    if ret.returncode != 0:
        print(f"❌ Failed with code {ret.returncode} after {duration:.2f}s")
        sys.exit(ret.returncode)
    print(f"✅ {desc} Completed in {duration:.2f}s ({duration/60:.2f} mins)")

def main():
    print("=" * 75)
    print(" 🥋 MASTER REPRODUCTION PIPELINE: Kwan-Loo et al. (IEEE Access, 2022)")
    print(" Dataset: Kranok-NV (3,683 videos) | Method: 13 Joint Angles + 10-Fold CV")
    print("=" * 75)
    
    # Check if extraction completed
    if not os.path.exists(EXTRACTION_FILE):
        run_cmd("python scripts/kwanloo_reproduction/step1_extract_kranok_features.py", "Step 1: Kranok-NV Feature Extraction")
    else:
        print(f"✅ Extraction already completed: {EXTRACTION_FILE}")
        
    # Run Step 2: 10-Fold Training and Evaluation
    run_cmd("python scripts/kwanloo_reproduction/step2_train_eval_kwanloo_10fold.py", "Step 2: 10-Fold Cross-Validation Training & Evaluation")
    
    # Run Step 3: Synthesis Report & Plots
    run_cmd("python scripts/kwanloo_reproduction/step3_generate_reproduction_report.py", "Step 3: Synthesis Report & Plot Generation")
    
    print("\n" + "=" * 75)
    print(" 🎉 ALL REPRODUCTION EXPERIMENTS FULLY COMPLETED!")
    print(" Report: reports/kwanloo_reproduction/reproduction_benchmark_report.md")
    print(" Chart : reports/kwanloo_reproduction/kwanloo_reproduction_comparison.png")
    print("=" * 75)

if __name__ == "__main__":
    main()
