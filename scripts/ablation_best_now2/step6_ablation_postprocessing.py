# scripts/ablation_best_now2/step6_ablation_postprocessing.py
# =====================================================
# Dimension 5: Inference Post-Processing & Thresholding Ablation
# Evaluates decision threshold sweep and temporal smoothing filters
# on BEST_NOW2 baseline model across 86,025 test samples.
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

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

MODEL_PATH = "models/fight_detection_final_BiGRU.keras"
DATA_DIR = "data/processed/datasets_final/FULL_DATA_step4_v2_olddata_NEW"
OUTPUT_DIR = "reports/ablation_study_BEST_NOW2"

def evaluate_threshold_sweep(y_true, y_prob):
    thresholds = [0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80]
    results = []

    print("\n" + "=" * 65)
    print(" 🎯 DIMENSION 5.1: DECISION THRESHOLD SWEEP (BEST_NOW2 86K Data)")
    print("=" * 65)
    print(f"{'Threshold (tau)':<16} | {'Accuracy':<10} | {'F1 (Fight)':<12} | {'Recall':<10} | {'Precision':<10}")
    print("-" * 65)

    for tau in thresholds:
        y_pred = (y_prob >= tau).astype(int)
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, pos_label=1)
        rec = recall_score(y_true, y_pred, pos_label=1)
        prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)

        results.append({
            "threshold": tau,
            "accuracy": float(acc),
            "f1": float(f1),
            "recall": float(rec),
            "precision": float(prec)
        })
        is_base = " (Baseline)" if tau == 0.50 else ""
        print(f"tau = {tau:<10.2f}{is_base:<5} | {acc*100:<9.2f}% | {f1:<12.4f} | {rec:<10.4f} | {prec:<10.4f}")

    return results

def evaluate_temporal_smoothing(y_true, y_prob):
    print("\n" + "=" * 65)
    print(" 🌊 DIMENSION 5.2: TEMPORAL FILTERING & SMOOTHING (BEST_NOW2 86K Data)")
    print("=" * 65)
    print(f"{'Filter Strategy':<25} | {'Accuracy':<10} | {'F1 (Fight)':<12} | {'Recall':<10} | {'Precision':<10}")
    print("-" * 65)

    smoothing_results = []
    
    # 1. Raw Threshold 0.50
    y_raw = (y_prob >= 0.50).astype(int)
    smoothing_results.append({
        "strategy": "Raw Window (No Filter)",
        "accuracy": float(accuracy_score(y_true, y_raw)),
        "f1": float(f1_score(y_true, y_raw, pos_label=1)),
        "recall": float(recall_score(y_true, y_raw, pos_label=1)),
        "precision": float(precision_score(y_true, y_raw, pos_label=1, zero_division=0))
    })

    # 2. Moving Average Windows W = 3, 5, 7
    for w in [3, 5, 7]:
        kernel = np.ones(w) / w
        prob_smooth = np.convolve(y_prob, kernel, mode='same')
        y_smooth = (prob_smooth >= 0.50).astype(int)
        
        acc = accuracy_score(y_true, y_smooth)
        f1 = f1_score(y_true, y_smooth, pos_label=1)
        rec = recall_score(y_true, y_smooth, pos_label=1)
        prec = precision_score(y_true, y_smooth, pos_label=1, zero_division=0)
        
        strat_name = f"Moving Average (W={w})"
        smoothing_results.append({
            "strategy": strat_name,
            "accuracy": float(acc),
            "f1": float(f1),
            "recall": float(rec),
            "precision": float(prec)
        })
        print(f"{strat_name:<25} | {acc*100:<9.2f}% | {f1:<12.4f} | {rec:<10.4f} | {prec:<10.4f}")

    # 3. Consecutive-K Alerts (K=2, K=3)
    for k in [2, 3]:
        raw_bool = (y_prob >= 0.50).astype(int)
        k_hit = np.zeros_like(raw_bool)
        for i in range(k - 1, len(raw_bool)):
            if np.all(raw_bool[i - k + 1:i + 1] == 1):
                k_hit[i] = 1

        acc = accuracy_score(y_true, k_hit)
        f1 = f1_score(y_true, k_hit, pos_label=1)
        rec = recall_score(y_true, k_hit, pos_label=1)
        prec = precision_score(y_true, k_hit, pos_label=1, zero_division=0)

        strat_name = f"Consecutive-K (K={k})"
        smoothing_results.append({
            "strategy": strat_name,
            "accuracy": float(acc),
            "f1": float(f1),
            "recall": float(rec),
            "precision": float(prec)
        })
        print(f"{strat_name:<25} | {acc*100:<9.2f}% | {f1:<12.4f} | {rec:<10.4f} | {prec:<10.4f}")

    return smoothing_results

def plot_pr_curves(thresh_results, save_path):
    taus = [r['threshold'] for r in thresh_results]
    f1s = [r['f1'] for r in thresh_results]
    recs = [r['recall'] for r in thresh_results]
    precs = [r['precision'] for r in thresh_results]

    plt.figure(figsize=(10, 6))
    plt.plot(taus, f1s, 'b-o', lw=2, label='F1-Score')
    plt.plot(taus, recs, 'g--s', lw=2, label='Recall (Fight)')
    plt.plot(taus, precs, 'r-.^', lw=2, label='Precision (Fight)')
    plt.axvline(0.50, color='gray', linestyle=':', label='Default tau=0.50')
    plt.title('Threshold Sensitivity Analysis (BEST_NOW2 Precision-Recall-F1 Trade-off)')
    plt.xlabel('Decision Threshold (tau)')
    plt.ylabel('Score')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'threshold_tradeoff.png'))
    plt.close()

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Loading Test Set from {DATA_DIR}...")
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    print(f"Loaded X_test: {X_test.shape} | y_test: {y_test.shape}")

    print(f"Loading Model: {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Running Inference on Test Set...")
    y_prob = model.predict(X_test, batch_size=1024, verbose=1).flatten()
    auc = roc_auc_score(y_test, y_prob)
    print(f"Test Set AUC-ROC: {auc:.4f}")

    # 5.1 Threshold sweep
    thresh_results = evaluate_threshold_sweep(y_test, y_prob)
    plot_pr_curves(thresh_results, OUTPUT_DIR)

    # 5.2 Temporal smoothing
    smooth_results = evaluate_temporal_smoothing(y_test, y_prob)

    out_json = {
        "auc_roc": float(auc),
        "threshold_sweep": thresh_results,
        "temporal_smoothing": smooth_results
    }
    with open(os.path.join(OUTPUT_DIR, "dim5_postprocessing.json"), 'w', encoding='utf-8') as f:
        json.dump(out_json, f, indent=2)

    print(f"\n✅ Dimension 5 Ablation completed! Results saved in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
