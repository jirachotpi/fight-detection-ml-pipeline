# scripts/ablation_bilstm/step6_ablation_postprocessing_bilstm.py
# =====================================================
# Dimension 5: Inference Post-Processing & Thresholding Ablation
# Evaluates decision threshold sweep and temporal smoothing filters
# on BEST_NOW2_BiLSTM baseline model across 86,025 test samples.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pair_smoothing import track_ids, smooth_within_tracks, consecutive_k_within_tracks

MODEL_PATH = "models/fight_detection_final_BiLSTM_BEST_NOW2.keras"
DATA_DIR = "data/processed/datasets_final/FULL_DATA_step4_v2_olddata_NEW"
OUTPUT_DIR = "reports/ablation_study_bilstm"

def evaluate_threshold_sweep(y_true, y_prob):
    thresholds = [0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80]
    results = []

    print("\n" + "=" * 65)
    print(" 🎯 DIMENSION 5.1: DECISION THRESHOLD SWEEP (BiLSTM - 86K Data)")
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

def evaluate_temporal_smoothing(y_true, y_prob, X_test):
    # Smoothing is done inside each pair track only (see scripts/pair_smoothing.py).
    # The old version smoothed the whole flattened test set, which mixed
    # different videos/pairs and used future windows, so it overstated the gain.
    ids = track_ids(X_test, stride=32)
    print()
    print("=" * 75)
    print(f" 🌊 DIMENSION 5.2: TEMPORAL SMOOTHING INSIDE EACH PAIR TRACK ({ids.max() + 1:,} tracks)")
    print("=" * 75)
    print(f"{'Filter Strategy':<35} | {'Accuracy':<10} | {'F1 (Fight)':<12} | {'Recall':<10} | {'Precision':<10}")
    print("-" * 75)

    smoothing_results = []

    def add(name, y_pred, mode):
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, pos_label=1)
        rec = recall_score(y_true, y_pred, pos_label=1)
        prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        smoothing_results.append({
            "strategy": name,
            "mode": mode,
            "accuracy": float(acc),
            "f1": float(f1),
            "recall": float(rec),
            "precision": float(prec)
        })
        print(f"{name:<35} | {acc*100:<9.2f}% | {f1:<12.4f} | {rec:<10.4f} | {prec:<10.4f}")

    # 1. Raw threshold 0.50
    add("Raw Window (No Filter)", (y_prob >= 0.50).astype(int), "raw")

    # 2. Moving average W = 3, 5, 7
    #    causal  = current + previous windows only (usable in real time)
    #    centered = also uses later windows of the same track (offline only)
    for w in [3, 5, 7]:
        p = smooth_within_tracks(y_prob, ids, w, causal=True)
        add(f"Moving Average causal (W={w})", (p >= 0.50).astype(int), "causal")
    for w in [3, 5, 7]:
        p = smooth_within_tracks(y_prob, ids, w, causal=False)
        add(f"Moving Average centered (W={w})", (p >= 0.50).astype(int), "centered")

    # 3. Consecutive-K alerts (K=2, K=3), counted inside each track
    raw_bool = (y_prob >= 0.50).astype(int)
    for k in [2, 3]:
        add(f"Consecutive-K (K={k})", consecutive_k_within_tracks(raw_bool, ids, k), "causal")

    return smoothing_results

def plot_threshold_tradeoff(results, save_path):
    taus = [r["threshold"] for r in results]
    f1s = [r["f1"] for r in results]
    recs = [r["recall"] for r in results]
    precs = [r["precision"] for r in results]

    plt.figure(figsize=(9, 6))
    plt.plot(taus, f1s, 'b-o', label='F1-Score', lw=2.5)
    plt.plot(taus, recs, 'g--s', label='Recall (Sensitivity)', lw=2)
    plt.plot(taus, precs, 'r-^', label='Precision', lw=2)
    plt.axvline(0.50, color='gray', linestyle=':', label='Default tau=0.50')

    plt.title('BEST_NOW2_BiLSTM: Precision-Recall-F1 Trade-off across Decision Thresholds (tau)')
    plt.xlabel('Decision Threshold (tau)')
    plt.ylabel('Score')
    plt.xticks(taus)
    plt.ylim(0.4, 1.0)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower left')

    plt.tight_layout()
    chart_path = os.path.join(save_path, "threshold_tradeoff.png")
    plt.savefig(chart_path, dpi=200)
    plt.close()
    print(f"   -> Saved: {chart_path}")

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading test dataset from FULL_DATA_step4_v2_olddata_NEW...")
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

    print(f"Loading trained BiLSTM baseline model from: {MODEL_PATH} ...")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}! Please train BiLSTM model first.")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Generating predictions on 86,025 test samples...")
    y_prob = model.predict(X_test, batch_size=1024, verbose=1).flatten()

    # Dimension 5.1: Threshold sweep
    threshold_results = evaluate_threshold_sweep(y_test, y_prob)
    plot_threshold_tradeoff(threshold_results, OUTPUT_DIR)

    # Dimension 5.2: Temporal Smoothing
    smoothing_results = evaluate_temporal_smoothing(y_test, y_prob, X_test)

    auc = roc_auc_score(y_test, y_prob)
    print(f"Test Set AUC-ROC: {auc:.4f}")

    output_data = {
        "auc_roc": float(auc),
        "threshold_sweep": threshold_results,
        "smoothing_filters": smoothing_results
    }

    json_path = os.path.join(OUTPUT_DIR, "dim5_postprocessing.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n✅ Dimension 5 BiLSTM Post-Processing Ablation Completed! Saved to: {json_path}")

if __name__ == "__main__":
    main()
