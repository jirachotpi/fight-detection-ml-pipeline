# scripts/generate_readme_charts.py
# =====================================================
# Rebuild the README charts from the saved evaluation JSON files:
#   docs/assets/benchmark_bigru_vs_bilstm.png  (final models, 86,025 test windows)
#   docs/assets/architecture_comparison.png    (8-epoch architecture ablation)
#   docs/assets/feature_importance_drop.png    (8-epoch leave-one-out feature ablation)
# Run from the repository root:  python scripts/generate_readme_charts.py
# =====================================================

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "docs/assets"
BIGRU_DIR = "reports/ablation_study_BEST_NOW2"
BILSTM_DIR = "reports/ablation_study_bilstm"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def smoothing_rows(dim5):
    rows = dim5.get("temporal_smoothing") or dim5.get("smoothing_filters") or []
    return {r["strategy"]: r for r in rows}


def plot_final_models():
    gru = load(os.path.join(BIGRU_DIR, "dim5_postprocessing.json"))
    lstm = load(os.path.join(BILSTM_DIR, "dim5_postprocessing.json"))
    g, l = smoothing_rows(gru), smoothing_rows(lstm)
    series = [
        ("2-Layer BiGRU + causal Moving Avg (W=7)", g["Moving Average causal (W=7)"], None, "#10b981"),
        ("2-Layer BiGRU (raw window score)", g["Raw Window (No Filter)"], gru["auc_roc"], "#3b82f6"),
        ("2-Layer BiLSTM (raw window score)", l["Raw Window (No Filter)"], lstm.get("auc_roc"), "#f59e0b"),
    ]
    metrics = [("accuracy", "Accuracy"), ("f1", "F1-Score (Fight)"),
               ("recall", "Recall (Fight)"), ("precision", "Precision (Fight)"), ("auc", "AUC-ROC")]

    x = np.arange(len(metrics))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (label, row, auc, color) in enumerate(series):
        vals = []
        for key, _ in metrics:
            v = auc if key == "auc" else row[key]
            vals.append(np.nan if v is None else v * 100)
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label, color=color)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}%",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontweight="bold")
    ax.set_ylim(70, 103)
    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("Final Models on 86,025 Test Windows (smoothing inside each tracked pair)",
                 fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "benchmark_bigru_vs_bilstm.png"), dpi=200)
    plt.close(fig)


NICE_NAMES = {
    "Arch_Wide_BiGRU_128": "Wide BiGRU (128 units)",
    "Arch_3Layer_BiGRU": "3-Layer BiGRU",
    "Arch_UniLSTM": "UniLSTM",
    "Arch_UniGRU": "UniGRU",
    "Arch_Narrow_BiGRU_32": "Narrow BiGRU (32 units)",
    "Arch_Transformer": "Transformer",
    "Arch_BiLSTM": "2-Layer BiLSTM",
    "Arch_1Layer_BiGRU": "1-Layer BiGRU",
    "Arch_1D_CNN": "1D-CNN",
    "Arch_Dense_MLP": "Dense MLP (no memory)",
}


def plot_architectures():
    arch = load(os.path.join(BIGRU_DIR, "dim2_architectures.json"))
    window = load(os.path.join(BIGRU_DIR, "dim3_temporal_window.json"))
    ref = next(r for r in window if r.get("window_length") == 64)

    rows = [("2-Layer BiGRU (reference)", ref["f1"], True)]
    rows += [(NICE_NAMES.get(r["architecture"], r["architecture"]), r["f1"], False) for r in arch]
    rows.sort(key=lambda r: r[1], reverse=True)

    fig, ax = plt.subplots(figsize=(13, 6))
    colors = ["#10b981" if is_ref else "#5a6678" for _, _, is_ref in rows]
    bars = ax.bar(range(len(rows)), [r[1] for r in rows], color=colors, edgecolor="#1e293b")
    for b, (_, v, _) in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.4f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1-Score (Fight Class)", fontweight="bold")
    ax.set_title("Architecture Ablation: every model retrained for 8 epochs (T = 64, 9 features)",
                 fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "architecture_comparison.png"), dpi=200)
    plt.close(fig)


def plot_feature_drop():
    """Leave-one-out runs were trained for 8 epochs, so the drop is measured against
    the 2-layer BiGRU trained for 8 epochs too (T = 64), not the fully trained model."""
    loo = load(os.path.join(BIGRU_DIR, "dim1_features.json"))["leave_one_out"]
    window = load(os.path.join(BIGRU_DIR, "dim3_temporal_window.json"))
    ref = next(r for r in window if r.get("window_length") == 64)["f1"]

    rows = sorted(((r["variant"].replace("w_o_", "w/o "), (ref - r["f1"]) * 100) for r in loo),
                  key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#e0385c" if d > 0 else "#10b981" for _, d in rows]
    bars = ax.barh([r[0] for r in rows], [r[1] for r in rows], color=colors, edgecolor="#1e293b")
    ax.axvline(0, color="#1e293b", lw=1)
    for b, (_, d) in zip(bars, rows):
        x = d + 0.6 if d >= 0 else d - 0.6
        ax.text(x, b.get_y() + b.get_height() / 2, f"{-d:+.2f}", va="center",
                ha="left" if d >= 0 else "right", fontsize=10, fontweight="bold")
    lo = min(r[1] for r in rows)
    ax.set_xlim(min(lo - 6, -6), max(r[1] for r in rows) + 8)
    ax.set_xlabel(f"F1 drop vs. 8-epoch 2-layer BiGRU reference (F1 {ref:.4f}), % points",
                  fontweight="bold")
    ax.set_title("Leave-One-Out Feature Ablation: every run trained for 8 epochs (T = 64)",
                 fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "feature_importance_drop.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    plot_final_models()
    plot_architectures()
    plot_feature_drop()
    print("Charts written to", OUT_DIR)
