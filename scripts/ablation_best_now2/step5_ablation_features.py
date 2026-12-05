# scripts/ablation_best_now2/step5_ablation_features.py
# =====================================================
# Dimension 1: Feature Component Ablation for BEST_NOW2
# 1. Leave-One-Out (LOO) Analysis (9 variants)
# 2. Functional Group Ablation (6 variants)
# 3. Cumulative Forward Selection (5 steps)
# Dataset: FULL_DATA_step4_v2_olddata_NEW (86,025 test samples)
# =====================================================

import os
import sys
import json
import numpy as np
from datetime import datetime

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

DATA_DIR = "data/processed/datasets_final/FULL_DATA_step4_v2_olddata_NEW"
OUTPUT_DIR = "reports/ablation_study_BEST_NOW2"
MODELS_DIR = "models/ablation_study_BEST_NOW2/features"

BATCH_SIZE = 512
EPOCHS = 8
LEARNING_RATE = 0.001
MAX_TRAIN_SAMPLES = 50000  # Representative balanced subset for CPU ablation
MAX_VAL_SAMPLES = 15000

FEATURE_NAMES = [
    "v_a", "a_a", "d_a",
    "v_b", "a_b", "d_b",
    "dist", "dist_change", "approach_vel"
]

def build_bigru_model(input_dim):
    """BiGRU architecture matching BEST_NOW2 baseline"""
    model = models.Sequential([
        layers.Input(shape=(64, input_dim)),
        layers.Bidirectional(layers.GRU(64, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.GRU(64, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name=f"BiGRU_{input_dim}D")
    model.compile(optimizer=optimizers.Adam(LEARNING_RATE), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train_and_eval_variant(variant_name, feature_indices, X_tr, y_tr, X_v, y_v, X_te, y_te):
    print(f"\n---> [{datetime.now().strftime('%H:%M:%S')}] Variant: {variant_name} (Dim: {len(feature_indices)})")
    
    X_tr_sub = X_tr[:, :, feature_indices]
    X_v_sub  = X_v[:, :, feature_indices]
    X_te_sub = X_te[:, :, feature_indices]
    
    model = build_bigru_model(len(feature_indices))
    
    cb_list = [
        callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True, verbose=0),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, min_lr=1e-5, verbose=0)
    ]
    
    model.fit(
        X_tr_sub, y_tr,
        validation_data=(X_v_sub, y_v),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cb_list,
        verbose=1
    )
    
    # Evaluate on FULL Test Set (86,025 samples)
    y_prob = model.predict(X_te_sub, batch_size=1024, verbose=0).flatten()
    y_pred = (y_prob >= 0.50).astype(int)
    
    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, pos_label=1)
    rec = recall_score(y_te, y_pred, pos_label=1)
    prec = precision_score(y_te, y_pred, pos_label=1, zero_division=0)
    auc = roc_auc_score(y_te, y_prob)
    
    res = {
        "variant": variant_name,
        "features": [FEATURE_NAMES[i] for i in feature_indices],
        "dim": len(feature_indices),
        "accuracy": float(acc),
        "f1": float(f1),
        "recall": float(rec),
        "precision": float(prec),
        "auc_roc": float(auc)
    }
    
    print(f"     ✅ [Result] Acc: {acc*100:.2f}% | F1: {f1:.4f} | Recall: {rec:.4f} | Prec: {prec:.4f} | AUC: {auc:.4f}")
    return res

def balance_subset(X, y, max_samples, seed=42):
    if len(X) <= max_samples:
        return X, y
    f_idx = np.where(y == 1)[0]
    n_idx = np.where(y == 0)[0]
    half = max_samples // 2
    np.random.seed(seed)
    c_f = np.random.choice(f_idx, min(len(f_idx), half), replace=False)
    c_n = np.random.choice(n_idx, min(len(n_idx), half), replace=False)
    chosen = np.concatenate([c_f, c_n])
    np.random.shuffle(chosen)
    return X[chosen], y[chosen]

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    print("Loading Dataset from FULL_DATA_step4_v2_olddata_NEW...")
    X_train_full = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train_full = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_val_full   = np.load(os.path.join(DATA_DIR, "X_val.npy"))
    y_val_full   = np.load(os.path.join(DATA_DIR, "y_val.npy"))
    X_test       = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test       = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    
    X_train, y_train = balance_subset(X_train_full, y_train_full, MAX_TRAIN_SAMPLES)
    X_val, y_val     = balance_subset(X_val_full, y_val_full, MAX_VAL_SAMPLES)
    print(f"Training subset: {X_train.shape} | Val subset: {X_val.shape} | Full Test: {X_test.shape}")
    
    json_path = os.path.join(OUTPUT_DIR, "dim1_features.json")
    all_results = {"leave_one_out": [], "functional_groups": [], "cumulative_forward": []}
    
    # 1.1 Leave-One-Out (LOO) Experiments (9 variants)
    print("\n" + "=" * 65)
    print(" 🧪 PART 1.1: LEAVE-ONE-OUT (LOO) ABLATION (BEST_NOW2 86K Data)")
    print("=" * 65)
    for i, f_name in enumerate(FEATURE_NAMES):
        indices = [j for j in range(9) if j != i]
        res = train_and_eval_variant(f"w_o_{f_name}", indices, X_train, y_train, X_val, y_val, X_test, y_test)
        all_results["leave_one_out"].append(res)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2)
            
    # 1.2 Functional Group Ablation (6 variants)
    print("\n" + "=" * 65)
    print(" 🧪 PART 1.2: FUNCTIONAL GROUP ABLATION (BEST_NOW2 86K Data)")
    print("=" * 65)
    group_configs = [
        ("w_o_Inter_Interaction", [0, 1, 2, 3, 4, 5]),
        ("w_o_Acceleration",      [0, 2, 3, 5, 6, 7, 8]),
        ("w_o_Direction",         [0, 1, 3, 4, 6, 7, 8]),
        ("w_o_Velocity",          [1, 2, 4, 5, 6, 7, 8]),
        ("Interaction_Only",      [6, 7, 8]),
        ("Naive_Vel_Dist",        [0, 3, 6])
    ]
    for v_name, indices in group_configs:
        res = train_and_eval_variant(v_name, indices, X_train, y_train, X_val, y_val, X_test, y_test)
        all_results["functional_groups"].append(res)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2)
            
    # 1.3 Cumulative Forward Addition (5 steps)
    print("\n" + "=" * 65)
    print(" 🧪 PART 1.3: CUMULATIVE FORWARD FEATURE SELECTION (BEST_NOW2 86K Data)")
    print("=" * 65)
    forward_configs = [
        ("Step1_Dist",                 [6]),
        ("Step2_Dist_Approach",        [6, 8]),
        ("Step3_Interaction",          [6, 7, 8]),
        ("Step4_Interaction_Vel",      [0, 3, 6, 7, 8]),
        ("Step5_Interaction_Vel_Acc",  [0, 1, 3, 4, 6, 7, 8])
    ]
    for v_name, indices in forward_configs:
        res = train_and_eval_variant(v_name, indices, X_train, y_train, X_val, y_val, X_test, y_test)
        all_results["cumulative_forward"].append(res)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2)
            
    print(f"\n✅ All Dimension 1 Feature Ablations Completed! Saved to {json_path}")

if __name__ == "__main__":
    main()
