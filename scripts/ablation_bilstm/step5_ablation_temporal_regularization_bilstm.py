# scripts/ablation_bilstm/step5_ablation_temporal_regularization_bilstm.py
# =====================================================
# Dimension 3 & 4: Temporal Windowing and Regularization Ablation
# for BEST_NOW2_BiLSTM on FULL_DATA_step4_v2_olddata_NEW (86,025 test samples)
# 1. Temporal Window Length: T in [8, 16, 32, 48, 64]
# 2. Regularization: Without BatchNorm, Dropout sweep (0.0, 0.2, 0.6)
# =====================================================

import os
import sys
import json
import numpy as np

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
OUTPUT_DIR = "reports/ablation_study_bilstm"

BATCH_SIZE = 512
EPOCHS = 8
LEARNING_RATE = 0.001
MAX_TRAIN_SAMPLES = 50000
MAX_VAL_SAMPLES = 15000

def train_and_eval(name, model, X_tr, y_tr, X_v, y_v, X_te, y_te):
    cb_list = [
        callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True, verbose=0),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, min_lr=1e-5, verbose=0)
    ]
    model.fit(
        X_tr, y_tr,
        validation_data=(X_v, y_v),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cb_list,
        verbose=1
    )
    y_prob = model.predict(X_te, batch_size=1024, verbose=0).flatten()
    y_pred = (y_prob >= 0.50).astype(int)
    
    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, pos_label=1)
    rec = recall_score(y_te, y_pred, pos_label=1)
    prec = precision_score(y_te, y_pred, pos_label=1, zero_division=0)
    auc = roc_auc_score(y_te, y_prob)
    
    res = {
        "experiment": name,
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
    
    print("Loading Full Dataset for BiLSTM Windowing & Regularization Ablation...")
    X_train_full = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train_full = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_val_full   = np.load(os.path.join(DATA_DIR, "X_val.npy"))
    y_val_full   = np.load(os.path.join(DATA_DIR, "y_val.npy"))
    X_test       = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test       = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    
    X_train, y_train = balance_subset(X_train_full, y_train_full, MAX_TRAIN_SAMPLES)
    X_val, y_val     = balance_subset(X_val_full, y_val_full, MAX_VAL_SAMPLES)
    print(f"Train subset: {X_train.shape} | Val subset: {X_val.shape} | Full Test: {X_test.shape}")
    
    # -------------------------------------------------------------
    # Dimension 3: Temporal Window Length (BiLSTM)
    # -------------------------------------------------------------
    print("\n" + "=" * 65)
    print(" ⏱️ DIMENSION 3: TEMPORAL WINDOW LENGTH ABLATION (BiLSTM - 86K Data)")
    print("=" * 65)
    
    window_lengths = [8, 16, 32, 48, 64]
    dim3_results = []
    
    for T in window_lengths:
        print(f"\n---> Testing Window Length T = {T} frames ({T/30.0:.2f} seconds)")
        X_tr_T = X_train[:, -T:, :]
        X_v_T  = X_val[:, -T:, :]
        X_te_T = X_test[:, -T:, :]
        
        m = models.Sequential([
            layers.Input(shape=(T, 9)),
            layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        m.compile(optimizer=optimizers.Adam(LEARNING_RATE), loss='binary_crossentropy', metrics=['accuracy'])
        
        res = train_and_eval(f"Window_T_{T}", m, X_tr_T, y_train, X_v_T, y_val, X_te_T, y_test)
        res["window_length"] = T
        res["duration_seconds"] = float(T / 30.0)
        dim3_results.append(res)
        
    with open(os.path.join(OUTPUT_DIR, "dim3_temporal_window.json"), 'w', encoding='utf-8') as f:
        json.dump(dim3_results, f, indent=2)
        
    # -------------------------------------------------------------
    # Dimension 4: Regularization Ablation (BiLSTM)
    # -------------------------------------------------------------
    print("\n" + "=" * 65)
    print(" ⚙️ DIMENSION 4: REGULARIZATION & MECHANISMS ABLATION (BiLSTM - 86K Data)")
    print("=" * 65)
    dim4_results = []
    
    # 4.1 Without BatchNorm
    print("\n---> Testing: Without Batch Normalization")
    m_no_bn = models.Sequential([
        layers.Input(shape=(64, 9)),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    m_no_bn.compile(optimizer=optimizers.Adam(LEARNING_RATE), loss='binary_crossentropy', metrics=['accuracy'])
    res_no_bn = train_and_eval("w_o_BatchNorm", m_no_bn, X_train, y_train, X_val, y_val, X_test, y_test)
    dim4_results.append(res_no_bn)
    
    # 4.2 Dropout Sensitivity: 0.0, 0.2, 0.6
    for drop in [0.0, 0.2, 0.6]:
        print(f"\n---> Testing: Dropout Rate = {drop}")
        m_drop = models.Sequential([
            layers.Input(shape=(64, 9)),
            layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
            layers.BatchNormalization(),
            layers.Dropout(drop),
            layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
            layers.BatchNormalization(),
            layers.Dropout(drop),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        m_drop.compile(optimizer=optimizers.Adam(LEARNING_RATE), loss='binary_crossentropy', metrics=['accuracy'])
        res_drop = train_and_eval(f"Dropout_{drop}", m_drop, X_train, y_train, X_val, y_val, X_test, y_test)
        dim4_results.append(res_drop)
        
    with open(os.path.join(OUTPUT_DIR, "dim4_regularization.json"), 'w', encoding='utf-8') as f:
        json.dump(dim4_results, f, indent=2)
        
    print(f"\n✅ Dimensions 3 & 4 BiLSTM Ablations Completed! Saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
