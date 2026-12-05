# scripts/ablation_bilstm/step5_ablation_architectures_bilstm.py
# =====================================================
# Dimension 2: Neural Architecture & Temporal Modeling Ablation
# Centered around BiLSTM on FULL_DATA_step4_v2_olddata_NEW (86,025 test samples)
# Evaluates:
# - Cell Types & Comparative Paradigms: BiGRU, UniLSTM, UniGRU, Transformer, 1D-CNN, MLP
# - Depth Variants: 1-Layer BiLSTM, 3-Layer BiLSTM (vs 2-Layer Baseline)
# - Width Variants: Narrow (32) BiLSTM, Wide (128) BiLSTM (vs 64 Units Baseline)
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
OUTPUT_DIR = "reports/ablation_study_bilstm"
MODELS_DIR = "models/ablation_study_bilstm/architectures"

BATCH_SIZE = 512
EPOCHS = 8
LEARNING_RATE = 0.001
MAX_TRAIN_SAMPLES = 50000
MAX_VAL_SAMPLES = 15000

# -------------------------------------------------------------
# Architecture Builders
# -------------------------------------------------------------
def build_bigru(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.GRU(64, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.GRU(64, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_BiGRU")

def build_unilstm(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(64, return_sequences=True),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.LSTM(64, return_sequences=False),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_UniLSTM")

def build_unigru(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.GRU(64, return_sequences=True),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.GRU(64, return_sequences=False),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_UniGRU")

def build_transformer(input_shape=(64, 9)):
    inputs = layers.Input(shape=input_shape)
    attn = layers.MultiHeadAttention(num_heads=4, key_dim=16)(inputs, inputs)
    x = layers.Add()([inputs, attn])
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    ff = layers.Dense(64, activation='relu')(x)
    ff = layers.Dense(input_shape[-1])(ff)
    x = layers.Add()([x, ff])
    x = layers.LayerNormalization()(x)
    
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return models.Model(inputs=inputs, outputs=outputs, name="Arch_Transformer")

def build_tcn_1dcnn(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(64, kernel_size=3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.MaxPooling1D(pool_size=2),
        layers.Conv1D(64, kernel_size=3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.GlobalAveragePooling1D(),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_1D_CNN")

def build_dense_mlp(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_Dense_MLP")

# BiLSTM Depth Variations
def build_1layer_bilstm(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_1Layer_BiLSTM")

def build_3layer_bilstm(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_3Layer_BiLSTM")

# BiLSTM Width Variations
def build_narrow_bilstm(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.LSTM(32, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.LSTM(32, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_Narrow_BiLSTM_32")

def build_wide_bilstm(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.LSTM(128, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_Wide_BiLSTM_128")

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

def train_and_eval_architecture(name, model, X_tr, y_tr, X_v, y_v, X_te, y_te):
    print(f"\n---> [{datetime.now().strftime('%H:%M:%S')}] Architecture: {name} (Params: {model.count_params():,})")
    
    cb_list = [
        callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True, verbose=0),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, min_lr=1e-5, verbose=0)
    ]
    
    model.compile(optimizer=optimizers.Adam(LEARNING_RATE), loss='binary_crossentropy', metrics=['accuracy'])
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
        "architecture": name,
        "parameters": int(model.count_params()),
        "accuracy": float(acc),
        "f1": float(f1),
        "recall": float(rec),
        "precision": float(prec),
        "auc_roc": float(auc)
    }
    print(f"     ✅ [Result] Acc: {acc*100:.2f}% | F1: {f1:.4f} | Recall: {rec:.4f} | Prec: {prec:.4f} | AUC: {auc:.4f}")
    return res

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    print("Loading datasets for BiLSTM Architecture Ablation Study...")
    X_train_full = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train_full = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_val_full   = np.load(os.path.join(DATA_DIR, "X_val.npy"))
    y_val_full   = np.load(os.path.join(DATA_DIR, "y_val.npy"))
    X_test       = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test       = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    
    X_train, y_train = balance_subset(X_train_full, y_train_full, MAX_TRAIN_SAMPLES)
    X_val, y_val     = balance_subset(X_val_full, y_val_full, MAX_VAL_SAMPLES)
    print(f"Train subset: {X_train.shape} | Val subset: {X_val.shape} | Full Test: {X_test.shape}")
    
    architectures = [
        ("Arch_BiGRU", build_bigru),
        ("Arch_UniLSTM", build_unilstm),
        ("Arch_UniGRU", build_unigru),
        ("Arch_Transformer", build_transformer),
        ("Arch_1D_CNN", build_tcn_1dcnn),
        ("Arch_Dense_MLP", build_dense_mlp),
        ("Arch_1Layer_BiLSTM", build_1layer_bilstm),
        ("Arch_3Layer_BiLSTM", build_3layer_bilstm),
        ("Arch_Narrow_BiLSTM_32", build_narrow_bilstm),
        ("Arch_Wide_BiLSTM_128", build_wide_bilstm)
    ]
    
    results = []
    print("\n" + "=" * 65)
    print(" 🏛️ DIMENSION 2: ARCHITECTURE ABLATION (Centered on BiLSTM - 86K Data)")
    print("=" * 65)
    
    for name, builder_func in architectures:
        model = builder_func(input_shape=(64, 9))
        r = train_and_eval_architecture(name, model, X_train, y_train, X_val, y_val, X_test, y_test)
        results.append(r)
        
    json_path = os.path.join(OUTPUT_DIR, "dim2_architectures.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Dimension 2 BiLSTM Architecture Ablation Completed! Saved to: {json_path}")

if __name__ == "__main__":
    main()
