# scripts/ablation/step5_ablation_architectures.py
# =====================================================
# Dimension 2: Neural Architecture & Temporal Modeling Ablation
# Evaluates cell types, depths, widths, and architecture families
# on the full 9 Physics Features dataset.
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

DATA_DIR = "data/processed/datasets_final/best_new"
OUTPUT_DIR = "reports/master_ablation_study"
MODELS_DIR = "models/ablation_study/architectures"

BATCH_SIZE = 512
EPOCHS = 8
LEARNING_RATE = 0.001
MAX_TRAIN_SAMPLES = 50000
MAX_VAL_SAMPLES = 15000

# -------------------------------------------------------------
# Architecture Builders
# -------------------------------------------------------------
def build_bilstm(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_BiLSTM")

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

def build_transformer(input_shape=(64, 9)):
    inputs = layers.Input(shape=input_shape)
    attn = layers.MultiHeadAttention(num_heads=4, key_dim=16)(inputs, inputs)
    x = layers.Add()([inputs, attn])
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    # Feedforward block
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
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        layers.Conv1D(64, kernel_size=3, padding='same', activation='relu'),
        layers.BatchNormalization(),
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
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_Dense_MLP")

def build_1layer_bigru(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.GRU(64, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_1Layer_BiGRU")

def build_3layer_bigru(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.GRU(64, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.GRU(64, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.GRU(32, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_3Layer_BiGRU")

def build_narrow_bigru_32(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.GRU(32, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.GRU(32, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_Narrow_BiGRU_32")

def build_wide_bigru_128(input_shape=(64, 9)):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.GRU(128, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.GRU(128, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="Arch_Wide_BiGRU_128")

def train_and_eval_arch(arch_name, builder_fn, X_tr, y_tr, X_v, y_v, X_te, y_te):
    print(f"\n---> Training Architecture: {arch_name}")
    model = builder_fn()
    model.compile(optimizer=optimizers.Adam(LEARNING_RATE), loss='binary_crossentropy', metrics=['accuracy'])
    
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
    
    y_prob = model.predict(X_te, batch_size=512, verbose=0).flatten()
    y_pred = (y_prob >= 0.50).astype(int)
    
    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, pos_label=1)
    rec = recall_score(y_te, y_pred, pos_label=1)
    prec = precision_score(y_te, y_pred, pos_label=1, zero_division=0)
    auc = roc_auc_score(y_te, y_prob)
    
    params = int(model.count_params())
    
    res = {
        "architecture": arch_name,
        "parameters": params,
        "accuracy": float(acc),
        "f1": float(f1),
        "recall": float(rec),
        "precision": float(prec),
        "auc_roc": float(auc)
    }
    
    print(f"     [Result] Params: {params:,} | Acc: {acc*100:.2f}% | F1: {f1:.4f} | Recall: {rec:.4f} | Prec: {prec:.4f} | AUC: {auc:.4f}")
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
    
    print("Loading Full 9 Physics Features Dataset for Architecture Ablation...")
    X_train_full = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train_full = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_val_full   = np.load(os.path.join(DATA_DIR, "X_val.npy"))
    y_val_full   = np.load(os.path.join(DATA_DIR, "y_val.npy"))
    X_test       = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test       = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    
    X_train, y_train = balance_subset(X_train_full, y_train_full, MAX_TRAIN_SAMPLES)
    X_val, y_val     = balance_subset(X_val_full, y_val_full, MAX_VAL_SAMPLES)
    print(f"Train subset: {X_train.shape} | Val subset: {X_val.shape} | Full Test: {X_test.shape}")
    
    arch_experiments = [
        ("BiLSTM",               build_bilstm),
        ("UniGRU_Forward",       build_unigru),
        ("UniLSTM_Forward",      build_unilstm),
        ("Transformer_Attention",build_transformer),
        ("1D_CNN_Temporal",      build_tcn_1dcnn),
        ("Dense_MLP_Static",     build_dense_mlp),
        ("1_Layer_BiGRU",        build_1layer_bigru),
        ("3_Layer_BiGRU",        build_3layer_bigru),
        ("Narrow_BiGRU_32",      build_narrow_bigru_32),
        ("Wide_BiGRU_128",       build_wide_bigru_128)
    ]
    
    json_path = os.path.join(OUTPUT_DIR, "dim2_architectures.json")
    results = []
    for name, fn in arch_experiments:
        res = train_and_eval_arch(name, fn, X_train, y_train, X_val, y_val, X_test, y_test)
        results.append(res)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
    print(f"\n✅ All Dimension 2 Architecture Ablations Completed! Saved to {json_path}")

if __name__ == "__main__":
    main()
