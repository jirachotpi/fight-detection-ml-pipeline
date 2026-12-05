# scripts/step5_train_kwanloo_frame_level_dense_dnn.py
# =====================================================
# Frame-Level Dense DNN Training for Kwan-Loo Joint Angles Features
# Input: 16 Joint Angles per single frame (Shape: [16])
# Exactly follows Kwan-Loo et al. (IEEE Access 2022):
# Input (16) -> Dense(128) -> Dense(64) -> Dense(32) -> Dense(1)
# =====================================================

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_curve, roc_auc_score, precision_score, recall_score

# =====================================================
# ⚙️ Configuration
# =====================================================
INPUT_DIR = "data/processed/datasets_final/kwanloo_joint_angles"
OUTPUT_DIR = "reports/benchmark_kwanloo_joint_angles/Frame_Dense_DNN"
MODELS_DIR = "models"

BATCH_SIZE = 1024
EPOCHS = 20
LEARNING_RATE = 0.001
MAX_FRAME_SAMPLES = 1000000  # 1,000,000 balanced frames for training

# =====================================================
# 📊 Plotting & Reporting Helpers
# =====================================================
def plot_training_history(history, save_path):
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])
    epochs_range = range(len(acc))

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Train Accuracy', color='blue')
    plt.plot(epochs_range, val_acc, label='Val Accuracy', color='orange')
    plt.title('Accuracy - Frame-Level Dense DNN')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Train Loss', color='blue')
    plt.plot(epochs_range, val_loss, label='Val Loss', color='orange')
    plt.title('Loss - Frame-Level Dense DNN')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_history.png'))
    plt.close()

def plot_roc_curve(y_true, y_prob, model_name, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc_val:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'roc_curve.png'))
    plt.close()
    return auc_val

def plot_confusion_matrix(y_true, y_pred, model_name, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Fight'],
                yticklabels=['Normal', 'Fight'])
    plt.xlabel('Predicted')
    plt.ylabel('Ground Truth')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'confusion_matrix.png'))
    plt.close()

def save_report(y_true, y_pred, y_prob, model_name, auc_val, save_path, extra_info=""):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, pos_label=1)
    prec = precision_score(y_true, y_pred, pos_label=1)
    rec = recall_score(y_true, y_pred, pos_label=1)
    cls_rep = classification_report(y_true, y_pred, target_names=['Normal', 'Fight'], digits=4)

    content = f"""=====================================================
 MODEL BENCHMARK REPORT: Kwan-Loo Joint Angles
=====================================================
Model Architecture : {model_name}
Feature Type       : Frame-Level Joint Angles (16 Angles per Frame)
Evaluation Mode    : {extra_info}
Date               : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
=====================================================

[Summary Metrics]
Accuracy         : {acc:.4f} ({acc*100:.2f}%)
F1-Score (Fight) : {f1:.4f}
Recall (Fight)   : {rec:.4f}
Precision (Fight): {prec:.4f}
AUC-ROC          : {auc_val:.4f}

[Classification Report]
{cls_rep}
=====================================================
"""
    with open(os.path.join(save_path, 'evaluation_report.txt'), 'w', encoding='utf-8') as f:
        f.write(content)
    print(content)

# =====================================================
# 🏗️ Model Architecture: Frame-Level Pure Dense DNN
# =====================================================
def build_frame_dense_dnn():
    """
    Exact Frame-level Dense DNN of Kwan-Loo et al. (IEEE Access 2022)
    Input (16) -> Dense(128) -> Dense(64) -> Dense(32) -> Dense(1)
    """
    model = models.Sequential([
        layers.Input(shape=(16,)),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="KwanLoo_Frame_Dense_DNN")
    model.compile(optimizer=optimizers.Adam(LEARNING_RATE), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def main():
    print("Loading Kwan-Loo Joint Angles dataset...")
    try:
        X_train_seq = np.load(os.path.join(INPUT_DIR, "X_train.npy"))
        y_train_seq = np.load(os.path.join(INPUT_DIR, "y_train.npy"))
        X_val_seq   = np.load(os.path.join(INPUT_DIR, "X_val.npy"))
        y_val_seq   = np.load(os.path.join(INPUT_DIR, "y_val.npy"))
        X_test_seq  = np.load(os.path.join(INPUT_DIR, "X_test.npy"))
        y_test_seq  = np.load(os.path.join(INPUT_DIR, "y_test.npy"))
    except FileNotFoundError as e:
        print(f"❌ Error loading dataset: {e}")
        return

    print(f"Loaded Sequences - Train: {X_train_seq.shape} | Val: {X_val_seq.shape} | Test: {X_test_seq.shape}")

    # Convert to Frame-level by reshaping
    print("\nReshaping Sequences to Frame-level (Shape: [N, 16])...")
    
    # Subsample sequences before flattening to conserve RAM and balance
    np.random.seed(42)
    f_idx = np.where(y_train_seq == 1)[0]
    n_idx = np.where(y_train_seq == 0)[0]
    
    # We need MAX_FRAME_SAMPLES // 64 sequences
    n_seq_needed = (MAX_FRAME_SAMPLES // 64) // 2
    chosen_f = np.random.choice(f_idx, min(len(f_idx), n_seq_needed), replace=False)
    chosen_n = np.random.choice(n_idx, min(len(n_idx), n_seq_needed), replace=False)
    chosen_train_seq = np.concatenate([chosen_f, chosen_n])
    np.random.shuffle(chosen_train_seq)

    X_train_sub = X_train_seq[chosen_train_seq]
    y_train_sub = y_train_seq[chosen_train_seq]

    # Flatten into frames
    X_train_frames = X_train_sub.reshape(-1, 16)
    y_train_frames = np.repeat(y_train_sub, 64)

    # Validation frames
    val_sub_idx = np.random.choice(len(y_val_seq), min(len(y_val_seq), 10000), replace=False)
    X_val_frames = X_val_seq[val_sub_idx].reshape(-1, 16)
    y_val_frames = np.repeat(y_val_seq[val_sub_idx], 64)

    print(f"Train Frames: {X_train_frames.shape} | Val Frames: {X_val_frames.shape}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    model = build_frame_dense_dnn()
    model.summary()

    model_path = os.path.join(MODELS_DIR, "fight_detection_kwanloo_joint_angles_Frame_Dense_DNN.keras")
    cb_list = [
        callbacks.ModelCheckpoint(model_path, save_best_only=True, monitor='val_loss', verbose=1),
        callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6, verbose=1)
    ]

    print("\n🚀 Training Frame-Level Dense DNN...")
    history = model.fit(
        X_train_frames, y_train_frames,
        validation_data=(X_val_frames, y_val_frames),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cb_list,
        verbose=1
    )

    plot_training_history(history, OUTPUT_DIR)

    # Evaluation on Test Set:
    # 1. Predict on each frame of the Test Set sequences
    print("\nEvaluating on Test Set (162,198 windows x 64 frames = 10,380,672 frames)...")
    best_model = tf.keras.models.load_model(model_path)

    # Flatten X_test_seq
    N_test, T, F = X_test_seq.shape
    X_test_frames = X_test_seq.reshape(-1, 16)

    # Predict in chunks to be memory-safe and fast
    frame_probs = best_model.predict(X_test_frames, batch_size=4096, verbose=1).flatten()

    # Aggregate window probabilities (mean probability across the 64 frames of each window)
    window_probs = frame_probs.reshape(N_test, T).mean(axis=1)
    window_preds = (window_probs > 0.5).astype(int)

    auc_val = plot_roc_curve(y_test_seq, window_probs, "Frame-Level Dense DNN (Window Aggregated)", OUTPUT_DIR)
    plot_confusion_matrix(y_test_seq, window_preds, "Frame-Level Dense DNN (Window Aggregated)", OUTPUT_DIR)
    save_report(y_test_seq, window_preds, window_probs, "Frame_Dense_DNN", auc_val, OUTPUT_DIR, extra_info="Window-Aggregated (Mean Pooling over 64 frames)")

    print("\n✅ Frame-Level Dense DNN training & evaluation finished successfully!")

if __name__ == "__main__":
    main()
