# scripts/train_bilstm_best_now2.py
# =====================================================
# Train BEST_NOW2 BiLSTM Baseline Model
# Architecture: 2-Layer BiLSTM(64) + BatchNorm + Dropout(0.4) + Dense(32) + Dense(1, sigmoid)
# Dataset: FULL_DATA_step4_v2_olddata_NEW (86,025 test samples, 9 physics features, T=64)
# =====================================================

import os
import sys
import shutil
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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score, roc_curve, roc_auc_score

DATA_DIR = "data/processed/datasets_final/FULL_DATA_step4_v2_olddata_NEW"
OUTPUT_DIR = "reports/Final_BiLSTM_BEST_NOW2"
MODELS_DIR = "models"
MODEL_FILENAME = "fight_detection_final_BiLSTM_BEST_NOW2.keras"
DASHBOARD_MODELS_DIR = "../fight_detection_dashboard/ai_engine/models"

BATCH_SIZE = 256
EPOCHS = 25
LEARNING_RATE = 0.001

def plot_training_history(history, save_path):
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, 'b-', label='Training Accuracy', lw=2)
    plt.plot(epochs_range, val_acc, 'r--', label='Validation Accuracy', lw=2)
    plt.title('Training & Validation Accuracy (BiLSTM BEST_NOW2)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, 'b-', label='Training Loss', lw=2)
    plt.plot(epochs_range, val_loss, 'r--', label='Validation Loss', lw=2)
    plt.title('Training & Validation Loss (BiLSTM BEST_NOW2)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    hist_file = os.path.join(save_path, 'training_history.png')
    plt.savefig(hist_file, dpi=200)
    plt.close()
    print(f"   -> Saved: {hist_file}")

def plot_roc_curve(y_true, y_pred_prob, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    auc_val = roc_auc_score(y_true, y_pred_prob)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2.5, label=f'BiLSTM BEST_NOW2 (AUC = {auc_val:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random Chance')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Recall / Sensitivity)')
    plt.title('ROC Curve - BiLSTM BEST_NOW2 (86,025 Test Samples)')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--', alpha=0.5)

    roc_file = os.path.join(save_path, 'roc_curve.png')
    plt.savefig(roc_file, dpi=200)
    plt.close()
    print(f"   -> Saved: {roc_file} (AUC: {auc_val:.4f})")
    return auc_val

def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Fight'],
                yticklabels=['Normal', 'Fight'])
    plt.xlabel('Predicted Label')
    plt.ylabel('Ground Truth Label')
    plt.title('Confusion Matrix - BiLSTM BEST_NOW2 (86,025 Test Samples)')
    
    cm_file = os.path.join(save_path, 'confusion_matrix.png')
    plt.savefig(cm_file, dpi=200)
    plt.close()
    print(f"   -> Saved: {cm_file}")

def save_evaluation_report(y_true, y_pred, y_prob, auc_val, save_path):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, pos_label=1)
    rec = recall_score(y_true, y_pred, pos_label=1)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    report_str = classification_report(y_true, y_pred, target_names=['Normal', 'Fight'], digits=4)

    content = f"""=====================================================
 BEST_NOW2 BiLSTM EVALUATION REPORT 🛡️
=====================================================
Model Architecture: 2-Layer BiLSTM(64) + BatchNorm + Dropout(0.4)
Feature Configuration: 9 Physics Interaction Features (T=64)
Evaluation Dataset: FULL_DATA_step4_v2_olddata_NEW (86,025 Test Samples)
Generated At: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
=====================================================

[Summary Metrics]
Accuracy  : {acc*100:.2f}% ({acc:.4f})
F1-Score  : {f1:.4f}
Recall    : {rec:.4f} ({rec*100:.2f}%)
Precision : {prec:.4f} ({prec*100:.2f}%)
AUC-ROC   : {auc_val:.4f}

[Comparison with BiGRU Baseline (BEST_NOW2)]
Metric          BiGRU Baseline      BiLSTM Baseline     Delta
-------------------------------------------------------------
Accuracy        95.88%              {acc*100:.2f}%              {(acc - 0.9588)*100:+.2f}%
F1-Score        0.8337              {f1:.4f}              {f1 - 0.8337:+.4f}
Recall          0.8400              {rec:.4f}              {rec - 0.8400:+.4f}
Precision       0.8300              {prec:.4f}              {prec - 0.8300:+.4f}
AUC-ROC         0.9805              {auc_val:.4f}              {auc_val - 0.9805:+.4f}

[Full Classification Report]
{report_str}
=====================================================
"""
    rep_file = os.path.join(save_path, 'evaluation_report.txt')
    with open(rep_file, 'w', encoding='utf-8') as f:
        f.write(content)
    print("\n" + content)
    return {
        "accuracy": float(acc),
        "f1": float(f1),
        "recall": float(rec),
        "precision": float(prec),
        "auc_roc": float(auc_val)
    }

def build_bilstm_best_now2(input_shape=(64, 9)):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="BEST_NOW2_BiLSTM")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def main():
    print("=" * 70)
    print(" 🚀 TRAINING BEST_NOW2 BiLSTM MODEL (9 Physics Features, T=64)")
    print(f" Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # 1. Load Data
    print(f"Loading data from: {DATA_DIR} ...")
    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
    y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

    print(f"Data Loaded: Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}")

    # 2. Build Model
    model = build_bilstm_best_now2(input_shape=(X_train.shape[1], X_train.shape[2]))
    model.summary()

    # 3. Train
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model_save_path = os.path.join(MODELS_DIR, MODEL_FILENAME)

    callbacks_list = [
        callbacks.ModelCheckpoint(model_save_path, save_best_only=True, monitor='val_loss', verbose=1),
        callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-5, verbose=1)
    ]

    print("\nStarting Training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks_list,
        verbose=1
    )

    # 4. Evaluate on Full Test Set (86,025 samples)
    print("\n" + "=" * 70)
    print(" 📊 EVALUATING ON FULL 86,025 TEST SAMPLES ...")
    print("=" * 70)
    y_prob = model.predict(X_test, batch_size=1024, verbose=1).flatten()
    y_pred = (y_prob >= 0.50).astype(int)

    # 5. Reports & Plots
    plot_training_history(history, OUTPUT_DIR)
    auc_val = plot_roc_curve(y_test, y_prob, OUTPUT_DIR)
    plot_confusion_matrix(y_test, y_pred, OUTPUT_DIR)
    metrics = save_evaluation_report(y_test, y_pred, y_prob, auc_val, OUTPUT_DIR)

    # Copy to dashboard ai_engine/models if directory exists
    if os.path.exists(DASHBOARD_MODELS_DIR):
        dst = os.path.join(DASHBOARD_MODELS_DIR, MODEL_FILENAME)
        shutil.copyfile(model_save_path, dst)
        print(f"📦 Model synced to Dashboard directory: {dst}")

    print("\n" + "=" * 70)
    print(" ✅ BEST_NOW2 BiLSTM TRAINING & EVALUATION COMPLETED!")
    print(f" Model saved to: {model_save_path}")
    print(f" Report saved to: {OUTPUT_DIR}")
    print("=" * 70)

if __name__ == "__main__":
    main()
