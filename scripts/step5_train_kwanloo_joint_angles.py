# scripts/step5_train_kwanloo_joint_angles.py
# =====================================================
# Model Training & Evaluation for Kwan-Loo Joint Angles Features
# Trains two models for thorough comparison:
# 1. BiGRU (Same architecture as our best_leatest model)
# 2. LSTM-DNN (Representative architecture of Kwan-Loo et al. 2022)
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
OUTPUT_DIR = "reports/benchmark_kwanloo_joint_angles"
MODELS_DIR = "models"

# Use batch size 256 for optimal CPU vectorized throughput
BATCH_SIZE = 256
EPOCHS = 20
LEARNING_RATE = 0.001
MAX_TRAIN_SAMPLES = 132260  # Exactly matches best_new train size (132,260)


# =====================================================
# 📊 Plotting & Reporting Helpers
# =====================================================
def plot_training_history(history, model_name, save_path):
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])
    epochs_range = range(len(acc))

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Train Accuracy', color='blue')
    plt.plot(epochs_range, val_acc, label='Val Accuracy', color='orange')
    plt.title(f'Accuracy - {model_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Train Loss', color='blue')
    plt.plot(epochs_range, val_loss, label='Val Loss', color='orange')
    plt.title(f'Loss - {model_name}')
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

def save_report(y_true, y_pred, y_prob, model_name, auc_val, save_path):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, pos_label=1)
    prec = precision_score(y_true, y_pred, pos_label=1)
    rec = recall_score(y_true, y_pred, pos_label=1)
    cls_rep = classification_report(y_true, y_pred, target_names=['Normal', 'Fight'], digits=4)

    content = f"""=====================================================
 MODEL BENCHMARK REPORT: Kwan-Loo Joint Angles
=====================================================
Model Architecture : {model_name}
Feature Type       : Joint Angles (16 Angles per Frame)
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
# 🏗️ Model Architectures
# =====================================================
def build_bigru(input_shape):
    """Identical to our best_leatest architecture"""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.GRU(64, return_sequences=True)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Bidirectional(layers.GRU(64, return_sequences=False)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="KwanLoo_BiGRU")
    model.compile(optimizer=optimizers.Adam(LEARNING_RATE), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_lstm_dnn(input_shape):
    """Representative architecture of Kwan-Loo et al. (2022)"""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name="KwanLoo_LSTM_DNN")
    model.compile(optimizer=optimizers.Adam(LEARNING_RATE), loss='binary_crossentropy', metrics=['accuracy'])
    return model

# =====================================================
# 🚀 Training Routine
# =====================================================
def train_and_eval(model_builder, model_name, model_save_name, X_train, y_train, X_val, y_val, X_test, y_test):
    print("\n" + "=" * 60)
    print(f" TRAINING: {model_name} on Joint Angles Features")
    print("=" * 60)

    save_dir = os.path.join(OUTPUT_DIR, model_name)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    input_shape = (X_train.shape[1], X_train.shape[2])
    model = model_builder(input_shape)
    model.summary()

    model_path = os.path.join(MODELS_DIR, f"{model_save_name}.keras")
    cb_list = [
        callbacks.ModelCheckpoint(model_path, save_best_only=True, monitor='val_loss', verbose=1),
        callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6, verbose=1)
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cb_list,
        verbose=1
    )

    print("\nEvaluating on Test Set...")
    best_model = tf.keras.models.load_model(model_path)
    y_prob = best_model.predict(X_test).flatten()
    y_pred = (y_prob > 0.5).astype(int)

    plot_training_history(history, model_name, save_dir)
    auc_val = plot_roc_curve(y_test, y_prob, model_name, save_dir)
    plot_confusion_matrix(y_test, y_pred, model_name, save_dir)
    save_report(y_test, y_pred, y_prob, model_name, auc_val, save_dir)

def main():
    print("Loading Kwan-Loo Joint Angles dataset...")
    try:
        X_train = np.load(os.path.join(INPUT_DIR, "X_train.npy"))
        y_train = np.load(os.path.join(INPUT_DIR, "y_train.npy"))
        X_val   = np.load(os.path.join(INPUT_DIR, "X_val.npy"))
        y_val   = np.load(os.path.join(INPUT_DIR, "y_val.npy"))
        X_test  = np.load(os.path.join(INPUT_DIR, "X_test.npy"))
        y_test  = np.load(os.path.join(INPUT_DIR, "y_test.npy"))
    except FileNotFoundError as e:
        print(f"❌ Error loading dataset: {e}")
        return

    print(f"Original Train Shape: {X_train.shape} | Val Shape: {X_val.shape} | Test Shape: {X_test.shape}")

    # Subsample Train to 132,260 (exact match to best_new)
    if len(X_train) > MAX_TRAIN_SAMPLES:
        print(f"Subsampling train set to {MAX_TRAIN_SAMPLES:,} samples (balanced 50:50) to match best_new scale...")
        f_idx = np.where(y_train == 1)[0]
        n_idx = np.where(y_train == 0)[0]
        half = MAX_TRAIN_SAMPLES // 2
        np.random.seed(42)
        chosen_f = np.random.choice(f_idx, half, replace=False)
        chosen_n = np.random.choice(n_idx, half, replace=False)
        chosen_idx = np.concatenate([chosen_f, chosen_n])
        np.random.shuffle(chosen_idx)
        X_train = X_train[chosen_idx]
        y_train = y_train[chosen_idx]
        print(f"Scaled Train Shape: {X_train.shape} (Fight={half:,}, Normal={half:,})")


    # Model 1: BiGRU with Joint Angles (Identical model architecture to compare feature representation)
    train_and_eval(
        model_builder=build_bigru,
        model_name="BiGRU",
        model_save_name="fight_detection_kwanloo_joint_angles_BiGRU",
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test
    )

    # Model 2: LSTM-DNN with Joint Angles (Representative architecture of Kwan-Loo et al.)
    train_and_eval(
        model_builder=build_lstm_dnn,
        model_name="LSTM_DNN",
        model_save_name="fight_detection_kwanloo_joint_angles_LSTM_DNN",
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test
    )

    print("\n✅ All Kwan-Loo Joint Angles benchmark trainings completed!")

if __name__ == "__main__":
    main()
