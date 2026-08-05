# scripts/step6_model_training.py
# =====================================================
# Step 6: Model Training (BiLSTM vs BiGRU)
#RUN COMMANDS:
#python scripts/step6_model_training.py --model gru
#python scripts/step6_model_training.py --model lstm
#python scripts/step6_model_training.py --model gru --units 256 --dropout 0.4 --epochs 100
# =====================================================

import os
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Bidirectional, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ลด Warning ของ TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# =====================================================
# 1. Model Architecture
# =====================================================

def create_model(input_shape, model_type='gru', units=128, dropout_rate=0.3, learning_rate=0.001):
    """
    สร้างโมเดล Deep Learning แบบ Dynamic (รองรับทั้ง LSTM และ GRU)
    """
    model = Sequential()
    
    # เลือก Layer ตามประเภทที่กำหนด
    if model_type.lower() == 'lstm':
        LayerType = LSTM
        print(f"🏗️ Building Bi-Directional LSTM Model...")
    elif model_type.lower() == 'gru':
        LayerType = GRU
        print(f"🏗️ Building Bi-Directional GRU Model...")
    else:
        raise ValueError("model_type must be 'lstm' or 'gru'")

    # Layer 1: Bi-Directional RNN
    model.add(Bidirectional(LayerType(units, return_sequences=True), input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(Dropout(dropout_rate))

    # Layer 2: Bi-Directional RNN
    model.add(Bidirectional(LayerType(units, return_sequences=False)))
    model.add(BatchNormalization())
    model.add(Dropout(dropout_rate))

    # Dense Layers (Classifier)
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation='sigmoid'))  # Binary Classification (0=Normal, 1=Fight)

    # Compile Model
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
    
    return model

# =====================================================
# 2. Visualization & Reporting
# =====================================================

def plot_history(history, output_dir, model_name):
    """กราฟ Accuracy และ Loss"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title(f'{model_name} Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss
    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title(f'{model_name} Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.savefig(f"{output_dir}/training_history.png")
    plt.close()

def plot_confusion_matrix(y_true, y_pred, output_dir):
    """Confusion Matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Fight'], 
                yticklabels=['Normal', 'Fight'])
    plt.title('Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f"{output_dir}/confusion_matrix.png")
    plt.close()

def plot_roc_curve(y_true, y_pred_proba, output_dir):
    """ROC Curve"""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig(f"{output_dir}/roc_curve.png")
    plt.close()

# =====================================================
# 3. Main Training Pipeline
# =====================================================

def main():
    # Parse Arguments
    parser = argparse.ArgumentParser(description='Train Fight Detection Model (BiLSTM/BiGRU)')
    parser.add_argument('--model', type=str, default='gru', choices=['lstm', 'gru'], 
                        help='Model architecture: "lstm" or "gru"')
    parser.add_argument('--dataset-dir', type=str, default='data/processed/datasets',
                        help='Path to loaded datasets')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--units', type=int, default=128, help='Number of units in RNN layers')
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--lr', type=float, default=0.001, help='Learning Rate')
    
    args = parser.parse_args()

    # Setup Output Directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"bi{args.model}" # bigru or bilstm
    output_dir = f"models/{model_name}_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n🚀 STARTING TRAINING PIPELINE: {model_name.upper()}")
    print("=" * 60)
    
    # 1. Load Data
    print("📂 Loading dataset...")
    try:
        X_train = np.load(f"{args.dataset_dir}/X_train.npy")
        y_train = np.load(f"{args.dataset_dir}/y_train.npy")
        X_val = np.load(f"{args.dataset_dir}/X_val.npy")
        y_val = np.load(f"{args.dataset_dir}/y_val.npy")
        X_test = np.load(f"{args.dataset_dir}/X_test.npy")
        y_test = np.load(f"{args.dataset_dir}/y_test.npy")
        print(f"   Train shape: {X_train.shape}")
        print(f"   Val shape:   {X_val.shape}")
        print(f"   Test shape:  {X_test.shape}")
    except FileNotFoundError:
        print("❌ Dataset files not found! Please run step5_dataset_construction.py first.")
        return

    # 2. Build Model
    model = create_model(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        model_type=args.model,
        units=args.units,
        dropout_rate=args.dropout,
        learning_rate=args.lr
    )
    model.summary()

    # Save Config
    config = vars(args)
    with open(f"{output_dir}/config.json", 'w') as f:
        json.dump(config, f, indent=4)

    # 3. Train
    print("\n🏋️ Training Started...")
    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True, monitor='val_accuracy', verbose=1),
        ReduceLROnPlateau(factor=0.5, patience=5, min_lr=0.00001, verbose=1),
        ModelCheckpoint(f"{output_dir}/best_model.h5", save_best_only=True, monitor='val_accuracy')
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # 4. Evaluate
    print("\n🧪 Evaluating on Test Set...")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    y_pred_proba = model.predict(X_test)
    y_pred = (y_pred_proba > 0.5).astype(int)

    # Print Report
    print(f"\n🏆 TEST RESULTS ({model_name.upper()}):")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   Loss: {loss:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Fight']))

    # 5. Save Results
    print(f"\n💾 Saving results to {output_dir}...")
    
    # Graphs
    plot_history(history, output_dir, model_name.upper())
    plot_confusion_matrix(y_test, y_pred, output_dir)
    plot_roc_curve(y_test, y_pred_proba, output_dir)
    
    # Metrics Text
    with open(f"{output_dir}/evaluation_results.txt", 'w') as f:
        f.write(f"Model: {model_name.upper()}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Loss: {loss:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(classification_report(y_test, y_pred, target_names=['Normal', 'Fight']))

    print("✅ Process Complete!")

if __name__ == "__main__":
    main()