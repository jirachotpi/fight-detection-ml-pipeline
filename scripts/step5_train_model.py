# scripts/step5_train_and_report.py
# =====================================================
# Step 5: Train Model & Generate Full Report 📊
# Supports: LSTM, BiLSTM, BiGRU
# =====================================================

import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, BatchNormalization, Bidirectional, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# =====================================================
# ⚙️ Configuration
# =====================================================

# เลือกโมเดลตรงนี้! ('LSTM', 'BiLSTM', 'BiGRU')
MODEL_TYPE = 'BiGRU'  

INPUT_DIR = "data/processed/datasets_final/FULL_DATA_step4_v2_olddata_NEW"
OUTPUT_DIR = "reports"
MODELS_DIR = "models"
MODEL_FILENAME = f"fight_detection_{MODEL_TYPE}.keras"

# Training Params
BATCH_SIZE =  64
EPOCHS = 50
LEARNING_RATE = 0.001

# =====================================================
# 🛠️ Model Architectures
# =====================================================

def build_model(input_shape, model_type='BiLSTM'):
    print(f"🏗️ Building Model: {model_type}")
    model = Sequential()
    
    # Input Layer explicitly
    model.add(Input(shape=input_shape))
    
    # --- Layer 1 ---
    if model_type == 'LSTM':
        model.add(LSTM(64, return_sequences=True))
    elif model_type == 'BiLSTM':
        model.add(Bidirectional(LSTM(64, return_sequences=True)))
    elif model_type == 'BiGRU':
        model.add(Bidirectional(GRU(64, return_sequences=True)))
        
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    # --- Layer 2 ---
    if model_type == 'LSTM':
        model.add(LSTM(64, return_sequences=False))
    elif model_type == 'BiLSTM':
        model.add(Bidirectional(LSTM(64, return_sequences=False)))
    elif model_type == 'BiGRU':
        model.add(Bidirectional(GRU(64, return_sequences=False)))
        
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    # --- Dense Layers ---
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(1, activation='sigmoid')) # Output 0-1
    
    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    return model

# =====================================================
# 📊 Reporting Functions
# =====================================================

def save_plots(history, y_true, y_pred, model_name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(OUTPUT_DIR, f"{model_name}_{timestamp}")
    os.makedirs(report_path, exist_ok=True)
    
    # 1. Training History Plot
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title(f'{model_name} Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(f'{model_name} Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.savefig(os.path.join(report_path, 'training_history.png'))
    plt.close()
    
    # 2. Confusion Matrix Heatmap
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Fight'], yticklabels=['Normal', 'Fight'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(report_path, 'confusion_matrix.png'))
    plt.close()
    
    return report_path

def save_text_report(y_true, y_pred, report_path, model_name, training_time):
    # Calculate Metrics
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    report_str = classification_report(y_true, y_pred, target_names=['Normal', 'Fight'])
    
    # Create Summary Content
    content = f"""
=====================================================
 FIGHT DETECTION MODEL REPORT 
=====================================================
Model Type: {model_name}
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
=====================================================

[Summary Metrics]
Accuracy : {acc:.4f} ({acc*100:.2f}%)
F1-Score : {f1:.4f}

[Classification Report]
{report_str}

[Confusion Matrix]
{confusion_matrix(y_true, y_pred)}

=====================================================
Generated by Step 5 Automation
=====================================================
"""
    with open(os.path.join(report_path, 'evaluation_report.txt'), 'w', encoding='utf-8') as f:
        f.write(content)
        
    print(content)

# =====================================================
# 🚀 Main Process
# =====================================================

def main():
    print(f"🧠 STEP 5: TRAINING & EVALUATION ({MODEL_TYPE})")
    print("=" * 60)
    
    # 1. Load Data
    X = np.load(os.path.join(INPUT_DIR, "X_features.npy"))
    y = np.load(os.path.join(INPUT_DIR, "y_labels.npy"))
    
    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Class Weights
    class_weights = class_weight.compute_class_weight(
        class_weight='balanced', classes=np.unique(y_train), y=y_train
    )
    class_weights_dict = dict(enumerate(class_weights))
    
    # 4. Build & Train
    model = build_model((X_train.shape[1], X_train.shape[2]), MODEL_TYPE)
    model.summary()
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    save_path = os.path.join(MODELS_DIR, MODEL_FILENAME)
    
    callbacks = [
        ModelCheckpoint(save_path, save_best_only=True, monitor='val_loss', mode='min'),
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
    ]
    
    print("\n🔥 Starting Training...")
    start_time = datetime.now()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights_dict,
        callbacks=callbacks,
        verbose=1
    )
    training_time = datetime.now() - start_time
    
    # 5. Evaluate & Generate Report
    print("\n📝 Generating Report...")
    
    # Predict (Threshold 0.5)
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Save everything
    report_folder = save_plots(history, y_test, y_pred, MODEL_TYPE)
    save_text_report(y_test, y_pred, report_folder, MODEL_TYPE, training_time)
    
    print(f"\n✅ All Done! Report saved to: {report_folder}")
    print(f"   - evaluation_report.txt")
    print(f"   - training_history.png")
    print(f"   - confusion_matrix.png")

if __name__ == "__main__":
    main()