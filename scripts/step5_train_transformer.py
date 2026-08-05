# scripts/step5_train_transformer.py
# =====================================================
# Step 5: Train Transformer Model (Attention Mechanism) 🤖
# =====================================================

import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# =====================================================
# ⚙️ Configuration
# =====================================================
MODEL_TYPE = 'Transformer'
INPUT_DIR = "data/processed/features"
OUTPUT_DIR = "reports"
MODELS_DIR = "models"
MODEL_FILENAME = f"fight_detection_transformer.keras"

# Hyperparameters (จูนมาสำหรับ Data ชุดนี้)
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001

# Transformer Specifics
HEAD_SIZE = 64      # ขนาดของ Attention Head
NUM_HEADS = 4       # จำนวนหัว (มองหลายมุมพร้อมกัน)
FF_DIM = 64         # ขนาดของ Feed Forward Network
NUM_TRANSFORMER_BLOCKS = 4 # จำนวนชั้นวางซ้อนกัน
DROPOUT = 0.25

# =====================================================
# 🛠️ Transformer Architecture
# =====================================================

def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    # 1. Attention and Normalization
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(x, x)
    res = x + inputs # Skip Connection (สำคัญมาก!)

    # 2. Feed Forward Part
    x = layers.LayerNormalization(epsilon=1e-6)(res)
    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    return x + res # Skip Connection

def build_transformer_model(input_shape):
    print(f"🏗️ Building Transformer Model...")
    inputs = layers.Input(shape=input_shape)
    
    # Projection Layer: ขยาย 4 Features ให้กว้างขึ้นเพื่อให้ Attention ทำงานง่าย
    x = layers.Dense(HEAD_SIZE)(inputs) 
    
    # Positional Encoding (แบบง่าย: ใช้ Conv1D จับลำดับก่อนเข้า Transformer)
    # หมายเหตุ: Transformer ปกติไม่รู้ลำดับเวลา ต้องมี Positional Encoding 
    # แต่สำหรับ Time-series สั้นๆ การใช้ Conv1D หรือปล่อยให้ Dense เรียนรู้ก็ใช้ได้
    x = layers.Conv1D(HEAD_SIZE, kernel_size=3, padding="same", activation="relu")(x)

    # Stack Transformer Blocks
    for _ in range(NUM_TRANSFORMER_BLOCKS):
        x = transformer_encoder(x, HEAD_SIZE, NUM_HEADS, FF_DIM, DROPOUT)

    # Output Part
    x = layers.GlobalAveragePooling1D(data_format="channels_last")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    
    optimizer = optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# =====================================================
# 📊 Reporting Functions (เหมือนเดิม)
# =====================================================

def save_plots(history, y_true, y_pred, model_name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(OUTPUT_DIR, f"{model_name}_{timestamp}")
    os.makedirs(report_path, exist_ok=True)
    
    # Plot History
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title('Accuracy')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.legend()
    plt.savefig(os.path.join(report_path, 'training_history.png'))
    plt.close()
    
    # Plot Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=['Normal', 'Fight'], yticklabels=['Normal', 'Fight'])
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(report_path, 'confusion_matrix.png'))
    plt.close()
    
    return report_path

def save_text_report(y_true, y_pred, report_path, model_name):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    report_str = classification_report(y_true, y_pred, target_names=['Normal', 'Fight'])
    
    content = f"""
=====================================================
 FIGHT DETECTION REPORT (TRANSFORMER) 🤖
=====================================================
Model: {model_name}
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
=====================================================
Accuracy : {acc:.4f} ({acc*100:.2f}%)
F1-Score : {f1:.4f}

{report_str}

Confusion Matrix:
{confusion_matrix(y_true, y_pred)}
=====================================================
"""
    with open(os.path.join(report_path, 'evaluation_report.txt'), 'w', encoding='utf-8') as f:
        f.write(content)
    print(content)

# =====================================================
# 🚀 Main Execution
# =====================================================

def main():
    print(f"🧠 STEP 5: TRAINING TRANSFORMER MODEL")
    print("=" * 60)
    
    # Load Data
    X = np.load(os.path.join(INPUT_DIR, "X_features.npy"))
    y = np.load(os.path.join(INPUT_DIR, "y_labels.npy"))
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Weights
    class_weights = class_weight.compute_class_weight(
        class_weight='balanced', classes=np.unique(y_train), y=y_train
    )
    class_weights_dict = dict(enumerate(class_weights))
    
    # Build
    model = build_transformer_model((X_train.shape[1], X_train.shape[2]))
    model.summary()
    
    # Train
    os.makedirs(MODELS_DIR, exist_ok=True)
    callbacks_list = [
        callbacks.ModelCheckpoint(os.path.join(MODELS_DIR, MODEL_FILENAME), save_best_only=True, monitor='val_loss'),
        callbacks.EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
    ]
    
    print("\n🔥 Starting Training (Transformer is heavier, be patient!)...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights_dict,
        callbacks=callbacks_list,
        verbose=1
    )
    
    # Evaluate
    print("\n📝 Generating Report...")
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    report_folder = save_plots(history, y_test, y_pred, MODEL_TYPE)
    save_text_report(y_test, y_pred, report_folder, MODEL_TYPE)
    
    print(f"\n✅ Done! Report saved to: {report_folder}")

if __name__ == "__main__":
    main()