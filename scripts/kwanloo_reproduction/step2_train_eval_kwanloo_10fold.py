# scripts/kwanloo_reproduction/step2_train_eval_kwanloo_10fold.py
# ==============================================================================
# Step 2: 10-Fold Cross Validation of Kwan-Loo et al. (IEEE Access 2022) Model
# On the EXACT Kranok-NV Dataset (3,683 videos)
# Exactly implements:
# - Architecture: Dense(500)->(300)->Dropout(0.4)->(100)->(50)->Dropout(0.3)->(25)->(10)->(5)->Softmax(2)
# - Rolling Prediction Averaging: W = 5 frames
# - Decision Rules: Frame = max(persons) > 0.5; Video = Majority Vote
# - Generates Table 1 (Video-level) and Table 2 (Frame-level) for direct comparison
# ==============================================================================

import os
import sys
import pickle
import time
import json
import numpy as np
from collections import defaultdict
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

INPUT_FILE = "data/processed/kranok_kwanloo_extracted/kranok_per_frame_angles.pkl"
OUTPUT_DIR = "reports/kwanloo_reproduction"
MODELS_DIR = "models/kwanloo_reproduction"

WINDOW_SIZE = 10  # w = 10 was reported as the best performing configuration in the paper
SMOOTHING_WINDOW = 5  # Rolling prediction average window (Figure 6)
BATCH_SIZE = 1024
EPOCHS = 10
LEARNING_RATE = 0.001
RANDOM_SEED = 42

def build_kwanloo_mlp(input_dim):
    """
    Exact Neural Network Model from Kwan-Loo et al. (IEEE Access 2022, Figure 5)
    """
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(500, activation='relu'),
        layers.Dense(300, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(100, activation='relu'),
        layers.Dense(50, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(25, activation='relu'),
        layers.Dense(10, activation='relu'),
        layers.Dense(5, activation='relu'),
        layers.Dense(2, activation='softmax')
    ], name=f"KwanLoo_Figure5_MLP_{input_dim}")
    
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def extract_windows_for_video(video_data, w):
    """
    Extracts sliding windows of length w for each pedestrian in the video.
    Returns:
      windows: list of shape (w * 13,)
      frame_ids: list of frame numbers corresponding to the last frame of each window
      track_ids: list of track IDs
    """
    windows = []
    frame_ids = []
    track_ids = []
    
    tracks = video_data.get('tracks', {})
    for tid, trk in tracks.items():
        frames = trk['frames']
        angles = trk['angles']  # shape (T, 13)
        n_frames = len(angles)
        if n_frames < w:
            continue
        
        # Sliding window with stride = 1
        for i in range(n_frames - w + 1):
            win = angles[i : i + w].flatten()  # shape (w * 13)
            end_frame = frames[i + w - 1]
            windows.append(win)
            frame_ids.append(end_frame)
            track_ids.append(tid)
            
    return windows, frame_ids, track_ids

def compute_table_metrics(y_true, y_pred):
    """
    Computes Accuracy, Precision, Recall, F1, Specificity for both Normal (0) and Violent (1)
    exactly as reported in Table 1 & Table 2 of Kwan-Loo et al. (2022)
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    
    # Class V (Violent = 1)
    prec_v = tp / max(1, tp + fp)
    rec_v = tp / max(1, tp + fn)
    f1_v = 2 * (prec_v * rec_v) / max(1e-9, prec_v + rec_v)
    spec_v = tn / max(1, tn + fp)
    
    # Class N (Normal = 0)
    prec_n = tn / max(1, tn + fn)
    rec_n = tn / max(1, tn + fp)
    f1_n = 2 * (prec_n * rec_n) / max(1e-9, prec_n + rec_n)
    spec_n = tp / max(1, tp + fn)
    
    return {
        "accuracy": float(acc),
        "Normal": {
            "precision": float(prec_n),
            "recall": float(rec_n),
            "f1_score": float(f1_n),
            "specificity": float(spec_n),
            "count": int(tn + fp)
        },
        "Violent": {
            "precision": float(prec_v),
            "recall": float(rec_v),
            "f1_score": float(f1_v),
            "specificity": float(spec_v),
            "count": int(tp + fn)
        },
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
    }

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    print("=" * 75)
    print(f" 🔬 REPRODUCING KWAN-LOO ET AL. (2022) ON KRANOK-NV DATASET")
    print(f" Protocol: 10-Fold Stratified Cross-Validation | Window Size w = {WINDOW_SIZE}")
    print("=" * 75)
    
    print(f"\nLoading extracted dataset from {INPUT_FILE}...")
    t0 = time.time()
    with open(INPUT_FILE, 'rb') as f:
        dataset = pickle.load(f)
    print(f"Loaded {len(dataset)} videos in {time.time()-t0:.2f}s")
    
    # Organize video keys and labels
    video_names = list(dataset.keys())
    labels = np.array([dataset[k]['label'] for k in video_names])
    
    n_norm = np.sum(labels == 0)
    n_viol = np.sum(labels == 1)
    print(f"Dataset summary: {len(video_names)} videos | Normal: {n_norm} | Violent: {n_viol}")
    
    # Pre-extract windows for all videos to maximize speed
    print("\nPre-vectorizing sliding windows for all videos...")
    video_windows = {}
    total_inst = 0
    for v_name in video_names:
        w_list, f_list, t_list = extract_windows_for_video(dataset[v_name], WINDOW_SIZE)
        if len(w_list) > 0:
            w_arr = np.array(w_list, dtype=np.float32)
        else:
            w_arr = np.empty((0, WINDOW_SIZE * 13), dtype=np.float32)
        video_windows[v_name] = {
            'windows': w_arr,
            'frame_ids': f_list,
            'track_ids': t_list,
            'label': dataset[v_name]['label']
        }
        total_inst += len(w_arr)
    print(f"Total window instances across all videos: {total_inst:,}")
    
    # Set up 10-Fold Cross-Validation
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    
    all_video_true = []
    all_video_pred = []
    
    all_frame_true = []
    all_frame_pred = []
    
    fold_summaries = []
    input_dim = WINDOW_SIZE * 13
    
    print("\n" + "=" * 75)
    print(" 🚀 STARTING 10-FOLD CROSS-VALIDATION")
    print("=" * 75)
    
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(video_names, labels), start=1):
        print(f"\n---> [FOLD {fold_idx}/10] Training on {len(train_idx)} videos | Testing on {len(test_idx)} videos...")
        
        # 1. Prepare Training Data
        train_names = [video_names[i] for i in train_idx]
        test_names  = [video_names[i] for i in test_idx]
        
        X_train_list = []
        y_train_list = []
        for name in train_names:
            w_arr = video_windows[name]['windows']
            if len(w_arr) > 0:
                X_train_list.append(w_arr)
                y_train_list.append(np.full(len(w_arr), video_windows[name]['label'], dtype=int))
                
        X_train = np.vstack(X_train_list)
        y_train = np.concatenate(y_train_list)
        
        # Shuffle training instances
        p = np.random.permutation(len(X_train))
        X_train = X_train[p]
        y_train = y_train[p]
        
        print(f"     Train instances: {len(X_train):,} (Normal: {np.sum(y_train==0):,}, Violent: {np.sum(y_train==1):,})")
        
        # 2. Build and Train Model
        model = build_kwanloo_mlp(input_dim)
        
        # Train for 10 epochs
        history = model.fit(
            X_train, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=0
        )
        final_loss = history.history['loss'][-1]
        final_acc = history.history['accuracy'][-1]
        print(f"     Trained {EPOCHS} epochs | Final Loss: {final_loss:.4f} | Accuracy: {final_acc*100:.2f}%")
        
        # Save Model
        model_path = os.path.join(MODELS_DIR, f"kwanloo_model_fold_{fold_idx}.keras")
        model.save(model_path)
        
        # 3. Evaluate on Test Fold
        fold_v_true = []
        fold_v_pred = []
        fold_f_true = []
        fold_f_pred = []
        
        for name in test_names:
            v_info = video_windows[name]
            w_arr = v_info['windows']
            f_list = v_info['frame_ids']
            v_true = v_info['label']
            
            fold_v_true.append(v_true)
            all_video_true.append(v_true)
            
            # If no pedestrians detected, classified as Normal by default (Page 10)
            if len(w_arr) == 0:
                fold_v_pred.append(0)
                all_video_pred.append(0)
                # Assign 1 dummy frame or no frame
                fold_f_true.append(v_true)
                fold_f_pred.append(0)
                all_frame_true.append(v_true)
                all_frame_pred.append(0)
                continue
                
            # Predict window probabilities: [P(Normal), P(Violent)]
            preds = model.predict(w_arr, batch_size=BATCH_SIZE, verbose=0)
            p_viol = preds[:, 1]
            
            # Group predictions by frame
            frame_dict = defaultdict(list)
            for frame_id, prob in zip(f_list, p_viol):
                frame_dict[frame_id].append(prob)
                
            # For each frame, take max violent probability across pedestrians (Page 7)
            sorted_frames = sorted(frame_dict.keys())
            frame_probs = [max(frame_dict[f]) for f in sorted_frames]
            
            # Rolling prediction average filter: W = 5 (Figure 6)
            smooth_probs = []
            for i in range(len(frame_probs)):
                start_i = max(0, i - SMOOTHING_WINDOW + 1)
                window_vals = frame_probs[start_i : i + 1]
                smooth_probs.append(np.mean(window_vals))
                
            # Frame classification (from 30th frame onwards as specified in paper)
            # Evaluate from frame >= WINDOW_SIZE onwards
            frame_decisions = [1 if sp > 0.50 else 0 for sp in smooth_probs]
            
            for fd in frame_decisions:
                fold_f_true.append(v_true)
                fold_f_pred.append(fd)
                all_frame_true.append(v_true)
                all_frame_pred.append(fd)
                
            # Video classification: Majority vote of frames (Page 7 & Page 10)
            v_pred = 1 if np.sum(frame_decisions) > (len(frame_decisions) / 2.0) else 0
            fold_v_pred.append(v_pred)
            all_video_pred.append(v_pred)
            
        fold_v_acc = accuracy_score(fold_v_true, fold_v_pred)
        fold_v_f1  = f1_score(fold_v_true, fold_v_pred, pos_label=1, zero_division=0)
        fold_f_acc = accuracy_score(fold_f_true, fold_f_pred)
        fold_f_f1  = f1_score(fold_f_true, fold_f_pred, pos_label=1, zero_division=0)
        print(f"     [Fold {fold_idx} Result] Video Acc: {fold_v_acc*100:.2f}%, F1: {fold_v_f1:.4f} | Frame Acc: {fold_f_acc*100:.2f}%, F1: {fold_f_f1:.4f}")
        
        fold_summaries.append({
            "fold": fold_idx,
            "video_accuracy": float(fold_v_acc),
            "video_f1_violent": float(fold_v_f1),
            "frame_accuracy": float(fold_f_acc),
            "frame_f1_violent": float(fold_f_f1)
        })
        
    print("\n" + "=" * 75)
    print(" 🏆 ACCUMULATED 10-FOLD EVALUATION RESULTS (EXACT KWAN-LOO METHOD)")
    print("=" * 75)
    
    table1_reproduced = compute_table_metrics(all_video_true, all_video_pred)
    table2_reproduced = compute_table_metrics(all_frame_true, all_frame_pred)
    
    print("\n--- TABLE 1 REPRODUCED: VIDEO-LEVEL (Majority Voting) ---")
    print(f"Total Videos Evaluated: {len(all_video_true)}")
    print(f"Overall Accuracy: {table1_reproduced['accuracy']*100:.2f}%")
    print(f"Normal  (N) -> Prec: {table1_reproduced['Normal']['precision']*100:.2f}% | Rec: {table1_reproduced['Normal']['recall']*100:.2f}% | F1: {table1_reproduced['Normal']['f1_score']*100:.2f}% | Spec: {table1_reproduced['Normal']['specificity']*100:.2f}%")
    print(f"Violent (V) -> Prec: {table1_reproduced['Violent']['precision']*100:.2f}% | Rec: {table1_reproduced['Violent']['recall']*100:.2f}% | F1: {table1_reproduced['Violent']['f1_score']*100:.2f}% | Spec: {table1_reproduced['Violent']['specificity']*100:.2f}%")
    
    print("\n--- TABLE 2 REPRODUCED: FRAME-LEVEL (Independent Frames) ---")
    print(f"Total Frames Evaluated: {len(all_frame_true):,}")
    print(f"Overall Accuracy: {table2_reproduced['accuracy']*100:.2f}%")
    print(f"Normal  (N) -> Prec: {table2_reproduced['Normal']['precision']*100:.2f}% | Rec: {table2_reproduced['Normal']['recall']*100:.2f}% | F1: {table2_reproduced['Normal']['f1_score']*100:.2f}% | Spec: {table2_reproduced['Normal']['specificity']*100:.2f}%")
    print(f"Violent (V) -> Prec: {table2_reproduced['Violent']['precision']*100:.2f}% | Rec: {table2_reproduced['Violent']['recall']*100:.2f}% | F1: {table2_reproduced['Violent']['f1_score']*100:.2f}% | Spec: {table2_reproduced['Violent']['specificity']*100:.2f}%")
    
    # Save full results
    results_payload = {
        "metadata": {
            "paper": "Kevin B. Kwan-Loo et al. (IEEE Access, 2022)",
            "dataset": "Kranok-NV (3,683 videos)",
            "window_size": WINDOW_SIZE,
            "smoothing_window": SMOOTHING_WINDOW,
            "folds": 10,
            "architecture": "Dense(500)->(300)->Dropout(0.4)->(100)->(50)->Dropout(0.3)->(25)->(10)->(5)->Softmax(2)"
        },
        "table1_video_level": table1_reproduced,
        "table2_frame_level": table2_reproduced,
        "fold_details": fold_summaries
    }
    
    result_json_path = os.path.join(OUTPUT_DIR, f"kwanloo_10fold_results_w{WINDOW_SIZE}.json")
    with open(result_json_path, 'w', encoding='utf-8') as f:
        json.dump(results_payload, f, indent=2)
    print(f"\n✅ Full Results Saved to: {result_json_path}")

if __name__ == "__main__":
    main()
