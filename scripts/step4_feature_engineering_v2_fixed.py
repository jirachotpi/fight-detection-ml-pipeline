# scripts/step4_feature_engineering_v2_fixed.py
# =====================================================
# FIXED PIPELINE: Video-level Splitting (No Data Leakage)
# =====================================================

import json
import pickle
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from scipy.interpolate import interp1d
import random

# =====================================================
# ⚙️ Configuration
# =====================================================
INPUT_CANDIDATES = "data/processed/candidates_old_V3/candidate_pairs.json"
INPUT_KEYPOINTS_DIR = "data/processed/keypoints_YOLO_DATA"
OUTPUT_DIR = "data/processed/datasets_final/FULL_DATA_step4_v2_olddata_NEW7"

SEQUENCE_LENGTH = 64   
STRIDE = 32            
AUGMENT = True         
BALANCE = True         

# =====================================================
# 🛠️ Helper Functions (คงเดิมจากโค้ดคุณ)
# =====================================================
def get_val(entry, potential_keys):
    for key in potential_keys:
        if key in entry: return entry[key]
    return None

def load_pkl_robust(video_name, track_id):
    base_dir = Path(INPUT_KEYPOINTS_DIR)
    patterns = [f"{video_name}_id{track_id}.pkl", f"{video_name}_track_{track_id}.pkl"]
    for pat in patterns:
        path = base_dir / pat
        if path.exists():
            with open(path, 'rb') as f: return pickle.load(f)
    return None

def get_centroid(keypoints):
    kp = np.array(keypoints).reshape(-1, 3 if len(np.array(keypoints))%3==0 else 2)
    pts = kp[:, :2]
    target_indices = [5, 6, 11, 12] # Shoulder & Hip
    valid_pts = [pts[idx] for idx in target_indices if idx < len(pts) and not np.all(pts[idx] == 0)]
    return np.mean(valid_pts, axis=0) if valid_pts else np.mean(pts, axis=0)

def compute_features(centroids_a, centroids_b):
    """คำนวณ 9 Physics Features ตาม Pipeline เดิม"""
    def get_physics(centroids):
        diff = np.diff(centroids, axis=0)
        diff = np.vstack([np.array([[0.0, 0.0]]), diff]) 
        vel = np.linalg.norm(diff, axis=1)
        direction = np.arctan2(diff[:, 1], diff[:, 0])
        acc = np.concatenate(([0.0], np.diff(vel)))
        return vel, acc, direction

    v_a, a_a, d_a = get_physics(centroids_a)
    v_b, a_b, d_b = get_physics(centroids_b)
    dist = np.linalg.norm(centroids_a - centroids_b, axis=1)
    dist_change = np.concatenate(([0.0], np.diff(dist)))
    approach_vel = -dist_change 
    
    return np.stack([v_a, a_a, d_a, v_b, a_b, d_b, dist, dist_change, approach_vel], axis=1)

def augment_sequence(sequence):
    noise = np.random.normal(0, 0.02, sequence.shape)
    return [sequence + noise]

# =====================================================
# 🚀 New Core Logic: Grouping by Video
# =====================================================

def run_pipeline():
    print("🚀 STARTING FIXED PIPELINE (Video-level Split)")
    print("=" * 60)
    
    with open(INPUT_CANDIDATES, 'r') as f:
        candidates = json.load(f)

    video_data_store = {} # { video_name: [ {feats: ..., label: ...}, ... ] }

    print("Phase 1: Feature Extraction & Grouping...")
    for entry in tqdm(candidates):
        video_name = get_val(entry, ['video', 'video_name'])
        pairs = entry.get('candidate_pairs', [entry])
        
        if video_name not in video_data_store:
            video_data_store[video_name] = []

        for p in pairs:
            t1, t2 = get_val(p, ['track_id_1', 'id_1']), get_val(p, ['track_id_2', 'id_2'])
            d1, d2 = load_pkl_robust(video_name, t1), load_pkl_robust(video_name, t2)
            
            if not d1 or not d2: continue

            # Align Frames & Extract
            fa = {x.get('frame', x.get('frame_id')): x.get('keypoints', x.get('pose')) for x in d1}
            fb = {x.get('frame', x.get('frame_id')): x.get('keypoints', x.get('pose')) for x in d2}
            common = sorted(list(set(fa.keys()) & set(fb.keys())))
            
            if len(common) < SEQUENCE_LENGTH: continue
            
            ca = np.array([get_centroid(fa[i]) for i in common])
            cb = np.array([get_centroid(fb[i]) for i in common])
            feats = compute_features(ca, cb)
            
            label = 1 if "fight" in video_name.lower() or "fi" in video_name.lower()[:2] else 0
            
            # Create Windows
            for i in range(0, len(feats) - SEQUENCE_LENGTH + 1, STRIDE):
                window = feats[i : i+SEQUENCE_LENGTH]
                video_data_store[video_name].append({'x': window, 'y': label})

    # --- หัวใจสำคัญ: แบ่งชุดข้อมูลด้วยชื่อวิดีโอ ---
    all_videos = list(video_data_store.keys())
    train_vids, test_vids = train_test_split(all_videos, test_size=0.2, random_state=42)
    train_vids, val_vids = train_test_split(train_vids, test_size=0.2, random_state=42)

    def collect_set(vid_list):
        X, y = [], []
        for v in vid_list:
            for item in video_data_store[v]:
                X.append(item['x'])
                y.append(item['y'])
        return X, y

    X_train, y_train = collect_set(train_vids)
    X_val, y_val = collect_set(val_vids)
    X_test, y_test = collect_set(test_vids)

    # --- Augmentation & Balancing (ทำเฉพาะชุด Train เท่านั้นเพื่อความถูกต้อง) ---
    if AUGMENT:
        print("Phase 2: Augmenting Train Data...")
        new_X, new_y = [], []
        for i in range(len(y_train)):
            if y_train[i] == 1:
                aug = augment_sequence(X_train[i])
                new_X.extend(aug)
                new_y.extend([1] * len(aug))
        X_train.extend(new_X)
        y_train.extend(new_y)

    if BALANCE:
        print("Phase 3: Balancing Train Classes...")
        f_idx = [i for i, label in enumerate(y_train) if label == 1]
        n_idx = [i for i, label in enumerate(y_train) if label == 0]
        min_size = min(len(f_idx), len(n_idx))
        keep_idx = random.sample(f_idx, min_size) + random.sample(n_idx, min_size)
        X_train = [X_train[i] for i in keep_idx]
        y_train = [y_train[i] for i in keep_idx]

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name, data_x, data_y in [('train', X_train, y_train), ('val', X_val, y_val), ('test', X_test, y_test)]:
        np.save(f"{OUTPUT_DIR}/X_{name}.npy", np.array(data_x))
        np.save(f"{OUTPUT_DIR}/y_{name}.npy", np.array(data_y))
    
    print(f"\n✅ DONE! Data saved without Leakage.")
    print(f"   Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")

if __name__ == "__main__":
    run_pipeline()