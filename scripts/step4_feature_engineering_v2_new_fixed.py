# scripts/step4_feature_engineering_v2_fixed.py
# =====================================================
# FIXED PIPELINE: Video-level Split + Folder Label + Active Fight Filter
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

# Project root (this file lives in scripts/), so paths work on any machine.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =====================================================
# ⚙️ Configuration
# =====================================================
INPUT_CANDIDATES = os.path.join(PROJECT_ROOT, "data/processed/candidates_LEATEST_V2/candidate_pairs.json")
OUTPUT_DIR = "data/processed/datasets_final/FULL_DATA_step4_v2_olddata_NEW2"

SEQUENCE_LENGTH = 64
STRIDE = 32
AUGMENT = True
BALANCE = True

# =====================================================
# 🏷️ Label Detection Logic (🔥 อัปเกรดความแม่นยำ 100% ตามชื่อไฟล์จริง)
# =====================================================
def get_label_from_name(video_name, file_path=""):
    path_lower = str(file_path).lower()
    vid_lower = str(video_name).lower()
    
    # 1. เช็คจากชื่อโฟลเดอร์โดยตรง (ถ้าแบ่งโฟลเดอร์ไว้ จะแม่นยำที่สุด)
    if '\\normal\\' in path_lower or '/normal/' in path_lower:
        return 0
    if '\\fight\\' in path_lower or '/fight/' in path_lower:
        return 1
        
    # 2. กรณีไม่มีชื่อโฟลเดอร์ให้เช็ค ให้เช็คจากชื่อไฟล์
    # ⚠️ เช็คกลุ่ม Normal ก่อนเสมอ ป้องกันคำว่า NonFight ไปตรงกับ Fight
    if 'nonfight' in vid_lower or 'non-fight' in vid_lower or 'normal' in vid_lower:
        return 0
    if vid_lower.startswith('n_'): # จับเคส N_0_0_0_1_0
        return 0
        
    # ⚠️ เช็คกลุ่ม Fight
    if 'fight' in vid_lower or 'violent' in vid_lower or 'violence' in vid_lower:
        return 1
    if vid_lower.startswith('f_'): # จับเคส F_0_1_0_0_0
        return 1
        
    return 0 # ค่าเริ่มต้นเป็น Normal หากไม่ตรงเงื่อนไขใดเลย

# =====================================================
# 🛠️ Helper Functions
# =====================================================
def get_centroid(keypoints):
    kp_array = np.array(keypoints)
    
    # รองรับฟอร์แมต (17, 3) ของ YOLO11-pose
    if kp_array.shape == (17, 3):
        points = kp_array
    elif len(kp_array.flatten()) == 51:
        points = kp_array.reshape(17, 3)
    else:
        flat = kp_array.flatten()
        points = flat.reshape(-1, 3) if len(flat) % 3 == 0 else flat.reshape(-1, 2)
        
    pts = points[:, :2]
    target_indices = [5, 6, 11, 12] # Shoulder & Hip
    valid_pts = [pts[idx] for idx in target_indices if idx < len(pts) and not np.all(pts[idx] == 0)]
    
    return np.mean(valid_pts, axis=0) if valid_pts else np.mean(pts, axis=0)

def compute_features(centroids_a, centroids_b):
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

# 🔥 กรองช็อตเดือด (Active Window Filter)
def is_active_fight(window_features):
    """
    เช็คว่าใน 64 เฟรมนี้ มีการต่อสู้จริงไหม (ใช้กฎฟิสิกส์พื้นฐาน)
    Index ของ features: 0=v_a, 3=v_b, 6=dist
    """
    avg_dist = np.mean(window_features[:, 6])
    avg_vel_a = np.mean(window_features[:, 0])
    avg_vel_b = np.mean(window_features[:, 3])
    max_vel = max(avg_vel_a, avg_vel_b)
    
    # เงื่อนไข: ถ้าอยู่ห่างกันเกิน 400 พิกเซล หรือ เคลื่อนไหวช้ามาก (< 1.5) ให้ถือว่าไม่สู้
    if avg_dist > 400.0 or max_vel < 1.5:
        return False 
    
    return True

# =====================================================
# 🚀 Core Logic
# =====================================================
def run_pipeline():
    print("🚀 STARTING FIXED PIPELINE (With Active Fight Filter & Folder Labels)")
    print("=" * 60)
    
    with open(INPUT_CANDIDATES, 'r', encoding='utf-8') as f:
        candidates = json.load(f)

    video_data_store = {}
    skipped_inactive_windows = 0 # นับยอดขยะที่โยนทิ้ง

    print("Phase 1: Feature Extraction & Grouping...")
    for entry in tqdm(candidates):
        video_name = entry.get('video')
        pairs = entry.get('candidate_pairs', [])
        
        if not pairs: continue
            
        if video_name not in video_data_store:
            video_data_store[video_name] = []

        pkl_path = pairs[0].get('path')
        if not pkl_path or not os.path.exists(pkl_path): continue
            
        with open(pkl_path, 'rb') as f:
            video_data = pickle.load(f)
            
        tracks_dict = {}
        for item in video_data:
            tid = item.get('track_id', item.get('id', item.get('track')))
            if tid is None: continue
            if tid not in tracks_dict: tracks_dict[tid] = []
            tracks_dict[tid].append(item)
            
        label = get_label_from_name(video_name, pkl_path)

        for p in pairs:
            t1_id, t2_id = p.get('track_id_1'), p.get('track_id_2')
            d1, d2 = tracks_dict.get(t1_id, []), tracks_dict.get(t2_id, [])
            
            if not d1 or not d2: continue

            fa = {x.get('frame_id', x.get('frame')): x.get('keypoints') for x in d1 if 'keypoints' in x}
            fb = {x.get('frame_id', x.get('frame')): x.get('keypoints') for x in d2 if 'keypoints' in x}
            common = sorted(list(set(fa.keys()) & set(fb.keys())))
            
            if len(common) < SEQUENCE_LENGTH: continue
            
            ca = np.array([get_centroid(fa[i]) for i in common])
            cb = np.array([get_centroid(fb[i]) for i in common])
            feats = compute_features(ca, cb)
            
            # Create Windows
            for i in range(0, len(feats) - SEQUENCE_LENGTH + 1, STRIDE):
                window = feats[i : i+SEQUENCE_LENGTH]
                
                # 🔥 ระบบคัดกรองทำงานตรงนี้ 🔥
                if label == 1:
                    if not is_active_fight(window):
                        skipped_inactive_windows += 1
                        continue # โยนช็อตที่เดินนิ่งๆ ทิ้งไปเลย!
                        
                video_data_store[video_name].append({'x': window, 'y': label})

    print(f"\n🧹 Cleaned up {skipped_inactive_windows:,} inactive windows from Fight class.")

    # --- แบ่งชุดข้อมูล ---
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

    # --- Augmentation & Balancing ---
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
        
        if min_size > 0:
            keep_idx = random.sample(f_idx, min_size) + random.sample(n_idx, min_size)
            X_train = [X_train[i] for i in keep_idx]
            y_train = [y_train[i] for i in keep_idx]

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name, data_x, data_y in [('train', X_train, y_train), ('val', X_val, y_val), ('test', X_test, y_test)]:
        np.save(f"{OUTPUT_DIR}/X_{name}.npy", np.array(data_x))
        np.save(f"{OUTPUT_DIR}/y_{name}.npy", np.array(data_y))
    
    print(f"\n✅ DONE! Data saved to: {OUTPUT_DIR}")
    print(f"   Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")
    
    print("\n📊 Class Distribution:")
    for name, y in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
        f_cnt = sum(1 for label in y if label == 1)
        n_cnt = sum(1 for label in y if label == 0)
        print(f"   {name:5}: Normal={n_cnt:<7} | Fight={f_cnt:<7} | Ratio={f_cnt/max(1, len(y))*100:.1f}% Fight")

if __name__ == "__main__":
    run_pipeline()