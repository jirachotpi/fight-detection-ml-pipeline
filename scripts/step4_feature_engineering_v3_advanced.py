# scripts/step4_feature_engineering_v3_advanced.py
# =====================================================
# ADVANCED PIPELINE: 13 Features + Subfolder Search + No Data Leakage
# =====================================================

import json
import pickle
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import random

# =====================================================
# ⚙️ Configuration
# =====================================================
INPUT_CANDIDATES = "data/processed/candidates_LEATEST/candidate_pairs.json"
INPUT_KEYPOINTS_DIR = "data/processed/newdata_keypoint/" # โค้ดจะดำน้ำหาในโฟลเดอร์ย่อยให้เอง
OUTPUT_DIR = "data/processed/datasets_final/step4_v3_ADVANCED"

SEQUENCE_LENGTH = 64   
STRIDE = 32            
AUGMENT = True         
BALANCE = True         

# =====================================================
# 🏷️ Label Detection Logic
# =====================================================
def get_label_from_name(video_name, file_path=""):
    path_lower = str(file_path).lower()
    vid_lower = str(video_name).lower()
    
    if '\\normal\\' in path_lower or '/normal/' in path_lower: return 0
    if '\\fight\\' in path_lower or '/fight/' in path_lower: return 1
        
    if 'nonfight' in vid_lower or 'non-fight' in vid_lower or 'normal' in vid_lower: return 0
    if vid_lower.startswith('n_'): return 0
        
    if 'fight' in vid_lower or 'violent' in vid_lower or 'violence' in vid_lower: return 1
    if vid_lower.startswith('f_'): return 1
        
    return 0

# =====================================================
# 🛠️ Helper Functions
# =====================================================
def parse_keypoints(keypoints):
    """แปลง keypoints ดิบให้อยู่ในรูป (17, 2) X, Y แบบทนทานต่อทุก Format"""
    kp_array = np.array(keypoints)
    
    # 1. ถ้ารูปแบบมาเป็น (17, 3) เรียบร้อยแล้ว
    if kp_array.shape == (17, 3):
        points = kp_array
    # 2. ถ้ามาเป็นแถวยาวๆ 51 ตัว (17 จุด * 3 ค่า X,Y,Conf)
    elif len(kp_array.flatten()) == 51:
        points = kp_array.reshape(17, 3)
    # 3. เผื่อกรณีอื่นๆ
    else:
        flat = kp_array.flatten()
        points = flat.reshape(-1, 3) if len(flat) % 3 == 0 else flat.reshape(-1, 2)
        
    return points[:, :2] # ตัดเอาแค่ X, Y ไปใช้งาน

def get_centroid_from_kp(pts):
    target_indices = [5, 6, 11, 12] # ไหล่และสะโพก
    valid_pts = [pts[idx] for idx in target_indices if idx < len(pts) and not np.all(pts[idx] == 0)]
    return np.mean(valid_pts, axis=0) if valid_pts else np.mean(pts, axis=0)

# =====================================================
# 🚀 ADVANCED FEATURE EXTRACTION (13 Features)
# =====================================================
def compute_advanced_features(kp_seq_a, kp_seq_b):
    centroids_a = np.array([get_centroid_from_kp(kp) for kp in kp_seq_a])
    centroids_b = np.array([get_centroid_from_kp(kp) for kp in kp_seq_b])
    
    # 1. ฟิสิกส์พื้นฐาน 9 ฟีเจอร์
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

    # 2. ฟีเจอร์ความสัมพันธ์ของอวัยวะ (Spatial Relationships) - 4 ฟีเจอร์ใหม่
    wrist_to_head_A2B = []
    wrist_to_head_B2A = []
    ankle_to_hip_A2B = []
    ankle_to_hip_B2A = []

    for i in range(len(kp_seq_a)):
        kpA, kpB = kp_seq_a[i], kp_seq_b[i]
        
        def min_dist(pts1, pts2, idx1, idx2):
            valid1 = [pts1[idx] for idx in idx1 if idx < len(pts1) and not np.all(pts1[idx] == 0)]
            valid2 = [pts2[idx] for idx in idx2 if idx < len(pts2) and not np.all(pts2[idx] == 0)]
            if not valid1 or not valid2: return 0.0
            distances = [np.linalg.norm(p1 - p2) for p1 in valid1 for p2 in valid2]
            return min(distances) if distances else 0.0

        wrist_to_head_A2B.append(min_dist(kpA, kpB, [9, 10], [0, 1, 2, 3, 4]))
        wrist_to_head_B2A.append(min_dist(kpB, kpA, [9, 10], [0, 1, 2, 3, 4]))
        ankle_to_hip_A2B.append(min_dist(kpA, kpB, [15, 16], [11, 12]))
        ankle_to_hip_B2A.append(min_dist(kpB, kpA, [15, 16], [11, 12]))

    return np.stack([
        v_a, a_a, d_a, v_b, a_b, d_b, dist, dist_change, approach_vel,
        np.array(wrist_to_head_A2B), np.array(wrist_to_head_B2A),
        np.array(ankle_to_hip_A2B), np.array(ankle_to_hip_B2A)
    ], axis=1)

def augment_sequence(sequence):
    noise = np.random.normal(0, 0.02, sequence.shape)
    return [sequence + noise]

# =====================================================
# 🚀 Core Logic
# =====================================================
def run_pipeline():
    print("🚀 STARTING ADVANCED PIPELINE (13 Features + Subfolder Search)")
    print("=" * 60)
    
    with open(INPUT_CANDIDATES, 'r', encoding='utf-8') as f:
        candidates = json.load(f)

    video_data_store = {} 
    base_dir = Path(INPUT_KEYPOINTS_DIR)

    print("Phase 1: Feature Extraction (13 Features)...")
    for entry in tqdm(candidates):
        video_name = entry.get('video_name', entry.get('video'))
        pairs = entry.get('candidate_pairs', [entry])
        if not pairs: continue

        # 🔍 ค้นหาไฟล์ .pkl โดยอัตโนมัติ (ทะลวงเข้าไปหาในโฟลเดอร์ย่อย)
        found_files = list(base_dir.rglob(f"{video_name}*.pkl"))
        if not found_files:
            continue # ถ้าหาไม่เจอจริงๆ ให้ข้ามไป
            
        pkl_path = found_files[0]
        label = get_label_from_name(video_name, str(pkl_path))

        with open(pkl_path, 'rb') as f:
            video_data = pickle.load(f)
            
        # จัดกลุ่ม Keypoints ตามรณีที่ 1 ไฟล์มีหลาย Track
        tracks_dict = {}
        for item in video_data:
            tid = item.get('track_id', item.get('id', item.get('track')))
            if tid is None: continue
            if tid not in tracks_dict: tracks_dict[tid] = []
            tracks_dict[tid].append(item)

        if video_name not in video_data_store:
            video_data_store[video_name] = []

        for p in pairs:
            t1, t2 = p.get('track_id_1', p.get('id_1')), p.get('track_id_2', p.get('id_2'))
            d1, d2 = tracks_dict.get(t1, []), tracks_dict.get(t2, [])
            
            if not d1 or not d2: continue

            fa = {x.get('frame_id', x.get('frame')): parse_keypoints(x.get('keypoints', x.get('pose'))) for x in d1}
            fb = {x.get('frame_id', x.get('frame')): parse_keypoints(x.get('keypoints', x.get('pose'))) for x in d2}
            common = sorted(list(set(fa.keys()) & set(fb.keys())))
            
            if len(common) < SEQUENCE_LENGTH: continue
            
            kp_seq_a = [fa[i] for i in common]
            kp_seq_b = [fb[i] for i in common]
            feats = compute_advanced_features(kp_seq_a, kp_seq_b)
            
            for i in range(0, len(feats) - SEQUENCE_LENGTH + 1, STRIDE):
                window = feats[i : i+SEQUENCE_LENGTH]
                video_data_store[video_name].append({'x': window, 'y': label})

    # กรองวิดีโอที่ไม่มี Data ออก
    all_videos = [v for v in video_data_store.keys() if len(video_data_store[v]) > 0]
    
    if not all_videos:
        print("\n❌ ไม่พบข้อมูลเลย! โปรดตรวจสอบว่ามีไฟล์ .pkl อยู่ใน data/processed/newdata_keypoint/ จริงหรือไม่")
        return

    # แบ่งชุดข้อมูล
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

    # Augment & Balance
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
    print(f"   Feature shape check: {np.array(X_train).shape} (ต้องลงท้ายด้วย 13 Features)")

if __name__ == "__main__":
    run_pipeline()