# scripts/step4_full_pipeline.py
# =====================================================
# ALL-IN-ONE PIPELINE: Feature Engineering + Augmentation + Balancing
# =====================================================
# แก้ไขล่าสุด:
# 1. เพิ่มระบบหา Key 'frame' และ 'keypoints' อัตโนมัติ (แก้ KeyError: frame_id)
# 2. รองรับโครงสร้างข้อมูลที่หลากหลาย
# =====================================================

import json
import pickle
import numpy as np
import pandas as pd
import os
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from scipy.interpolate import interp1d

# =====================================================
# ⚙️ Configuration
# =====================================================

INPUT_CANDIDATES = "data/processed/candidates/candidate_pairs_filtered.json"
INPUT_KEYPOINTS_DIR = "data/processed/keypoints_YOLO_DATA"
ANNOTATIONS_DIR = "data/annotations"
OUTPUT_DIR = "data/processed/datasets_final"

SEQUENCE_LENGTH = 64   
STRIDE = 32            
AUGMENT = True         
BALANCE = True         

# =====================================================
# 🛠️ Helper Functions: Robust Search
# =====================================================

def get_val(entry, potential_keys):
    """ช่วยหาค่าจาก key หลายๆ แบบที่เป็นไปได้"""
    for key in potential_keys:
        if key in entry:
            return entry[key]
    return None

def load_pkl_robust(video_name, track_id):
    """โหลดไฟล์ PKL โดยลองสุ่มชื่อไฟล์หลายรูปแบบ"""
    base_dir = Path(INPUT_KEYPOINTS_DIR)
    patterns = [
        f"{video_name}_id{track_id}.pkl",          
        f"{Path(video_name).stem}_id{track_id}.pkl", 
        f"{video_name}_track_{track_id}.pkl",       
        f"{video_name}*_id{track_id}.pkl"           
    ]
    
    for pat in patterns:
        if "*" in pat:
            files = list(base_dir.glob(pat))
            if files:
                with open(files[0], 'rb') as f: return pickle.load(f)
        else:
            path = base_dir / pat
            if path.exists():
                with open(path, 'rb') as f: return pickle.load(f)
    return None

# =====================================================
# 🛠️ Helper Functions: Physics & Features
# =====================================================

def get_centroid(keypoints):
    """หาจุดกึ่งกลางลำตัว (Centroid)"""
    kp = np.array(keypoints)
    if kp.ndim == 1:
        if len(kp) % 3 == 0: kp = kp.reshape(-1, 3)
        elif len(kp) % 2 == 0: kp = kp.reshape(-1, 2)
    
    if kp.shape[1] > 2: pts = kp[:, :2] 
    else: pts = kp
    
    # ใช้จุด ไหล่(5,6) และ สะโพก(11,12) 
    target_indices = [5, 6, 11, 12] 
    valid_pts = []
    
    for idx in target_indices:
        if idx < len(pts) and not np.all(pts[idx] == 0):
            valid_pts.append(pts[idx])
    
    if len(valid_pts) > 0: return np.mean(valid_pts, axis=0)
    
    valid_all = pts[~np.all(pts == 0, axis=1)]
    if len(valid_all) > 0: return np.mean(valid_all, axis=0)
    return np.array([0.0, 0.0])

def compute_features(centroids_a, centroids_b):
    """คำนวณฟีเจอร์ฟิสิกส์เชิงลึก"""
    
    def get_physics(centroids):
        diff = np.diff(centroids, axis=0)
        diff = np.vstack([np.array([[0.0, 0.0]]), diff]) 
        vel = np.linalg.norm(diff, axis=1)
        direction = np.arctan2(diff[:, 1], diff[:, 0])
        acc = np.concatenate(([0.0], np.diff(vel)))
        return vel, acc, direction

    vel_a, acc_a, dir_a = get_physics(centroids_a)
    vel_b, acc_b, dir_b = get_physics(centroids_b)
    
    dist = np.linalg.norm(centroids_a - centroids_b, axis=1)
    dist_change = np.concatenate(([0.0], np.diff(dist)))
    approach_vel = -dist_change 
    
    features = np.stack([
        vel_a, acc_a, dir_a,
        vel_b, acc_b, dir_b,
        dist, dist_change, approach_vel
    ], axis=1)
    
    return features

def augment_sequence(sequence):
    """สร้างข้อมูลเทียม"""
    aug_data = []
    noise = np.random.normal(0, 0.02, sequence.shape)
    aug_data.append(sequence + noise)
    
    original_len = len(sequence)
    x = np.linspace(0, 1, original_len)
    f = interp1d(x, sequence, axis=0, kind='linear')
    aug_data.append(f(np.linspace(0, 1, original_len)))
    
    return aug_data

# =====================================================
# 🚀 Logic การประมวลผล (แก้ใหม่ตรงนี้)
# =====================================================

def process_pair(data_a, data_b, video_name, seq_fight, seq_normal):
    # --- AUTO DETECT KEYS ---
    if not data_a or not data_b: return
    
    # สุ่มตัวอย่างมาหาชื่อ Key
    sample_item = data_a[0]
    
    # 1. หา Key ของ Frame ID ('frame', 'frame_id', 'id')
    frame_key = None
    for k in ['frame_id', 'frame', 'frame_idx', 'id']:
        if k in sample_item:
            frame_key = k
            break
    
    # 2. หา Key ของ Keypoints ('keypoints', 'pose', 'kps')
    kp_key = None
    for k in ['keypoints', 'keypoint', 'pose', 'kps', 'data']:
        if k in sample_item:
            kp_key = k
            break
            
    if not frame_key or not kp_key:
        # ถ้าหาไม่เจอจริงๆ ให้ข้าม
        # print(f"Skipping {video_name}: Unknown format {sample_item.keys()}")
        return

    # --- ALIGN FRAMES ---
    fa = {x[frame_key]: x[kp_key] for x in data_a}
    fb = {x[frame_key]: x[kp_key] for x in data_b}
    
    common = sorted(list(set(fa.keys()) & set(fb.keys())))
    if len(common) < SEQUENCE_LENGTH: return
    
    # --- EXTRACT FEATURES ---
    ca = np.array([get_centroid(fa[i]) for i in common])
    cb = np.array([get_centroid(fb[i]) for i in common])
    
    feats = compute_features(ca, cb)
    
    # --- LABELING ---
    is_fight = 1 if "fight" in video_name.lower() or "fi" in video_name.lower()[:2] else 0
    
    # --- SLIDING WINDOW ---
    for i in range(0, len(feats) - SEQUENCE_LENGTH + 1, STRIDE):
        window = feats[i : i+SEQUENCE_LENGTH]
        if is_fight: seq_fight.append(window)
        else: seq_normal.append(window)

# =====================================================
# 🚀 Main Loop
# =====================================================

def run_pipeline():
    print("🚀 STARTING ALL-IN-ONE PIPELINE (Key Auto-Fix)")
    print("=" * 60)
    
    try:
        with open(INPUT_CANDIDATES, 'r') as f:
            candidates = json.load(f)
    except Exception as e:
        print(f"❌ Error loading JSON: {e}")
        return

    sequences_fight = []
    sequences_normal = []
    processed_count = 0
    
    print("\nPhase 1: Feature Extraction...")
    
    for entry in tqdm(candidates):
        video_name = get_val(entry, ['video_file', 'video', 'video_name', 'file_name'])
        track_a_id = get_val(entry, ['track_id_1', 'id_1', 'track1'])
        track_b_id = get_val(entry, ['track_id_2', 'id_2', 'track2'])
        
        # กรณี JSON ซ้อน
        if track_a_id is None and 'candidate_pairs' in entry:
            sub_pairs = entry['candidate_pairs']
            video_name = entry.get('video') or video_name
            for sub in sub_pairs:
                t1 = get_val(sub, ['track_id_1', 'id_1'])
                t2 = get_val(sub, ['track_id_2', 'id_2'])
                d1 = load_pkl_robust(video_name, t1)
                d2 = load_pkl_robust(video_name, t2)
                if d1 and d2:
                    process_pair(d1, d2, video_name, sequences_fight, sequences_normal)
            continue 
            
        if not video_name or track_a_id is None: continue
            
        data_a = load_pkl_robust(video_name, track_a_id)
        data_b = load_pkl_robust(video_name, track_b_id)
        
        if data_a and data_b:
            process_pair(data_a, data_b, video_name, sequences_fight, sequences_normal)
            processed_count += 1

    print(f"\n📊 Extraction Result:")
    print(f"   - Normal Sequences: {len(sequences_normal)}")
    print(f"   - Fight Sequences:  {len(sequences_fight)}")
    
    if len(sequences_fight) == 0 and len(sequences_normal) == 0:
        print("❌ ERROR: No sequences generated.")
        return

    # Augmentation
    if AUGMENT and len(sequences_fight) > 0:
        print("\nPhase 2: Augmenting Fight Data...")
        aug_list = []
        for seq in tqdm(sequences_fight):
            aug_list.extend(augment_sequence(seq))
        sequences_fight.extend(aug_list)

    # Balancing
    if BALANCE and len(sequences_fight) > 0 and len(sequences_normal) > 0:
        print("\nPhase 3: Balancing Classes...")
        target_count = min(len(sequences_fight), len(sequences_normal))
        import random
        random.shuffle(sequences_fight)
        random.shuffle(sequences_normal)
        sequences_fight = sequences_fight[:target_count]
        sequences_normal = sequences_normal[:target_count]

    # Save
    X = np.array(sequences_fight + sequences_normal)
    y = np.array([1]*len(sequences_fight) + [0]*len(sequences_normal))
    
    idx = np.arange(len(X))
    np.random.shuffle(idx)
    X = X[idx]
    y = y[idx]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(f"{OUTPUT_DIR}/X_train.npy", X_train)
    np.save(f"{OUTPUT_DIR}/y_train.npy", y_train)
    np.save(f"{OUTPUT_DIR}/X_val.npy", X_val)
    np.save(f"{OUTPUT_DIR}/y_val.npy", y_val)
    np.save(f"{OUTPUT_DIR}/X_test.npy", X_test)
    np.save(f"{OUTPUT_DIR}/y_test.npy", y_test)
    
    print(f"\n✅ SUCCESS! Data saved to {OUTPUT_DIR}")
    print(f"   Train: {X_train.shape}")
    print(f"   Val:   {X_val.shape}")
    print(f"   Test:  {X_test.shape}")

if __name__ == "__main__":
    run_pipeline()