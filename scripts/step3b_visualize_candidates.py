# scripts/step3b_visualize_candidates.py
# =====================================================
# Step 3b: Visualize Candidate Pairs (Sanity Check)
# =====================================================

import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
import random

# =====================================================
# ⚙️ Configuration
# =====================================================

CANDIDATES_FILE = "data/processed/candidates/candidate_pairs.json"
KEYPOINTS_DIR = "data\processed\keypoints_YOLO_DATA"  # โฟลเดอร์เก็บ .pkl (ต้องตรงกับ Step 3)
OUTPUT_DIR = "data/processed/visualizations" # ที่เก็บรูปภาพผลลัพธ์
MAX_SAMPLES = 20  # สุ่มมาเช็คแค่ 20 คู่พอ (จะได้ไม่รอนาน)

# เส้นเชื่อมกระดูก (COCO/YOLO Format 17 points)
SKELETON_CONNECTIONS = [
    (5, 7), (7, 9), (6, 8), (8, 10),       # Arms
    (11, 13), (13, 15), (12, 14), (14, 16), # Legs
    (5, 6), (11, 12),                      # Shoulders, Hips
    (5, 11), (6, 12)                       # Torso
]

# =====================================================
# 🛠️ Helper Functions
# =====================================================

def load_pkl(video_name, track_id):
    """
    พยายามหาไฟล์ .pkl ให้เจอ (รองรับทั้งชื่อแบบมี track_id และไม่มี)
    """
    # ลองหาแบบระบุ ID ตรงๆ
    expected_name = f"{video_name}_track_{track_id}.pkl"
    path = Path(KEYPOINTS_DIR) / expected_name
    if path.exists():
        with open(path, 'rb') as f: return pickle.load(f)
        
    # ลองหาแบบ ID อยู่ข้างหลัง (RWF Style)
    expected_name_2 = f"{video_name}_id{track_id}.pkl"
    path_2 = Path(KEYPOINTS_DIR) / expected_name_2
    if path_2.exists():
        with open(path_2, 'rb') as f: return pickle.load(f)

    # ถ้าไม่เจอ ลองค้นหาจากไฟล์ทั้งหมด
    for f in Path(KEYPOINTS_DIR).glob(f"*{video_name}*"):
        if str(track_id) in f.name:
            with open(f, 'rb') as file: return pickle.load(file)
            
    return None

def draw_skeleton(ax, keypoints, color, label):
    """วาดโครงกระดูกคนลงในกราฟ"""
    kp = np.array(keypoints)
    
    # แปลง Shape ข้อมูลให้ใช้ง่าย
    if len(kp) == 51:   # YOLO flattened (17*3)
        points = kp.reshape(17, 3)
    elif len(kp) >= 99: # MediaPipe flattened
        points = kp.reshape(33, -1)[:, :3]
    else:
        return # ข้อมูลผิดรูปแบบ
        
    x = points[:, 0]
    y = points[:, 1]
    conf = points[:, 2]

    # วาดจุด (Joints)
    valid = conf > 0.2
    ax.scatter(x[valid], y[valid], c=color, s=20, label=label)

    # วาดเส้น (Limbs) - ใช้ Logic ของ YOLO 17 points เป็นหลัก
    for i, j in SKELETON_CONNECTIONS:
        if i < len(x) and j < len(x):
            if conf[i] > 0.2 and conf[j] > 0.2:
                ax.plot([x[i], x[j]], [y[i], y[j]], c=color, lw=2)

# =====================================================
# 🚀 Main Process
# =====================================================

def visualize_candidates():
    print(f"👀 STEP 3b: VISUALIZATION SANITY CHECK")
    print(f"   Reading: {CANDIDATES_FILE}")
    print("=" * 60)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Load Candidates
    if not os.path.exists(CANDIDATES_FILE):
        print("❌ Candidate file not found!")
        return
        
    with open(CANDIDATES_FILE, 'r') as f:
        data = json.load(f)
        
    # Flatten list of pairs
    all_pairs = []
    for vid_group in data:
        for pair in vid_group['candidate_pairs']:
            pair['video_name'] = vid_group['video'] # แปะชื่อวิดีโอลงไปในคู่
            all_pairs.append(pair)
            
    print(f"📂 Found {len(all_pairs)} pairs total.")
    
    # 2. Random Select
    selected_pairs = all_pairs
    if len(all_pairs) > MAX_SAMPLES:
        selected_pairs = random.sample(all_pairs, MAX_SAMPLES)
        print(f"🎲 Randomly selected {MAX_SAMPLES} pairs to visualize...")

    # 3. Plotting
    success_count = 0
    for idx, pair in enumerate(selected_pairs):
        vid_name = pair['video_name']
        id1 = pair['track_id_1']
        id2 = pair['track_id_2']
        scale_type = pair.get('data_type', 'unknown')
        
        # Load Data
        t1_data = load_pkl(vid_name, id1)
        t2_data = load_pkl(vid_name, id2)
        
        if not t1_data or not t2_data:
            print(f"⚠️ Missing keypoint file for {vid_name} (ID {id1} or {id2})")
            continue
            
        # Find common frames
        frames1 = {item['frame'] for item in t1_data}
        frames2 = {item['frame'] for item in t2_data}
        common = sorted(list(frames1 & frames2))
        
        if not common: continue
        
        # Pick a middle frame to show
        target_frame = common[len(common)//2]
        
        # Get Keypoints
        kp1 = next(item['keypoints'] for item in t1_data if item['frame'] == target_frame)
        kp2 = next(item['keypoints'] for item in t2_data if item['frame'] == target_frame)
        
        # Setup Plot
        fig, ax = plt.subplots(figsize=(8, 8))
        
        draw_skeleton(ax, kp1, 'blue', f'ID {id1}')
        draw_skeleton(ax, kp2, 'red', f'ID {id2}')
        
        ax.set_title(f"{vid_name}\nFrame: {target_frame} | Type: {scale_type}")
        ax.legend()
        ax.invert_yaxis() # กลับหัวแกน Y (เพราะภาพเริ่ม 0,0 จากมุมบนซ้าย)
        
        # Save
        out_name = f"{vid_name}_f{target_frame}_id{id1}_vs_id{id2}.png"
        out_path = os.path.join(OUTPUT_DIR, out_name)
        plt.savefig(out_path)
        plt.close()
        
        print(f"   📸 Saved: {out_name}")
        success_count += 1

    print("\n" + "="*60)
    print(f"✅ Visualization Complete! ({success_count} images generated)")
    print(f"📁 Check folder: {OUTPUT_DIR}")
    print("="*60)

if __name__ == "__main__":
    visualize_candidates()