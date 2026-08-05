# scripts/step3_candidate_selection.py
# =====================================================
# Step 3: Candidate Selection (FINAL UNIVERSAL - ALL DATASETS)
# =====================================================

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import os
import json
import re  # <-- เพิ่ม import re เข้ามาเพื่อใช้จัดการชื่อไฟล์

# ⚙️ Configuration
# =====================================================
# ตรวจสอบให้แน่ใจว่า path นี้ชี้ไปที่โฟลเดอร์ที่มีไฟล์ .pkl ครบทุก Dataset
INPUT_DIR = "data/processed/keypoints_YOLO_DATA"       
OUTPUT_DIR = "data/processed/candidates_OLD_DATA_2"

# 🛠️ Helper Functions
# =====================================================
def setup_directories():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_pkl(file_path):
    try:
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    except:
        return None

def check_scale_type(keypoints_data):
    """Auto-detect Scale: Pixel or Normalized"""
    try:
        check_count = 0
        for item in keypoints_data:
            kp = np.array(item['keypoints']).flatten()
            kp = kp[kp != 0]
            if len(kp) > 0:
                if np.max(kp) > 2.0: return 'pixel'
                check_count += 1
                if check_count >= 5: break
        return 'normalized'
    except:
        return 'normalized'

def parse_video_info(filename):
    """Parse video name and track ID from filename"""
    try:
        # ตัด .pkl ออกก่อน
        filename_no_ext = filename.replace(".pkl", "")
        
        # 1. เช็คแพทเทิร์นเก่า (_track_ หรือ _id)
        if "_track_" in filename_no_ext:
            parts = filename_no_ext.split("_track_")
            return parts[0], int(parts[1])
        elif "_id" in filename_no_ext:
            parts = filename_no_ext.split("_id")
            return parts[0], int(parts[1])
            
        # 2. 🔥 แพทเทิร์นใหม่: กรณีชื่อไฟล์ลงท้ายด้วย _ตัวเลข (เช่น Fight_001_1.pkl)
        match = re.search(r'(.*)_(\d+)$', filename_no_ext)
        if match:
            return match.group(1), int(match.group(2))
            
        # 3. ถ้าไม่ตรงอะไรเลย
        return filename_no_ext, hash(filename) % 10000
    except:
        return filename.replace(".pkl", ""), 0

def calculate_centroid(keypoints):
    """Calculate body centroid"""
    kp_array = np.array(keypoints)
    if len(kp_array) == 51:   # YOLO 17 pts
        points = kp_array.reshape(17, 3)
        indices = [5, 6, 11, 12]
    elif len(kp_array) >= 99: # MediaPipe 33 pts
        points = kp_array.reshape(33, -1)[:, :3]
        indices = [11, 12, 23, 24]
    else:
        return np.mean(kp_array.reshape(-1, 3)[:, :2], axis=0)

    x, y = [], []
    for idx in indices:
        if points[idx][2] > 0.3: # conf threshold
            x.append(points[idx][0])
            y.append(points[idx][1])
            
    if not x: return np.mean(points[:, :2], axis=0)
    return np.array([np.mean(x), np.mean(y)])

def get_temporal_overlap(track1, track2):
    t1 = {item.get('frame_id', item.get('frame')): item for item in track1}
    t2 = {item.get('frame_id', item.get('frame')): item for item in track2}
    common = sorted(list(set(t1.keys()) & set(t2.keys())))
    return common, t1, t2

# 🚀 Main Process
# =====================================================
def process_candidates():
    print(f"🎯 STEP 3: CANDIDATE SELECTION (ALL DATASETS)")
    print(f"📂 Reading from: {INPUT_DIR}")
    print("=" * 60)
    setup_directories()

    # 1. Scan ALL .pkl files
    all_files = list(Path(INPUT_DIR).rglob('*.pkl'))
    if not all_files:
        print(f"❌ No .pkl files found! Please check INPUT_DIR path.")
        return

    print(f"📂 Found {len(all_files)} total track files.")

    # 2. Group by Video
    video_groups = {}
    for f_path in all_files:
        video_name, track_id = parse_video_info(f_path.name)
        if video_name not in video_groups: video_groups[video_name] = []
        video_groups[video_name].append({'path': f_path, 'id': track_id})

    print(f"🎬 Processing {len(video_groups)} unique videos...")
    
    candidate_pairs_list = []
    
    # 3. Process
    for video_name, tracks_info in tqdm(video_groups.items()):
        if len(tracks_info) < 2: continue
            
        loaded_tracks = []
        scale_type = 'normalized'
        
        # Load tracks
        for info in tracks_info:
            data = load_pkl(info['path'])
            if data:
                if not loaded_tracks: scale_type = check_scale_type(data)
                loaded_tracks.append({'id': info['id'], 'data': data})
        
        # Set Distance Limit
        limit = 400 if scale_type == 'pixel' else 0.5
        
        # Match Pairs
        for i in range(len(loaded_tracks)):
            for j in range(i + 1, len(loaded_tracks)):
                t1, t2 = loaded_tracks[i], loaded_tracks[j]
                
                # Check Overlap
                common, d1, d2 = get_temporal_overlap(t1['data'], t2['data'])
                if len(common) < 30: continue 
                
                # Check Distance
                avg_dist, valid_frames = 0, 0
                for f in common:
                    c1 = calculate_centroid(d1[f]['keypoints'])
                    c2 = calculate_centroid(d2[f]['keypoints'])
                    dist = np.linalg.norm(c1 - c2)
                    
                    if dist < limit:
                        avg_dist += dist
                        valid_frames += 1
                
                if valid_frames >= 30:
                    final_dist = avg_dist / valid_frames
                    # Normalize pixel dist for display
                    display_dist = final_dist / 640.0 if scale_type == 'pixel' else final_dist
                    
                    # กรองคู่ที่เป็นคนเดียวกัน (Distance = 0) ออก เพื่อลดขยะ
                    if display_dist == 0.0: continue 

                    candidate_pairs_list.append({
                        'video': video_name,
                        'track_id_1': t1['id'],
                        'track_id_2': t2['id'],
                        'frames': valid_frames,
                        'avg_distance': float(display_dist),
                        'data_type': scale_type
                    })

    # 4. Save Combined Result
    final_output = []
    unique_vids = set(p['video'] for p in candidate_pairs_list)
    for vid in unique_vids:
        pairs = [p for p in candidate_pairs_list if p['video'] == vid]
        final_output.append({'video': vid, 'candidate_pairs': pairs})
        
    out_file = os.path.join(OUTPUT_DIR, "candidate_pairs.json")
    with open(out_file, 'w') as f:
        json.dump(final_output, f, indent=4)
        
    print("\n" + "="*60)
    print(f"✅ DONE! All datasets merged into: {out_file}")
    print(f"📊 Total Valid Pairs: {len(candidate_pairs_list)}")
    print("="*60)

if __name__ == "__main__":
    process_candidates()