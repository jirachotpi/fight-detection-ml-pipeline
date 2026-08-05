# scripts/step3_candidate_selection_yolo.py
# =====================================================
# Step 3: Candidate Selection (FOR NEW PIPELINE - PERFECT MATCH)
# =====================================================

import pickle
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os
import json

# ⚙️ Configuration
# =====================================================
# ชี้ไปที่โฟลเดอร์หลัก รหัสจะมุดเข้า Fight/Normal เอง
INPUT_DIR = "data/processed/newdata_keypoint"       
OUTPUT_DIR = "data/processed/candidates_LEATEST"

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
            if 'keypoints' not in item: continue
            kp = np.array(item['keypoints']).flatten()
            kp = kp[kp != 0]
            if len(kp) > 0:
                if np.max(kp) > 2.0: return 'pixel'
                check_count += 1
                if check_count >= 5: break
        return 'normalized'
    except:
        return 'normalized'

def calculate_centroid(keypoints):
    """Calculate body centroid (รองรับ Array (17, 3) จาก Step 2 ใหม่)"""
    kp_array = np.array(keypoints)
    
    if kp_array.shape == (17, 3): # รูปแบบจาก Step 2 ใหม่
        points = kp_array
        indices = [5, 6, 11, 12]
    elif len(kp_array.flatten()) == 51:   # รูปแบบเก่า
        points = kp_array.reshape(17, 3)
        indices = [5, 6, 11, 12]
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
    # รองรับทั้งคีย์ 'frame_id' จากแบบใหม่ และ 'frame' จากแบบเก่า
    t1 = {item.get('frame_id', item.get('frame')): item for item in track1}
    t2 = {item.get('frame_id', item.get('frame')): item for item in track2}
    common = sorted(list(set(t1.keys()) & set(t2.keys())))
    return common, t1, t2

# 🚀 Main Process
# =====================================================
def process_candidates():
    print(f"🎯 STEP 3: CANDIDATE SELECTION (PERFECT MATCH FOR STEP 2)")
    print(f"📂 Reading from: {INPUT_DIR}")
    print("=" * 60)
    setup_directories()

    # 1. Scan ALL .pkl files in subfolders (หาใน Fight และ Normal อัตโนมัติ)
    all_files = list(Path(INPUT_DIR).rglob('*.pkl'))
    if not all_files:
        print(f"❌ No .pkl files found! Please check INPUT_DIR path.")
        return

    print(f"🎬 Processing {len(all_files)} video files...")
    
    candidate_pairs_list = []
    
    # 2. Process each video file directly
    for f_path in tqdm(all_files):
        # ตัดคำว่า _keypoints ออกเพื่อให้ชื่อวิดีโอกลับมาสะอาด
        video_name = f_path.stem.replace('_keypoints', '')
        
        data = load_pkl(f_path)
        if not data: continue
            
        # แยกข้อมูลของแต่ละคน (Track ID) ที่อยู่ในไฟล์เดียวกัน
        tracks_dict = {}
        for item in data:
            # ดึง Track ID
            tid = item.get('track_id', item.get('id', item.get('track', None)))
            if tid is None: continue
                
            if tid not in tracks_dict:
                tracks_dict[tid] = []
            tracks_dict[tid].append(item)
            
        # แปลงเป็น list 
        loaded_tracks = [{'id': tid, 'data': tdata} for tid, tdata in tracks_dict.items()]
        
        # ถ้าใน 1 วิดีโอ มีคนน้อยกว่า 2 คน (ไม่มีคู่ให้จับ) ให้ข้าม
        if len(loaded_tracks) < 2: continue
        
        scale_type = check_scale_type(data)
        limit = 400 if scale_type == 'pixel' else 0.5
        
        # 3. Match Pairs (หาคู่ที่อยู่ใกล้กัน)
        for i in range(len(loaded_tracks)):
            for j in range(i + 1, len(loaded_tracks)):
                t1, t2 = loaded_tracks[i], loaded_tracks[j]
                
                common, d1, d2 = get_temporal_overlap(t1['data'], t2['data'])
                if len(common) < 30: continue 
                
                avg_dist, valid_frames = 0, 0
                for f in common:
                    if 'keypoints' not in d1[f] or 'keypoints' not in d2[f]: continue
                        
                    c1 = calculate_centroid(d1[f]['keypoints'])
                    c2 = calculate_centroid(d2[f]['keypoints'])
                    dist = np.linalg.norm(c1 - c2)
                    
                    if dist < limit:
                        avg_dist += dist
                        valid_frames += 1
                
                if valid_frames >= 30:
                    final_dist = avg_dist / valid_frames
                    display_dist = final_dist / 640.0 if scale_type == 'pixel' else final_dist
                    
                    if display_dist == 0.0: continue 

                    candidate_pairs_list.append({
                        'video': video_name,
                        'path': str(f_path), # เก็บ path ไว้เผื่อใช้เช็ค label โฟลเดอร์ใน Step 4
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
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(final_output, f, indent=4)
        
    print("\n" + "="*60)
    print(f"✅ DONE! All datasets merged into: {out_file}")
    print(f"📊 Total Valid Pairs: {len(candidate_pairs_list)}")
    print("="*60)

if __name__ == "__main__":
    process_candidates()