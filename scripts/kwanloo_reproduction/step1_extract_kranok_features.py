# scripts/kwanloo_reproduction/step1_extract_kranok_features.py
# ==============================================================================
# Step 1: Extract 13 Joint Angles from Kranok-NV Dataset (Kwan-Loo et al., 2022)
# Processes all 3,683 videos (3,000 Normal + 683 Violent)
# Exactly follows Kwan-Loo et al. (IEEE Access 2022):
# - 13 Joint Angles per pedestrian per frame in [-180, 180] degrees
# - Missing joints set to 270.0 degrees
# ==============================================================================

import os
import sys
import glob
import pickle
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

INPUT_KEYPOINTS_DIR = "data/dataKranokcsvkeypointandtacking/Step2_KeypointsCSV"
OUTPUT_DIR = "data/processed/kranok_kwanloo_extracted"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "kranok_per_frame_angles.pkl")

def compute_13_angles(pts, confs, min_conf=0.1):
    """
    Computes 13 joint angles according to Kwan-Loo et al. (IEEE Access 2022):
    00: neck (right shoulder)
    01: neck (left shoulder)
    02: right shoulder (right elbow)
    03: right elbow (right wrist)
    04: left shoulder (left elbow)
    05: left elbow (left wrist)
    06: neck (right waist/hip)
    07: right waist (right knee)
    08: right knee (right heel/ankle)
    09: neck (left waist/hip)
    10: left waist (left knee)
    11: left knee (left heel/ankle)
    12: neck (nose)
    Returns: list of 13 floats in degrees [-180.0, 180.0], missing = 270.0
    """
    c_l = confs[5]
    c_r = confs[6]
    if c_l >= min_conf and c_r >= min_conf:
        neck = (pts[5] + pts[6]) / 2.0
        neck_val = True
    elif c_l >= min_conf:
        neck = pts[5]
        neck_val = True
    elif c_r >= min_conf:
        neck = pts[6]
        neck_val = True
    else:
        neck = np.array([0.0, 0.0])
        neck_val = False

    pairs = [
        ('neck', 6),   # 00: neck - right shoulder
        ('neck', 5),   # 01: neck - left shoulder
        (6, 8),        # 02: right shoulder - right elbow
        (8, 10),       # 03: right elbow - right wrist
        (5, 7),        # 04: left shoulder - left elbow
        (7, 9),        # 05: left elbow - left wrist
        ('neck', 12),  # 06: neck - right waist
        (12, 14),      # 07: right waist - right knee
        (14, 16),      # 08: right knee - right heel
        ('neck', 11),  # 09: neck - left waist
        (11, 13),      # 10: left waist - left knee
        (13, 15),      # 11: left knee - left heel
        ('neck', 0)    # 12: neck - nose
    ]

    angles = []
    for a, b in pairs:
        if a == 'neck':
            if not neck_val or confs[b] < min_conf:
                angles.append(270.0)
                continue
            pa = neck
            pb = pts[b]
        else:
            if confs[a] < min_conf or confs[b] < min_conf:
                angles.append(270.0)
                continue
            pa = pts[a]
            pb = pts[b]
        
        dx = pb[0] - pa[0]
        dy = pb[1] - pa[1]
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            angles.append(270.0)
        else:
            ang = np.degrees(np.arctan2(dy, dx))
            angles.append(float(ang))
    return angles

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 70)
    print(" 🥋 KWAN-LOO ET AL. (2022) KRANOK-NV FEATURE EXTRACTION")
    print("=" * 70)
    
    norm_pattern = os.path.join(INPUT_KEYPOINTS_DIR, "Normal", "*.csv")
    viol_pattern_1 = os.path.join(INPUT_KEYPOINTS_DIR, "Violent", "*.csv")
    viol_pattern_2 = os.path.join(INPUT_KEYPOINTS_DIR, "Violent", "2people", "*.csv")
    
    norm_files = sorted(glob.glob(norm_pattern))
    viol_files = sorted(glob.glob(viol_pattern_1) + glob.glob(viol_pattern_2))
    
    print(f"Found Normal CSVs : {len(norm_files)}")
    print(f"Found Violent CSVs: {len(viol_files)}")
    print(f"Total Videos      : {len(norm_files) + len(viol_files)}")
    assert len(norm_files) == 3000, f"Expected 3000 Normal videos, got {len(norm_files)}"
    assert len(viol_files) == 683, f"Expected 683 Violent videos, got {len(viol_files)}"
    
    all_videos = [(f, 0) for f in norm_files] + [(f, 1) for f in viol_files]
    
    dataset = {}
    t0 = time.time()
    total_frames_extracted = 0
    total_tracks_extracted = 0
    
    col_x = [f'x{i}' for i in range(17)]
    col_y = [f'y{i}' for i in range(17)]
    col_c = [f'conf{i}' for i in range(17)]
    
    print("\nExtracting 13 Joint Angles per pedestrian across all videos...")
    for file_path, label in tqdm(all_videos, desc="Processing Videos"):
        v_name = os.path.basename(file_path).replace("_keypoints.csv", "")
        try:
            df = pd.read_csv(file_path)
            if len(df) == 0:
                dataset[v_name] = {'label': label, 'tracks': {}}
                continue
                
            # Process by pedestrian track_id
            tracks_dict = {}
            for tid, group in df.groupby('track_id'):
                group = group.sort_values('frame')
                frames = group['frame'].values
                pts_x = group[col_x].values
                pts_y = group[col_y].values
                confs = group[col_c].values
                
                track_angles = []
                for idx in range(len(group)):
                    pts = np.column_stack([pts_x[idx], pts_y[idx]])
                    cf = confs[idx]
                    ang = compute_13_angles(pts, cf)
                    track_angles.append(ang)
                
                track_angles = np.array(track_angles, dtype=np.float32)
                tracks_dict[int(tid)] = {
                    'frames': frames.astype(int),
                    'angles': track_angles
                }
                total_frames_extracted += len(track_angles)
                total_tracks_extracted += 1
                
            dataset[v_name] = {'label': label, 'tracks': tracks_dict}
        except Exception as e:
            print(f"\n⚠️ Error reading {file_path}: {e}")
            dataset[v_name] = {'label': label, 'tracks': {}}
            
    print(f"\n✅ Extraction Complete in {time.time()-t0:.2f} seconds!")
    print(f"Total Videos: {len(dataset)}")
    print(f"Total Pedestrian Tracks: {total_tracks_extracted:,}")
    print(f"Total Frame Feature Vectors: {total_frames_extracted:,}")
    
    print(f"\nSaving extracted dataset to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'wb') as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
        
    file_size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"✅ Saved successfully! File size: {file_size_mb:.2f} MB")

if __name__ == "__main__":
    main()
