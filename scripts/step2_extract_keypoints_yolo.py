# scripts/step2_extract_keypoints_yolo.py
# =====================================================
# Step 2: Keypoint Extraction using YOLO11n-pose (Full Fix)
# =====================================================

import os
import cv2
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import time
import torch
from ultralytics import YOLO
import argparse

try:
    import psutil
except ImportError:
    psutil = None  # Optional dependency

# =====================================================
# CONFIGURATION (ตั้งค่าการทำงานที่นี่)
# =====================================================

# 1. เลือกโหมดการทำงาน: "all", "fight", หรือ "normal"
PROCESS_MODE = "normal"  

# 2. ชื่อโมเดล (จะโหลดเองถ้าไม่มี)
MODEL_NAME = 'yolo11n-pose.pt'

# 3. การตั้งค่า Device
DEVICE = 0 if torch.cuda.is_available() else 'cpu'

# =====================================================
# Helper Functions
# =====================================================

def setup_directories():
    """Create necessary directories"""
    dirs = [
        "data/processed/keypoints_UBI",
        "data/logs/keypoints_UBI"
    ]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

def is_video_fully_processed(video_name, output_dir, tracks_csv, min_track_length=30):
    """Check if video is fully processed by counting output files"""
    try:
        tracks_df = pd.read_csv(tracks_csv)
        track_lengths = tracks_df['id'].value_counts()
        expected_tracks = track_lengths[track_lengths >= min_track_length].index.tolist()
        
        if len(expected_tracks) == 0:
            return True 
        
        # Determine base name for searching files
        base_name = video_name
        if video_name.startswith("fight_"):
            base_name = video_name[6:]
        elif video_name.startswith("normal_"):
            base_name = video_name[7:]
        
        # Search for existing .pkl files
        existing_tracks = list(Path(output_dir).glob(f"{base_name}_track_*.pkl"))
        
        existing_track_ids = set()
        for track_file in existing_tracks:
            try:
                # Filename format: name_track_123.pkl
                track_id = int(track_file.stem.split('_track_')[-1])
                existing_track_ids.add(track_id)
            except:
                pass
        
        # Check if we have all expected tracks
        missing_tracks = set(expected_tracks) - existing_track_ids
        return len(missing_tracks) == 0
            
    except Exception as e:
        return False

def find_video_file(video_name, video_dir="data/raw_videos"):
    """Find video file searching in subfolders (fight/normal)"""
    
    # Extract base name to handle prefixes
    base_name = video_name
    if video_name.startswith("fight_"):
        base_name = video_name[6:]
        search_dirs = [f"{video_dir}/fight"]
    elif video_name.startswith("normal_"):
        base_name = video_name[7:]
        search_dirs = [f"{video_dir}/normal"]
    else:
        search_dirs = [video_dir, f"{video_dir}/fight", f"{video_dir}/normal"]
    
    video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV"]
    
    for search_dir in search_dirs:
        for ext in video_extensions:
            # 1. Try with base name (e.g. F_0_1_0_0_0.mp4)
            possible_path = Path(search_dir) / f"{base_name}{ext}"
            if possible_path.exists():
                return str(possible_path)
            
            # 2. Try with full name (e.g. fight_F_0_1_0_0_0.mp4)
            possible_path = Path(search_dir) / f"{video_name}{ext}"
            if possible_path.exists():
                return str(possible_path)
    
    return None

# =====================================================
# Main Keypoint Extraction Function (YOLO Logic)
# =====================================================

def extract_keypoints_for_video(video_path, tracks_csv, output_dir, model,
                                min_track_length=30):
    """
    Extract keypoints using YOLO11n-pose
    """
    
    video_name = Path(video_path).stem
    
    # Load tracking data
    try:
        tracks_df = pd.read_csv(tracks_csv)
    except Exception as e:
        print(f"   ❌ Error loading CSV: {e}")
        return None
    
    if len(tracks_df) == 0:
        return None
    
    # Filter Valid Tracks (Must be long enough)
    track_lengths = tracks_df['id'].value_counts()
    valid_tracks = track_lengths[track_lengths >= min_track_length].index.tolist()
    
    if len(valid_tracks) == 0:
        return None
        
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"   ❌ Cannot open video")
        return None
    
    # Get video properties for normalization
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Prepare storage
    keypoints_data = {track_id: [] for track_id in valid_tracks}
    
    # Statistics
    stats = {
        'video_name': video_name,
        'successful_extractions': 0,
        'failed_extractions': 0,
        'tracks_completed': 0
    }
    
    frame_id = 0
    pbar = tqdm(total=total_frames, desc=f"   Processing", leave=False)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_id += 1
        
        # Get tracks for current frame
        frame_tracks = tracks_df[
            (tracks_df['frame'] == frame_id) & 
            (tracks_df['id'].isin(valid_tracks))
        ]
        
        if len(frame_tracks) == 0:
            pbar.update(1)
            continue
            
        for _, track in frame_tracks.iterrows():
            track_id = int(track['id'])
            x, y, w, h = int(track['x']), int(track['y']), int(track['w']), int(track['h'])
            
            # Skip invalid boxes
            if w <= 0 or h <= 0: continue
            
            # Add padding (10%)
            padding = 0.1
            pad_w, pad_h = int(w * padding), int(h * padding)
            x1, y1 = max(0, x - pad_w), max(0, y - pad_h)
            x2, y2 = min(img_w, x + w + pad_w), min(img_h, y + h + pad_h)
            
            # Crop ROI
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0: continue
            
            # --- YOLO11 INFERENCE ---
            try:
                # Run YOLO on the ROI
                results = model(roi, verbose=False, device=DEVICE)
                
                # Check if keypoints detected
                if results[0].keypoints is not None and len(results[0].keypoints.data) > 0:
                    # Get first person detected in crop
                    kpts = results[0].keypoints.data[0].cpu().numpy() # shape (17, 3)
                    
                    final_keypoints = []
                    
                    for kp in kpts:
                        kx, ky, kconf = kp
                        
                        # Convert ROI coords -> Global coords
                        global_x = x1 + kx
                        global_y = y1 + ky
                        
                        # Normalize (0.0 - 1.0)
                        norm_x = global_x / img_w
                        norm_y = global_y / img_h
                        
                        final_keypoints.extend([norm_x, norm_y, kconf])
                    
                    # Save Data
                    keypoints_data[track_id].append({
                        'frame': frame_id,
                        'keypoints': final_keypoints, # 51 values
                        'bbox': [x, y, w, h],
                        'type': 'person'
                    })
                    stats['successful_extractions'] += 1
                else:
                    # Inference failed/No pose -> Zero padding
                    keypoints_data[track_id].append({
                        'frame': frame_id,
                        'keypoints': [0.0] * 51,
                        'bbox': [x, y, w, h],
                        'type': 'person'
                    })
                    stats['failed_extractions'] += 1
                    
            except Exception as e:
                # Error -> Zero padding
                keypoints_data[track_id].append({
                    'frame': frame_id,
                    'keypoints': [0.0] * 51, 
                    'bbox': [x, y, w, h],
                    'type': 'person'
                })
                stats['failed_extractions'] += 1
        
        pbar.update(1)
        
    cap.release()
    pbar.close()
    
    # Save Keypoints to PKL files
    saved_count = 0
    for track_id, data in keypoints_data.items():
        if len(data) >= min_track_length:
            # Construct filename
            base_name = video_name
            if video_name.startswith("fight_"):
                base_name = video_name[6:]
            elif video_name.startswith("normal_"):
                base_name = video_name[7:]
            
            output_file = os.path.join(output_dir, f"{base_name}_track_{track_id}.pkl")
            
            try:
                with open(output_file, 'wb') as f:
                    pickle.dump(data, f)
                saved_count += 1
            except Exception as e:
                print(f"      ⚠️  Error saving track {track_id}: {e}")
                
    stats['tracks_completed'] = saved_count
    return stats

# =====================================================
# Batch Processing System
# =====================================================

def process_all_videos(video_dir="data/raw_videos",
                       tracks_dir="data/processed/tracks",
                       output_dir="data/processed/keypoints_UBI",
                       min_track_length=30):
    
    print(f"🎯 STEP 2: KEYPOINT EXTRACTION (YOLO11n-pose)")
    print(f"⚙️  Mode: {PROCESS_MODE.upper()}")
    print("=" * 50)
    
    # Load Model
    print(f"🚀 Loading YOLO Model: {MODEL_NAME} on {DEVICE}...")
    model = YOLO(MODEL_NAME)
    
    setup_directories()
    
    # Find all CSV files
    csv_files = sorted(Path(tracks_dir).glob("*_tracks.csv"))
    if not csv_files:
        print(f"❌ No tracking CSV files found in {tracks_dir}")
        return

    print(f"📋 Found {len(csv_files)} tracking files")
    
    # --- LOOP THROUGH CSV FILES ---
    for i, csv_path in enumerate(csv_files, 1):
        video_name = csv_path.stem.replace("_tracks", "")
        
        # -------------------------------------------------
        # 🛑 FILTER LOGIC (เลือกทำเฉพาะ Fight หรือ Normal)
        # -------------------------------------------------
        is_fight = "fight" in video_name.lower()
        is_normal = "normal" in video_name.lower()

        if PROCESS_MODE == "fight" and not is_fight:
            continue
        if PROCESS_MODE == "normal" and not is_normal:
            continue
        # -------------------------------------------------
        
        # Check if already done
        if is_video_fully_processed(video_name, output_dir, str(csv_path), min_track_length):
            print(f"[{i}/{len(csv_files)}] ⏭️  Skipping {video_name} (Already Done)")
            continue
            
        # Find Video File
        video_path = find_video_file(video_name, video_dir)
        
        if not video_path:
            print(f"[{i}/{len(csv_files)}] ⚠️  Video NOT found: {video_name}")
            continue
            
        print(f"[{i}/{len(csv_files)}] 🔄 Processing: {video_name}")
        
        # RUN EXTRACTION
        stats = extract_keypoints_for_video(
            video_path=video_path,
            tracks_csv=str(csv_path),
            output_dir=output_dir,
            model=model, 
            min_track_length=min_track_length
        )
        
        if stats:
             print(f"    ✅ Saved {stats['tracks_completed']} tracks (Succ: {stats['successful_extractions']})")

    print("\n🎉 All Done!")

# =====================================================
# Main Entry Point
# =====================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--min-length', type=int, default=30, help='Minimum frames per track')
    args = parser.parse_args()
    
    # เรียกฟังก์ชันหลัก
    process_all_videos(min_track_length=args.min_length)

if __name__ == "__main__":
    main()