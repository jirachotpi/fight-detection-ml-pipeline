# scripts/step2_extract_keypoints.py
# =====================================================
# Step 2: Keypoint Extraction using MediaPipe Pose
# =====================================================

import os
import cv2
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import mediapipe as mp
import time

try:
    import psutil
except ImportError:
    psutil = None  # Optional dependency

# =====================================================
# MediaPipe Setup
# =====================================================

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# =====================================================
# Helper Functions
# =====================================================

def setup_directories():
    """Create necessary directories"""
    dirs = [
        "data/processed/keypoints",
        "data/logs/keypoints"
    ]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

def is_video_fully_processed(video_name, output_dir, tracks_csv, min_track_length=30):
    """
    Check if video is fully processed by comparing processed tracks with valid tracks
    """
    try:
        # Load tracking data to get valid track count
        tracks_df = pd.read_csv(tracks_csv)
        track_lengths = tracks_df['id'].value_counts()
        expected_tracks = track_lengths[track_lengths >= min_track_length].index.tolist()
        
        if len(expected_tracks) == 0:
            return True  # No valid tracks, consider as processed
        
        # Check how many tracks are already processed
        base_name = video_name
        if video_name.startswith("fight_"):
            base_name = video_name[6:]
        elif video_name.startswith("normal_"):
            base_name = video_name[7:]
        
        existing_tracks = list(Path(output_dir).glob(f"{base_name}_track_*.pkl"))
        
        # Extract track IDs from filenames
        existing_track_ids = set()
        for track_file in existing_tracks:
            try:
                # Extract track ID from filename like "F_0_1_0_0_0_track_123.pkl"
                track_id = int(track_file.stem.split('_track_')[1])
                existing_track_ids.add(track_id)
            except:
                pass
        
        # Check if all expected tracks are processed
        missing_tracks = set(expected_tracks) - existing_track_ids
        
        if len(missing_tracks) == 0:
            return True  # All tracks processed
        else:
            return False  # Some tracks missing
            
    except Exception as e:
        return False  # If error, treat as not processed

def find_video_file(video_name, video_dir="data/raw_videos"):
    """Find video file from various locations"""
    
    # Extract base name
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
            # Try with base name
            possible_path = Path(search_dir) / f"{base_name}{ext}"
            if possible_path.exists():
                return str(possible_path)
            
            # Try with full name
            possible_path = Path(search_dir) / f"{video_name}{ext}"
            if possible_path.exists():
                return str(possible_path)
    
    return None

# =====================================================
# Main Keypoint Extraction Function
# =====================================================

def extract_keypoints_for_video(video_path, tracks_csv, output_dir, 
                                min_track_length=30, 
                                min_detection_confidence=0.5,
                                min_tracking_confidence=0.5):
    """
    Extract keypoints for all tracks in a video
    
    Args:
        video_path: Path to video file
        tracks_csv: Path to tracking CSV from Step 1
        output_dir: Directory to save keypoint files
        min_track_length: Minimum track length to process (default: 30 frames = 1 sec)
        min_detection_confidence: MediaPipe detection confidence
        min_tracking_confidence: MediaPipe tracking confidence
    
    Returns:
        dict: Statistics about extraction
    """
    
    video_name = Path(video_path).stem
    
    # Load tracking data
    try:
        tracks_df = pd.read_csv(tracks_csv)
    except Exception as e:
        print(f"   ❌ Error loading CSV: {e}")
        return None
    
    if len(tracks_df) == 0:
        print(f"   ⚠️  Empty tracking file")
        return None
    
    # Get unique tracks and filter by length
    track_lengths = tracks_df['id'].value_counts()
    valid_tracks = track_lengths[track_lengths >= min_track_length].index.tolist()
    
    if len(valid_tracks) == 0:
        print(f"   ⚠️  No tracks >= {min_track_length} frames")
        return None
    
    print(f"   📊 Total tracks: {len(track_lengths)}, Valid tracks: {len(valid_tracks)}")
    
    # Initialize MediaPipe Pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,  # 0=Lite, 1=Full, 2=Heavy
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence
    )
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"   ❌ Cannot open video")
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Storage for keypoints per track
    keypoints_data = {track_id: [] for track_id in valid_tracks}
    
    # Statistics
    stats = {
        'video_name': video_name,
        'total_tracks': len(valid_tracks),
        'frames_processed': 0,
        'successful_extractions': 0,
        'failed_extractions': 0,
        'tracks_completed': 0
    }
    
    # Process frames
    frame_id = 0
    pbar = tqdm(total=total_frames, desc=f"   Extracting", leave=False)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_id += 1
        
        # Get tracks for current frame (only valid tracks)
        frame_tracks = tracks_df[
            (tracks_df['frame'] == frame_id) & 
            (tracks_df['id'].isin(valid_tracks))
        ]
        
        if len(frame_tracks) == 0:
            pbar.update(1)
            continue
        
        # Process each track in this frame
        for _, track in frame_tracks.iterrows():
            track_id = int(track['id'])
            x, y, w, h = int(track['x']), int(track['y']), int(track['w']), int(track['h'])
            
            # Validate bounding box
            if w <= 0 or h <= 0:
                continue
            
            # Add padding (10%)
            padding = 0.1
            pad_w = int(w * padding)
            pad_h = int(h * padding)
            
            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(frame.shape[1], x + w + pad_w)
            y2 = min(frame.shape[0], y + h + pad_h)
            
            # Extract ROI
            roi = frame[y1:y2, x1:x2]
            
            if roi.size == 0:
                continue
            
            # Convert to RGB for MediaPipe
            rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            try:
                results = pose.process(rgb_roi)
                
                if results.pose_landmarks:
                    # Extract keypoints
                    keypoints = []
                    for landmark in results.pose_landmarks.landmark:
                        keypoints.extend([
                            landmark.x,
                            landmark.y,
                            landmark.visibility
                        ])
                    
                    # Store keypoint data
                    keypoints_data[track_id].append({
                        'frame': frame_id,
                        'keypoints': keypoints,  # 33 landmarks × 3 = 99 values
                        'bbox': [x, y, w, h],
                        'bbox_padded': [x1, y1, x2-x1, y2-y1]
                    })
                    
                    stats['successful_extractions'] += 1
                else:
                    # No pose detected - store zeros
                    keypoints_data[track_id].append({
                        'frame': frame_id,
                        'keypoints': [0.0] * 99,
                        'bbox': [x, y, w, h],
                        'bbox_padded': [x1, y1, x2-x1, y2-y1]
                    })
                    stats['failed_extractions'] += 1
                    
            except Exception as e:
                # Error in processing
                keypoints_data[track_id].append({
                    'frame': frame_id,
                    'keypoints': [0.0] * 99,
                    'bbox': [x, y, w, h],
                    'bbox_padded': [x1, y1, x2-x1, y2-y1]
                })
                stats['failed_extractions'] += 1
        
        stats['frames_processed'] += 1
        pbar.update(1)
    
    cap.release()
    pose.close()
    pbar.close()
    
    # Save keypoints for each track
    saved_count = 0
    for track_id, data in keypoints_data.items():
        if len(data) >= min_track_length:
            # Use base video name without prefix for output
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
# Batch Processing
# =====================================================

def process_all_videos(video_dir="data/raw_videos",
                      tracks_dir="data/processed/tracks",
                      output_dir="data/processed/keypoints",
                      min_track_length=30):
    """
    Process all videos to extract keypoints
    """
    
    print("🎯 STEP 2: KEYPOINT EXTRACTION")
    print("=" * 50)
    
    # Check system info
    import platform
    import psutil
    
    print(f"\n💻 System Information:")
    print(f"   OS: {platform.system()} {platform.release()}")
    print(f"   CPU: {psutil.cpu_count()} cores")
    print(f"   RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB")
    print(f"   📌 Note: MediaPipe uses CPU (TensorFlow Lite + XNNPACK)")
    print(f"   📌 GPU acceleration not available for MediaPipe Pose")
    
    setup_directories()
    
    # Find all tracking CSV files
    csv_files = sorted(Path(tracks_dir).glob("*_tracks.csv"))
    
    if not csv_files:
        print(f"❌ No tracking CSV files found in {tracks_dir}")
        return
    
    print(f"📋 Found {len(csv_files)} tracking files")
    
    # Check existing processed files
    existing_keypoints = list(Path(output_dir).glob("*.pkl"))
    print(f"📁 Existing keypoint files: {len(existing_keypoints)}")
    
    # Separate processed and unprocessed
    videos_to_process = []
    videos_skipped = []
    
    for csv_path in csv_files:
        video_name = csv_path.stem.replace("_tracks", "")
        
        # Check if video is fully processed
        if is_video_fully_processed(video_name, output_dir, str(csv_path), min_track_length):
            # Get stats for skipped video
            base_name = video_name
            if video_name.startswith("fight_"):
                base_name = video_name[6:]
            elif video_name.startswith("normal_"):
                base_name = video_name[7:]
            
            existing_tracks = list(Path(output_dir).glob(f"{base_name}_track_*.pkl"))
            videos_skipped.append({
                'name': video_name,
                'tracks': len(existing_tracks)
            })
        else:
            # Find video file
            video_path = find_video_file(video_name, video_dir)
            
            if video_path:
                videos_to_process.append({
                    'name': video_name,
                    'video_path': video_path,
                    'csv_path': str(csv_path)
                })
            else:
                print(f"⚠️  Cannot find video: {video_name}")
    
    # Show summary
    if videos_skipped:
        print(f"\n⏭️  Skipping {len(videos_skipped)} already processed videos:")
        # Show first 5 examples
        for vid in videos_skipped[:5]:
            print(f"   ✅ {vid['name']}: {vid['tracks']} tracks")
        if len(videos_skipped) > 5:
            total_tracks = sum(v['tracks'] for v in videos_skipped)
            print(f"   ... and {len(videos_skipped)-5} more ({total_tracks} tracks total)")
    
    if not videos_to_process:
        print(f"\n🎉 All videos already processed!")
        print(f"💡 Delete files in {output_dir} to reprocess")
        return
    
    print(f"\n🔄 Processing {len(videos_to_process)} remaining videos\n")
    
    # Process each video
    all_stats = []
    success_count = 0
    start_time = time.time()
    
    for i, video_info in enumerate(videos_to_process, 1):
        print(f"[{i}/{len(videos_to_process)}] {video_info['name']}")
        
        try:
            stats = extract_keypoints_for_video(
                video_path=video_info['video_path'],
                tracks_csv=video_info['csv_path'],
                output_dir=output_dir,
                min_track_length=min_track_length
            )
            
            if stats:
                all_stats.append(stats)
                success_count += 1
                
                print(f"   ✅ Completed: {stats['tracks_completed']} tracks saved")
                print(f"      Success: {stats['successful_extractions']}, Failed: {stats['failed_extractions']}")
            else:
                print(f"   ❌ Failed")
        
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        # Time estimate
        elapsed = time.time() - start_time
        avg_time = elapsed / i
        remaining = avg_time * (len(videos_to_process) - i)
        print(f"   ⏱️  Elapsed: {elapsed/60:.1f}m, Remaining: {remaining/60:.1f}m\n")
    
    # Final summary
    print("=" * 50)
    print("🎉 STEP 2 COMPLETE!")
    print(f"✅ Successfully processed: {success_count}/{len(videos_to_process)} videos")
    print(f"⏱️  Total time: {(time.time() - start_time)/60:.1f} minutes")
    
    if all_stats:
        total_tracks = sum(s['tracks_completed'] for s in all_stats)
        total_success = sum(s['successful_extractions'] for s in all_stats)
        total_failed = sum(s['failed_extractions'] for s in all_stats)
        
        print(f"\n📊 Overall Statistics:")
        print(f"   🎯 Total tracks saved: {total_tracks}")
        print(f"   ✅ Successful extractions: {total_success:,}")
        print(f"   ❌ Failed extractions: {total_failed:,}")
        print(f"   📈 Success rate: {total_success/(total_success+total_failed)*100:.1f}%")
    
    # List output files
    output_files = list(Path(output_dir).glob("*.pkl"))
    print(f"\n📁 Total keypoint files: {len(output_files)}")
    print(f"📂 Output directory: {output_dir}")

# =====================================================
# Quick Test Function
# =====================================================

def test_single_video(video_name):
    """
    Test keypoint extraction on a single video
    """
    
    print(f"🧪 TESTING KEYPOINT EXTRACTION")
    print(f"Video: {video_name}")
    print("=" * 50)
    
    setup_directories()
    
    # Find files
    tracks_csv = f"data/processed/tracks/{video_name}_tracks.csv"
    video_path = find_video_file(video_name)
    
    if not os.path.exists(tracks_csv):
        print(f"❌ Tracking file not found: {tracks_csv}")
        return
    
    if not video_path:
        print(f"❌ Video file not found for: {video_name}")
        return
    
    print(f"📹 Video: {video_path}")
    print(f"📊 Tracks: {tracks_csv}\n")
    
    # Extract keypoints
    stats = extract_keypoints_for_video(
        video_path=video_path,
        tracks_csv=tracks_csv,
        output_dir="data/processed/keypoints",
        min_track_length=30
    )
    
    if stats:
        print(f"\n✅ Test completed successfully!")
        print(f"   Tracks saved: {stats['tracks_completed']}")
        print(f"   Success: {stats['successful_extractions']}")
        print(f"   Failed: {stats['failed_extractions']}")
        
        # Check output files  
        # Try with both full name and base name
        base_name = video_name
        if video_name.startswith("fight_"):
            base_name = video_name[6:]
        elif video_name.startswith("normal_"):
            base_name = video_name[7:]
        
        output_files = list(Path("data/processed/keypoints").glob(f"{base_name}_track_*.pkl"))
        if not output_files:
            output_files = list(Path("data/processed/keypoints").glob(f"{video_name}_track_*.pkl"))
        
        print(f"\n📁 Output files ({len(output_files)}):")
        for f in sorted(output_files[:5]):
            size_kb = f.stat().st_size / 1024
            print(f"   - {f.name} ({size_kb:.1f} KB)")
        if len(output_files) > 5:
            print(f"   ... and {len(output_files)-5} more")
    else:
        print(f"\n❌ Test failed")

# =====================================================
# Main
# =====================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract keypoints from tracking data')
    parser.add_argument('--mode', choices=['all', 'test'], default='all',
                       help='Mode: all (process all videos) or test (single video)')
    parser.add_argument('--video', type=str, default='fight_F_0_1_0_0_0',
                       help='Video name for test mode (without extension)')
    parser.add_argument('--min-length', type=int, default=30,
                       help='Minimum track length to process (frames)')
    
    args = parser.parse_args()
    
    if args.mode == 'test':
        test_single_video(args.video)
    else:
        process_all_videos(min_track_length=args.min_length)

if __name__ == "__main__":
    main()