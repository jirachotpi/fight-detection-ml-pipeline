# scripts/visualize_keypoints_tracking.py
# =====================================================
# Visualize Keypoints + Tracking Together
# =====================================================

import os
import cv2
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse

# =====================================================
# Configuration
# =====================================================

# MediaPipe Pose connections (33 landmarks)
POSE_CONNECTIONS = [
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),  # Right eye
    (0, 4), (4, 5), (5, 6), (6, 8),  # Left eye
    (9, 10),  # Mouth
    
    # Upper body
    (11, 12),  # Shoulders
    (11, 13), (13, 15),  # Right arm
    (12, 14), (14, 16),  # Left arm
    (15, 17), (15, 19), (15, 21),  # Right hand
    (16, 18), (16, 20), (16, 22),  # Left hand
    
    # Torso
    (11, 23), (12, 24),  # Shoulder to hip
    (23, 24),  # Hips
    
    # Legs
    (23, 25), (25, 27), (27, 29), (27, 31),  # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32),  # Left leg
]

# Landmark names for reference
LANDMARK_NAMES = [
    'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer',
    'right_eye_inner', 'right_eye', 'right_eye_outer',
    'left_ear', 'right_ear', 'mouth_left', 'mouth_right',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_pinky', 'right_pinky',
    'left_index', 'right_index', 'left_thumb', 'right_thumb',
    'left_hip', 'right_hip', 'left_knee', 'right_knee',
    'left_ankle', 'right_ankle', 'left_heel', 'right_heel',
    'left_foot_index', 'right_foot_index'
]

# Colors for different parts
COLOR_FACE = (255, 255, 0)      # Cyan
COLOR_UPPER_BODY = (0, 255, 0)  # Green
COLOR_LOWER_BODY = (0, 0, 255)  # Red

# Track colors (cycling)
TRACK_COLORS = [
    (0, 255, 0),    # Green
    (255, 0, 0),    # Blue
    (0, 0, 255),    # Red
    (255, 255, 0),  # Cyan
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Yellow
    (128, 0, 128),  # Purple
    (255, 165, 0),  # Orange
]

# =====================================================
# Helper Functions
# =====================================================

def find_video_file(video_name, video_dir="data/raw_videos"):
    """Find video file from various locations"""
    base_name = video_name
    if video_name.startswith("fight_"):
        base_name = video_name[6:]
        search_dirs = [f"{video_dir}/fight"]
    elif video_name.startswith("normal_"):
        base_name = video_name[7:]
        search_dirs = [f"{video_dir}/normal"]
    else:
        search_dirs = [video_dir, f"{video_dir}/fight", f"{video_dir}/normal"]
    
    video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI"]
    
    for search_dir in search_dirs:
        for ext in video_extensions:
            possible_path = Path(search_dir) / f"{base_name}{ext}"
            if possible_path.exists():
                return str(possible_path)
            possible_path = Path(search_dir) / f"{video_name}{ext}"
            if possible_path.exists():
                return str(possible_path)
    return None

def load_keypoints_for_video(video_name, keypoints_dir):
    """Load all keypoint files for a video"""
    base_name = video_name
    if video_name.startswith("fight_"):
        base_name = video_name[6:]
    elif video_name.startswith("normal_"):
        base_name = video_name[7:]
    
    keypoint_files = list(Path(keypoints_dir).glob(f"{base_name}_track_*.pkl"))
    
    keypoints_data = {}
    for kp_file in keypoint_files:
        try:
            track_id = int(kp_file.stem.split('_track_')[1])
            with open(kp_file, 'rb') as f:
                data = pickle.load(f)
            keypoints_data[track_id] = {item['frame']: item for item in data}
        except Exception as e:
            print(f"⚠️  Error loading {kp_file.name}: {e}")
    
    return keypoints_data

def draw_keypoints(frame, keypoints, bbox, color, show_connections=True, 
                  show_landmarks=True, show_labels=False):
    """Draw keypoints and skeleton on frame"""
    if max(keypoints) == 0:  # No keypoints detected
        return
    
    # Reshape keypoints: 99 values → 33 landmarks × 3 (x, y, visibility)
    keypoints_array = np.array(keypoints).reshape(33, 3)
    
    # Get bounding box info for coordinate conversion
    x, y, w, h = bbox
    
    # Draw connections (skeleton)
    if show_connections:
        for connection in POSE_CONNECTIONS:
            start_idx, end_idx = connection
            
            if start_idx >= len(keypoints_array) or end_idx >= len(keypoints_array):
                continue
            
            start_point = keypoints_array[start_idx]
            end_point = keypoints_array[end_idx]
            
            # Check visibility
            if start_point[2] < 0.5 or end_point[2] < 0.5:
                continue
            
            # Convert normalized coordinates to pixel coordinates
            start_x = int(x + start_point[0] * w)
            start_y = int(y + start_point[1] * h)
            end_x = int(x + end_point[0] * w)
            end_y = int(y + end_point[1] * h)
            
            # Choose color based on body part
            if start_idx < 11:  # Face
                line_color = COLOR_FACE
            elif start_idx < 23:  # Upper body
                line_color = COLOR_UPPER_BODY
            else:  # Lower body
                line_color = COLOR_LOWER_BODY
            
            cv2.line(frame, (start_x, start_y), (end_x, end_y), line_color, 2)
    
    # Draw landmarks (keypoints)
    if show_landmarks:
        for i, landmark in enumerate(keypoints_array):
            if landmark[2] < 0.5:  # Low visibility
                continue
            
            # Convert to pixel coordinates
            lm_x = int(x + landmark[0] * w)
            lm_y = int(y + landmark[1] * h)
            
            # Choose color
            if i < 11:
                point_color = COLOR_FACE
            elif i < 23:
                point_color = COLOR_UPPER_BODY
            else:
                point_color = COLOR_LOWER_BODY
            
            # Draw circle
            cv2.circle(frame, (lm_x, lm_y), 3, point_color, -1)
            cv2.circle(frame, (lm_x, lm_y), 3, (255, 255, 255), 1)
            
            # Draw labels (optional, can be cluttered)
            if show_labels and i in [0, 11, 12, 15, 16, 23, 24]:  # Key points only
                cv2.putText(frame, LANDMARK_NAMES[i][:4], 
                           (lm_x + 5, lm_y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, 
                           (255, 255, 255), 1)

# =====================================================
# Main Visualization Function
# =====================================================

def create_visualization_video(video_path, tracks_csv, keypoints_dir, output_path,
                               start_frame=0, num_frames=None, fps=None,
                               show_bbox=True, show_keypoints=True, 
                               show_skeleton=True, show_labels=False,
                               resize_factor=1.0):
    """
    Create visualization video with tracking + keypoints
    """
    
    print(f"🎬 Creating visualization")
    print(f"   Video: {Path(video_path).name}")
    
    # Load tracking data
    try:
        tracks_df = pd.read_csv(tracks_csv)
        print(f"   ✅ Loaded {len(tracks_df)} detections")
    except Exception as e:
        print(f"   ❌ Error loading tracks: {e}")
        return False
    
    # Load keypoints data
    video_name = Path(tracks_csv).stem.replace("_tracks", "")
    keypoints_data = load_keypoints_for_video(video_name, keypoints_dir)
    print(f"   ✅ Loaded keypoints for {len(keypoints_data)} tracks")
    
    if len(keypoints_data) == 0:
        print(f"   ⚠️  No keypoint data found!")
        return False
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"   ❌ Cannot open video")
        return False
    
    # Video properties
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * resize_factor)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * resize_factor)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    output_fps = fps if fps is not None else original_fps
    
    print(f"   📹 {width}x{height} @ {output_fps:.1f} fps")
    
    # Determine range
    if num_frames is None:
        end_frame = total_frames
        num_frames = total_frames - start_frame
    else:
        end_frame = min(start_frame + num_frames, total_frames)
    
    print(f"   🎞️  Processing frames {start_frame} to {end_frame}")
    
    # Setup writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))
    
    if not out.isOpened():
        print(f"   ❌ Cannot create output video")
        cap.release()
        return False
    
    # Skip to start frame
    for _ in range(start_frame):
        ret, _ = cap.read()
        if not ret:
            break
    
    frame_id = start_frame
    frames_written = 0
    
    pbar = tqdm(total=num_frames, desc="   Creating video")
    
    while frame_id < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_id += 1
        
        # Resize if needed
        if resize_factor != 1.0:
            frame = cv2.resize(frame, (width, height))
        
        # Get tracks for current frame
        frame_tracks = tracks_df[tracks_df['frame'] == frame_id]
        
        tracks_with_keypoints = 0
        
        # Draw each track
        for _, track in frame_tracks.iterrows():
            track_id = int(track['id'])
            x, y, w, h = int(track['x']), int(track['y']), int(track['w']), int(track['h'])
            score = track['score']
            
            # Apply resize factor
            if resize_factor != 1.0:
                x = int(x * resize_factor)
                y = int(y * resize_factor)
                w = int(w * resize_factor)
                h = int(h * resize_factor)
            
            # Color for this track
            color = TRACK_COLORS[track_id % len(TRACK_COLORS)]
            
            # Draw bounding box
            if show_bbox:
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                
                # Track ID label
                label = f"ID:{track_id}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame, (x, y - label_size[1] - 10), 
                            (x + label_size[0], y), color, -1)
                cv2.putText(frame, label, (x, y - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw keypoints if available
            if track_id in keypoints_data and frame_id in keypoints_data[track_id]:
                kp_data = keypoints_data[track_id][frame_id]
                keypoints = kp_data['keypoints']
                bbox = kp_data['bbox']
                
                # Apply resize factor to bbox
                if resize_factor != 1.0:
                    bbox = [int(b * resize_factor) for b in bbox]
                
                # Draw keypoints and skeleton
                if show_keypoints or show_skeleton:
                    draw_keypoints(
                        frame, 
                        keypoints, 
                        bbox, 
                        color,
                        show_connections=show_skeleton,
                        show_landmarks=show_keypoints,
                        show_labels=show_labels
                    )
                    tracks_with_keypoints += 1
        
        # Info overlay
        info_lines = [
            f"Frame: {frame_id}/{total_frames}",
            f"Tracks: {len(frame_tracks)}",
            f"w/ Keypoints: {tracks_with_keypoints}"
        ]
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 90), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw text
        y_offset = 30
        for line in info_lines:
            cv2.putText(frame, line, (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 25
        
        # Legend
        legend_y = height - 100
        cv2.putText(frame, "Skeleton:", (20, legend_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "Face", (20, legend_y + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_FACE, 1)
        cv2.putText(frame, "Upper", (20, legend_y + 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_UPPER_BODY, 1)
        cv2.putText(frame, "Lower", (20, legend_y + 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_LOWER_BODY, 1)
        
        out.write(frame)
        frames_written += 1
        pbar.update(1)
    
    cap.release()
    out.release()
    pbar.close()
    
    print(f"\n   ✅ Visualization complete!")
    print(f"      Output: {output_path}")
    print(f"      Frames: {frames_written}")
    print(f"      Size: {os.path.getsize(output_path) / 1024 / 1024:.1f} MB")
    
    return True

# =====================================================
# Interactive Mode
# =====================================================

def interactive_mode():
    """Interactive video selection"""
    
    print("🎨 KEYPOINTS + TRACKING VISUALIZATION")
    print("=" * 50)
    
    keypoints_dir = "data/processed/keypoints"
    tracks_dir = "data/processed/tracks"
    
    # Get unique video names from keypoint files
    keypoint_files = list(Path(keypoints_dir).glob("*_track_*.pkl"))
    
    if not keypoint_files:
        print(f"❌ No keypoint files found in {keypoints_dir}")
        print(f"💡 Run Step 2 first: python scripts/step2_extract_keypoints.py")
        return
    
    # Extract unique video names
    video_names = set()
    for kp_file in keypoint_files:
        # Extract base name without _track_X
        parts = kp_file.stem.split('_track_')
        if len(parts) == 2:
            video_names.add(parts[0])
    
    video_names = sorted(list(video_names))
    
    print(f"\n📋 Available videos with keypoints ({len(video_names)} total):\n")
    
    # Show first 20
    display_limit = 20
    for i, video_name in enumerate(video_names[:display_limit], 1):
        # Count tracks
        track_files = list(Path(keypoints_dir).glob(f"{video_name}_track_*.pkl"))
        print(f"   {i:3d}. {video_name:30s} ({len(track_files):3d} tracks)")
    
    if len(video_names) > display_limit:
        print(f"\n   ... and {len(video_names) - display_limit} more")
    
    print(f"\n{'=' * 50}")
    
    try:
        choice = int(input(f"\nSelect video (1-{min(len(video_names), display_limit)}): "))
        
        if 1 <= choice <= min(len(video_names), display_limit):
            base_video_name = video_names[choice - 1]
            
            # Reconstruct full video name with prefix
            # Try to find matching tracking file
            possible_names = [
                f"fight_{base_video_name}",
                f"normal_{base_video_name}",
                base_video_name
            ]
            
            video_name = None
            tracks_csv = None
            
            for name in possible_names:
                csv_path = Path(tracks_dir) / f"{name}_tracks.csv"
                if csv_path.exists():
                    video_name = name
                    tracks_csv = str(csv_path)
                    break
            
            if not tracks_csv:
                print(f"❌ Cannot find tracking file for {base_video_name}")
                return
            
            print(f"\n✅ Selected: {video_name}")
            
            # Find video file
            video_path = find_video_file(video_name)
            if not video_path:
                print(f"❌ Cannot find video file")
                return
            
            # Get parameters
            print("\n⚙️  Configuration:")
            start_frame = int(input("   Start frame (default 0): ") or "0")
            num_frames = input("   Number of frames (default 300): ")
            num_frames = int(num_frames) if num_frames else 300
            
            show_skeleton = input("   Show skeleton? (Y/n): ").lower() != 'n'
            show_keypoints = input("   Show keypoints? (Y/n): ").lower() != 'n'
            show_bbox = input("   Show bounding boxes? (Y/n): ").lower() != 'n'
            
            resize = input("   Resize factor (default 0.75): ") or "0.75"
            resize_factor = float(resize)
            
            # Output
            output_dir = "data/visualizations"
            os.makedirs(output_dir, exist_ok=True)
            output_path = f"{output_dir}/{base_video_name}_keypoints.mp4"
            
            # Create visualization
            print(f"\n🎬 Creating visualization...")
            success = create_visualization_video(
                video_path=video_path,
                tracks_csv=tracks_csv,
                keypoints_dir=keypoints_dir,
                output_path=output_path,
                start_frame=start_frame,
                num_frames=num_frames,
                show_bbox=show_bbox,
                show_keypoints=show_keypoints,
                show_skeleton=show_skeleton,
                resize_factor=resize_factor
            )
            
            if success:
                print(f"\n🎉 Success! Open video:")
                print(f"   {output_path}")
        else:
            print("❌ Invalid selection")
    
    except (ValueError, KeyboardInterrupt):
        print("\n⏭️  Cancelled")

# =====================================================
# Main
# =====================================================

def main():
    parser = argparse.ArgumentParser(description='Visualize keypoints with tracking')
    parser.add_argument('--video', type=str, help='Video name (without prefix/extension)')
    parser.add_argument('--start', type=int, default=0, help='Start frame')
    parser.add_argument('--frames', type=int, default=300, help='Number of frames')
    parser.add_argument('--no-skeleton', action='store_true', help='Hide skeleton')
    parser.add_argument('--no-keypoints', action='store_true', help='Hide keypoints')
    parser.add_argument('--no-bbox', action='store_true', help='Hide bounding boxes')
    
    args = parser.parse_args()
    
    if args.video:
        # Direct mode
        # Implementation here if needed
        print("Direct mode not yet implemented. Use interactive mode.")
        interactive_mode()
    else:
        # Interactive mode
        interactive_mode()

if __name__ == "__main__":
    main()