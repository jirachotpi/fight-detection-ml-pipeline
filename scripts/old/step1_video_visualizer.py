# Step 1: Create Debug Videos with Tracking Visualization
# ========================================================

import os
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse

# ========================================================
# Configuration
# ========================================================

# Colors for different track IDs (cycling)
COLORS = [
    (0, 255, 0),      # Green
    (255, 0, 0),      # Blue
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
    (0, 255, 255),    # Yellow
    (128, 0, 128),    # Purple
    (255, 165, 0),    # Orange
    (0, 128, 255),    # Light Blue
    (255, 128, 0),    # Light Orange
]

# ========================================================
# Main Function: Create Debug Video
# ========================================================

def create_debug_video(video_path, csv_path, output_path, 
                       start_frame=0, num_frames=None, 
                       fps=None, show_confidence=True,
                       show_frame_info=True, resize_factor=1.0):
    """
    Create debug video with bounding boxes and track IDs
    
    Args:
        video_path: Path to original video
        csv_path: Path to tracking CSV from Step 1
        output_path: Path to save output video
        start_frame: Start from this frame (default: 0)
        num_frames: Number of frames to process (None = all)
        fps: Output FPS (None = same as input)
        show_confidence: Show confidence scores
        show_frame_info: Show frame number and track count
        resize_factor: Resize output (1.0 = original size, 0.5 = half)
    """
    
    print(f"🎬 Creating debug video")
    print(f"   Video: {Path(video_path).name}")
    print(f"   Tracks: {Path(csv_path).name}")
    
    # Load tracking data
    try:
        df = pd.read_csv(csv_path)
        print(f"   ✅ Loaded {len(df)} detections")
    except Exception as e:
        print(f"   ❌ Error loading CSV: {e}")
        return False
    
    # Open input video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"   ❌ Cannot open video: {video_path}")
        return False
    
    # Get video properties
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * resize_factor)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * resize_factor)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    output_fps = fps if fps is not None else original_fps
    
    print(f"   📹 Video info:")
    print(f"      Size: {width}x{height}")
    print(f"      FPS: {original_fps:.1f} → {output_fps:.1f}")
    print(f"      Total frames: {total_frames}")
    
    # Determine processing range
    if num_frames is None:
        end_frame = total_frames
        num_frames = total_frames - start_frame
    else:
        end_frame = min(start_frame + num_frames, total_frames)
    
    print(f"   🎞️  Processing frames {start_frame} to {end_frame}")
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))
    
    if not out.isOpened():
        print(f"   ❌ Cannot create output video")
        cap.release()
        return False
    
    # Get unique track IDs for statistics
    unique_tracks = df['id'].unique()
    print(f"   👥 Unique tracks: {len(unique_tracks)}")
    
    # Track history for trajectories
    track_history = {}  # {track_id: [(x, y), ...]}
    max_history = 30  # Keep last 30 positions
    
    # Skip to start frame
    for _ in range(start_frame):
        ret, _ = cap.read()
        if not ret:
            break
    
    frame_id = start_frame
    frames_written = 0
    
    # Progress bar
    pbar = tqdm(total=num_frames, desc="Creating video")
    
    while frame_id < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_id += 1
        
        # Resize if needed
        if resize_factor != 1.0:
            frame = cv2.resize(frame, (width, height))
        
        # Get tracks for current frame
        frame_tracks = df[df['frame'] == frame_id]
        
        # Draw each track
        for _, track in frame_tracks.iterrows():
            track_id = int(track['id'])
            x, y, w, h = int(track['x']), int(track['y']), int(track['w']), int(track['h'])
            score = track['score']
            
            # Apply resize factor to coordinates
            if resize_factor != 1.0:
                x = int(x * resize_factor)
                y = int(y * resize_factor)
                w = int(w * resize_factor)
                h = int(h * resize_factor)
            
            # Choose color based on track ID
            color = COLORS[track_id % len(COLORS)]
            
            # Calculate center
            cx = x + w // 2
            cy = y + h // 2
            
            # Update track history
            if track_id not in track_history:
                track_history[track_id] = []
            track_history[track_id].append((cx, cy))
            if len(track_history[track_id]) > max_history:
                track_history[track_id].pop(0)
            
            # Draw trajectory
            if len(track_history[track_id]) > 1:
                points = track_history[track_id]
                for i in range(len(points) - 1):
                    # Fade effect
                    alpha = (i + 1) / len(points)
                    thickness = max(1, int(2 * alpha))
                    cv2.line(frame, points[i], points[i + 1], color, thickness)
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw center point
            cv2.circle(frame, (cx, cy), 4, color, -1)
            
            # Prepare label
            if show_confidence:
                label = f"ID:{track_id} ({score:.2f})"
            else:
                label = f"ID:{track_id}"
            
            # Calculate label size and position
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            label_x = x
            label_y = y - 10
            
            # Ensure label is within frame
            if label_y < label_size[1]:
                label_y = y + h + label_size[1] + 10
            
            # Draw label background
            cv2.rectangle(frame, 
                         (label_x, label_y - label_size[1] - 5), 
                         (label_x + label_size[0], label_y + 5), 
                         color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (label_x, label_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw frame info overlay
        if show_frame_info:
            info_lines = [
                f"Frame: {frame_id}/{total_frames}",
                f"Active Tracks: {len(frame_tracks)}",
                f"Total Unique: {len(unique_tracks)}"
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
        
        # Write frame
        out.write(frame)
        frames_written += 1
        pbar.update(1)
    
    # Cleanup
    cap.release()
    out.release()
    pbar.close()
    
    print(f"\n   ✅ Debug video created!")
    print(f"      Output: {output_path}")
    print(f"      Frames: {frames_written}")
    print(f"      Size: {os.path.getsize(output_path) / 1024 / 1024:.1f} MB")
    
    return True


# ========================================================
# Batch Processing
# ========================================================

def create_debug_videos_batch(video_dir="data/raw_videos",
                              csv_dir="data/processed/tracks",
                              output_dir="data/debug_videos",
                              num_videos=5,
                              frames_per_video=300):
    """
    Create debug videos for multiple videos
    """
    
    print("🎬 BATCH DEBUG VIDEO CREATION")
    print("=" * 50)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all CSV files
    csv_files = sorted(Path(csv_dir).glob("*_tracks.csv"))
    
    if not csv_files:
        print(f"❌ No tracking CSV files found in {csv_dir}")
        return
    
    print(f"📋 Found {len(csv_files)} tracking files")
    
    # Limit number of videos
    csv_files = csv_files[:num_videos]
    print(f"🎯 Processing {len(csv_files)} videos\n")
    
    success_count = 0
    
    for i, csv_path in enumerate(csv_files, 1):
        print(f"\n[{i}/{len(csv_files)}] " + "=" * 40)
        
        # Find corresponding video file
        video_name = csv_path.stem.replace("_tracks", "")
        video_path = None
        
        # Extract base name without fight_/normal_ prefix
        base_name = video_name
        if video_name.startswith("fight_"):
            base_name = video_name[6:]  # Remove "fight_" prefix
            search_dirs = [f"{video_dir}/fight"]
        elif video_name.startswith("normal_"):
            base_name = video_name[7:]  # Remove "normal_" prefix
            search_dirs = [f"{video_dir}/normal"]
        else:
            search_dirs = [video_dir, f"{video_dir}/fight", f"{video_dir}/normal"]
        
        video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV"]
        
        for search_dir in search_dirs:
            for ext in video_extensions:
                # Try with base name
                possible_path = Path(search_dir) / f"{base_name}{ext}"
                if possible_path.exists():
                    video_path = str(possible_path)
                    break
                
                # Try with full name
                possible_path = Path(search_dir) / f"{video_name}{ext}"
                if possible_path.exists():
                    video_path = str(possible_path)
                    break
            
            if video_path:
                break
        
        if not video_path:
            print(f"⚠️  Cannot find video for {video_name}")
            continue
        
        # Output path
        output_path = f"{output_dir}/{video_name}_debug.mp4"
        
        # Skip if already exists
        if os.path.exists(output_path):
            print(f"⏭️  Skipping (already exists): {video_name}_debug.mp4")
            continue
        
        # Create debug video
        success = create_debug_video(
            video_path=video_path,
            csv_path=str(csv_path),
            output_path=output_path,
            start_frame=0,
            num_frames=frames_per_video,
            show_confidence=True,
            show_frame_info=True,
            resize_factor=0.75  # Reduce size for faster processing
        )
        
        if success:
            success_count += 1
    
    print(f"\n{'=' * 50}")
    print(f"🎉 Batch processing complete!")
    print(f"✅ Successfully created: {success_count}/{len(csv_files)} videos")
    print(f"📁 Output directory: {output_dir}")


# ========================================================
# Interactive Mode
# ========================================================

def interactive_mode():
    """
    Interactive selection of video to visualize
    """
    
    print("🎬 STEP 1 DEBUG VIDEO CREATOR - INTERACTIVE MODE")
    print("=" * 50)
    
    csv_dir = "data/processed/tracks"
    csv_files = sorted(Path(csv_dir).glob("*_tracks.csv"))
    
    if not csv_files:
        print(f"❌ No tracking CSV files found in {csv_dir}")
        return
    
    print(f"\n📋 Available videos ({len(csv_files)} total):\n")
    
    # Show first 20
    display_limit = 20
    for i, csv_file in enumerate(csv_files[:display_limit], 1):
        video_name = csv_file.stem.replace("_tracks", "")
        
        # Get quick stats
        try:
            df = pd.read_csv(csv_file)
            detections = len(df)
            tracks = df['id'].nunique()
            print(f"   {i:3d}. {video_name:30s} ({detections:6,d} detections, {tracks:3d} tracks)")
        except:
            print(f"   {i:3d}. {video_name:30s} (error reading)")
    
    if len(csv_files) > display_limit:
        print(f"\n   ... and {len(csv_files) - display_limit} more")
    
    print(f"\n{'=' * 50}")
    
    try:
        choice = int(input(f"\nSelect video number (1-{min(len(csv_files), display_limit)}): "))
        
        if 1 <= choice <= min(len(csv_files), display_limit):
            selected_csv = csv_files[choice - 1]
            video_name = selected_csv.stem.replace("_tracks", "")
            
            print(f"\n✅ Selected: {video_name}")
            
            # Find video file
            video_path = None
            
            # Extract base name without fight_/normal_ prefix
            base_name = video_name
            if video_name.startswith("fight_"):
                base_name = video_name[6:]  # Remove "fight_" prefix
                search_dirs = ["data/raw_videos/fight"]
            elif video_name.startswith("normal_"):
                base_name = video_name[7:]  # Remove "normal_" prefix
                search_dirs = ["data/raw_videos/normal"]
            else:
                search_dirs = ["data/raw_videos", "data/raw_videos/fight", "data/raw_videos/normal"]
            
            video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV"]
            
            print(f"\n🔍 Searching for video file:")
            print(f"   Base name: {base_name}")
            print(f"   Search dirs: {search_dirs}")
            
            for search_dir in search_dirs:
                for ext in video_extensions:
                    # Try with base name
                    possible_path = Path(search_dir) / f"{base_name}{ext}"
                    print(f"   Trying: {possible_path}")
                    if possible_path.exists():
                        video_path = str(possible_path)
                        print(f"   ✅ Found!")
                        break
                    
                    # Try with full name (in case no prefix in filename)
                    possible_path = Path(search_dir) / f"{video_name}{ext}"
                    print(f"   Trying: {possible_path}")
                    if possible_path.exists():
                        video_path = str(possible_path)
                        print(f"   ✅ Found!")
                        break
                
                if video_path:
                    break
            
            if not video_path:
                print(f"❌ Cannot find video file for {video_name}")
                return
            
            # Get parameters
            print("\n⚙️  Configuration:")
            start_frame = int(input("   Start frame (default 0): ") or "0")
            num_frames = input("   Number of frames (default all, or enter number): ")
            num_frames = int(num_frames) if num_frames else None
            
            resize = input("   Resize factor (0.5=half, 1.0=full, default 0.75): ") or "0.75"
            resize_factor = float(resize)
            
            # Output path
            output_dir = "data/debug_videos"
            os.makedirs(output_dir, exist_ok=True)
            output_path = f"{output_dir}/{video_name}_debug.mp4"
            
            # Create video
            print(f"\n🎬 Creating debug video...")
            success = create_debug_video(
                video_path=video_path,
                csv_path=str(selected_csv),
                output_path=output_path,
                start_frame=start_frame,
                num_frames=num_frames,
                show_confidence=True,
                show_frame_info=True,
                resize_factor=resize_factor
            )
            
            if success:
                print(f"\n🎉 Success! Open video with:")
                print(f"   {output_path}")
        else:
            print("❌ Invalid selection")
    
    except (ValueError, KeyboardInterrupt):
        print("\n⏭️  Cancelled")


# ========================================================
# Main
# ========================================================

def main():
    parser = argparse.ArgumentParser(description='Create debug videos from Step 1 tracking results')
    parser.add_argument('--mode', choices=['interactive', 'batch'], default='interactive',
                       help='Mode: interactive (select one) or batch (process multiple)')
    parser.add_argument('--num-videos', type=int, default=5,
                       help='Number of videos to process in batch mode')
    parser.add_argument('--frames', type=int, default=300,
                       help='Number of frames per video in batch mode')
    
    args = parser.parse_args()
    
    if args.mode == 'interactive':
        interactive_mode()
    else:
        create_debug_videos_batch(
            num_videos=args.num_videos,
            frames_per_video=args.frames
        )


if __name__ == "__main__":
    main()