# scripts/step1_detect_track.py
# =====================================================
# Step 1: Detection + Tracking
# =====================================================

import os
import cv2
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path

# สำหรับ YOLO
from ultralytics import YOLO

# Simple Tracker Implementation
class SimpleTracker:
    """Simple centroid-based tracker"""
    def __init__(self, max_disappeared=30, max_distance=100):
        self.next_id = 0
        self.objects = {}  # {id: centroid}
        self.disappeared = {}  # {id: count}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid, bbox):
        """Register new object"""
        self.objects[self.next_id] = {
            'centroid': centroid,
            'bbox': bbox
        }
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def deregister(self, object_id):
        """Remove object"""
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, detections):
        """Update tracker with new detections"""
        # detections = [(x, y, w, h, conf), ...]
        
        if len(detections) == 0:
            # No detections - mark all as disappeared
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.get_tracks()

        # Calculate centroids from detections
        input_centroids = []
        input_bboxes = []
        for (x, y, w, h, conf) in detections:
            cX = int(x + w / 2.0)
            cY = int(y + h / 2.0)
            input_centroids.append((cX, cY))
            input_bboxes.append((x, y, w, h, conf))

        # If no existing objects, register all
        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i], input_bboxes[i])
        else:
            # Calculate distances between existing objects and new detections
            object_centroids = [obj['centroid'] for obj in self.objects.values()]
            object_ids = list(self.objects.keys())
            
            # Distance matrix
            D = np.zeros((len(object_centroids), len(input_centroids)))
            for i, obj_centroid in enumerate(object_centroids):
                for j, input_centroid in enumerate(input_centroids):
                    D[i, j] = np.sqrt((obj_centroid[0] - input_centroid[0])**2 + 
                                    (obj_centroid[1] - input_centroid[1])**2)
            
            # Hungarian algorithm (simplified - greedy assignment)
            used_rows = set()
            used_cols = set()
            
            # Sort by distance and assign
            indices = np.unravel_index(np.argsort(D, axis=None), D.shape)
            for i, j in zip(indices[0], indices[1]):
                if i in used_rows or j in used_cols:
                    continue
                
                # Check if distance is reasonable
                if D[i, j] <= self.max_distance:
                    # Update existing object
                    object_id = object_ids[i]
                    self.objects[object_id]['centroid'] = input_centroids[j]
                    self.objects[object_id]['bbox'] = input_bboxes[j]
                    self.disappeared[object_id] = 0
                    
                    used_rows.add(i)
                    used_cols.add(j)
            
            # Handle unmatched detections (new objects)
            unused_cols = set(range(len(input_centroids))) - used_cols
            for j in unused_cols:
                self.register(input_centroids[j], input_bboxes[j])
            
            # Handle unmatched existing objects (disappeared)
            unused_rows = set(range(len(object_centroids))) - used_rows
            for i in unused_rows:
                object_id = object_ids[i]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

        return self.get_tracks()

    def get_tracks(self):
        """Return current tracks"""
        tracks = []
        for obj_id, obj_data in self.objects.items():
            x, y, w, h, conf = obj_data['bbox']
            tracks.append({
                'id': obj_id,
                'bbox': (x, y, w, h),
                'confidence': conf
            })
        return tracks


def run_detection_tracking(video_path, output_csv, confidence_threshold=0.5, debug_mode=False):
    """
    Run detection and tracking on a single video
    
    Args:
        video_path: Path to input video
        output_csv: Path to output CSV file
        confidence_threshold: Minimum confidence for detection
        debug_mode: If True, show debug information and save sample frames
    """
    
    print(f"🎬 Processing: {Path(video_path).name}")
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("❌ CUDA not available! This script requires GPU.")
        print("💡 Please ensure you have:")
        print("   - NVIDIA GPU with CUDA support")
        print("   - PyTorch with CUDA installed: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
        return False
    
    print(f"✅ Using GPU: {torch.cuda.get_device_name()}")
    
    # Load YOLO model with CUDA
    try:
        model = YOLO("yolov8n.pt")  # Will download if not exists
        model.to('cuda')  # Force use CUDA
        print("✅ YOLO model loaded on GPU")
    except Exception as e:
        print(f"❌ Error loading YOLO: {e}")
        return False
    
    # Initialize tracker
    tracker = SimpleTracker(
        max_disappeared=30,    # คนหายได้กี่เฟรม (30 = 1 วิ @30fps)
        max_distance=150       # ระยะห่างสูงสุดที่ยอมรับ (pixel)
    )
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return False
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"📹 Video info: {total_frames} frames, {fps:.1f} FPS")
    
    # Results storage
    results = []
    frame_id = 0
    
    # Progress bar
    pbar = tqdm(total=total_frames, desc="Detecting & Tracking")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_id += 1
        
        # YOLO detection (force CUDA)
        detections = model(frame, verbose=False, device='cuda')[0]
        
        # Extract person detections
        person_detections = []
        if detections.boxes is not None:
            for box in detections.boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                
                # Filter: person class (0) and confidence threshold
                if class_id == 0 and confidence >= confidence_threshold:
                    x, y = int(x1), int(y1)
                    w, h = int(x2 - x1), int(y2 - y1)
                    person_detections.append((x, y, w, h, confidence))
        
        # Update tracker
        tracks = tracker.update(person_detections)
        
        # Store results
        for track in tracks:
            track_id = track['id']
            x, y, w, h = track['bbox']
            conf = track['confidence']
            
            results.append([frame_id, track_id, x, y, w, h, conf])
        
        # Debug mode: Save sample frames with bounding boxes
        if debug_mode and frame_id % 30 == 1:  # Every 30 frames
            debug_frame = frame.copy()
            for track in tracks:
                track_id = track['id']
                x, y, w, h = track['bbox']
                
                # Draw bounding box
                cv2.rectangle(debug_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(debug_frame, f"ID: {track_id}", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Save debug frame
            debug_dir = "data/logs/debug_frames"
            os.makedirs(debug_dir, exist_ok=True)
            debug_path = f"{debug_dir}/{Path(video_path).stem}_frame_{frame_id:04d}.jpg"
            cv2.imwrite(debug_path, debug_frame)
        
        pbar.update(1)
    
    cap.release()
    pbar.close()
    
    # Save to CSV
    df = pd.DataFrame(results, columns=["frame", "id", "x", "y", "w", "h", "score"])
    df.to_csv(output_csv, index=False)
    
    print(f"✅ Saved: {output_csv}")
    print(f"📊 Results: {len(df)} detections, {df['id'].nunique()} unique tracks")
    
    # Quick stats
    if len(df) > 0:
        track_counts = df['id'].value_counts()
        print(f"📈 Track lengths: min={track_counts.min()}, max={track_counts.max()}, avg={track_counts.mean():.1f}")
    
    return True


def setup_directories():
    """Create necessary directories"""
    dirs = [
        "data/raw_videos",
        "data/processed/tracks",
        "data/logs"
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"📁 Created: {dir_path}")


def check_existing_results(output_dir):
    """Check existing processed files and return summary"""
    existing_files = list(Path(output_dir).glob("*_tracks.csv"))
    processed_videos = []
    
    for csv_file in existing_files:
        # Try to read and validate CSV
        try:
            df = pd.read_csv(csv_file)
            if len(df) > 0 and all(col in df.columns for col in ["frame", "id", "x", "y", "w", "h", "score"]):
                video_name = csv_file.stem.replace("_tracks", "")
                processed_videos.append({
                    'name': video_name,
                    'csv_file': csv_file,
                    'detections': len(df),
                    'tracks': df['id'].nunique() if 'id' in df.columns else 0,
                    'frames': df['frame'].max() if 'frame' in df.columns else 0
                })
        except Exception as e:
            print(f"⚠️ Invalid CSV file: {csv_file} ({e})")
    
    return processed_videos


def is_video_processed(video_path, output_dir):
    """Check if video is already processed"""
    relative_path = Path(video_path).relative_to(Path("data/raw_videos"))
    output_name = str(relative_path).replace("/", "_").replace("\\", "_")
    output_name = Path(output_name).stem + "_tracks.csv"
    output_csv = Path(output_dir) / output_name
    
    if output_csv.exists():
        try:
            df = pd.read_csv(output_csv)
            # Check if file is valid and not empty
            if len(df) > 0 and all(col in df.columns for col in ["frame", "id", "x", "y", "w", "h", "score"]):
                return True, output_csv, len(df), df['id'].nunique()
            else:
                print(f"⚠️ Invalid/empty CSV found: {output_csv}")
                return False, output_csv, 0, 0
        except Exception as e:
            print(f"⚠️ Corrupted CSV found: {output_csv} ({e})")
            return False, output_csv, 0, 0
    
    return False, output_csv, 0, 0
    """Create necessary directories"""
    dirs = [
        "data/raw_videos",
        "data/processed/tracks",
        "data/logs"
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"📁 Created: {dir_path}")


def main():
    """Main function to process all videos in raw_videos folder"""
    
    print("🚀 Step 1: Detection + Tracking")
    print("=" * 50)
    
    # Setup directories
    setup_directories()
    
    # Configuration
    VIDEO_DIR = "data/raw_videos"
    OUTPUT_DIR = "data/processed/tracks"
    CONFIDENCE_THRESHOLD = 0.5  # ปรับได้: 0.3=หลวม, 0.7=เข้มงวด
    
    # Find all video files (including subfolders)
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    video_files = []
    
    # Search in main directory and subfolders
    for ext in video_extensions:
        # Main directory
        video_files.extend(Path(VIDEO_DIR).glob(f"*{ext}"))
        # Subfolders (like fight/, normal/)
        video_files.extend(Path(VIDEO_DIR).glob(f"*/*{ext}"))
    
    if not video_files:
        print(f"❌ No video files found in {VIDEO_DIR}")
        print(f"💡 Searched for videos in:")
        print(f"   - {VIDEO_DIR}/*.{{mp4,avi,mov,mkv}}")
        print(f"   - {VIDEO_DIR}/*/*.{{mp4,avi,mov,mkv}}")
        
        # Show current directory structure
        print(f"\n📁 Current directory structure:")
        for item in Path(VIDEO_DIR).rglob("*"):
            if item.is_file():
                print(f"   📄 {item.relative_to(VIDEO_DIR)}")
            elif item.is_dir() and item != Path(VIDEO_DIR):
                print(f"   📁 {item.relative_to(VIDEO_DIR)}/")
        return
    
    print(f"📹 Found {len(video_files)} video files:")
    for video in video_files:
        print(f"   - {video.name}")
    
    # Process each video
    success_count = 0
    for video_path in video_files:
        # Create output filename (preserve folder structure in name)
        relative_path = video_path.relative_to(Path(VIDEO_DIR))
        output_name = str(relative_path).replace("/", "_").replace("\\", "_")
        output_name = Path(output_name).stem + "_tracks.csv"
        output_csv = Path(OUTPUT_DIR) / output_name
        
        # Skip if already processed
        if output_csv.exists():
            print(f"⏭️  Skipping {video_path.name} (already processed)")
            continue
        
        # Process video
        success = run_detection_tracking(
            str(video_path), 
            str(output_csv), 
            CONFIDENCE_THRESHOLD
        )
        
        if success:
            success_count += 1
            print(f"✅ Completed: {video_path.name}")
        else:
            print(f"❌ Failed: {video_path.name}")
        
        print("-" * 30)
    
    print(f"\n🎉 Step 1 Complete!")
    print(f"✅ Successfully processed: {success_count}/{len(video_files)} videos")
    print(f"📁 Results saved in: {OUTPUT_DIR}")
    
    # List output files
    csv_files = list(Path(OUTPUT_DIR).glob("*_tracks.csv"))
    if csv_files:
        print(f"\n📋 Generated files:")
        for csv_file in csv_files:
            print(f"   - {csv_file.name}")


if __name__ == "__main__":
    main()  