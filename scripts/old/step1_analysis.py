# Step 1 Result Analysis Tools
# ============================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from pathlib import Path
import cv2

# ============================
# 1. STATISTICAL ANALYSIS
# ============================

def analyze_tracking_results(csv_dir="data/processed/tracks"):
    """Analyze all tracking CSV files"""
    
    print("📊 STEP 1 RESULTS ANALYSIS")
    print("=" * 50)
    
    csv_files = list(Path(csv_dir).glob("*_tracks.csv"))
    if not csv_files:
        print(f"❌ No CSV files found in {csv_dir}")
        return
    
    all_stats = []
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            video_name = csv_file.stem.replace("_tracks", "")
            
            if len(df) == 0:
                print(f"⚠️ {video_name}: Empty file")
                continue
            
            # Calculate statistics
            track_lengths = df['id'].value_counts()
            detections_per_frame = df.groupby('frame').size()
            
            stats = {
                'video': video_name,
                'total_detections': len(df),
                'unique_tracks': df['id'].nunique(),
                'total_frames': df['frame'].max() - df['frame'].min() + 1,
                'min_track_length': track_lengths.min(),
                'max_track_length': track_lengths.max(),
                'avg_track_length': track_lengths.mean(),
                'median_track_length': track_lengths.median(),
                'avg_people_per_frame': detections_per_frame.mean(),
                'max_people_per_frame': detections_per_frame.max(),
                'short_tracks': sum(track_lengths < 30),  # < 1 second
                'medium_tracks': sum((track_lengths >= 30) & (track_lengths < 300)),  # 1-10 seconds
                'long_tracks': sum(track_lengths >= 300)  # > 10 seconds
            }
            
            all_stats.append(stats)
            
            # Print individual video stats
            print(f"\n🎬 {video_name}:")
            print(f"   📊 Detections: {stats['total_detections']:,}")
            print(f"   👥 Unique tracks: {stats['unique_tracks']}")
            print(f"   🎞️  Frames: {stats['total_frames']}")
            print(f"   📏 Track lengths: {stats['min_track_length']}-{stats['max_track_length']} (avg: {stats['avg_track_length']:.1f})")
            print(f"   👥 Avg people/frame: {stats['avg_people_per_frame']:.1f} (max: {stats['max_people_per_frame']})")
            print(f"   🏷️  Track distribution: {stats['short_tracks']} short, {stats['medium_tracks']} medium, {stats['long_tracks']} long")
            
            # Quality assessment
            quality_issues = []
            if stats['avg_people_per_frame'] > 10:
                quality_issues.append("Too many detections per frame")
            if stats['unique_tracks'] > stats['avg_people_per_frame'] * 10:
                quality_issues.append("Too many track switches")
            if stats['short_tracks'] > stats['unique_tracks'] * 0.7:
                quality_issues.append("Too many short tracks")
            
            if quality_issues:
                print(f"   ⚠️  Issues: {', '.join(quality_issues)}")
            else:
                print(f"   ✅ Quality: Good")
                
        except Exception as e:
            print(f"❌ Error reading {csv_file}: {e}")
    
    # Overall summary
    if all_stats:
        df_stats = pd.DataFrame(all_stats)
        print(f"\n📋 OVERALL SUMMARY ({len(all_stats)} videos):")
        print(f"   🎯 Total detections: {df_stats['total_detections'].sum():,}")
        print(f"   👥 Total tracks: {df_stats['unique_tracks'].sum()}")
        print(f"   📊 Avg detections/video: {df_stats['total_detections'].mean():.0f}")
        print(f"   👥 Avg tracks/video: {df_stats['unique_tracks'].mean():.1f}")
        print(f"   📏 Avg track length: {df_stats['avg_track_length'].mean():.1f}")
        
        return df_stats
    
    return None


# ============================
# 2. VISUAL ANALYSIS
# ============================

def create_debug_video(video_path, csv_path, output_path, 
                      start_frame=0, num_frames=300, fps=30):
    """Create debug video with bounding boxes and track IDs"""
    
    print(f"🎥 Creating debug video for {Path(video_path).name}")
    
    # Load tracking data
    df = pd.read_csv(csv_path)
    
    # Open input video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return False
    
    # Get video properties
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Colors for different track IDs (cycling through colors)
    colors = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
        (128, 0, 128),  # Purple
        (255, 165, 0),  # Orange
    ]
    
    frame_id = 0
    frames_written = 0
    
    # Skip to start frame
    for _ in range(start_frame):
        ret, frame = cap.read()
        if not ret:
            break
        frame_id += 1
    
    print(f"📊 Processing frames {start_frame} to {start_frame + num_frames}")
    
    while frames_written < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_id += 1
        
        # Get tracks for current frame
        frame_tracks = df[df['frame'] == frame_id]
        
        # Draw bounding boxes and track IDs
        for _, track in frame_tracks.iterrows():
            track_id = int(track['id'])
            x, y, w, h = int(track['x']), int(track['y']), int(track['w']), int(track['h'])
            score = track['score']
            
            # Choose color based on track ID
            color = colors[track_id % len(colors)]
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw track ID and confidence
            label = f"ID:{track_id} ({score:.2f})"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
            
            # Background for text
            cv2.rectangle(frame, (x, y - label_size[1] - 10), 
                         (x + label_size[0], y), color, -1)
            
            # Text
            cv2.putText(frame, label, (x, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Add frame info
        info_text = f"Frame: {frame_id} | Tracks: {len(frame_tracks)}"
        cv2.putText(frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(frame)
        frames_written += 1
    
    cap.release()
    out.release()
    
    print(f"✅ Debug video saved: {output_path}")
    print(f"📊 Processed {frames_written} frames")
    return True


# ============================
# 3. TRACK VISUALIZATION
# ============================

def plot_tracking_analysis(csv_path, save_plots=True):
    """Create visualization plots for tracking analysis"""
    
    df = pd.read_csv(csv_path)
    video_name = Path(csv_path).stem.replace("_tracks", "")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Tracking Analysis: {video_name}', fontsize=16)
    
    # 1. Track length distribution
    track_lengths = df['id'].value_counts()
    axes[0, 0].hist(track_lengths, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Track Length Distribution')
    axes[0, 0].set_xlabel('Track Length (frames)')
    axes[0, 0].set_ylabel('Number of Tracks')
    axes[0, 0].axvline(track_lengths.mean(), color='red', linestyle='--', 
                      label=f'Mean: {track_lengths.mean():.1f}')
    axes[0, 0].legend()
    
    # 2. People per frame over time
    detections_per_frame = df.groupby('frame').size()
    axes[0, 1].plot(detections_per_frame.index, detections_per_frame.values, 
                   color='green', alpha=0.7)
    axes[0, 1].set_title('People Count Over Time')
    axes[0, 1].set_xlabel('Frame')
    axes[0, 1].set_ylabel('Number of People')
    axes[0, 1].axhline(detections_per_frame.mean(), color='red', linestyle='--',
                      label=f'Mean: {detections_per_frame.mean():.1f}')
    axes[0, 1].legend()
    
    # 3. Track ID timeline
    top_tracks = track_lengths.head(20)  # Show top 20 longest tracks
    for i, (track_id, length) in enumerate(top_tracks.items()):
        track_frames = df[df['id'] == track_id]['frame'].values
        y_pos = [i] * len(track_frames)
        axes[1, 0].scatter(track_frames, y_pos, s=1, alpha=0.6, label=f'ID {track_id}')
    
    axes[1, 0].set_title('Track Timeline (Top 20 longest tracks)')
    axes[1, 0].set_xlabel('Frame')
    axes[1, 0].set_ylabel('Track Index')
    
    # 4. Confidence score distribution
    axes[1, 1].hist(df['score'], bins=30, alpha=0.7, color='orange', edgecolor='black')
    axes[1, 1].set_title('Detection Confidence Distribution')
    axes[1, 1].set_xlabel('Confidence Score')
    axes[1, 1].set_ylabel('Number of Detections')
    axes[1, 1].axvline(df['score'].mean(), color='red', linestyle='--',
                      label=f'Mean: {df["score"].mean():.3f}')
    axes[1, 1].legend()
    
    plt.tight_layout()
    
    if save_plots:
        output_path = f"data/logs/{video_name}_analysis.png"
        os.makedirs("data/logs", exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"📊 Analysis plots saved: {output_path}")
    
    plt.show()


# ============================
# 4. MAIN ANALYSIS FUNCTION
# ============================

def analyze_step1_results():
    """Main function to analyze Step 1 results"""
    
    print("🔍 ANALYZING STEP 1 RESULTS")
    print("=" * 40)
    
    # 1. Statistical analysis
    stats_df = analyze_tracking_results()
    
    if stats_df is None:
        return
    
    # 2. Ask user which video to analyze in detail
    csv_files = list(Path("data/processed/tracks").glob("*_tracks.csv"))
    
    print(f"\n🎯 SELECT VIDEO FOR DETAILED ANALYSIS:")
    for i, csv_file in enumerate(csv_files):
        video_name = csv_file.stem.replace("_tracks", "")
        print(f"   {i+1}. {video_name}")
    
    try:
        choice = int(input(f"\nEnter number (1-{len(csv_files)}), or 0 to skip: "))
        
        if 1 <= choice <= len(csv_files):
            selected_csv = csv_files[choice-1]
            video_name = selected_csv.stem.replace("_tracks", "")
            
            print(f"\n🎬 Analyzing: {video_name}")
            
            # Create plots
            plot_tracking_analysis(selected_csv)
            
            # Ask if user wants debug video
            create_debug = input("\n🎥 Create debug video? (y/n): ").lower().startswith('y')
            
            if create_debug:
                # Find corresponding video file
                video_path = None
                video_dirs = ["data/raw_videos", "data/raw_videos/fight", "data/raw_videos/normal"]
                video_extensions = [".mp4", ".avi", ".mov", ".mkv"]
                
                for video_dir in video_dirs:
                    for ext in video_extensions:
                        possible_path = Path(video_dir) / f"{video_name}{ext}"
                        if possible_path.exists():
                            video_path = str(possible_path)
                            break
                    if video_path:
                        break
                
                if video_path:
                    output_video = f"data/logs/{video_name}_debug.mp4"
                    
                    # Get parameters
                    start_frame = int(input("Start frame (default 0): ") or "0")
                    num_frames = int(input("Number of frames (default 300): ") or "300")
                    
                    create_debug_video(video_path, selected_csv, output_video, 
                                     start_frame, num_frames)
                else:
                    print(f"❌ Cannot find video file for {video_name}")
        
    except (ValueError, KeyboardInterrupt):
        print("\n⏭️ Skipping detailed analysis")
    
    # 3. Overall recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    
    avg_tracks = stats_df['unique_tracks'].mean()
    avg_detections = stats_df['total_detections'].mean()
    avg_people = stats_df['avg_people_per_frame'].mean()
    
    if avg_people > 8:
        print("   ⚠️ High detection rate - consider increasing confidence threshold")
    elif avg_people < 1:
        print("   ⚠️ Low detection rate - consider decreasing confidence threshold")
    else:
        print("   ✅ Detection rate looks good")
    
    if avg_tracks > avg_people * 5:
        print("   ⚠️ Many track switches - consider adjusting tracking parameters")
    else:
        print("   ✅ Tracking stability looks good")
    
    print("   🚀 Ready for Step 2: Keypoint Extraction!")


if __name__ == "__main__":
    analyze_step1_results()