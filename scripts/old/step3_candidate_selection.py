# scripts/step3_candidate_selection.py
# =====================================================
# Step 3: Candidate Selection - Select Interacting Pairs/Groups
# =====================================================

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import os
from collections import defaultdict
import json

# =====================================================
# Configuration
# =====================================================

# Selection criteria
CRITERIA = {
    'max_distance': 200,        # pixels - คู่ที่อยู่ใกล้กัน < 200px
    'min_velocity': 2.0,        # pixels/frame - มีการเคลื่อนไหว
    'min_interaction_frames': 30,  # frames - โต้ตอบกันอย่างน้อย 30 เฟรม
    'max_pair_distance': 300,   # pixels - ระยะห่างสูงสุดของคู่
}

# =====================================================
# Helper Functions
# =====================================================

def extract_centroid(keypoints):
    """
    Extract centroid from keypoints (using shoulders + hips)
    """
    kp = np.array(keypoints).reshape(33, 3)
    
    # Use reliable landmarks: shoulders (11,12) and hips (23,24)
    reliable_indices = [11, 12, 23, 24]
    
    centroids = []
    for idx in reliable_indices:
        if kp[idx, 2] > 0.5:  # Good visibility
            centroids.append(kp[idx, :2])
    
    if len(centroids) > 0:
        return np.mean(centroids, axis=0)
    else:
        # Fallback to nose
        if kp[0, 2] > 0.5:
            return kp[0, :2]
        return None

def calculate_velocity(centroids):
    """
    Calculate velocity from centroid sequence
    """
    if len(centroids) < 2:
        return 0.0
    
    velocities = []
    for i in range(1, len(centroids)):
        if centroids[i] is not None and centroids[i-1] is not None:
            dx = centroids[i][0] - centroids[i-1][0]
            dy = centroids[i][1] - centroids[i-1][1]
            velocity = np.sqrt(dx**2 + dy**2)
            velocities.append(velocity)
    
    if len(velocities) > 0:
        return np.mean(velocities)
    return 0.0

def calculate_distance(centroid1, centroid2):
    """
    Calculate distance between two centroids
    """
    if centroid1 is None or centroid2 is None:
        return float('inf')
    
    return np.sqrt((centroid1[0] - centroid2[0])**2 + (centroid1[1] - centroid2[1])**2)

# =====================================================
# Main Selection Functions
# =====================================================

def extract_track_features(keypoints_file):
    """
    Extract features from a single track
    """
    with open(keypoints_file, 'rb') as f:
        data = pickle.load(f)
    
    if len(data) < 10:  # Too short
        return None
    
    # Extract centroids
    centroids = []
    frames = []
    
    for frame_data in data:
        centroid = extract_centroid(frame_data['keypoints'])
        if centroid is not None:
            # Convert normalized coords to pixel coords
            bbox = frame_data['bbox']
            x_pixel = bbox[0] + centroid[0] * bbox[2]
            y_pixel = bbox[1] + centroid[1] * bbox[3]
            centroids.append([x_pixel, y_pixel])
            frames.append(frame_data['frame'])
    
    if len(centroids) < 10:
        return None
    
    # Calculate features
    velocity = calculate_velocity(centroids)
    
    return {
        'centroids': centroids,
        'frames': frames,
        'velocity': velocity,
        'track_length': len(centroids)
    }

def find_interacting_pairs(video_tracks_dict, criteria):
    """
    Find pairs/groups of tracks that interact with each other
    """
    track_ids = list(video_tracks_dict.keys())
    
    if len(track_ids) < 2:
        return []
    
    pairs = []
    
    # Check all pairs
    for i in range(len(track_ids)):
        for j in range(i+1, len(track_ids)):
            track_a_id = track_ids[i]
            track_b_id = track_ids[j]
            
            track_a = video_tracks_dict[track_a_id]
            track_b = video_tracks_dict[track_b_id]
            
            # Find overlapping frames
            frames_a = set(track_a['frames'])
            frames_b = set(track_b['frames'])
            common_frames = sorted(frames_a & frames_b)
            
            if len(common_frames) < criteria['min_interaction_frames']:
                continue
            
            # Calculate distances during interaction
            distances = []
            for frame in common_frames:
                idx_a = track_a['frames'].index(frame)
                idx_b = track_b['frames'].index(frame)
                
                centroid_a = track_a['centroids'][idx_a]
                centroid_b = track_b['centroids'][idx_b]
                
                dist = calculate_distance(centroid_a, centroid_b)
                distances.append(dist)
            
            avg_distance = np.mean(distances)
            min_distance = np.min(distances)
            
            # Check if pair is interacting
            if min_distance < criteria['max_distance']:
                # Both have motion
                if (track_a['velocity'] > criteria['min_velocity'] or 
                    track_b['velocity'] > criteria['min_velocity']):
                    
                    pairs.append({
                        'track_a': track_a_id,
                        'track_b': track_b_id,
                        'common_frames': len(common_frames),
                        'avg_distance': avg_distance,
                        'min_distance': min_distance,
                        'velocity_a': track_a['velocity'],
                        'velocity_b': track_b['velocity'],
                        'interaction_score': (
                            len(common_frames) / 
                            (avg_distance + 1) * 
                            (track_a['velocity'] + track_b['velocity'])
                        )
                    })
    
    # Sort by interaction score
    pairs.sort(key=lambda x: x['interaction_score'], reverse=True)
    
    return pairs

def process_video(video_name, keypoints_dir, criteria):
    """
    Process all tracks from a video to find candidates
    """
    # Find all tracks for this video
    base_name = video_name.replace("fight_", "").replace("normal_", "")
    track_files = list(Path(keypoints_dir).glob(f"{base_name}_track_*.pkl"))
    
    if len(track_files) < 2:
        return None
    
    # Extract features for all tracks
    video_tracks = {}
    
    for track_file in track_files:
        track_id = int(track_file.stem.split('_track_')[1])
        features = extract_track_features(track_file)
        
        if features is not None:
            video_tracks[track_id] = features
    
    if len(video_tracks) < 2:
        return None
    
    # Find interacting pairs
    pairs = find_interacting_pairs(video_tracks, criteria)
    
    if len(pairs) == 0:
        return None
    
    return {
        'video': video_name,
        'total_tracks': len(video_tracks),
        'candidate_pairs': pairs,
        'top_pair': pairs[0] if pairs else None
    }

# =====================================================
# Batch Processing
# =====================================================

def select_candidates(keypoints_dir="data\processed\keypoints",
                     output_dir="data/processed/candidates",
                     criteria=CRITERIA):
    """
    Select candidate pairs/groups from all videos
    """
    
    print("🎯 STEP 3: CANDIDATE SELECTION")
    print("=" * 60)
    
    print(f"\n⚙️  Selection Criteria:")
    for key, value in criteria.items():
        print(f"   {key}: {value}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get unique video names
    keypoint_files = list(Path(keypoints_dir).glob("*_track_*.pkl"))
    
    video_names = set()
    for kp_file in keypoint_files:
        parts = kp_file.stem.split('_track_')
        if len(parts) == 2:
            video_names.add(parts[0])
    
    video_names = sorted(list(video_names))
    
    print(f"\n📹 Found {len(video_names)} unique videos")
    print(f"🔄 Processing...\n")
    
    # Process each video
    results = []
    videos_with_candidates = 0
    total_pairs = 0
    
    for video_name in tqdm(video_names, desc="Analyzing videos"):
        result = process_video(video_name, keypoints_dir, criteria)
        
        if result is not None:
            results.append(result)
            videos_with_candidates += 1
            total_pairs += len(result['candidate_pairs'])
    
    # Save results
    output_file = Path(output_dir) / "candidate_pairs.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n📊 RESULTS:")
    print(f"   Total videos: {len(video_names)}")
    print(f"   Videos with candidates: {videos_with_candidates} ({videos_with_candidates/len(video_names)*100:.1f}%)")
    print(f"   Total candidate pairs: {total_pairs}")
    print(f"   Avg pairs/video: {total_pairs/videos_with_candidates:.1f}")
    
    # Statistics
    if results:
        interaction_scores = [r['top_pair']['interaction_score'] for r in results if r['top_pair']]
        
        print(f"\n📈 Interaction Statistics:")
        print(f"   Mean score: {np.mean(interaction_scores):.2f}")
        print(f"   Median score: {np.median(interaction_scores):.2f}")
        print(f"   Max score: {np.max(interaction_scores):.2f}")
    
    # Save summary
    summary_df = pd.DataFrame([
        {
            'video': r['video'],
            'total_tracks': r['total_tracks'],
            'num_pairs': len(r['candidate_pairs']),
            'top_score': r['top_pair']['interaction_score'] if r['top_pair'] else 0,
            'top_pair': f"{r['top_pair']['track_a']}-{r['top_pair']['track_b']}" if r['top_pair'] else None
        }
        for r in results
    ])
    
    summary_df.to_csv(Path(output_dir) / "candidate_summary.csv", index=False)
    
    print(f"\n💾 Results saved:")
    print(f"   {output_file}")
    print(f"   {Path(output_dir) / 'candidate_summary.csv'}")
    
    # Top 10 videos with highest interaction
    if len(summary_df) > 0:
        print(f"\n🏆 Top 10 Videos with Highest Interaction:")
        top10 = summary_df.nlargest(10, 'top_score')
        print(top10[['video', 'num_pairs', 'top_score', 'top_pair']].to_string(index=False))
    
    return results

# =====================================================
# Main
# =====================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Select candidate interacting pairs')
    parser.add_argument('--keypoints-dir', type=str, default='data/processed/keypoints',
                       help='Directory containing keypoint files')
    parser.add_argument('--output-dir', type=str, default='data/processed/candidates',
                       help='Output directory')
    parser.add_argument('--max-distance', type=int, default=200,
                       help='Maximum distance for interaction (pixels)')
    parser.add_argument('--min-velocity', type=float, default=2.0,
                       help='Minimum velocity (pixels/frame)')
    
    args = parser.parse_args()
    
    criteria = CRITERIA.copy()
    criteria['max_distance'] = args.max_distance
    criteria['min_velocity'] = args.min_velocity
    
    select_candidates(
        keypoints_dir=args.keypoints_dir,
        output_dir=args.output_dir,
        criteria=criteria
    )

if __name__ == "__main__":
    main()