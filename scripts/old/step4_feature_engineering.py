# scripts/step4_feature_engineering.py
# =====================================================
# Step 4: Motion & Interaction Feature Engineering
# =====================================================

import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import os

# =====================================================
# Feature Extraction Functions
# =====================================================

def extract_centroid(keypoints, bbox):
    """Extract centroid from keypoints (pixel coordinates)"""
    kp = np.array(keypoints).reshape(33, 3)
    
    # Use shoulders (11,12) and hips (23,24)
    reliable_indices = [11, 12, 23, 24]
    
    centroids = []
    for idx in reliable_indices:
        if kp[idx, 2] > 0.5:  # Good visibility
            x_pixel = bbox[0] + kp[idx, 0] * bbox[2]
            y_pixel = bbox[1] + kp[idx, 1] * bbox[3]
            centroids.append([x_pixel, y_pixel])
    
    if len(centroids) > 0:
        return np.mean(centroids, axis=0)
    
    # Fallback to nose
    if kp[0, 2] > 0.5:
        x_pixel = bbox[0] + kp[0, 0] * bbox[2]
        y_pixel = bbox[1] + kp[0, 1] * bbox[3]
        return np.array([x_pixel, y_pixel])
    
    return None

def load_track_centroids(keypoints_file):
    """Load centroids for a track"""
    try:
        with open(keypoints_file, 'rb') as f:
            data = pickle.load(f)
        
        centroids = []
        frames = []
        
        for frame_data in data:
            centroid = extract_centroid(frame_data['keypoints'], frame_data['bbox'])
            if centroid is not None:
                centroids.append(centroid)
                frames.append(frame_data['frame'])
        
        return np.array(centroids), np.array(frames)
    except:
        return None, None

def calculate_motion_features(centroids, window_size=5):
    """
    Calculate motion features from centroid sequence
    
    Returns dict with:
    - velocities: frame-to-frame velocities
    - accelerations: frame-to-frame accelerations
    - directions: movement directions (radians)
    """
    if len(centroids) < 2:
        return None
    
    # Velocities
    velocities = []
    for i in range(1, len(centroids)):
        dx = centroids[i, 0] - centroids[i-1, 0]
        dy = centroids[i, 1] - centroids[i-1, 1]
        velocity = np.sqrt(dx**2 + dy**2)
        velocities.append(velocity)
    
    velocities = np.array(velocities)
    
    # Accelerations (change in velocity)
    accelerations = []
    for i in range(1, len(velocities)):
        accel = velocities[i] - velocities[i-1]
        accelerations.append(abs(accel))
    
    accelerations = np.array(accelerations)
    
    # Directions (angle of movement)
    directions = []
    for i in range(1, len(centroids)):
        dx = centroids[i, 0] - centroids[i-1, 0]
        dy = centroids[i, 1] - centroids[i-1, 1]
        if dx != 0 or dy != 0:
            direction = np.arctan2(dy, dx)
            directions.append(direction)
        else:
            directions.append(0)
    
    directions = np.array(directions)
    
    return {
        'velocities': velocities,
        'accelerations': accelerations if len(accelerations) > 0 else np.array([0]),
        'directions': directions
    }

def calculate_interaction_features(centroids_a, centroids_b, frames_a, frames_b):
    """
    Calculate interaction features between two tracks
    
    Returns:
    - distances: frame-by-frame distances
    - distance_changes: rate of distance change
    - approach_velocities: velocity of approach
    """
    # Find common frames
    common_frames = sorted(set(frames_a) & set(frames_b))
    
    if len(common_frames) < 2:
        return None
    
    distances = []
    for frame in common_frames:
        idx_a = np.where(frames_a == frame)[0][0]
        idx_b = np.where(frames_b == frame)[0][0]
        
        dist = np.sqrt(
            (centroids_a[idx_a, 0] - centroids_b[idx_b, 0])**2 +
            (centroids_a[idx_a, 1] - centroids_b[idx_b, 1])**2
        )
        distances.append(dist)
    
    distances = np.array(distances)
    
    # Distance changes
    distance_changes = []
    for i in range(1, len(distances)):
        change = distances[i] - distances[i-1]
        distance_changes.append(change)
    
    distance_changes = np.array(distance_changes)
    
    # Approach velocity (negative = approaching, positive = moving apart)
    approach_velocities = -distance_changes  # Negative change = getting closer
    
    return {
        'distances': distances,
        'distance_changes': distance_changes,
        'approach_velocities': approach_velocities,
        'common_frames': np.array(common_frames)
    }

def extract_pair_features(video_name, pair_info, keypoints_dir):
    """
    Extract features for a pair of tracks
    """
    # Get base name
    base_name = video_name.replace("fight_", "").replace("normal_", "")
    
    # Load tracks
    track_a_file = Path(keypoints_dir) / f"{base_name}_track_{pair_info['track_a']}.pkl"
    track_b_file = Path(keypoints_dir) / f"{base_name}_track_{pair_info['track_b']}.pkl"
    
    if not track_a_file.exists() or not track_b_file.exists():
        return None
    
    # Load centroids
    centroids_a, frames_a = load_track_centroids(track_a_file)
    centroids_b, frames_b = load_track_centroids(track_b_file)
    
    if centroids_a is None or centroids_b is None:
        return None
    
    if len(centroids_a) < 10 or len(centroids_b) < 10:
        return None
    
    # Calculate motion features for each track
    motion_a = calculate_motion_features(centroids_a)
    motion_b = calculate_motion_features(centroids_b)
    
    if motion_a is None or motion_b is None:
        return None
    
    # Calculate interaction features
    interaction = calculate_interaction_features(centroids_a, centroids_b, frames_a, frames_b)
    
    if interaction is None:
        return None
    
    return {
        'video': video_name,
        'pair': f"{pair_info['track_a']}-{pair_info['track_b']}",
        'motion_a': motion_a,
        'motion_b': motion_b,
        'interaction': interaction,
        'frames': interaction['common_frames']
    }

# =====================================================
# Sequence Creation (Sliding Window)
# =====================================================

def create_sequences(features, window_size=64, overlap=0.5):
    """
    Create sliding window sequences from features
    """
    motion_a = features['motion_a']
    motion_b = features['motion_b']
    interaction = features['interaction']
    frames = features['frames']
    
    # Align all features to common frames
    min_len = min(
        len(motion_a['velocities']),
        len(motion_b['velocities']),
        len(interaction['distances'])
    )
    
    if min_len < window_size:
        return []
    
    sequences = []
    step = int(window_size * (1 - overlap))
    
    for start_idx in range(0, min_len - window_size + 1, step):
        end_idx = start_idx + window_size
        
        # Extract window
        sequence_features = {
            # Motion features for track A
            'velocity_a': motion_a['velocities'][start_idx:end_idx],
            'acceleration_a': motion_a['accelerations'][start_idx:min(end_idx, len(motion_a['accelerations']))],
            'direction_a': motion_a['directions'][start_idx:end_idx],
            
            # Motion features for track B
            'velocity_b': motion_b['velocities'][start_idx:end_idx],
            'acceleration_b': motion_b['accelerations'][start_idx:min(end_idx, len(motion_b['accelerations']))],
            'direction_b': motion_b['directions'][start_idx:end_idx],
            
            # Interaction features
            'distance': interaction['distances'][start_idx:end_idx],
            'distance_change': interaction['distance_changes'][start_idx:min(end_idx, len(interaction['distance_changes']))],
            'approach_velocity': interaction['approach_velocities'][start_idx:min(end_idx, len(interaction['approach_velocities']))],
            
            # Metadata
            'start_frame': frames[start_idx],
            'end_frame': frames[end_idx-1] if end_idx <= len(frames) else frames[-1],
            'video': features['video'],
            'pair': features['pair']
        }
        
        # Pad if needed
        for key in ['acceleration_a', 'acceleration_b', 'distance_change', 'approach_velocity']:
            if len(sequence_features[key]) < window_size:
                pad_len = window_size - len(sequence_features[key])
                sequence_features[key] = np.pad(
                    sequence_features[key], 
                    (0, pad_len), 
                    mode='edge'
                )
        
        sequences.append(sequence_features)
    
    return sequences

# =====================================================
# Main Processing
# =====================================================

def process_all_pairs(candidates_file, keypoints_dir, output_dir, 
                     window_size=64, overlap=0.5):
    """
    Process all candidate pairs to extract features
    """
    
    print("⚙️  STEP 4: FEATURE ENGINEERING")
    print("=" * 60)
    
    print(f"\n📂 Input:")
    print(f"   Candidates: {candidates_file}")
    print(f"   Keypoints: {keypoints_dir}")
    print(f"   Window size: {window_size}")
    print(f"   Overlap: {overlap}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load candidates
    with open(candidates_file, 'r') as f:
        candidates = json.load(f)
    
    print(f"\n📊 Loaded {len(candidates)} videos with candidates")
    
    total_pairs = sum(len(v['candidate_pairs']) for v in candidates)
    print(f"   Total pairs: {total_pairs:,}")
    
    # Process all pairs
    all_sequences = []
    successful_pairs = 0
    failed_pairs = 0
    
    print(f"\n🔄 Processing pairs...")
    
    for video_data in tqdm(candidates, desc="Videos"):
        video_name = video_data['video']
        
        for pair_info in video_data['candidate_pairs']:
            # Extract features
            features = extract_pair_features(video_name, pair_info, keypoints_dir)
            
            if features is None:
                failed_pairs += 1
                continue
            
            # Create sequences
            sequences = create_sequences(features, window_size, overlap)
            
            if len(sequences) == 0:
                failed_pairs += 1
                continue
            
            all_sequences.extend(sequences)
            successful_pairs += 1
    
    print(f"\n📈 Results:")
    print(f"   Successful pairs: {successful_pairs:,} ({successful_pairs/total_pairs*100:.1f}%)")
    print(f"   Failed pairs: {failed_pairs:,}")
    print(f"   Total sequences: {len(all_sequences):,}")
    print(f"   Avg sequences/pair: {len(all_sequences)/successful_pairs:.1f}")
    
    # Save sequences
    output_file = Path(output_dir) / f"feature_sequences_w{window_size}.pkl"
    with open(output_file, 'wb') as f:
        pickle.dump(all_sequences, f)
    
    print(f"\n💾 Saved: {output_file}")
    print(f"   Size: {os.path.getsize(output_file) / 1024 / 1024:.1f} MB")
    
    # Statistics
    if len(all_sequences) > 0:
        # Sample sequence
        sample = all_sequences[0]
        
        print(f"\n📊 Sequence Statistics:")
        print(f"   Features per sequence:")
        for key in ['velocity_a', 'velocity_b', 'distance']:
            if key in sample:
                print(f"      {key}: {len(sample[key])} values")
        
        # Video distribution
        videos = [s['video'] for s in all_sequences]
        fight_seqs = sum(1 for v in videos if v.startswith('F_'))
        normal_seqs = sum(1 for v in videos if v.startswith('N_'))
        
        print(f"\n📋 Distribution:")
        print(f"   Fight sequences: {fight_seqs:,} ({fight_seqs/len(all_sequences)*100:.1f}%)")
        print(f"   Normal sequences: {normal_seqs:,} ({normal_seqs/len(all_sequences)*100:.1f}%)")
        print(f"   Ratio: 1:{normal_seqs/fight_seqs:.2f}")
    
    return all_sequences

# =====================================================
# Main
# =====================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract motion & interaction features')
    parser.add_argument('--candidates', type=str,
                       default='data/processed/candidates/candidate_pairs_filtered.json',
                       help='Candidate pairs JSON')
    parser.add_argument('--keypoints-dir', type=str,
                       default='data/processed/keypoints',
                       help='Keypoints directory')
    parser.add_argument('--output-dir', type=str,
                       default='data/processed/features',
                       help='Output directory')
    parser.add_argument('--window-size', type=int, default=64,
                       help='Sliding window size (frames)')
    parser.add_argument('--overlap', type=float, default=0.5,
                       help='Window overlap ratio')
    
    args = parser.parse_args()
    
    process_all_pairs(
        candidates_file=args.candidates,
        keypoints_dir=args.keypoints_dir,
        output_dir=args.output_dir,
        window_size=args.window_size,
        overlap=args.overlap
    )

if __name__ == "__main__":
    main()