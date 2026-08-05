# scripts/step5_dataset_construction.py
# =====================================================
# Step 5: Dataset Construction + Augmentation + Balancing
# =====================================================

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import os

# =====================================================
# Annotation Loading
# =====================================================

def load_annotation(video_name, annotations_dir="data/annotations"):
    """Load frame-level annotations for a video"""
    # Remove prefix
    base_name = video_name.replace("fight_", "").replace("normal_", "")
    
    # Try different extensions
    for prefix in ["", "F_", "N_"]:
        ann_file = Path(annotations_dir) / f"{prefix}{base_name}.csv"
        if ann_file.exists():
            try:
                df = pd.read_csv(ann_file, header=None)
                return df[0].values  # Return label array
            except:
                continue
    
    # If no annotation, infer from video name
    if video_name.startswith("F_") or video_name.startswith("fight_"):
        # Fight video - assume some frames are fight
        return None  # Will use heuristic
    else:
        # Normal video - all frames are 0
        return np.zeros(10000)  # Large enough array

def get_sequence_label(video_name, start_frame, end_frame, annotations):
    """
    Determine label for a sequence based on annotation
    """
    if annotations is None:
        # No annotation - use video type
        if video_name.startswith("F_") or video_name.startswith("fight_"):
            return 1  # Fight video - assume fight
        else:
            return 0  # Normal video
    
    # Get labels for frame range
    try:
        frame_labels = annotations[start_frame:end_frame+1]
        
        if len(frame_labels) == 0:
            # Out of range - use video type
            return 1 if video_name.startswith("F_") else 0
        
        # Majority vote with threshold
        fight_ratio = np.sum(frame_labels) / len(frame_labels)
        
        # Label as fight if >= 70% frames are fight
        return 1 if fight_ratio >= 0.7 else 0
    except:
        # Error - use video type
        return 1 if video_name.startswith("F_") else 0

# =====================================================
# Data Augmentation
# =====================================================

def temporal_stretch(sequence, factor=1.0):
    """
    Stretch or compress sequence temporally
    factor < 1.0: compress (faster)
    factor > 1.0: stretch (slower)
    """
    if factor == 1.0:
        return sequence
    
    augmented = {}
    for key, values in sequence.items():
        if isinstance(values, np.ndarray) and len(values) > 0:
            # Resample to original length
            indices = np.linspace(0, len(values)-1, int(len(values)/factor))
            indices = np.clip(indices, 0, len(values)-1).astype(int)
            augmented[key] = values[indices]
            
            # Pad or trim to original length
            if len(augmented[key]) < len(values):
                # Pad
                pad_len = len(values) - len(augmented[key])
                augmented[key] = np.pad(augmented[key], (0, pad_len), mode='edge')
            elif len(augmented[key]) > len(values):
                # Trim
                augmented[key] = augmented[key][:len(values)]
        else:
            augmented[key] = values
    
    return augmented

def add_gaussian_noise(sequence, sigma=0.05):
    """Add Gaussian noise to features"""
    augmented = {}
    for key, values in sequence.items():
        if isinstance(values, np.ndarray) and len(values) > 0:
            if key in ['velocity_a', 'velocity_b', 'distance']:
                # Add noise
                mean_val = np.mean(np.abs(values))
                noise = np.random.normal(0, sigma * mean_val, values.shape)
                augmented[key] = values + noise
            else:
                augmented[key] = values
        else:
            augmented[key] = values
    
    return augmented

def horizontal_flip(sequence):
    """Flip sequence horizontally (mirror)"""
    augmented = {}
    for key, values in sequence.items():
        if isinstance(values, np.ndarray) and len(values) > 0:
            if 'direction' in key:
                # Flip direction
                augmented[key] = -values
            else:
                # Keep as is (velocity, distance unchanged by horizontal flip)
                augmented[key] = values
        else:
            augmented[key] = values
    
    return augmented

def augment_sequence(sequence, num_augmentations=2):
    """
    Create augmented versions of a sequence
    """
    augmented_sequences = [sequence]  # Original
    
    # Temporal stretch
    if num_augmentations >= 1:
        augmented_sequences.append(temporal_stretch(sequence.copy(), 0.9))  # Faster
    
    if num_augmentations >= 2:
        augmented_sequences.append(temporal_stretch(sequence.copy(), 1.1))  # Slower
    
    # Noise
    if num_augmentations >= 3:
        augmented_sequences.append(add_gaussian_noise(sequence.copy(), 0.05))
    
    # Flip
    if num_augmentations >= 4:
        augmented_sequences.append(horizontal_flip(sequence.copy()))
    
    return augmented_sequences

# =====================================================
# Dataset Construction
# =====================================================

def construct_dataset(sequences_file, annotations_dir, output_dir,
                     augment_fight=True, balance_classes=True):
    """
    Construct final dataset with labels, augmentation, and balancing
    """
    
    print("📦 STEP 5: DATASET CONSTRUCTION")
    print("=" * 60)
    
    print(f"\n📂 Input:")
    print(f"   Sequences: {sequences_file}")
    print(f"   Annotations: {annotations_dir}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load sequences
    print(f"\n⏳ Loading sequences...")
    with open(sequences_file, 'rb') as f:
        sequences = pickle.load(f)
    
    print(f"   Loaded: {len(sequences):,} sequences")
    
    # Add labels
    print(f"\n🏷️  Adding labels...")
    labeled_sequences = []
    
    # Cache annotations
    annotation_cache = {}
    
    for seq in tqdm(sequences, desc="Labeling"):
        video = seq['video']
        
        # Load annotation (cached)
        if video not in annotation_cache:
            annotation_cache[video] = load_annotation(video, annotations_dir)
        
        annotations = annotation_cache[video]
        
        # Get label
        label = get_sequence_label(
            video, 
            seq['start_frame'], 
            seq['end_frame'], 
            annotations
        )
        
        seq['label'] = label
        labeled_sequences.append(seq)
    
    # Count labels
    fight_seqs = [s for s in labeled_sequences if s['label'] == 1]
    normal_seqs = [s for s in labeled_sequences if s['label'] == 0]
    
    print(f"\n📊 Original Distribution:")
    print(f"   Fight: {len(fight_seqs):,} ({len(fight_seqs)/len(labeled_sequences)*100:.1f}%)")
    print(f"   Normal: {len(normal_seqs):,} ({len(normal_seqs)/len(labeled_sequences)*100:.1f}%)")
    print(f"   Ratio: 1:{len(normal_seqs)/len(fight_seqs):.2f}")
    
    # Augmentation
    if augment_fight:
        print(f"\n🔄 Augmenting fight sequences...")
        augmented_fight = []
        
        for seq in tqdm(fight_seqs, desc="Augmenting"):
            # Original + 2 augmented versions
            aug_seqs = augment_sequence(seq, num_augmentations=2)
            augmented_fight.extend(aug_seqs)
        
        print(f"   Fight sequences after augmentation: {len(augmented_fight):,} (×{len(augmented_fight)/len(fight_seqs):.1f})")
        
        fight_seqs = augmented_fight
    
    # Balancing
    if balance_classes:
        print(f"\n⚖️  Balancing classes...")
        
        target_size = min(len(fight_seqs), len(normal_seqs))
        
        # Undersample normal
        if len(normal_seqs) > target_size:
            normal_seqs = np.random.choice(normal_seqs, target_size, replace=False).tolist()
        
        # Oversample fight if needed
        if len(fight_seqs) < target_size:
            additional = target_size - len(fight_seqs)
            fight_seqs.extend(np.random.choice(fight_seqs, additional, replace=True).tolist())
        
        print(f"   Balanced size: {len(fight_seqs):,} fight, {len(normal_seqs):,} normal")
    
    # Combine
    final_sequences = fight_seqs + normal_seqs
    np.random.shuffle(final_sequences)
    
    print(f"\n📈 Final Dataset:")
    print(f"   Total sequences: {len(final_sequences):,}")
    print(f"   Fight: {len(fight_seqs):,} ({len(fight_seqs)/len(final_sequences)*100:.1f}%)")
    print(f"   Normal: {len(normal_seqs):,} ({len(normal_seqs)/len(final_sequences)*100:.1f}%)")
    
    # Convert to arrays
    print(f"\n🔧 Converting to arrays...")
    X_data = []
    y_data = []
    
    for seq in tqdm(final_sequences, desc="Converting"):
        # Stack features
        features = np.stack([
            seq['velocity_a'],
            seq['acceleration_a'],
            seq['direction_a'],
            seq['velocity_b'],
            seq['acceleration_b'],
            seq['direction_b'],
            seq['distance'],
            seq['distance_change'],
            seq['approach_velocity']
        ], axis=1)  # Shape: (64, 9)
        
        X_data.append(features)
        y_data.append(seq['label'])
    
    X_data = np.array(X_data)  # Shape: (N, 64, 9)
    y_data = np.array(y_data)  # Shape: (N,)
    
    print(f"   X shape: {X_data.shape}")
    print(f"   y shape: {y_data.shape}")
    
    # Train/Val/Test split
    print(f"\n✂️  Splitting dataset...")
    
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_data, y_data, test_size=0.15, random_state=42, stratify=y_data
    )
    
    # Second split: train vs val
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.15/0.85, random_state=42, stratify=y_temp
    )
    
    print(f"   Train: {X_train.shape[0]:,} ({np.sum(y_train==1):,} fight, {np.sum(y_train==0):,} normal)")
    print(f"   Val:   {X_val.shape[0]:,} ({np.sum(y_val==1):,} fight, {np.sum(y_val==0):,} normal)")
    print(f"   Test:  {X_test.shape[0]:,} ({np.sum(y_test==1):,} fight, {np.sum(y_test==0):,} normal)")
    
    # Normalization
    print(f"\n📏 Normalizing features...")
    
    scaler = StandardScaler()
    
    # Fit on training data
    X_train_flat = X_train.reshape(-1, X_train.shape[-1])
    scaler.fit(X_train_flat)
    
    # Transform all splits
    X_train_norm = scaler.transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
    X_test_norm = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)
    
    print(f"   ✅ Normalized to mean=0, std=1")
    
    # Save
    print(f"\n💾 Saving dataset...")
    
    output_file = Path(output_dir) / "fight_dataset.npz"
    np.savez(
        output_file,
        X_train=X_train_norm,
        y_train=y_train,
        X_val=X_val_norm,
        y_val=y_val,
        X_test=X_test_norm,
        y_test=y_test
    )
    
    # Save scaler
    scaler_file = Path(output_dir) / "scaler.pkl"
    with open(scaler_file, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"   Dataset: {output_file}")
    print(f"   Scaler: {scaler_file}")
    print(f"   Total size: {os.path.getsize(output_file) / 1024 / 1024:.1f} MB")
    
    print(f"\n✅ DATASET READY FOR TRAINING!")
    
    return X_train_norm, y_train, X_val_norm, y_val, X_test_norm, y_test

# =====================================================
# Main
# =====================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Construct final dataset')
    parser.add_argument('--sequences', type=str,
                       default='data/processed/features/feature_sequences_w64.pkl',
                       help='Feature sequences file')
    parser.add_argument('--annotations', type=str,
                       default='data/annotations',
                       help='Annotations directory')
    parser.add_argument('--output', type=str,
                       default='data/processed/datasets',
                       help='Output directory')
    parser.add_argument('--no-augment', action='store_true',
                       help='Skip augmentation')
    parser.add_argument('--no-balance', action='store_true',
                       help='Skip balancing')
    
    args = parser.parse_args()
    
    construct_dataset(
        sequences_file=args.sequences,
        annotations_dir=args.annotations,
        output_dir=args.output,
        augment_fight=not args.no_augment,
        balance_classes=not args.no_balance
    )

if __name__ == "__main__":
    main()