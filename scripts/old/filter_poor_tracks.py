# scripts/filter_poor_tracks.py
# =====================================================
# Filter out poor quality tracks
# =====================================================

import pandas as pd
import shutil
from pathlib import Path
from tqdm import tqdm
import os

def filter_tracks(quality_report_path="data/logs/track_quality_report.csv",
                 keypoints_dir="data/processed/keypoints",
                 output_dir="data/processed/keypoints_filtered",
                 backup_dir="data/processed/keypoints_backup"):
    """
    Filter tracks based on quality criteria
    """
    
    print("🔍 FILTERING POOR QUALITY TRACKS")
    print("=" * 60)
    
    # Load quality report
    df = pd.read_csv(quality_report_path)
    
    print(f"📊 Original Statistics:")
    print(f"   Total tracks: {len(df):,}")
    print(f"   Avg visibility: {df['avg_visibility'].mean():.3f}")
    print(f"   Avg success rate: {df['success_rate'].mean():.1%}")
    
    # Define filtering criteria
    criteria = {
        'min_visibility': 0.4,      # Visibility >= 40%
        'min_success_rate': 0.2,    # Success rate >= 20%
        'min_frames': 30,           # At least 30 frames (1 sec)
    }
    
    print(f"\n⚙️  Filter Criteria:")
    print(f"   Min visibility: {criteria['min_visibility']}")
    print(f"   Min success rate: {criteria['min_success_rate']}")
    print(f"   Min frames: {criteria['min_frames']}")
    
    # Apply filters
    good_tracks = df[
        (df['avg_visibility'] >= criteria['min_visibility']) &
        (df['success_rate'] >= criteria['min_success_rate']) &
        (df['frames'] >= criteria['min_frames'])
    ]
    
    poor_tracks = df[
        (df['avg_visibility'] < criteria['min_visibility']) |
        (df['success_rate'] < criteria['min_success_rate']) |
        (df['frames'] < criteria['min_frames'])
    ]
    
    print(f"\n📈 Filtering Results:")
    print(f"   ✅ Good tracks: {len(good_tracks):,} ({len(good_tracks)/len(df)*100:.1f}%)")
    print(f"   ❌ Poor tracks: {len(poor_tracks):,} ({len(poor_tracks)/len(df)*100:.1f}%)")
    
    # Quality improvement
    print(f"\n💡 Quality Improvement:")
    print(f"   Before: avg_vis={df['avg_visibility'].mean():.3f}, success={df['success_rate'].mean():.1%}")
    print(f"   After:  avg_vis={good_tracks['avg_visibility'].mean():.3f}, success={good_tracks['success_rate'].mean():.1%}")
    
    # Ask for confirmation
    print(f"\n⚠️  This will:")
    print(f"   1. Move {len(poor_tracks):,} poor tracks to backup")
    print(f"   2. Keep {len(good_tracks):,} good tracks for Step 3")
    
    confirm = input("\n❓ Proceed with filtering? (yes/no): ")
    
    if confirm.lower() != 'yes':
        print("❌ Cancelled")
        return
    
    # Create directories
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(backup_dir, exist_ok=True)
    
    print(f"\n📁 Moving files...")
    
    # Move good tracks
    good_count = 0
    for track_name in tqdm(good_tracks['track'], desc="Moving good tracks"):
        src = Path(keypoints_dir) / f"{track_name}.pkl"
        if src.exists():
            dst = Path(output_dir) / f"{track_name}.pkl"
            shutil.copy2(src, dst)
            good_count += 1
    
    # Move poor tracks to backup
    poor_count = 0
    for track_name in tqdm(poor_tracks['track'], desc="Backing up poor tracks"):
        src = Path(keypoints_dir) / f"{track_name}.pkl"
        if src.exists():
            dst = Path(backup_dir) / f"{track_name}.pkl"
            shutil.move(src, dst)
            poor_count += 1
    
    print(f"\n✅ Filtering Complete!")
    print(f"   Moved to filtered: {good_count:,} tracks")
    print(f"   Moved to backup: {poor_count:,} tracks")
    
    # Save filtered track list
    good_tracks.to_csv("data/logs/good_tracks.csv", index=False)
    poor_tracks.to_csv("data/logs/poor_tracks.csv", index=False)
    
    print(f"\n📋 Lists saved:")
    print(f"   - data/logs/good_tracks.csv")
    print(f"   - data/logs/poor_tracks.csv")
    
    print(f"\n💡 Next Steps:")
    print(f"   Use 'data/processed/keypoints_filtered' for Step 3")
    print(f"   Backup is in 'data/processed/keypoints_backup' (can delete if needed)")

if __name__ == "__main__":
    filter_tracks()