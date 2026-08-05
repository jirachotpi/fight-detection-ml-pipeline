# scripts/analyze_keypoint_quality.py
# =====================================================
# Complete Keypoint Quality Analysis
# =====================================================

import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# =====================================================
# Configuration
# =====================================================

# MediaPipe landmark names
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

# Landmark groups
LANDMARK_GROUPS = {
    'Face': list(range(0, 11)),
    'Upper Body': list(range(11, 23)),
    'Lower Body': list(range(23, 33))
}

# =====================================================
# Analysis Functions
# =====================================================

def analyze_visibility_statistics(keypoint_files, max_files=None):
    """
    1. Overall Visibility Statistics
    """
    print("📊 VISIBILITY STATISTICS")
    print("=" * 60)
    
    all_visibilities = []
    frame_count = 0
    
    files_to_process = keypoint_files[:max_files] if max_files else keypoint_files
    
    for kp_file in tqdm(files_to_process, desc="Processing files"):
        try:
            with open(kp_file, 'rb') as f:
                data = pickle.load(f)
            
            for frame_data in data:
                keypoints = np.array(frame_data['keypoints']).reshape(33, 3)
                visibilities = keypoints[:, 2]
                all_visibilities.extend(visibilities[visibilities > 0])
                frame_count += 1
        except Exception as e:
            print(f"⚠️  Error loading {kp_file.name}: {e}")
    
    if not all_visibilities:
        print("❌ No visibility data found")
        return None
    
    all_visibilities = np.array(all_visibilities)
    
    # Statistics
    print(f"\n📈 Overall Statistics:")
    print(f"   Files analyzed: {len(files_to_process)}")
    print(f"   Total frames: {frame_count:,}")
    print(f"   Total landmarks: {len(all_visibilities):,}")
    print(f"   Average visibility: {np.mean(all_visibilities):.3f}")
    print(f"   Median visibility: {np.median(all_visibilities):.3f}")
    print(f"   Std deviation: {np.std(all_visibilities):.3f}")
    print(f"   Min visibility: {np.min(all_visibilities):.3f}")
    print(f"   Max visibility: {np.max(all_visibilities):.3f}")
    
    # Distribution
    print(f"\n📊 Distribution:")
    high = np.sum(all_visibilities > 0.8)
    medium = np.sum((all_visibilities >= 0.5) & (all_visibilities <= 0.8))
    low = np.sum(all_visibilities < 0.5)
    total = len(all_visibilities)
    
    print(f"   High (>0.8):     {high:8,} ({high/total*100:5.1f}%)")
    print(f"   Medium (0.5-0.8): {medium:8,} ({medium/total*100:5.1f}%)")
    print(f"   Low (<0.5):      {low:8,} ({low/total*100:5.1f}%)")
    
    # Quality assessment
    avg_vis = np.mean(all_visibilities)
    print(f"\n💡 Quality Assessment:")
    if avg_vis > 0.8:
        print(f"   ✅ EXCELLENT - Very high quality keypoints")
    elif avg_vis > 0.6:
        print(f"   ✅ GOOD - High quality, suitable for analysis")
    elif avg_vis > 0.4:
        print(f"   ⚠️  FAIR - Moderate quality, may need filtering")
    else:
        print(f"   ❌ POOR - Low quality, consider re-processing")
    
    return all_visibilities


def analyze_per_landmark_statistics(keypoint_files, max_files=None):
    """
    2. Per-Landmark Statistics
    """
    print("\n" + "=" * 60)
    print("🎯 PER-LANDMARK STATISTICS")
    print("=" * 60)
    
    landmark_stats = {i: [] for i in range(33)}
    
    files_to_process = keypoint_files[:max_files] if max_files else keypoint_files
    
    for kp_file in tqdm(files_to_process, desc="Analyzing landmarks"):
        try:
            with open(kp_file, 'rb') as f:
                data = pickle.load(f)
            
            for frame_data in data:
                keypoints = np.array(frame_data['keypoints']).reshape(33, 3)
                for i in range(33):
                    if keypoints[i, 2] > 0:
                        landmark_stats[i].append(keypoints[i, 2])
        except:
            continue
    
    # Create summary table
    landmark_summary = []
    
    for i, values in landmark_stats.items():
        if values:
            landmark_summary.append({
                'ID': i,
                'Name': LANDMARK_NAMES[i],
                'Count': len(values),
                'Mean': np.mean(values),
                'Std': np.std(values),
                'Min': np.min(values),
                'Max': np.max(values)
            })
    
    df = pd.DataFrame(landmark_summary)
    df = df.sort_values('Mean', ascending=False)
    
    # Print by groups
    for group_name, indices in LANDMARK_GROUPS.items():
        print(f"\n📍 {group_name}:")
        group_df = df[df['ID'].isin(indices)].copy()
        
        for _, row in group_df.iterrows():
            quality_icon = "✅" if row['Mean'] > 0.7 else "⚠️" if row['Mean'] > 0.5 else "❌"
            print(f"   {quality_icon} {row['ID']:2d}. {row['Name']:20s}: "
                  f"μ={row['Mean']:.3f} σ={row['Std']:.3f} (n={row['Count']:,})")
    
    # Best and worst
    print(f"\n🏆 Top 5 Most Reliable Landmarks:")
    for _, row in df.head(5).iterrows():
        print(f"   {row['ID']:2d}. {row['Name']:20s}: {row['Mean']:.3f}")
    
    print(f"\n⚠️  Bottom 5 Least Reliable Landmarks:")
    for _, row in df.tail(5).iterrows():
        print(f"   {row['ID']:2d}. {row['Name']:20s}: {row['Mean']:.3f}")
    
    return df


def analyze_track_quality(keypoint_files, max_files=None):
    """
    3. Track Quality Report
    """
    print("\n" + "=" * 60)
    print("📋 TRACK QUALITY REPORT")
    print("=" * 60)
    
    quality_report = []
    
    files_to_process = keypoint_files[:max_files] if max_files else keypoint_files
    
    for kp_file in tqdm(files_to_process, desc="Analyzing tracks"):
        try:
            with open(kp_file, 'rb') as f:
                data = pickle.load(f)
            
            track_name = kp_file.stem
            total_frames = len(data)
            
            all_vis = []
            success_count = 0
            high_quality_count = 0
            
            for frame_data in data:
                keypoints = np.array(frame_data['keypoints']).reshape(33, 3)
                visibilities = keypoints[:, 2]
                valid_vis = visibilities[visibilities > 0]
                
                if len(valid_vis) > 0:
                    success_count += 1
                    frame_avg_vis = np.mean(valid_vis)
                    all_vis.append(frame_avg_vis)
                    
                    if frame_avg_vis > 0.7:
                        high_quality_count += 1
            
            quality_report.append({
                'track': track_name,
                'frames': total_frames,
                'success': success_count,
                'high_quality': high_quality_count,
                'success_rate': success_count / total_frames if total_frames > 0 else 0,
                'high_quality_rate': high_quality_count / total_frames if total_frames > 0 else 0,
                'avg_visibility': np.mean(all_vis) if all_vis else 0,
                'std_visibility': np.std(all_vis) if all_vis else 0
            })
        except Exception as e:
            continue
    
    if not quality_report:
        print("❌ No track data found")
        return None
    
    df = pd.DataFrame(quality_report)
    df = df.sort_values('avg_visibility', ascending=False)
    
    # Overall statistics
    print(f"\n📊 Overall Track Statistics:")
    print(f"   Total tracks: {len(df)}")
    print(f"   Avg frames/track: {df['frames'].mean():.1f}")
    print(f"   Avg success rate: {df['success_rate'].mean():.1%}")
    print(f"   Avg visibility: {df['avg_visibility'].mean():.3f}")
    
    # Quality distribution
    excellent = len(df[df['avg_visibility'] > 0.8])
    good = len(df[(df['avg_visibility'] >= 0.6) & (df['avg_visibility'] <= 0.8)])
    fair = len(df[(df['avg_visibility'] >= 0.4) & (df['avg_visibility'] < 0.6)])
    poor = len(df[df['avg_visibility'] < 0.4])
    
    print(f"\n📈 Quality Distribution:")
    print(f"   Excellent (>0.8):  {excellent:5d} ({excellent/len(df)*100:5.1f}%)")
    print(f"   Good (0.6-0.8):    {good:5d} ({good/len(df)*100:5.1f}%)")
    print(f"   Fair (0.4-0.6):    {fair:5d} ({fair/len(df)*100:5.1f}%)")
    print(f"   Poor (<0.4):       {poor:5d} ({poor/len(df)*100:5.1f}%)")
    
    # Top tracks
    print(f"\n🏆 Top 10 Highest Quality Tracks:")
    print(f"   {'Track':<40s} {'Frames':>8s} {'Success':>8s} {'Avg Vis':>8s}")
    print(f"   {'-'*40} {'-'*8} {'-'*8} {'-'*8}")
    for _, row in df.head(10).iterrows():
        print(f"   {row['track']:<40s} {row['frames']:8d} "
              f"{row['success_rate']:7.1%} {row['avg_visibility']:8.3f}")
    
    # Bottom tracks
    print(f"\n⚠️  Bottom 10 Lowest Quality Tracks:")
    print(f"   {'Track':<40s} {'Frames':>8s} {'Success':>8s} {'Avg Vis':>8s}")
    print(f"   {'-'*40} {'-'*8} {'-'*8} {'-'*8}")
    for _, row in df.tail(10).iterrows():
        print(f"   {row['track']:<40s} {row['frames']:8d} "
              f"{row['success_rate']:7.1%} {row['avg_visibility']:8.3f}")
    
    return df


def create_visualizations(all_visibilities, landmark_df, track_df, output_dir="data/logs"):
    """
    Create visualization plots
    """
    print("\n" + "=" * 60)
    print("📊 CREATING VISUALIZATIONS")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # 1. Visibility Distribution
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Keypoint Quality Analysis', fontsize=16, fontweight='bold')
    
    # 1.1 Overall visibility histogram
    axes[0, 0].hist(all_visibilities, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].axvline(np.mean(all_visibilities), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(all_visibilities):.3f}')
    axes[0, 0].set_xlabel('Visibility Score')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Overall Visibility Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 1.2 Per-landmark visibility
    landmark_df_sorted = landmark_df.sort_values('Mean', ascending=True)
    colors = ['red' if x < 0.5 else 'orange' if x < 0.7 else 'green' 
              for x in landmark_df_sorted['Mean']]
    
    axes[0, 1].barh(range(len(landmark_df_sorted)), landmark_df_sorted['Mean'], color=colors, alpha=0.7)
    axes[0, 1].set_yticks(range(len(landmark_df_sorted)))
    axes[0, 1].set_yticklabels(landmark_df_sorted['Name'], fontsize=6)
    axes[0, 1].set_xlabel('Average Visibility')
    axes[0, 1].set_title('Per-Landmark Visibility')
    axes[0, 1].axvline(0.7, color='blue', linestyle='--', alpha=0.5, label='Good threshold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='x')
    
    # 1.3 Track quality distribution
    axes[1, 0].hist(track_df['avg_visibility'], bins=30, alpha=0.7, 
                    color='lightcoral', edgecolor='black')
    axes[1, 0].axvline(track_df['avg_visibility'].mean(), color='red', linestyle='--',
                       label=f'Mean: {track_df["avg_visibility"].mean():.3f}')
    axes[1, 0].set_xlabel('Average Visibility')
    axes[1, 0].set_ylabel('Number of Tracks')
    axes[1, 0].set_title('Track Quality Distribution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 1.4 Track length vs quality
    axes[1, 1].scatter(track_df['frames'], track_df['avg_visibility'], 
                      alpha=0.5, s=20, c=track_df['avg_visibility'], 
                      cmap='RdYlGn', vmin=0, vmax=1)
    axes[1, 1].set_xlabel('Track Length (frames)')
    axes[1, 1].set_ylabel('Average Visibility')
    axes[1, 1].set_title('Track Length vs Quality')
    axes[1, 1].grid(True, alpha=0.3)
    
    cbar = plt.colorbar(axes[1, 1].collections[0], ax=axes[1, 1])
    cbar.set_label('Visibility')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, "keypoint_quality_analysis.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")
    
    plt.close()


def save_reports(landmark_df, track_df, output_dir="data/logs"):
    """
    Save detailed reports to CSV
    """
    print("\n💾 SAVING REPORTS")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Landmark report
    landmark_report_path = os.path.join(output_dir, "landmark_quality_report.csv")
    landmark_df.to_csv(landmark_report_path, index=False)
    print(f"   ✅ Landmark report: {landmark_report_path}")
    
    # Track report
    track_report_path = os.path.join(output_dir, "track_quality_report.csv")
    track_df.to_csv(track_report_path, index=False)
    print(f"   ✅ Track report: {track_report_path}")


# =====================================================
# Main Function
# =====================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze keypoint quality')
    parser.add_argument('--keypoints-dir', type=str, default='data/processed/keypoints',
                       help='Directory containing keypoint files')
    parser.add_argument('--max-files', type=int, default=None,
                       help='Maximum number of files to analyze (None = all)')
    parser.add_argument('--output-dir', type=str, default='data/logs',
                       help='Output directory for reports and plots')
    parser.add_argument('--no-plots', action='store_true',
                       help='Skip generating plots')
    
    args = parser.parse_args()
    
    print("🔍 KEYPOINT QUALITY ANALYSIS")
    print("=" * 60)
    print(f"Keypoints directory: {args.keypoints_dir}")
    print(f"Output directory: {args.output_dir}")
    
    # Find keypoint files
    keypoint_files = list(Path(args.keypoints_dir).glob("*.pkl"))
    
    if not keypoint_files:
        print(f"\n❌ No keypoint files found in {args.keypoints_dir}")
        print(f"💡 Run Step 2 first: python scripts/step2_extract_keypoints.py")
        return
    
    print(f"Found {len(keypoint_files)} keypoint files")
    
    if args.max_files:
        print(f"Analyzing first {args.max_files} files (use --max-files None for all)")
    else:
        print(f"Analyzing all files")
    
    print()
    
    # Run analyses
    all_visibilities = analyze_visibility_statistics(keypoint_files, args.max_files)
    
    if all_visibilities is None:
        return
    
    landmark_df = analyze_per_landmark_statistics(keypoint_files, args.max_files)
    track_df = analyze_track_quality(keypoint_files, args.max_files)
    
    # Create visualizations
    if not args.no_plots and landmark_df is not None and track_df is not None:
        create_visualizations(all_visibilities, landmark_df, track_df, args.output_dir)
    
    # Save reports
    if landmark_df is not None and track_df is not None:
        save_reports(landmark_df, track_df, args.output_dir)
    
    print("\n" + "=" * 60)
    print("✅ ANALYSIS COMPLETE!")
    print("=" * 60)
    print(f"\n📁 Check output in: {args.output_dir}")
    print(f"   - keypoint_quality_analysis.png")
    print(f"   - landmark_quality_report.csv")
    print(f"   - track_quality_report.csv")


if __name__ == "__main__":
    main()