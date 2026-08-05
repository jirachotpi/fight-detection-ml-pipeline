# scripts/step3b_filter_top_pairs.py
# =====================================================
# Step 3b: Filter Top-K Interaction Pairs per Video
# =====================================================

import json
import pandas as pd
import numpy as np
from pathlib import Path
import argparse

def filter_top_k_pairs(input_file, output_file, top_k=20, 
                       min_score=None, max_pairs_total=None):
    """
    Filter to keep only top-K pairs per video
    
    Args:
        input_file: Input candidate pairs JSON
        output_file: Output filtered JSON
        top_k: Number of top pairs to keep per video
        min_score: Minimum interaction score (optional)
        max_pairs_total: Maximum total pairs across all videos (optional)
    """
    
    print("🔍 FILTERING TOP-K INTERACTION PAIRS")
    print("=" * 60)
    
    # Load data
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    print(f"\n📊 Original Statistics:")
    total_pairs_orig = sum(len(v['candidate_pairs']) for v in data)
    print(f"   Videos: {len(data)}")
    print(f"   Total pairs: {total_pairs_orig:,}")
    print(f"   Avg pairs/video: {total_pairs_orig/len(data):.1f}")
    
    # Filter by top-K per video
    filtered = []
    all_pairs = []
    
    for video_data in data:
        pairs = video_data['candidate_pairs']
        
        if not pairs:
            continue
        
        # Sort by interaction score
        sorted_pairs = sorted(pairs, key=lambda x: x['interaction_score'], reverse=True)
        
        # Apply min_score filter if specified
        if min_score:
            sorted_pairs = [p for p in sorted_pairs if p['interaction_score'] >= min_score]
        
        # Take top-K
        top_pairs = sorted_pairs[:top_k]
        
        if len(top_pairs) > 0:
            filtered.append({
                'video': video_data['video'],
                'total_tracks': video_data['total_tracks'],
                'candidate_pairs': top_pairs,
                'top_pair': top_pairs[0]
            })
            
            # Collect all pairs with video info for global filtering
            for pair in top_pairs:
                all_pairs.append({
                    'video': video_data['video'],
                    'pair': pair
                })
    
    # Global filtering by total count (if specified)
    if max_pairs_total and len(all_pairs) > max_pairs_total:
        print(f"\n⚠️  Applying global limit: {max_pairs_total} pairs")
        
        # Sort all pairs globally
        all_pairs.sort(key=lambda x: x['pair']['interaction_score'], reverse=True)
        all_pairs = all_pairs[:max_pairs_total]
        
        # Reconstruct filtered list
        video_pairs = {}
        for item in all_pairs:
            video = item['video']
            if video not in video_pairs:
                video_pairs[video] = []
            video_pairs[video].append(item['pair'])
        
        # Rebuild filtered structure
        filtered = []
        for video_data in data:
            video = video_data['video']
            if video in video_pairs:
                pairs = video_pairs[video]
                filtered.append({
                    'video': video,
                    'total_tracks': video_data['total_tracks'],
                    'candidate_pairs': pairs,
                    'top_pair': pairs[0]
                })
    
    # Save filtered data
    with open(output_file, 'w') as f:
        json.dump(filtered, f, indent=2)
    
    # Statistics
    total_pairs_filtered = sum(len(v['candidate_pairs']) for v in filtered)
    
    print(f"\n📈 Filtered Statistics:")
    print(f"   Videos with pairs: {len(filtered)}")
    print(f"   Total pairs: {total_pairs_filtered:,}")
    print(f"   Avg pairs/video: {total_pairs_filtered/len(filtered):.1f}")
    print(f"   Reduction: {(1 - total_pairs_filtered/total_pairs_orig)*100:.1f}%")
    
    # Score statistics
    scores = [p['interaction_score'] for v in filtered for p in v['candidate_pairs']]
    
    print(f"\n📊 Interaction Score Statistics:")
    print(f"   Mean: {np.mean(scores):.2f}")
    print(f"   Median: {np.median(scores):.2f}")
    print(f"   Min: {np.min(scores):.2f}")
    print(f"   Max: {np.max(scores):.2f}")
    print(f"   Std: {np.std(scores):.2f}")
    
    # Create summary
    summary_df = pd.DataFrame([
        {
            'video': v['video'],
            'num_pairs': len(v['candidate_pairs']),
            'top_score': v['top_pair']['interaction_score'],
            'top_pair': f"{v['top_pair']['track_a']}-{v['top_pair']['track_b']}",
            'avg_distance': v['top_pair']['avg_distance'],
            'min_distance': v['top_pair']['min_distance']
        }
        for v in filtered
    ])
    
    summary_file = Path(output_file).parent / "candidate_summary_filtered.csv"
    summary_df.to_csv(summary_file, index=False)
    
    print(f"\n💾 Files saved:")
    print(f"   {output_file}")
    print(f"   {summary_file}")
    
    # Top videos
    print(f"\n🏆 Top 10 Videos (after filtering):")
    top10 = summary_df.nlargest(10, 'top_score')
    print(top10[['video', 'num_pairs', 'top_score']].to_string(index=False))
    
    # Distribution by video type
    fight_videos = len([v for v in filtered if v['video'].startswith('F_')])
    normal_videos = len([v for v in filtered if v['video'].startswith('N_')])
    
    print(f"\n📋 Distribution:")
    print(f"   Fight videos: {fight_videos}")
    print(f"   Normal videos: {normal_videos}")
    print(f"   Ratio: {fight_videos}:{normal_videos}")
    
    return filtered, summary_df

def main():
    parser = argparse.ArgumentParser(description='Filter top-K pairs per video')
    parser.add_argument('--input', type=str, 
                       default='data/processed/candidates/candidate_pairs.json',
                       help='Input candidate pairs JSON')
    parser.add_argument('--output', type=str,
                       default='data/processed/candidates/candidate_pairs_filtered.json',
                       help='Output filtered JSON')
    parser.add_argument('--top-k', type=int, default=20,
                       help='Keep top-K pairs per video')
    parser.add_argument('--min-score', type=float, default=None,
                       help='Minimum interaction score')
    parser.add_argument('--max-total', type=int, default=None,
                       help='Maximum total pairs across all videos')
    
    args = parser.parse_args()
    
    print(f"⚙️  Filter Settings:")
    print(f"   Top-K per video: {args.top_k}")
    if args.min_score:
        print(f"   Min score: {args.min_score}")
    if args.max_total:
        print(f"   Max total pairs: {args.max_total:,}")
    print()
    
    filter_top_k_pairs(
        input_file=args.input,
        output_file=args.output,
        top_k=args.top_k,
        min_score=args.min_score,
        max_pairs_total=args.max_total
    )

if __name__ == "__main__":
    main()