# scripts/step3b_filter_top_pairs.py
# =====================================================
# Step 3b: Filter Top-K Pairs (Distance Based for New Pipeline)
# =====================================================

import json
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import os

def filter_top_k_pairs(input_file, output_file, top_k=10):
    """
    คัดเลือกคู่ที่ดีที่สุด (ระยะห่างน้อยที่สุด) จำนวน K คู่ต่อวิดีโอ
    """
    
    print("🔍 STEP 3b: FILTERING TOP PAIRS (By Minimum Distance)")
    print("=" * 60)
    
    # 1. Load Data
    if not os.path.exists(input_file):
        print(f"❌ Input file not found: {input_file}")
        return

    with open(input_file, 'r') as f:
        data = json.load(f)
    
    total_pairs_orig = sum(len(v['candidate_pairs']) for v in data)
    print(f"📊 Original Data:")
    print(f"   - Videos: {len(data)}")
    print(f"   - Total Pairs: {total_pairs_orig:,}")
    
    filtered_data = []
    
    # 2. Process Each Video
    for video_data in data:
        pairs = video_data['candidate_pairs']
        
        if not pairs:
            continue
            
        # --- LOGIC การคัดเลือกใหม่ ---
        # เรียงลำดับตาม 'avg_distance' จาก น้อย -> มาก (ใกล้กันที่สุดคือดีที่สุด)
        # (ระวัง: ถ้าเป็น 0.0 คือคู่ซ้ำ เราตัดออกไปแล้วใน step 3 แต่กันเหนียวไว้)
        
        valid_pairs = [p for p in pairs if p['avg_distance'] > 0.0001] # ตัด 0.0 ทิ้ง (Ghost ID)
        
        # Sort by distance (Ascending: น้อยสุดขึ้นก่อน)
        sorted_pairs = sorted(valid_pairs, key=lambda x: x['avg_distance'])
        
        # เลือก Top-K
        top_pairs = sorted_pairs[:top_k]
        
        if top_pairs:
            filtered_data.append({
                'video': video_data['video'],
                'candidate_pairs': top_pairs
            })
            
    # 3. Save Output
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(filtered_data, f, indent=4)
        
    # 4. Generate Summary Report
    total_pairs_new = sum(len(v['candidate_pairs']) for v in filtered_data)
    
    # สร้าง CSV สรุปข้อมูลง่ายๆ
    summary_rows = []
    for v in filtered_data:
        best_pair = v['candidate_pairs'][0]
        summary_rows.append({
            'video': v['video'],
            'pairs_kept': len(v['candidate_pairs']),
            'best_pair_id': f"{best_pair['track_id_1']}-{best_pair['track_id_2']}",
            'min_avg_dist': best_pair['avg_distance'],
            'data_type': best_pair.get('data_type', 'unknown')
        })
        
    df_summary = pd.DataFrame(summary_rows)
    csv_path = str(Path(output_file).parent / "candidate_summary_filtered.csv")
    df_summary.to_csv(csv_path, index=False)

    print("\n📈 Filtering Result:")
    print(f"   - Total Pairs Remaining: {total_pairs_new:,}")
    print(f"   - Reduction: {(1 - total_pairs_new/total_pairs_orig)*100:.1f}% cleaned")
    print(f"   - Output Saved: {output_file}")
    print(f"   - Summary CSV: {csv_path}")
    print("=" * 60)

if __name__ == "__main__":
    # Default Settings
    INPUT_FILE = "data/processed/candidates/candidate_pairs.json"
    OUTPUT_FILE = "data/processed/candidates/candidate_pairs_filtered.json"
    TOP_K = 5  # เอาแค่ 5 คู่ที่ดีที่สุดต่อคลิปก็พอ (ลดงาน Step 4)
    
    filter_top_k_pairs(INPUT_FILE, OUTPUT_FILE, TOP_K)