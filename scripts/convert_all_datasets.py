import pandas as pd
import pickle
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

# =====================================================
# CONFIGURATION
# =====================================================

# รูปแบบ: ( 'Path ของโฟลเดอร์', 'ชื่อที่จะแปะหน้าไฟล์ (Tag)' )
SOURCE_FOLDERS = [
    # (r"D:\fight_detection_project\data\dataCCTVandNONCCTV\step2_keypointsCSV\csv\CCTV_DATA\testing", "CCTV_DATA_testing"),
    # (r"D:\fight_detection_project\data\dataCCTVandNONCCTV\step2_keypointsCSV\csv\CCTV_DATA\training", "CCTV_DATA_training"),
    # (r"D:\fight_detection_project\data\dataCCTVandNONCCTV\step2_keypointsCSV\csv\CCTV_DATA\validation", "CCTV_DATA_validation"),
    # (r"D:\fight_detection_project\data\dataCCTVandNONCCTV\step2_keypointsCSV\csv\NON_CCTV_DATA\testing", "NON_CCTV_DATA_testing"),
    # (r"D:\fight_detection_project\data\dataCCTVandNONCCTV\step2_keypointsCSV\csv\NON_CCTV_DATA\training", "NON_CCTV_DATA_training"),
    # (r"D:\fight_detection_project\data\dataCCTVandNONCCTV\step2_keypointsCSV\csv\NON_CCTV_DATA\validation", "NON_CCTV_DATA_validation"),
    # (r"D:\fight_detection_project\data\dataRWF-2000\step2_pose\csv\train\NonFight", "RWF-2000_train_normal"),
    # (r"D:\fight_detection_project\data\dataRWF-2000\step2_pose\csv\val\NonFight", "RWF-2000_val_normal"),
    #(r"D:\fight_detection_project\data\dataKranokcsvkeypointandtacking\Step2_KeypointsCSV\Normal", "Kranok_normal"),
    (r"data\dataKranokcsvkeypointandtacking\Step2_KeypointsCSV\Violent", "Kranok_normal"),
]

# โฟลเดอร์ปลายทาง
OUTPUT_DIR = "data/processed/keypoints_ALL_DATA"

# ✅ ตั้งค่าเป็น None เพื่อให้ระบบหาขนาดภาพเองจาก CSV แต่ละไฟล์
VIDEO_RESOLUTION = None 

# =====================================================
# CONVERTER FUNCTION
# =====================================================

def convert_csv_to_pkl(csv_path, output_dir, prefix=""):
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"❌ Error reading {csv_path}: {e}")
        return 0

    # -------------------------------------------------
    # Auto-Resolution Detection Logic
    # -------------------------------------------------
    if VIDEO_RESOLUTION is None:
        # หาค่า Max X และ Max Y จากทุกคอลัมน์ที่เป็น coordinate
        x_cols = [c for c in df.columns if c.startswith('x')]
        y_cols = [c for c in df.columns if c.startswith('y')]
        
        if x_cols and y_cols:
            max_x = df[x_cols].max().max()
            max_y = df[y_cols].max().max()
            
            # ป้องกันการหารด้วย 0 และเผื่อขอบนิดหน่อย
            img_w = max(max_x, 1.0)
            img_h = max(max_y, 1.0)
        else:
            img_w, img_h = 1920, 1080 # Fallback
    else:
        img_w, img_h = VIDEO_RESOLUTION

    # ตั้งชื่อไฟล์เบื้องต้น
    original_name = Path(csv_path).stem.replace('_keypoints', '')
    
    # สร้างชื่อไฟล์พื้นฐานแบบมี Prefix
    base_filename = f"{prefix}_{original_name}.pkl"
    output_path_base = os.path.join(output_dir, base_filename)

    # เช็คว่ามี track_id ไหม ถ้าไม่มีให้สร้างขึ้นมา
    if 'track_id' not in df.columns:
        df['track_id'] = 1
        
    grouped = df.groupby('track_id')
    saved_tracks = 0
    
    for track_id, group in grouped:
        track_data = []
        
        for _, row in group.iterrows():
            keypoints = []
            xs, ys = [], []
            
            # ดึง 17 จุด YOLO
            for i in range(17):
                x_raw = row.get(f'x{i}', 0)
                y_raw = row.get(f'y{i}', 0)
                conf = row.get(f'conf{i}', 0)
                
                # Normalize
                x_norm = x_raw / img_w
                y_norm = y_raw / img_h
                
                keypoints.extend([x_norm, y_norm, conf])
                
                if conf > 0 and x_raw > 0:
                    xs.append(x_norm)
                    ys.append(y_norm)
            
            # สร้าง BBox
            if xs and ys:
                bbox = [min(xs), min(ys), max(xs), max(ys)]
            else:
                bbox = [0, 0, 0, 0]
                
            frame_data = {
                'frame': int(row['frame']) if 'frame' in row else 0,
                'keypoints': keypoints,
                'bbox': bbox,
                'type': 'person'
            }
            track_data.append(frame_data)
            
        # บันทึกถ้า Track ยาวพอ (>10 เฟรม)
        if len(track_data) >= 10:
            # แก้ชื่อไฟล์ให้มี track_id ห้อยท้าย
            final_path = output_path_base.replace('.pkl', f'_id{track_id}.pkl')
            
            # เขียนไฟล์
            with open(final_path, 'wb') as f:
                pickle.dump(track_data, f)
            saved_tracks += 1
            
    return saved_tracks

# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"🚀 Starting Mass Conversion (Auto-Resolution Mode)...")
    
    total_files = 0
    total_tracks = 0
    
    # ⚠️ จุดที่แก้ไข: วนลูปโดยรับค่า 2 ตัวแปร (Path และ Tag)
    for folder_path, tag_name in SOURCE_FOLDERS:
        
        # เช็คว่าโฟลเดอร์มีจริงไหม
        if not os.path.exists(folder_path):
            print(f"⚠️ Warning: Folder not found -> {folder_path}")
            continue

        print(f"\nProcessing: {folder_path}")
        print(f"🏷️  Tag Prefix: {tag_name}")
        
        # ค้นหาไฟล์ CSV
        csv_files = list(Path(folder_path).glob("*.csv"))
        
        for csv in tqdm(csv_files):
            # ส่ง tag_name เข้าไปเป็น prefix โดยตรงเลย
            count = convert_csv_to_pkl(csv, OUTPUT_DIR, prefix=tag_name)
            if count:
                total_tracks += count
                total_files += 1
                
    print(f"\n✅ All Done!")
    print(f"   Processed {total_files} CSV files")
    print(f"   Created {total_tracks} PKL files in '{OUTPUT_DIR}'")