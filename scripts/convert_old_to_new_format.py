import pickle
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

# ==========================================
# ⚙️ ตั้งค่า Path (เช็คตรงนี้ให้ดีครับ!)
# เปลี่ยนตรงนี้ให้ตรงกับโฟลเดอร์ที่เก็บ .pkl แบบเก่าของคุณ (แบบที่รวมรายวิดีโอ)
OLD_DATA_DIR = "data/processed/newdata_keypoint" 
NEW_DATA_DIR = "data/processed/keypoints_converted_yolo_style" 
os.makedirs(NEW_DATA_DIR, exist_ok=True)

def convert_to_yolo_style():
    # 🔥 เปลี่ยนเป็น rglob เพื่อให้ดำน้ำหาในโฟลเดอร์ย่อยได้
    old_files = list(Path(OLD_DATA_DIR).rglob("*.pkl"))
    print(f"🔍 ค้นหาในโฟลเดอร์: {OLD_DATA_DIR}")
    print(f"✅ Found {len(old_files)} files to convert...")

    if len(old_files) == 0:
        print("❌ ไม่เจอไฟล์เลย! โปรดเช็ค path ตัวแปร OLD_DATA_DIR อีกครั้งครับ")
        return

    for file_path in tqdm(old_files):
        video_name = file_path.stem
        
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
        except Exception as e:
            print(f"⚠️ ข้ามไฟล์ {video_name} เพราะอ่านไม่ได้: {e}")
            continue

        # 1. Group by Track ID
        tracks = {}
        for entry in data:
            tid = entry.get('track_id', entry.get('id', entry.get('track')))
            if tid is None: continue
            if tid not in tracks:
                tracks[tid] = []
            tracks[tid].append(entry)

        # 2. Process each track
        for tid, frames in tracks.items():
            processed_frames = []
            for f in frames:
                if 'keypoints' not in f and 'pose' not in f: continue
                
                # รองรับชื่อ keypoints หลายแบบ
                kp_raw = f.get('keypoints', f.get('pose'))
                kp_array = np.array(kp_raw)
                
                # จัดทรงให้เป็น (17, 3) เสมอ
                if kp_array.shape == (17, 3):
                    kp = kp_array
                elif len(kp_array.flatten()) == 51:
                    kp = kp_array.reshape(17, 3)
                else:
                    flat = kp_array.flatten()
                    kp = flat.reshape(-1, 3) if len(flat) % 3 == 0 else np.zeros((17, 3)) # กันพัง

                bbox = f.get('bbox', [0, 0, 100, 100]) # [x1, y1, x2, y2]
                
                bw = max(1, bbox[2] - bbox[0])
                bh = max(1, bbox[3] - bbox[1])

                # การ Normalize ให้เหมือนเวอร์ชัน YOLO (Relative to BBox)
                kp_norm = kp.copy()
                kp_norm[:, 0] = (kp[:, 0] - bbox[0]) / bw
                kp_norm[:, 1] = (kp[:, 1] - bbox[1]) / bh
                
                # ทำเป็นแถวยาว 51 ตัว (17*3) ตามฟอร์แมตใหม่
                kp_flatten = kp_norm.flatten()

                processed_frames.append({
                    'frame_id': f.get('frame_id', f.get('frame', 0)),
                    'track_id': tid,
                    'bbox': bbox,
                    'keypoints': kp_flatten
                })

            # 3. Save separated file (1 คน = 1 ไฟล์)
            if len(processed_frames) > 0:
                output_filename = f"{video_name}_id{tid}.pkl"
                with open(os.path.join(NEW_DATA_DIR, output_filename), 'wb') as f_out:
                    pickle.dump(processed_frames, f_out)

if __name__ == "__main__":
    convert_to_yolo_style()
    print("🎉 Conversion Complete!")