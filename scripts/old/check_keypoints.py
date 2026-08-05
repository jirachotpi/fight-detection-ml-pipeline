# สร้างไฟล์ check_keypoints.py
import pickle
from pathlib import Path

pkl_file = "data/processed/keypoints/F_0_1_0_0_0_track_1.pkl"

with open(pkl_file, 'rb') as f:
    data = pickle.load(f)

print(f"Track length: {len(data)} frames")
print(f"First frame: {data[0]['frame']}")
print(f"Last frame: {data[-1]['frame']}")

# Count successful vs failed
success = sum(1 for d in data if max(d['keypoints']) > 0)
failed = len(data) - success

print(f"Success: {success}, Failed: {failed}")
print(f"Success rate: {success/len(data)*100:.1f}%")