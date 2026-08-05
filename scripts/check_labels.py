import json
import random

INPUT_CANDIDATES = "data/processed/candidates_old_data/candidate_pairs.json"

FIGHT_KEYWORDS = ['fight', 'violent', 'violence', '/f_', '\\f_', 'f_']
NORMAL_KEYWORDS = ['normal', 'nonfight', 'non-fight', '/n_', '\\n_', 'n_']

def get_label_from_name(video_name, file_path=""):
    text_to_check = str(file_path).lower() + "_" + str(video_name).lower()
    for kw in FIGHT_KEYWORDS:
        if kw in text_to_check: return "1 (Fight 🥊)"
    for kw in NORMAL_KEYWORDS:
        if kw in text_to_check: return "0 (Normal 🚶)"
    return "0 (Unknown -> Default Normal)"

def verify_labels():
    with open(INPUT_CANDIDATES, 'r', encoding='utf-8') as f:
        candidates = json.load(f)
        
    fight_samples = []
    normal_samples = []
    
    # จำลองการให้ Label แบบเดียวกับที่ Step 4 ทำ
    for entry in candidates:
        vid_name = entry.get('video')
        pairs = entry.get('candidate_pairs', [])
        if not pairs: continue
            
        path = pairs[0].get('path', '')
        label = get_label_from_name(vid_name, path)
        
        if "Fight" in label:
            fight_samples.append((vid_name, path, label))
        else:
            normal_samples.append((vid_name, path, label))

    # สุ่มแสดงผลอย่างละ 5 วิดีโอ
    print("=" * 60)
    print("🔍 ตรวจสอบการให้ Label (สุ่มตัวอย่างคลาสละ 5 วิดีโอ)")
    print("=" * 60)
    
    print("\n🥊 กลุ่ม FIGHT (ควรมาจากโฟลเดอร์ Fight):")
    for vid, path, lbl in random.sample(fight_samples, min(5, len(fight_samples))):
        print(f"[{lbl}] ไฟล์: {vid} | Path: {path.split('newdata_keypoint')[-1]}")

    print("\n🚶 กลุ่ม NORMAL (ควรมาจากโฟลเดอร์ Normal):")
    for vid, path, lbl in random.sample(normal_samples, min(5, len(normal_samples))):
        print(f"[{lbl}] ไฟล์: {vid} | Path: {path.split('newdata_keypoint')[-1]}")
        
    print("\n📊 สรุปจำนวนวิดีโอทั้งหมดก่อนเข้า Step 4:")
    print(f"   - Fight Videos  : {len(fight_samples)} คลิป")
    print(f"   - Normal Videos : {len(normal_samples)} คลิป")
    print("=" * 60)

if __name__ == "__main__":
    verify_labels()