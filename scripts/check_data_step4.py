# check_data_step4.py
import numpy as np
import os
from collections import Counter

# ⚙️ กำหนด Path ให้ตรงกับโฟลเดอร์ที่คุณตั้งไว้ใน Step 4 / Step 5
DATA_DIR = "data/processed/datasets_final/best_new"

def check_data():
    print("=====================================================")
    print(f"🔍 INSPECTING DATASET: {DATA_DIR}")
    print("=====================================================\n")

    splits = ['train', 'val', 'test']
    
    total_samples = 0
    
    for split in splits:
        x_path = os.path.join(DATA_DIR, f"X_{split}.npy")
        y_path = os.path.join(DATA_DIR, f"y_{split}.npy")
        
        if not os.path.exists(x_path) or not os.path.exists(y_path):
            print(f"❌ File not found for split: {split}")
            continue
            
        # โหลดข้อมูล
        X = np.load(x_path)
        y = np.load(y_path)
        
        total_samples += len(y)
        
        # นับจำนวน Class
        class_counts = Counter(y)
        normal_cnt = class_counts.get(0, 0)
        fight_cnt = class_counts.get(1, 0)
        
        print(f"📊 โฟลเดอร์: {split.upper()}")
        print(f"   X Shape (Features) : {X.shape}  --> (จำนวนช็อต, จำนวนเฟรม(Timesteps), จำนวนฟีเจอร์)")
        print(f"   y Shape (Labels)   : {y.shape}")
        print(f"   สัดส่วนข้อมูล      : Normal (0) = {normal_cnt:,} ช็อต | Fight (1) = {fight_cnt:,} ช็อต")
        
        if len(y) > 0:
            print(f"   % การต่อสู้        : {(fight_cnt / len(y)) * 100:.2f}%")
            
        print("-" * 55)

    print(f"\n✅ รวมข้อมูลทั้งหมด (Total Samples): {total_samples:,} ช็อต\n")

    # แอบดูตัวเลขฟีเจอร์ของช็อตแรกในชุด Train
    try:
        X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
        y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
        
        print("👀 แอบดูข้อมูลจริง (ช็อตที่ 1 ในชุด Train):")
        print(f"   Label คือ: {'Fight (1)' if y_train[0] == 1 else 'Normal (0)'}")
        print(f"   จำนวนเฟรมใน 1 ช็อต: {X_train.shape[1]}")
        print(f"   จำนวนฟีเจอร์ในแต่ละเฟรม: {X_train.shape[2]} มิติ")
        print("   ตัวอย่างค่าตัวเลข (เฟรมแรกสุด):")
        print(f"   {X_train[0][0]}") # โชว์เฟรมที่ 0 ของช็อตที่ 0
    except Exception as e:
        print("ไม่สามารถโชว์ตัวอย่างข้อมูลได้:", e)

if __name__ == "__main__":
    check_data()