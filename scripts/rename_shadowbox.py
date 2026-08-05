import os
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================
# โฟลเดอร์ที่เก็บข้อมูล CSV (ใส่ r นำหน้าเพื่อรองรับ Path Windows)
TRACKS_DIR = r"data\processed\keypoints_UBI"

# คำที่ต้องการค้นหา (เดิม)
TARGET_WORD = "N"   

# คำที่จะเอามาแทนที่ (ใหม่)
NEW_PREFIX = "normal_UBI"

# ระบุเลขไฟล์ที่จะแก้ 
# ถ้าใส่ [] คือแก้ทุกไฟล์ที่มีคำว่า Violent ในโฟลเดอร์นั้น
TARGET_IDS = [] 

def rename_files():
    print("🔄 START RENAMING PROCESS (CSV ONLY)...")
    
    # เช็คว่าโฟลเดอร์มีอยู่จริงไหม
    if not os.path.exists(TRACKS_DIR):
        print(f"❌ Error: ไม่พบโฟลเดอร์ {TRACKS_DIR}")
        return

    # 1. หาไฟล์ CSV ทั้งหมด
    csv_files = list(Path(TRACKS_DIR).glob(f"*{TARGET_WORD}*.pkl"))
    
    if not csv_files:
        print(f"⚠️ ไม่พบไฟล์ที่มีคำว่า '{TARGET_WORD}' ในโฟลเดอร์นี้")
        return

    count = 0
    for csv_path in csv_files:
        filename = csv_path.name
        
        # เช็คว่าเป็นไฟล์ที่เราต้องการแก้หรือไม่ (ดูจากเลข ID)
        is_target = False
        if not TARGET_IDS: # ถ้าไม่ระบุ ID ก็เอาหมด
            is_target = True
        else:
            for tid in TARGET_IDS:
                if tid in filename:
                    is_target = True
                    break
        
        if not is_target:
            continue

        # สร้างชื่อใหม่
        # เช่น Violent_00011.csv -> Normal_ShadowBox_Kranok_00011.csv
        new_filename = filename.replace(TARGET_WORD, NEW_PREFIX)
        new_csv_path = csv_path.parent / new_filename
        
        # เริ่มเปลี่ยนชื่อ
        print(f"\n📝 Processing: {filename}")
        
        # Rename CSV
        try:
            os.rename(csv_path, new_csv_path)
            print(f"   ✅ Renamed CSV -> {new_filename}")
            count += 1
        except Exception as e:
            print(f"   ❌ Error renaming CSV: {e}")
            continue

    print(f"\n🎉 Done! Renamed {count} CSV files.")

if __name__ == "__main__":
    rename_files()