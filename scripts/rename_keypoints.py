import os
import csv
from pathlib import Path

# =====================================================
# ⚙️ ตั้งค่า: ชี้ไปที่โฟลเดอร์ที่มีไฟล์ .pkl ของคุณอยู่
# =====================================================
TARGET_DIR = r"data/processed/step2_keypointspkl/train/Fight"
LOG_FILE = "data/processed/step2_keypointspkl/rename_train_log.csv" 

def rename_files_in_folder():
    target_path = Path(TARGET_DIR)
    if not target_path.exists():
        print(f"❌ ไม่พบโฟลเดอร์ที่: {TARGET_DIR}")
        return

    rename_history = []
    
    # ดึงชื่อโฟลเดอร์มาทำเป็นตัวพิมพ์เล็ก (เช่น 'Fight' -> 'fight')
    folder_prefix = target_path.name.lower() 
    
    # ค้นหาไฟล์ .pkl ทั้งในโฟลเดอร์นี้ และโฟลเดอร์ย่อย (recursive)
    files = list(target_path.rglob("*.pkl"))
    
    if not files:
        print(f"❓ ไม่พบไฟล์ .pkl ใน {TARGET_DIR}")
        return

    print(f"🔍 พบไฟล์ทั้งหมด {len(files)} ไฟล์ ในโฟลเดอร์ {target_path.name}")

    for old_file in files:
        # 1. ตัด '_' ตัวหน้าสุดของชื่อไฟล์เดิมออก (ถ้ามี)
        clean_old_name = old_file.name.lstrip('_')
        
        # 2. สร้างชื่อใหม่: เอาคำว่า fight_ นำหน้าชื่อเดิม
        new_name = f"{folder_prefix}_{clean_old_name}"
        new_file = old_file.parent / new_name
        
        # 3. ป้องกันเปลี่ยนชื่อซ้ำซ้อน (ถ้าไฟล์มีคำว่า fight_ นำหน้าอยู่แล้วให้ข้าม)
        if old_file.name == new_name or old_file.name.startswith(f"{folder_prefix}_"):
            continue

        # เก็บประวัติ
        rename_history.append({
            "original_path": str(old_file),
            "new_path": str(new_file),
            "original_name": old_file.name,
            "new_name": new_name
        })
        
        # เปลี่ยนชื่อจริง
        try:
            old_file.rename(new_file)
        except Exception as e:
            print(f"⚠️ พลาดที่ไฟล์ {old_file.name}: {e}")

    # บันทึกประวัติ
    if rename_history:
        with open(LOG_FILE, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=["original_path", "new_path", "original_name", "new_name"])
            if f.tell() == 0: writer.writeheader()
            writer.writerows(rename_history)
        
        print("\n" + "="*40)
        print(f"✅ เปลี่ยนชื่อสำเร็จ! {len(rename_history)} ไฟล์")
        print(f"📄 บันทึกประวัติเพิ่มใน: {LOG_FILE}")
        print("="*40)
    else:
        print("✨ ไฟล์ทั้งหมดถูกเปลี่ยนชื่อเป็นรูปแบบที่ถูกต้องอยู่แล้ว")

if __name__ == "__main__":
    confirm = input(f"ต้องการเติมคำว่า '{Path(TARGET_DIR).name.lower()}_' หน้าชื่อไฟล์ใน {TARGET_DIR} หรือไม่? (y/n): ")
    if confirm.lower() == 'y':
        rename_files_in_folder()