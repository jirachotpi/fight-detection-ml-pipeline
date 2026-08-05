import csv
from pathlib import Path

# =====================================================
# ⚙️ ตั้งค่า: ชี้ไปที่ไฟล์ Log ที่บันทึกประวัติเอาไว้
# =====================================================
LOG_FILE = "data/processed/step2_keypointspkl/rename_folder_log.csv"

def undo_rename_files():
    log_path = Path(LOG_FILE)
    if not log_path.exists():
        print(f"❌ ไม่พบไฟล์ประวัติ: {LOG_FILE}")
        return

    # 1. อ่านประวัติทั้งหมดจาก CSV
    with open(log_path, mode='r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        history = list(reader)

    if not history:
        print("❓ ไม่มีข้อมูลประวัติการเปลี่ยนชื่อในไฟล์ Log")
        return

    print(f"🔍 พบประวัติการเปลี่ยนชื่อทั้งหมด {len(history)} รายการ")
    
    # 2. ทำย้อนกลับ (Reverse) เผื่อมีการเปลี่ยนชื่อซ้ำซ้อน จะได้แก้จากล่าสุดกลับไปหาอันเก่าสุด
    history.reverse()

    success_count = 0
    error_count = 0

    # 3. เริ่มกระบวนการคืนค่าชื่อไฟล์
    for row in history:
        current_path = Path(row['new_path'])
        original_path = Path(row['original_path'])

        # เช็คว่าไฟล์ที่ถูกเปลี่ยนชื่อไปแล้ว ยังอยู่ตรงนั้นไหม
        if current_path.exists():
            try:
                # เปลี่ยนชื่อจาก ปัจจุบัน -> อดีต
                current_path.rename(original_path)
                success_count += 1
            except Exception as e:
                print(f"⚠️ พลาดที่ไฟล์ {current_path.name}: {e}")
                error_count += 1
        elif original_path.exists():
            # ถ้าหา current_path ไม่เจอ แต่เจอ original_path แปลว่าอาจจะถูกเปลี่ยนกลับไปแล้ว
            pass
        else:
            print(f"⚠️ ไม่พบไฟล์ทั้งต้นทางและปลายทาง: {current_path.name}")
            error_count += 1

    # 4. สรุปผล
    print("\n" + "="*40)
    print(f"✅ คืนค่าชื่อไฟล์สำเร็จ! {success_count} ไฟล์")
    if error_count > 0:
        print(f"⚠️ มีไฟล์ที่เกิดข้อผิดพลาด หรือหาไม่เจอ {error_count} ไฟล์")
    print("="*40)

if __name__ == "__main__":
    confirm = input(f"ต้องการคืนค่าชื่อไฟล์ตามประวัติใน {Path(LOG_FILE).name} หรือไม่? (y/n): ")
    if confirm.lower() == 'y':
        undo_rename_files()