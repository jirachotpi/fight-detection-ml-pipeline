import pickle
import numpy as np
import os

# เลือกไฟล์ .pkl ที่คุณเพิ่งแปลงมาสัก 1 ไฟล์
FILE_PATH = r"data\processed\keypoints_NEW_DATA\CCTV_DATA_fight_0954_id35449.pkl" 
# (เปลี่ยน path ให้ตรงกับไฟล์ของคุณ)

if not os.path.exists(FILE_PATH):
    print("❌ หาไฟล์ไม่เจอ ตรวจสอบ Path อีกทีครับ")
else:
    with open(FILE_PATH, 'rb') as f:
        data = pickle.load(f)

    print(f"📂 ตรวจสอบไฟล์: {os.path.basename(FILE_PATH)}")
    print(f"📊 จำนวนเฟรมทั้งหมด: {len(data)}")
    
    if len(data) > 0:
        # ดึงเฟรมแรกมาดู
        first_frame = data[0]
        kps = np.array(first_frame['keypoints'])
        
        # แยก x, y, conf
        xs = kps[0::3]
        ys = kps[1::3]
        confs = kps[2::3]
        
        print("\n--- 🔍 ตัวอย่างข้อมูลเฟรมที่ 0 ---")
        print(f"Max X (ควร <= 1.0): {max(xs):.4f}")
        print(f"Max Y (ควร <= 1.0): {max(ys):.4f}")
        print(f"Min X (ควร >= 0.0): {min(xs):.4f}")
        print(f"Min Y (ควร >= 0.0): {min(ys):.4f}")
        
        # เช็คว่ามีค่าหลุดไหม
        if max(xs) > 1.0 or max(ys) > 1.0:
            print("\n⚠️ เตือน: มีค่าเกิน 1.0 (อาจเป็นเพราะ Auto-Resolution หารด้วยค่า Max ของตัวเอง เลยได้ 1.0 พอดี ถือว่าปกติครับ)")
        elif max(xs) > 1.5:
            print("\n❌ ผิดปกติ: ค่าเกิน 1.0 ไปเยอะมาก แสดงว่าตัวหารผิด")
        else:
            print("\n✅ ข้อมูลดูดี! (อยู่ในช่วง 0-1)")

        print(f"\nBBox ตัวอย่าง: {first_frame['bbox']}")
    else:
        print("❌ ไฟล์ว่างเปล่า ไม่มีข้อมูล")