# scripts/step6_inference.py
# =====================================================
# Step 6: Universal Real-time Fight Detection 🎥
# Support: BiGRU / BiLSTM / Transformer
# =====================================================

import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
from collections import deque
import argparse
import os
import time

# =====================================================
# ⚙️ Configuration
# =====================================================

# ค่าเริ่มต้น (สามารถเปลี่ยนตอนรันคำสั่งได้)
DEFAULT_MODEL_PATH = "models/fight_detection_final_Transformer.keras" # หรือ BiGRU/BiLSTM
YOLO_MODEL = "yolov8n-pose.pt" # ใช้ Nano model เพื่อความเร็ว

# พารามิเตอร์ระบบ (ต้องตรงกับตอนเทรน Step 4 เป๊ะๆ)
SEQUENCE_LENGTH = 64    # จำนวนเฟรมย้อนหลัง
NUM_FEATURES = 9        # จำนวนฟีเจอร์ (Physics 9 ตัว)
CONF_THRESHOLD = 0.50   # เกณฑ์ตัดสิน (เกิน 50% = ตีกัน)
SKIP_FRAME = 1          # ลดภาระเครื่อง: ประมวลผลทุกๆ 1 เฟรม (1=ทำทุกเฟรม)

# การแสดงผล
COLOR_NORMAL = (0, 255, 0)      # สีเขียว
COLOR_FIGHT = (0, 0, 255)       # สีแดง
COLOR_WAIT = (0, 255, 255)      # สีเหลือง
FONT = cv2.FONT_HERSHEY_SIMPLEX

# =====================================================
# 🛠️ Physics Feature Engine (Core Logic)
# =====================================================

def get_centroid(keypoints_xy):
    """คำนวณจุดศูนย์กลางตัวคน (Centroid)"""
    pts = keypoints_xy # Shape: (N, 2)
    
    # Priority 1: ใช้ไหล่ (5,6) และ สะโพก (11,12) มาหาจุดกลางลำตัว
    target_indices = [5, 6, 11, 12]
    valid_pts = []
    
    for idx in target_indices:
        if idx < len(pts) and not np.all(pts[idx] == 0):
            valid_pts.append(pts[idx])
            
    if len(valid_pts) > 0: 
        return np.mean(valid_pts, axis=0)
    
    # Priority 2: ถ้าไม่เห็นไหล่/สะโพก ให้ใช้จุดทั้งหมดที่มี
    valid_all = pts[~np.all(pts == 0, axis=1)]
    if len(valid_all) > 0: 
        return np.mean(valid_all, axis=0)
        
    # Fallback: คืนค่า 0 ถ้าไม่เห็นอะไรเลย
    return np.array([0.0, 0.0])

def compute_physics_features(centroids_seq_a, centroids_seq_b):
    """
    คำนวณ 9 Features ฟิสิกส์จากลำดับการเคลื่อนที่
    Input: (64, 2) ของคน A และ B
    Output: Tensor (1, 64, 9) พร้อมเข้าโมเดล
    """
    
    def get_physics(centroids):
        # 1. Velocity (ความเร็ว)
        diff = np.diff(centroids, axis=0) # ลดลง 1 เฟรม
        diff = np.vstack([np.array([[0.0, 0.0]]), diff]) # เติม 0 ข้างหน้าให้ครบ
        
        vel = np.linalg.norm(diff, axis=1) # ขนาดความเร็ว
        direction = np.arctan2(diff[:, 1], diff[:, 0]) # ทิศทาง (Radian)
        
        # 2. Acceleration (ความเร่ง)
        acc = np.concatenate(([0.0], np.diff(vel))) # ดิฟความเร็ว
        
        return vel, acc, direction

    # คำนวณแยกรายบุคคล
    vel_a, acc_a, dir_a = get_physics(centroids_seq_a)
    vel_b, acc_b, dir_b = get_physics(centroids_seq_b)
    
    # 3. Interaction Features (ความสัมพันธ์)
    # ระยะห่าง (Distance)
    dist = np.linalg.norm(centroids_seq_a - centroids_seq_b, axis=1)
    
    # การเปลี่ยนแปลงระยะห่าง (Approach Velocity)
    dist_change = np.concatenate(([0.0], np.diff(dist)))
    approach_vel = -dist_change # ค่าบวก = วิ่งเข้าหากัน
    
    # รวมร่าง 9 Features
    # Shape: (64, 9)
    features = np.stack([
        vel_a, acc_a, dir_a,
        vel_b, acc_b, dir_b,
        dist, dist_change, approach_vel
    ], axis=1)
    
    # เพิ่มมิติ Batch size เป็น (1, 64, 9)
    return np.expand_dims(features, axis=0)

# =====================================================
# 🚀 AI Detector Class
# =====================================================

class FightDetector:
    def __init__(self, video_path, model_path, output_path):
        self.video_path = video_path
        self.output_path = output_path
        self.model_path = model_path
        
        print(f"⚡ Initializing System...")
        print(f"   - Loading Fight Model: {model_path}")
        
        # 1. Load Fight Model (Universal)
        try:
            self.fight_model = tf.keras.models.load_model(model_path)
            print("   ✅ Model loaded successfully!")
        except Exception as e:
            print(f"   ❌ Error loading model: {e}")
            print("      (Tip: Ensure you are using the .keras file from Step 5)")
            exit()

        # 2. Load YOLO
        print(f"   - Loading YOLO: {YOLO_MODEL}")
        self.yolo_model = YOLO(YOLO_MODEL)
        
        # 3. Memory Setup
        # เก็บประวัติการเคลื่อนที่ของแต่ละ ID: { track_id: deque([(x,y), ...]) }
        self.track_history = {} 
        
        # เก็บสถานะการตีกันเพื่อโชว์ผลค้างไว้แป๊บนึง (Debounce)
        self.fight_status = {} # { pair_key: frames_left }

    def process_video(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {self.video_path}")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        # Setup Video Writer
        writer = None
        if self.output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(self.output_path, fourcc, fps, (width, height))
            print(f"   - Output will be saved to: {self.output_path}")

        print("\n▶️  Start Inference... (Press 'q' to stop)")
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            frame_idx += 1
            if frame_idx % SKIP_FRAME != 0:
                continue # ข้ามเฟรมเพื่อความเร็ว

            # --- 1. YOLO Tracking ---
            results = self.yolo_model.track(frame, persist=True, verbose=False)[0]
            
            current_frame_data = {} # {id: {'centroid':..., 'box':...}}
            
            if results.boxes.id is not None:
                boxes = results.boxes.xyxy.cpu().numpy()
                track_ids = results.boxes.id.int().cpu().numpy()
                keypoints = results.keypoints.data.cpu().numpy() # (N, 17, 3)
                
                for box, track_id, kp in zip(boxes, track_ids, keypoints):
                    centroid = get_centroid(kp[:, :2])
                    
                    # Update History
                    if track_id not in self.track_history:
                        self.track_history[track_id] = deque(maxlen=SEQUENCE_LENGTH)
                    self.track_history[track_id].append(centroid)
                    
                    current_frame_data[track_id] = {
                        'centroid': centroid,
                        'box': box,
                        'history_len': len(self.track_history[track_id])
                    }

            # --- 2. Fight Recognition Logic ---
            active_ids = list(current_frame_data.keys())
            fight_pairs = [] # เก็บคู่ที่ตีกันในเฟรมนี้
            
            # จับคู่ทุกคนกับทุกคน (Pairwise Check)
            for i in range(len(active_ids)):
                for j in range(i + 1, len(active_ids)):
                    id1, id2 = active_ids[i], active_ids[j]
                    
                    hist1 = self.track_history[id1]
                    hist2 = self.track_history[id2]
                    
                    # เช็คว่าข้อมูลครบ 64 เฟรมหรือยัง?
                    if len(hist1) == SEQUENCE_LENGTH and len(hist2) == SEQUENCE_LENGTH:
                        # เตรียมข้อมูลเข้าโมเดล
                        seq1 = np.array(hist1)
                        seq2 = np.array(hist2)
                        input_tensor = compute_physics_features(seq1, seq2)
                        
                        # ทำนาย!
                        prob = self.fight_model.predict(input_tensor, verbose=0)[0][0]
                        
                        if prob > CONF_THRESHOLD:
                            fight_pairs.append((id1, id2, prob))
                            # บันทึกสถานะว่าคู่นี้ตีกัน (Debounce 5 เฟรม)
                            self.fight_status[f"{id1}-{id2}"] = 5 

            # --- 3. Visualization ---
            
            # วาดเส้นและกล่อง
            detected_ids = set()
            
            # 3.1 วาดคู่ที่ตีกัน (เส้นแดงเชื่อม)
            for id1, id2, prob in fight_pairs:
                detected_ids.add(id1)
                detected_ids.add(id2)
                
                p1 = current_frame_data[id1]['centroid'].astype(int)
                p2 = current_frame_data[id2]['centroid'].astype(int)
                
                # วาดเส้นเชื่อม
                cv2.line(frame, p1, p2, COLOR_FIGHT, 4)
                
                # วาด % ความมั่นใจ
                mid_x = (p1[0] + p2[0]) // 2
                mid_y = (p1[1] + p2[1]) // 2
                cv2.putText(frame, f"FIGHT! {prob:.0%}", (mid_x, mid_y - 10), 
                           FONT, 0.8, COLOR_FIGHT, 3)

            # 3.2 วาดกล่องคน (แยกสีตามสถานะ)
            for track_id, info in current_frame_data.items():
                x1, y1, x2, y2 = info['box'].astype(int)
                hist_len = info['history_len']
                
                if track_id in detected_ids:
                    # คนร้าย (สีแดง)
                    color = COLOR_FIGHT
                    label = f"ID:{track_id} FIGHTER"
                elif hist_len < SEQUENCE_LENGTH:
                    # กำลังรอข้อมูล (สีเหลือง)
                    color = COLOR_WAIT
                    label = f"ID:{track_id} Wait {hist_len}/{SEQUENCE_LENGTH}"
                else:
                    # คนปกติ (สีเขียว)
                    color = COLOR_NORMAL
                    label = f"ID:{track_id} Normal"
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), FONT, 0.5, color, 2)

            # 3.3 Status Bar ด้านบน
            cv2.rectangle(frame, (0, 0), (width, 40), (0, 0, 0), -1)
            status_text = f"Model: {os.path.basename(self.model_path)} | Persons: {len(active_ids)} | Fight: {len(fight_pairs)}"
            cv2.putText(frame, status_text, (10, 25), FONT, 0.6, (255, 255, 255), 1)

            # Show & Save
            cv2.imshow('AI Fight Detection System', frame)
            if writer: writer.write(frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        if writer: writer.release()
        cv2.destroyAllWindows()
        print("\n✅ Process Finished.")

# =====================================================
# Main Execution
# =====================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Fight Detection Inference")
    parser.add_argument('--video', type=str, required=True, help='Path to video file')
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL_PATH, help='Path to .keras model file')
    parser.add_argument('--output', type=str, default='output_result.mp4', help='Output video file')
    
    args = parser.parse_args()
    
    detector = FightDetector(args.video, args.model, args.output)
    detector.process_video()