import cv2
import numpy as np
import tensorflow as tf
from collections import deque
from ultralytics import YOLO

# =====================================================
# ⚙️ Configuration
# =====================================================
MODEL_PATH = "models/fight_detection_final_BiGRU.keras"
VIDEO_PATH = "data/raw_videos/fight/F_205_0_1_0_0.mp4" # 👈 เปลี่ยนเป็นคลิปของคุณ
OUTPUT_PATH = "reports/demo_result_final.mp4"

SEQUENCE_LENGTH = 64

BUFFER_A = deque(maxlen=SEQUENCE_LENGTH)
BUFFER_B = deque(maxlen=SEQUENCE_LENGTH)

# =====================================================
# 🧠 Load Models (ตาม Pipeline ของคุณเป๊ะ!)
# =====================================================
print("Loading BiGRU Model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Loading YOLO11n-pose for Keypoints & ByteTrack for Tracking...")
# ใช้ YOLO11n-pose ตามที่คุณระบุ
pose_model = YOLO('yolo11n-pose.pt') 

# =====================================================
# 🛠️ Pipeline Functions (จาก Step 4)
# =====================================================

def get_centroid(keypoints):
    """หาจุดกึ่งกลาง (Centroid) จากจุดไหล่และสะโพก"""
    pts = np.array(keypoints)
    # YOLO Pose Indices: 5(L-Shoulder), 6(R-Shoulder), 11(L-Hip), 12(R-Hip)
    target_indices = [5, 6, 11, 12] 
    valid_pts = []
    
    for idx in target_indices:
        if idx < len(pts) and not np.all(pts[idx] == 0):
            valid_pts.append(pts[idx])
            
    if len(valid_pts) > 0: 
        return np.mean(valid_pts, axis=0)
    
    valid_all = pts[~np.all(pts == 0, axis=1)]
    if len(valid_all) > 0: 
        return np.mean(valid_all, axis=0)
    return np.array([0.0, 0.0])

def compute_features(centroids_a, centroids_b):
    """คำนวณฟีเจอร์ฟิสิกส์ 9 ตัว (รวดเดียว 64 เฟรม)"""
    def get_physics(centroids):
        diff = np.diff(centroids, axis=0)
        diff = np.vstack([np.array([[0.0, 0.0]]), diff]) 
        vel = np.linalg.norm(diff, axis=1)
        direction = np.arctan2(diff[:, 1], diff[:, 0])
        acc = np.concatenate(([0.0], np.diff(vel)))
        return vel, acc, direction

    vel_a, acc_a, dir_a = get_physics(centroids_a)
    vel_b, acc_b, dir_b = get_physics(centroids_b)
    
    dist = np.linalg.norm(centroids_a - centroids_b, axis=1)
    dist_change = np.concatenate(([0.0], np.diff(dist)))
    approach_vel = -dist_change 
    
    features = np.stack([
        vel_a, acc_a, dir_a,
        vel_b, acc_b, dir_b,
        dist, dist_change, approach_vel
    ], axis=1)
    
    return features

# =====================================================
# 📹 Main Processing Loop
# =====================================================
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

target_a_id = None
target_b_id = None
last_c_a = np.array([0.0, 0.0])
last_c_b = np.array([0.0, 0.0])

prediction_text = "Buffering..."
color_status = (255, 255, 255)

print("🚀 Starting Inference...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # 1. ตรวจจับ & Track ด้วย ByteTrack + ดึง Keypoints ด้วย YOLO11n-pose
    # กำหนด tracker="bytetrack.yaml" ตามที่คุณใช้ใน Pipeline
    results = pose_model.track(frame, tracker="bytetrack.yaml", persist=True, classes=[0], verbose=False)
    
    annotated_frame = results[0].plot()
    c_a, c_b = last_c_a, last_c_b 

    if results[0].boxes is not None and results[0].boxes.id is not None:
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        keypoints = results[0].keypoints.xy.cpu().numpy()

        # ล็อค ID ของคน 2 คนแรกที่เจอ
        if target_a_id is None and len(track_ids) >= 2:
            target_a_id, target_b_id = track_ids[0], track_ids[1]

        idx_a = np.where(track_ids == target_a_id)[0]
        idx_b = np.where(track_ids == target_b_id)[0]

        if len(idx_a) > 0:
            c_a = get_centroid(keypoints[idx_a[0]])
            last_c_a = c_a
        if len(idx_b) > 0:
            c_b = get_centroid(keypoints[idx_b[0]])
            last_c_b = c_b

        # วาดเส้นเชื่อม Centroid สีส้ม (Visual Effect)
        if target_a_id is not None and target_b_id is not None:
            pt_a = (int(c_a[0]), int(c_a[1]))
            pt_b = (int(c_b[0]), int(c_b[1]))
            cv2.circle(annotated_frame, pt_a, 8, (0, 255, 255), -1)
            cv2.circle(annotated_frame, pt_b, 8, (0, 255, 255), -1)
            cv2.line(annotated_frame, pt_a, pt_b, (0, 165, 255), 3)

    # 2. สะสม Centroid ให้ครบ 64 เฟรม (ตาม Step 4)
    BUFFER_A.append(c_a)
    BUFFER_B.append(c_b)

    # 3. คำนวณ Features & ทำนายผล
    if len(BUFFER_A) == SEQUENCE_LENGTH:
        ca_seq = np.array(BUFFER_A)
        cb_seq = np.array(BUFFER_B)
        
        # คำนวณ 9 Features รวดเดียว 64 เฟรม
        features_seq = compute_features(ca_seq, cb_seq) 
        
        # โยนเข้า BiGRU
        input_data = np.expand_dims(features_seq, axis=0) # (1, 64, 9)
        pred_prob = model.predict(input_data, verbose=0)[0][0]

        if pred_prob > 0.5:
            prediction_text = f"FIGHT DETECTED ({pred_prob*100:.1f}%)"
            color_status = (0, 0, 255) # แดง
        else:
            prediction_text = f"NORMAL ({ (1-pred_prob)*100:.1f}%)"
            color_status = (0, 255, 0) # เขียว
    else:
        prediction_text = f"Buffering... {len(BUFFER_A)}/{SEQUENCE_LENGTH}"

    # 4. แสดงผลลัพธ์บนเฟรม
    cv2.rectangle(annotated_frame, (0, 0), (width, 80), (0, 0, 0), -1)
    cv2.putText(annotated_frame, prediction_text, (30, 55), cv2.FONT_HERSHEY_DUPLEX, 1.5, color_status, 3)

    out.write(annotated_frame)
    cv2.imshow('Fight Detection (YOLO11-Pose + ByteTrack + BiGRU)', annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"✅ Demo Video Saved Successfully: {OUTPUT_PATH}")