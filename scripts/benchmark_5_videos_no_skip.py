import cv2
import numpy as np
import collections
import time
import csv
import os
import gc
import torch
import tensorflow as tf
from ultralytics import YOLO
from tensorflow.keras.models import load_model

# Project root (this file lives in scripts/), so paths work on any machine.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ================= HARDWARE CHECK =================
print("\n" + "="*40)
print("🖥️  ตรวจสอบสถานะฮาร์ดแวร์ (Hardware Status)")
print("="*40)
print(f"PyTorch รองรับ GPU (CUDA) หรือไม่?: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"อุปกรณ์ที่ใช้รัน YOLO: {torch.cuda.get_device_name(0)}")

gpus = tf.config.list_physical_devices('GPU')
print(f"TensorFlow รองรับ GPU หรือไม่?: {len(gpus) > 0}")
if len(gpus) > 0:
    print(f"อุปกรณ์ที่ใช้รัน BiLSTM/BiGRU: {gpus[0].name}")
else:
    print("⚠️ TensorFlow กำลังทำงานบน CPU (อาจทำให้ความเร็วตกลง)")
print("="*40 + "\n")

# ================= CONFIGURATION =================
# ใส่ Path ของวิดีโอทั้ง 5 คลิปของคุณ
VIDEO_PATHS = [
    r"data/raw_videos/fight/F_1_0_1_0_1.mp4",
    r"data/raw_videos/fight/F_1_0_1_0_2.mp4",
    r"data/raw_videos/fight/F_1_0_1_0_3.mp4",
    r"data/raw_videos/fight/F_1_0_1_0_4.mp4",
    r"data/raw_videos/fight/F_1_0_1_0_5.mp4"
]

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "reports/benchmark_results_no_skip")  # เปลี่ยนเป็นโฟลเดอร์ที่คุณต้องการเซฟผลลัพธ์
SEQ_LEN = 64

MODELS_TO_COMPARE = {
    "BiGRU": os.path.join(PROJECT_ROOT, "models/fight_detection_final_BiGRU_20260308_203134.keras"),
    "BiLSTM": os.path.join(PROJECT_ROOT, "models/fight_detection_final_BiLSTM_20260308_223018.keras")
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= CORE FUNCTION =================
def run_benchmark_single_video(video_path, model_name, action_model, pose_model):
    # ดึงชื่อไฟล์วิดีโอ (เช่น 'fight_001')
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    expected_feat = action_model.input_shape[-1]
    
    print(f"  ▶️ กำลังรัน: วิดีโอ [{video_name}] | โมเดล [{model_name}] (ประมวลผลทุกเฟรม)")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ❌ Error: ไม่สามารถเปิดไฟล์ {video_path} ได้ ข้ามคลิปนี้...")
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = int(cap.get(cv2.CAP_PROP_FPS))
    
    # กำหนดชื่อไฟล์ Output
    vid_filename = os.path.join(OUTPUT_DIR, f"result_{video_name}_{model_name}.mp4")
    log_filename = os.path.join(OUTPUT_DIR, f"log_{video_name}_{model_name}.csv")
    
    out_video = cv2.VideoWriter(vid_filename, cv2.VideoWriter_fourcc(*'mp4v'), fps_video, (width, height))
    
    # เปิดไฟล์ CSV เพื่อบันทึกรายเฟรม
    log_file = open(log_filename, mode='w', newline='')
    csv_writer = csv.writer(log_file)
    csv_writer.writerow(['frame', 'timestamp', 'status', 'fight_conf', 'latency_ms', 'fps_realtime'])

    track_history = collections.defaultdict(lambda: collections.deque(maxlen=SEQ_LEN))
    
    frame_idx = 0
    total_latency = 0
    predict_count = 0
    conf_list = []
    
    start_bench = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame_idx += 1
        loop_start = time.time()
        
        # 1. YOLO Tracking
        results = pose_model.track(frame, persist=True, verbose=False)
        annotated_frame = results[0].plot()
        
        status, fight_score = "WAITING", 0.0

        if results[0].boxes is not None and results[0].boxes.id is not None:
            ids = results[0].boxes.id.int().cpu().numpy()
            kpts = results[0].keypoints.xyn.cpu().numpy()
            
            # เก็บ Keypoints ลง Buffer
            for i, tid in enumerate(ids):
                flat_kp = kpts[i].flatten()
                if len(flat_kp) == 34: 
                    track_history[tid].append(flat_kp)
            
            # 2. Prediction เมื่อข้อมูลครบ 64 เฟรม (สำหรับ 2 คนแรก)
            if len(ids) >= 2:
                id1, id2 = ids[0], ids[1]
                if len(track_history[id1]) == SEQ_LEN and len(track_history[id2]) == SEQ_LEN:
                    combined = np.concatenate([np.array(track_history[id1]), np.array(track_history[id2])], axis=-1)
                    input_data = np.expand_dims(combined[:, :expected_feat], axis=0)
                    
                    # 🔥 [จุดที่แก้ไข] เปลี่ยนการใช้ .predict() เป็นการเรียกโมเดลโดยตรง (Direct Inference)
                    # ลด Overhead จาก Graph Building ทำให้ความเร็วเพิ่มขึ้นอย่างมากเมื่อทำนายทีละเฟรม
                    prob = action_model(input_data, training=False).numpy()[0][0]
                    
                    fight_score = prob * 100
                    status = "FIGHTING" if prob > 0.5 else "NORMAL"
                    
                    predict_count += 1
                    conf_list.append(fight_score)

        # 3. คำนวณความเร็ว (Latency & FPS)
        latency = (time.time() - loop_start) * 1000
        fps_real = 1000 / latency if latency > 0 else 0
        total_latency += latency

        # 4. วาด Dashboard ลงบนวิดีโอ
        color = (0, 0, 255) if status == "FIGHTING" else (0, 255, 0)
        cv2.rectangle(annotated_frame, (10, 10), (450, 140), (0, 0, 0), -1)
        cv2.putText(annotated_frame, f"{model_name} | {video_name}", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
        cv2.putText(annotated_frame, f"STATUS: {status}", (25, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
        cv2.putText(annotated_frame, f"Conf: {fight_score:.1f}% | FPS: {fps_real:.1f}", (25, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # 5. บันทึกผล
        out_video.write(annotated_frame)
        csv_writer.writerow([frame_idx, time.strftime("%H:%M:%S"), status, f"{fight_score:.2f}", f"{latency:.2f}", f"{fps_real:.2f}"])

        # แสดงผลหน้าจอ
        cv2.imshow("Benchmarking Models", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    # สิ้นสุด 1 วิดีโอ
    cap.release()
    out_video.release()
    log_file.close()
    
    # สรุปสถิติ
    total_time = time.time() - start_bench
    avg_fps = predict_count / total_time if total_time > 0 else 0
    avg_lat = total_latency / predict_count if predict_count > 0 else 0
    max_conf = max(conf_list) if conf_list else 0

    return {
        "Video_Name": video_name,
        "Model": model_name,
        "Avg_FPS": round(avg_fps, 2),
        "Avg_Latency_ms": round(avg_lat, 2),
        "Max_Fight_Conf": round(max_conf, 2),
        "Total_Predicted_Frames": predict_count
    }

# ================= MAIN EXECUTION =================
if __name__ == "__main__":
    print("🚀 เริ่มระบบ Benchmark (Optimized Version)...")
    
    # บังคับ YOLO ให้พยายามใช้ GPU ถ้ามี
    device_to_use = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    pose_model = YOLO("yolo11n-pose.pt").to(device_to_use)
    
    summary_results = []

    # วนลูป 1: รันตามโมเดล
    for model_name, model_path in MODELS_TO_COMPARE.items():
        print(f"\n🧠 โหลดโมเดล: {model_name}...")
        action_model = load_model(model_path)
        
        # วนลูป 2: รันทีละวิดีโอ (1-5 คลิป)
        for video_path in VIDEO_PATHS:
            result = run_benchmark_single_video(
                video_path=video_path,
                model_name=model_name,
                action_model=action_model,
                pose_model=pose_model
            )
            if result:
                summary_results.append(result)
                
        # เคลียร์ Memory เมื่อรันครบ 5 คลิปสำหรับโมเดลนี้
        del action_model
        gc.collect()
        tf.keras.backend.clear_session() # เคลียร์ Keras session เพิ่มความเสถียร

    # ================= สร้างไฟล์สรุปรวมทั้งหมด =================
    if summary_results:
        final_csv_path = os.path.join(OUTPUT_DIR, "final_batch_comparison_report.csv")
        with open(final_csv_path, mode='w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=summary_results[0].keys())
            writer.writeheader()
            writer.writerows(summary_results)

        print(f"\n✅ ประมวลผลเสร็จสมบูรณ์ทั้ง 5 คลิป และ 2 โมเดล!")
        print(f"📊 สรุปผลการทำงานรวมถูกเซฟไว้ที่: {final_csv_path}")
        cv2.destroyAllWindows()