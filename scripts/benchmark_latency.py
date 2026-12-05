# scripts/benchmark_latency.py
# =====================================================
# Latency & Throughput Benchmark Suite for Fight Detection
# Measures:
# 1. BiGRU (BEST_NOW2) vs BiLSTM (BEST_NOW2_BiLSTM)
# 2. Batch Size = 1 (Single Real-time CCTV Stream) vs Batch Size = 8 (Multi-Camera)
# 3. Statistical Distribution: Mean, Median (P50), P95, P99, Min, Max, Std Dev, FPS
# 4. Feature Extraction Latency (9-Physics Features from Keypoints)
# =====================================================

import os
import sys
import time
import numpy as np

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

BIGRU_PATH = "models/fight_detection_final_BiGRU.keras"
if not os.path.exists(BIGRU_PATH):
    BIGRU_PATH = "models/ablation_study_BEST_NOW2/architectures/Arch_BiGRU.keras"
    if not os.path.exists(BIGRU_PATH):
        # Fallback to leatest
        BIGRU_PATH = "models/fight_detection_final_BiGRU_20260312_011611_leatest.keras"

BILSTM_PATH = "models/fight_detection_final_BiLSTM_BEST_NOW2.keras"

def benchmark_model(model_name, model, input_shape, num_runs=500, warmup=50):
    print(f"\n📊 Benchmarking: {model_name} (Input: {input_shape})")
    dummy_input = tf.random.normal(input_shape, dtype=tf.float32)

    # 1. Warm-up (Crucial to eliminate graph compilation / allocation overhead)
    for _ in range(warmup):
        _ = model(dummy_input, training=False)

    # 2. Timing loop
    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = model(dummy_input, training=False)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

    latencies = np.array(latencies)
    batch_size = input_shape[0]
    mean_lat = np.mean(latencies)
    median_lat = np.median(latencies)
    p95_lat = np.percentile(latencies, 95)
    p99_lat = np.percentile(latencies, 99)
    std_lat = np.std(latencies)
    fps = (batch_size * 1000.0) / mean_lat

    print(f"   - Mean Latency   : {mean_lat:.3f} ms / batch ({mean_lat/batch_size:.3f} ms / sample)")
    print(f"   - Median (P50)   : {median_lat:.3f} ms")
    print(f"   - 95th Percentile: {p95_lat:.3f} ms")
    print(f"   - 99th Percentile: {p99_lat:.3f} ms")
    print(f"   - Std Deviation  : ±{std_lat:.3f} ms")
    print(f"   - Throughput     : {fps:.1f} samples/sec (FPS)")

    return {
        "model": model_name,
        "batch_size": batch_size,
        "mean_ms": float(mean_lat),
        "median_ms": float(median_lat),
        "p95_ms": float(p95_lat),
        "p99_ms": float(p99_lat),
        "std_ms": float(std_lat),
        "fps": float(fps)
    }

def benchmark_physics_feature_extraction(num_runs=1000, warmup=100):
    print("\n🔬 Benchmarking: 9-Physics Interaction Feature Extraction")
    # Simulate centroids for 2 people over 64 frames
    ca = np.random.randn(64, 2).astype(np.float32)
    cb = np.random.randn(64, 2).astype(np.float32)

    def compute_features(c1, c2):
        # 1. Individual kinematics
        diff1 = np.vstack([[0, 0], np.diff(c1, axis=0)])
        v1 = np.linalg.norm(diff1, axis=1, keepdims=True)
        a1 = np.vstack([[0], np.diff(v1, axis=0)])
        d1 = np.arctan2(diff1[:, 1:], diff1[:, :1])

        diff2 = np.vstack([[0, 0], np.diff(c2, axis=0)])
        v2 = np.linalg.norm(diff2, axis=1, keepdims=True)
        a2 = np.vstack([[0], np.diff(v2, axis=0)])
        d2 = np.arctan2(diff2[:, 1:], diff2[:, :1])

        # 2. Inter-person kinematics
        dist = np.linalg.norm(c1 - c2, axis=1, keepdims=True)
        dist_change = np.vstack([[0], np.diff(dist, axis=0)])
        approach_vel = -dist_change

        return np.hstack([v1, a1, d1, v2, a2, d2, dist, dist_change, approach_vel])

    # Warmup
    for _ in range(warmup):
        _ = compute_features(ca, cb)

    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = compute_features(ca, cb)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    latencies = np.array(latencies)
    mean_lat = np.mean(latencies)
    p95_lat = np.percentile(latencies, 95)
    print(f"   - Mean Feature Calculation: {mean_lat:.4f} ms per window")
    print(f"   - 95th Percentile         : {p95_lat:.4f} ms per window")
    print(f"   - Feature Extraction Rate : {1000.0/mean_lat:.0f} pairs/sec")
    return mean_lat

def main():
    print("=" * 65)
    print(" ⏱️ FIGHT DETECTION INFERENCE LATENCY BENCHMARK SUITE")
    print(f" CPU: Intel/AMD, OS: Windows, TF: {tf.__version__}")
    print("=" * 65)

    # 1. Feature Extraction
    feat_lat = benchmark_physics_feature_extraction()

    # 2. Load Models
    print("\nLoading models for benchmark...")
    bilstm_model = None
    if os.path.exists(BILSTM_PATH):
        print(f"Loaded BiLSTM from: {BILSTM_PATH}")
        bilstm_model = tf.keras.models.load_model(BILSTM_PATH, compile=False)

    bigru_model = None
    # Look for BiGRU model in several possible paths
    candidate_bigru_paths = [
        "models/fight_detection_final_BiGRU.keras",
        "models/fight_detection_final_BiGRU_20260312_011611_leatest.keras",
        "../fight_detection_dashboard/ai_engine/models/fight_detection_final_BiGRU_BEST_NOW2.keras"
    ]
    for p in candidate_bigru_paths:
        if os.path.exists(p):
            print(f"Loaded BiGRU from: {p}")
            bigru_model = tf.keras.models.load_model(p, compile=False)
            break

    # 3. Benchmark Batch Size = 1 (Real-time Single Stream)
    print("\n" + "=" * 65)
    print(" 🟢 SCENARIO 1: SINGLE CCTV STREAM (Batch Size = 1)")
    print("=" * 65)
    res_bilstm_b1 = None
    res_bigru_b1 = None
    if bigru_model:
        res_bigru_b1 = benchmark_model("BEST_NOW2 (BiGRU)", bigru_model, (1, 64, 9), num_runs=500)
    if bilstm_model:
        res_bilstm_b1 = benchmark_model("BEST_NOW2 (BiLSTM)", bilstm_model, (1, 64, 9), num_runs=500)

    # 4. Benchmark Batch Size = 8 (Multi-Camera Stream)
    print("\n" + "=" * 65)
    print(" 🔵 SCENARIO 2: MULTI-CAMERA STREAM (Batch Size = 8)")
    print("=" * 65)
    res_bilstm_b8 = None
    res_bigru_b8 = None
    if bigru_model:
        res_bigru_b8 = benchmark_model("BEST_NOW2 (BiGRU)", bigru_model, (8, 64, 9), num_runs=300)
    if bilstm_model:
        res_bilstm_b8 = benchmark_model("BEST_NOW2 (BiLSTM)", bilstm_model, (8, 64, 9), num_runs=300)

    # Summary
    print("\n" + "=" * 65)
    print(" 📋 SUMMARY COMPARISON TABLE")
    print("=" * 65)
    print(f"{'Model & Batch':<25} | {'Mean Latency':<12} | {'P95 Latency':<12} | {'Throughput (FPS)':<16}")
    print("-" * 65)
    for r in [res_bigru_b1, res_bilstm_b1, res_bigru_b8, res_bilstm_b8]:
        if r:
            lbl = f"{r['model']} (B={r['batch_size']})"
            print(f"{lbl:<25} | {r['mean_ms']:<9.3f} ms | {r['p95_ms']:<9.3f} ms | {r['fps']:<16.1f}")
    print("=" * 65)

if __name__ == "__main__":
    main()
