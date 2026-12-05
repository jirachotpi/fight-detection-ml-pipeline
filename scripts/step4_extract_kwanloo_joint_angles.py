# scripts/step4_extract_kwanloo_joint_angles.py
# =====================================================
# Joint Angles Feature Extraction (Kwan-Loo et al., IEEE Access 2022 Baseline)
# Extracts 16 Joint Angles (8 angles for Person A + 8 angles for Person B)
# Uses Video-level Splitting (Random State 42) for 100% fair Apple-to-Apple comparison
# =====================================================

import json
import pickle
import numpy as np
import os
import sys
import random
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass


# =====================================================
# ⚙️ Configuration
# =====================================================
INPUT_CANDIDATES = "data/processed/candidates_old_V3/candidate_pairs.json"
INPUT_KEYPOINTS_DIR = "data/processed/keypoints_YOLO_DATA"
OUTPUT_DIR = "data/processed/datasets_final/kwanloo_joint_angles"

SEQUENCE_LENGTH = 64
STRIDE = 32
AUGMENT = True
BALANCE = True
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# =====================================================
# 🏷️ Label Detection Logic
# =====================================================
def get_label_from_name(video_name):
    vid_lower = str(video_name).lower()
    if 'nonfight' in vid_lower or 'non-fight' in vid_lower or 'normal' in vid_lower:
        return 0
    if vid_lower.startswith('n_'):
        return 0
    if 'fight' in vid_lower or 'violent' in vid_lower or 'violence' in vid_lower:
        return 1
    if vid_lower.startswith('f_'):
        return 1
    return 0

# =====================================================
# 📐 Joint Angles Calculation (Kwan-Loo et al., 2022)
# =====================================================
def compute_joint_angles(keypoints):
    """
    Computes 8 key joint angles for a person:
    1. Left Elbow:   (5: L_Shoulder,  7: L_Elbow,   9: L_Wrist)
    2. Right Elbow:  (6: R_Shoulder,  8: R_Elbow,  10: R_Wrist)
    3. Left Shoulder:(11: L_Hip,       5: L_Shoulder,7: L_Elbow)
    4. Right Shoulder:(12: R_Hip,      6: R_Shoulder,8: R_Elbow)
    5. Left Knee:    (11: L_Hip,      13: L_Knee,   15: L_Ankle)
    6. Right Knee:   (12: R_Hip,      14: R_Knee,   16: R_Ankle)
    7. Left Hip:     (5: L_Shoulder,  11: L_Hip,    13: L_Knee)
    8. Right Hip:    (6: R_Shoulder,  12: R_Hip,    14: R_Knee)
    Returns: numpy array of shape (8,), normalized to [0, 1]
    """
    kp = np.array(keypoints).reshape(-1, 3 if len(np.array(keypoints)) % 3 == 0 else 2)
    pts = kp[:, :2]  # (17, 2)

    triplets = [
        (5, 7, 9),    # Left Elbow
        (6, 8, 10),   # Right Elbow
        (11, 5, 7),   # Left Shoulder
        (12, 6, 8),   # Right Shoulder
        (11, 13, 15), # Left Knee
        (12, 14, 16), # Right Knee
        (5, 11, 13),  # Left Hip
        (6, 12, 14),  # Right Hip
    ]

    angles = []
    for a, b, c in triplets:
        if a < len(pts) and b < len(pts) and c < len(pts):
            p_a, p_b, p_c = pts[a], pts[b], pts[c]
            if np.all(p_a == 0) or np.all(p_b == 0) or np.all(p_c == 0):
                angles.append(0.0)
            else:
                ba = p_a - p_b
                bc = p_c - p_b
                norm_ba = np.linalg.norm(ba)
                norm_bc = np.linalg.norm(bc)
                if norm_ba < 1e-6 or norm_bc < 1e-6:
                    angles.append(0.0)
                else:
                    cosine = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
                    angles.append(float(np.arccos(cosine) / np.pi))
        else:
            angles.append(0.0)

    return np.array(angles, dtype=np.float32)

def compute_pair_features(fa_list, fb_list):
    """
    For aligned frames, computes 16 joint angles (8 for person A + 8 for person B)
    """
    features = []
    for ka, kb in zip(fa_list, fb_list):
        ang_a = compute_joint_angles(ka)
        ang_b = compute_joint_angles(kb)
        pair_angles = np.concatenate([ang_a, ang_b])  # shape (16,)
        features.append(pair_angles)
    return np.array(features, dtype=np.float32)

def load_pkl_robust(video_name, track_id):
    base_dir = Path(INPUT_KEYPOINTS_DIR)
    patterns = [
        f"{video_name}_id{track_id}.pkl",
        f"{video_name}_track_{track_id}.pkl"
    ]
    for pat in patterns:
        path = base_dir / pat
        if path.exists():
            with open(path, 'rb') as f:
                return pickle.load(f)
    return None

def augment_sequence(sequence):
    noise = np.random.normal(0, 0.02, sequence.shape)
    return [np.clip(sequence + noise, 0.0, 1.0)]

# =====================================================
# 🚀 Execution Pipeline
# =====================================================
def run_pipeline():
    print("🚀 STARTING KWAN-LOO ET AL. (2022) JOINT ANGLES FEATURE EXTRACTION")
    print(f"   Input Candidates: {INPUT_CANDIDATES}")
    print(f"   Input Keypoints : {INPUT_KEYPOINTS_DIR}")
    print(f"   Output Directory: {OUTPUT_DIR}")
    print("=" * 65)

    with open(INPUT_CANDIDATES, 'r', encoding='utf-8') as f:
        candidates = json.load(f)

    video_data_store = {}

    print("Phase 1: Extracting 16 Joint Angles from Candidate Pairs (Optimized)...")
    for entry in tqdm(candidates):
        video_name = entry.get('video') or entry.get('video_name')
        pairs = entry.get('candidate_pairs', [entry])

        if not pairs:
            continue

        if video_name not in video_data_store:
            video_data_store[video_name] = []

        label = get_label_from_name(video_name)

        # Collect all unique track_ids needed for this video
        needed_tracks = set()
        for p in pairs:
            t1 = p.get('track_id_1') if p.get('track_id_1') is not None else p.get('id_1')
            t2 = p.get('track_id_2') if p.get('track_id_2') is not None else p.get('id_2')
            if t1 is not None: needed_tracks.add(t1)
            if t2 is not None: needed_tracks.add(t2)

        # Pre-load and pre-compute 8 angles per track once per video
        track_angles = {}
        for tid in needed_tracks:
            d = load_pkl_robust(video_name, tid)
            if not d:
                continue
            f_map = {}
            for x in d:
                fid = x.get('frame') if x.get('frame') is not None else x.get('frame_id')
                kp = x.get('keypoints') if x.get('keypoints') is not None else x.get('pose')
                if fid is not None and kp is not None:
                    f_map[fid] = compute_joint_angles(kp)
            if f_map:
                track_angles[tid] = f_map

        # Now assemble pairs efficiently from cached angles
        for p in pairs:
            t1 = p.get('track_id_1') if p.get('track_id_1') is not None else p.get('id_1')
            t2 = p.get('track_id_2') if p.get('track_id_2') is not None else p.get('id_2')

            if t1 not in track_angles or t2 not in track_angles:
                continue

            fa_dict = track_angles[t1]
            fb_dict = track_angles[t2]
            common = sorted(set(fa_dict.keys()) & set(fb_dict.keys()))

            if len(common) < SEQUENCE_LENGTH:
                continue

            # Stack 16 angles across common frames
            feats = np.stack([np.concatenate([fa_dict[f], fb_dict[f]]) for f in common])

            for i in range(0, len(feats) - SEQUENCE_LENGTH + 1, STRIDE):
                window = feats[i : i + SEQUENCE_LENGTH]
                video_data_store[video_name].append({'x': window, 'y': label})


    # --- Video-level Split (Deterministic with Random State 42) ---
    all_videos = sorted(list(video_data_store.keys()))
    train_vids, test_vids = train_test_split(all_videos, test_size=0.2, random_state=RANDOM_SEED)
    train_vids, val_vids = train_test_split(train_vids, test_size=0.2, random_state=RANDOM_SEED)

    print(f"\nPhase 2: Video-level Split:")
    print(f"   Total Videos: {len(all_videos)} (Train: {len(train_vids)}, Val: {len(val_vids)}, Test: {len(test_vids)})")

    def collect_set(vid_list):
        X, y = [], []
        for v in vid_list:
            for item in video_data_store[v]:
                X.append(item['x'])
                y.append(item['y'])
        return X, y

    X_train, y_train = collect_set(train_vids)
    X_val, y_val = collect_set(val_vids)
    X_test, y_test = collect_set(test_vids)

    # --- Augmentation & Balancing for Train Set only ---
    if AUGMENT:
        print("Phase 3: Augmenting Train Data with Gaussian Noise...")
        new_X, new_y = [], []
        for i in range(len(y_train)):
            if y_train[i] == 1:
                aug = augment_sequence(X_train[i])
                new_X.extend(aug)
                new_y.extend([1] * len(aug))
        X_train.extend(new_X)
        y_train.extend(new_y)

    if BALANCE:
        print("Phase 4: Balancing Train Classes...")
        f_idx = [i for i, l in enumerate(y_train) if l == 1]
        n_idx = [i for i, l in enumerate(y_train) if l == 0]
        min_size = min(len(f_idx), len(n_idx))
        keep_idx = random.sample(f_idx, min_size) + random.sample(n_idx, min_size)
        random.shuffle(keep_idx)
        X_train = [X_train[i] for i in keep_idx]
        y_train = [y_train[i] for i in keep_idx]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    X_train_arr = np.array(X_train, dtype=np.float32)
    y_train_arr = np.array(y_train, dtype=np.int32)
    X_val_arr = np.array(X_val, dtype=np.float32)
    y_val_arr = np.array(y_val, dtype=np.int32)
    X_test_arr = np.array(X_test, dtype=np.float32)
    y_test_arr = np.array(y_test, dtype=np.int32)

    np.save(f"{OUTPUT_DIR}/X_train.npy", X_train_arr)
    np.save(f"{OUTPUT_DIR}/y_train.npy", y_train_arr)
    np.save(f"{OUTPUT_DIR}/X_val.npy", X_val_arr)
    np.save(f"{OUTPUT_DIR}/y_val.npy", y_val_arr)
    np.save(f"{OUTPUT_DIR}/X_test.npy", X_test_arr)
    np.save(f"{OUTPUT_DIR}/y_test.npy", y_test_arr)

    print(f"\n✅ DONE! Kwan-Loo Joint Angles dataset created successfully!")
    print(f"   Train : Shape={X_train_arr.shape} | Fight={np.sum(y_train_arr==1)}, Normal={np.sum(y_train_arr==0)}")
    print(f"   Val   : Shape={X_val_arr.shape} | Fight={np.sum(y_val_arr==1)}, Normal={np.sum(y_val_arr==0)}")
    print(f"   Test  : Shape={X_test_arr.shape} | Fight={np.sum(y_test_arr==1)}, Normal={np.sum(y_test_arr==0)}")

if __name__ == "__main__":
    run_pipeline()
