# scripts/step6_inference.py
# =====================================================
# Step 6: Fight detection on a video file or camera
#
# Builds the input exactly like the training data (step 2 + step 4):
#   - YOLO11-Pose + ByteTrack, keypoints divided by frame width/height (0-1)
#   - torso centroid = mean of shoulders and hips (COCO 5, 6, 11, 12)
#   - each pair uses only frames where BOTH people were tracked
#   - 64-frame windows, a new prediction every 32 frames (training stride)
#   - optional causal moving average over the last W window scores of the
#     same pair (W=7 gives the 96.79% / F1 0.8702 result in the README)
#
# Usage:
#   python scripts/step6_inference.py --video path/to/video.mp4
#   python scripts/step6_inference.py --video 0                 # webcam
#   python scripts/step6_inference.py --video clip.mp4 --no-show --output out.mp4
# =====================================================

import argparse
import os
import sys
from collections import deque

import cv2
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from ultralytics import YOLO  # noqa: E402

DEFAULT_MODEL_PATH = "models/fight_detection_final_BiGRU.keras"
DEFAULT_YOLO = "yolo11n-pose.pt"

SEQUENCE_LENGTH = 64   # frames per window (training value)
STRIDE = 32            # frames between predictions (training value)
NUM_FEATURES = 9
TORSO_KEYPOINTS = [5, 6, 11, 12]
PAIR_DISTANCE_FACTOR = 2.5   # pair two people only if centroids are closer than 2.5 x person height

COLOR_NORMAL = (0, 200, 0)
COLOR_FIGHT = (0, 0, 255)
COLOR_WAIT = (0, 200, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def torso_centroid(kp_xy_norm):
    """Mean of shoulders and hips; falls back to all detected keypoints.

    Keypoints that are not visible (confidence < 0.5) are set to (0, 0) by the caller and ignored.
    Returns None when no keypoint is visible.
    """
    pts = np.asarray(kp_xy_norm, dtype=np.float64)
    visible = ~np.all(pts == 0, axis=1)
    torso = [pts[i] for i in TORSO_KEYPOINTS if i < len(pts) and visible[i]]
    if torso:
        return np.mean(torso, axis=0)
    if visible.any():
        return pts[visible].mean(axis=0)
    return None


def physics_features(centroids_a, centroids_b):
    """Same 9 features as step4_feature_engineering_v2_NEWDATA.compute_features."""
    def per_person(c):
        diff = np.vstack([[0.0, 0.0], np.diff(c, axis=0)])
        vel = np.linalg.norm(diff, axis=1)
        direction = np.arctan2(diff[:, 1], diff[:, 0])
        acc = np.concatenate(([0.0], np.diff(vel)))
        return vel, acc, direction

    v_a, a_a, d_a = per_person(centroids_a)
    v_b, a_b, d_b = per_person(centroids_b)
    dist = np.linalg.norm(centroids_a - centroids_b, axis=1)
    dist_change = np.concatenate(([0.0], np.diff(dist)))
    return np.stack([v_a, a_a, d_a, v_b, a_b, d_b, dist, dist_change, -dist_change], axis=1)


class PairState:
    def __init__(self, smooth_window):
        self.centroids = deque(maxlen=SEQUENCE_LENGTH)   # (centroid_a, centroid_b) on shared frames
        self.frames_since_pred = 0
        self.scores = deque(maxlen=max(1, smooth_window))
        self.last_seen = 0

    @property
    def smoothed(self):
        return float(np.mean(self.scores)) if self.scores else None


class FightDetector:
    def __init__(self, model_path, yolo_path, threshold, smooth_window, stride):
        print(f"Loading fight model: {model_path}")
        self.model = tf.keras.models.load_model(model_path)
        print(f"Loading pose model:  {yolo_path}")
        self.yolo = YOLO(yolo_path)
        self.threshold = threshold
        self.smooth_window = smooth_window
        self.stride = stride
        self.pairs = {}
        self.frame_idx = 0

    def _people(self, result, width, height):
        people = {}
        if result.boxes is None or result.boxes.id is None or result.keypoints is None:
            return people
        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.int().cpu().numpy()
        kps = result.keypoints.data.cpu().numpy()        # (N, 17, 3): pixels + confidence
        for box, tid, kp in zip(boxes, ids, kps):
            kp_norm = kp[:, :2] / np.array([width, height], dtype=np.float64)
            kp_norm[(kp[:, 2] < 0.5) | np.all(kp[:, :2] == 0, axis=1)] = 0.0   # not visible
            c = torso_centroid(kp_norm)
            if c is None:
                continue
            people[int(tid)] = {"box": box, "centroid": c,
                                "height": (box[3] - box[1]) / height}
        return people

    def step(self, frame):
        """Process one frame. Returns (people, alerts) where alerts maps pair -> score."""
        self.frame_idx += 1
        height, width = frame.shape[:2]
        result = self.yolo.track(frame, persist=True, verbose=False, tracker="bytetrack.yaml")[0]
        people = self._people(result, width, height)

        ids = sorted(people)
        due = []
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = people[ids[i]], people[ids[j]]
                key = (ids[i], ids[j])
                state = self.pairs.get(key)
                close = np.linalg.norm(a["centroid"] - b["centroid"]) <= \
                    PAIR_DISTANCE_FACTOR * max(a["height"], b["height"])
                if state is None and not close:
                    continue
                if state is None:
                    state = self.pairs[key] = PairState(self.smooth_window)
                state.centroids.append((a["centroid"], b["centroid"]))
                state.last_seen = self.frame_idx
                state.frames_since_pred += 1
                if len(state.centroids) == SEQUENCE_LENGTH and \
                        (not state.scores or state.frames_since_pred >= self.stride):
                    due.append(key)

        if due:
            batch = np.stack([
                physics_features(np.array([c[0] for c in self.pairs[k].centroids]),
                                 np.array([c[1] for c in self.pairs[k].centroids]))
                for k in due
            ]).astype(np.float32)
            probs = self.model(batch, training=False).numpy().reshape(-1)
            for k, p in zip(due, probs):
                self.pairs[k].scores.append(float(p))
                self.pairs[k].frames_since_pred = 0

        # forget pairs not seen for a while
        for k in [k for k, s in self.pairs.items() if self.frame_idx - s.last_seen > SEQUENCE_LENGTH]:
            del self.pairs[k]

        alerts = {}
        for k, s in self.pairs.items():
            score = s.smoothed
            if score is not None and score >= self.threshold and k[0] in people and k[1] in people:
                alerts[k] = score
        return people, alerts


def draw(frame, people, alerts, pairs):
    fighters = {pid for k in alerts for pid in k}
    def box_center(pid):
        x1, y1, x2, y2 = people[pid]["box"]
        return int((x1 + x2) / 2), int((y1 + y2) / 2)

    for (a, b), score in alerts.items():
        c1, c2 = box_center(a), box_center(b)
        cv2.line(frame, c1, c2, COLOR_FIGHT, 3)
        mid = ((c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2 - 10)
        cv2.putText(frame, f"FIGHT {score:.0%}", mid, FONT, 0.8, COLOR_FIGHT, 2)
    waiting = {pid for k, s in pairs.items() if not s.scores for pid in k}
    for pid, info in people.items():
        x1, y1, x2, y2 = info["box"].astype(int)
        if pid in fighters:
            color, label = COLOR_FIGHT, f"ID {pid} FIGHT"
        elif pid in waiting:
            color, label = COLOR_WAIT, f"ID {pid} collecting"
        else:
            color, label = COLOR_NORMAL, f"ID {pid}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(15, y1 - 8)), FONT, 0.5, color, 2)
    return frame


def main():
    parser = argparse.ArgumentParser(description="Run fight detection on a video or camera")
    parser.add_argument("--video", required=True, help="Video file path, or a camera index such as 0")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Trained .keras model")
    parser.add_argument("--yolo", default=DEFAULT_YOLO, help="YOLO pose weights")
    parser.add_argument("--output", default="output_result.mp4", help="Annotated output video ('' to skip)")
    parser.add_argument("--threshold", type=float, default=0.50, help="Alert threshold on the (smoothed) score")
    parser.add_argument("--smooth", type=int, default=7,
                        help="Causal moving average over the last N window scores of a pair (1 = off)")
    parser.add_argument("--stride", type=int, default=STRIDE, help="Frames between predictions for a pair")
    parser.add_argument("--no-show", action="store_true", help="Do not open a preview window")
    args = parser.parse_args()

    source = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {args.video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    detector = FightDetector(args.model, args.yolo, args.threshold, args.smooth, args.stride)
    writer = None
    if args.output:
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        print(f"Writing annotated video to {args.output}")

    alert_frames = 0
    print("Running... (press q in the preview window to stop)")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        people, alerts = detector.step(frame)
        if alerts:
            alert_frames += 1
        frame = draw(frame, people, alerts, detector.pairs)
        cv2.rectangle(frame, (0, 0), (width, 32), (0, 0, 0), -1)
        cv2.putText(frame, f"{os.path.basename(args.model)} | people {len(people)} | fight pairs {len(alerts)}",
                    (10, 22), FONT, 0.6, (255, 255, 255), 1)
        if writer:
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("Fight Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Done. Frames: {detector.frame_idx}, frames with a fight alert: {alert_frames}")


if __name__ == "__main__":
    main()
