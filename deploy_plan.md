# 🚀 Fight Detection — Web Dashboard Deployment Plan (Final)

## เป้าหมาย

ออกแบบและสร้างระบบ **Web Dashboard เฝ้าระวังการทะเลาะวิวาท** แบบ Real-time สำหรับกล้อง CCTV หลายตัวตามสถานที่สาธารณะ/อาคาร โดยใช้โมเดล BiGRU ที่ดีที่สุด พร้อมรองรับการ upgrade โมเดล ทำงานร่วมกันผ่าน GitHub และ deploy ทั้งแบบ Local (Windows) และ Cloud (Vercel + Render)

---

## 📋 สรุปข้อกำหนดจากผู้ใช้

| หัวข้อ | รายละเอียด |
|---|---|
| **กล้อง CCTV** | สถานที่สาธารณะ/อาคาร — รองรับ RTSP (IP Camera) + upload video ทดสอบ |
| **Server** | Local ก่อน (Windows) → Cloud: Frontend/Vercel, Backend/Render |
| **Alert** | Email (SMTP) + Real-time notification บนเว็บให้เจ้าหน้าที่เห็นทันที |
| **OS** | Windows (dev) |
| **Repo** | GitHub repo แยกใหม่ เฉพาะโค้ด dashboard (ไม่รวมไฟล์ขนาดใหญ่) |
| **ทีม** | ทำงานร่วมกันผ่าน GitHub ได้ |

---

## User Review Required

> [!IMPORTANT]
> **ข้อจำกัดสำคัญของ Cloud Deployment ที่ต้องเข้าใจ:**
>
> **AI Inference (YOLO + BiGRU) ไม่สามารถรันบน Vercel/Render ฟรีได้** เพราะ:
> - ต้องการ RAM 2-4 GB ต่อกล้อง 1 ตัว
> - ต้องการ GPU หรือ CPU แรงๆ
> - Render free tier หยุดทำงานเมื่อ idle 15 นาที
>
> **แนวทางแก้ไข (Hybrid Architecture):**
> - **AI Engine** → รันบน local machine ที่อยู่ใกล้กล้อง (on-premise)
> - **Backend API + Database** → Cloud (Render + MongoDB Atlas)
> - **Frontend** → Vercel
>
> ✅ วิธีนี้เหมาะกับการใช้งานจริง เพราะ AI engine ต้องเข้าถึงกล้องในเครือข่ายเดียวกันอยู่แล้ว

> [!WARNING]
> **สำหรับ Local Testing ก่อน:**
> ทุก service รันบน localhost ก่อน ไม่ต้อง cloud จนกว่าจะพร้อม
> ต้องติดตั้ง: Python 3.10+, Node.js 18+, Docker Desktop สำหรับ MongoDB/Redis

---

## สถาปัตยกรรมระบบ

### Hybrid Architecture (Production)

```mermaid
graph TD
    subgraph "On-Premise (Local Network)"
        CAM["📷 IP Cameras\nRTSP Stream"]
        AI["🤖 AI Engine\nWindows / Linux PC\n(YOLO + BiGRU)"]
    end

    subgraph "Cloud (Internet)"
        BE["⚡ Backend API\nFastAPI on Render"]
        FE["🌐 Frontend\nNext.js on Vercel"]
        DB["🍃 MongoDB Atlas\nDatabase"]
        RD["⚡ Upstash Redis\nCache + Pub/Sub"]
        FS["💾 Cloudinary / S3\nVideo Clips + Images"]
    end

    subgraph "Users"
        OFF["👮 เจ้าหน้าที่\nBrowser"]
        EMAIL["📧 Email Alert"]
    end

    CAM --"RTSP"--> AI
    AI --"REST API + Events"--> BE
    BE <--> DB
    BE <--> RD
    BE --> FS
    BE --"WebSocket"--> FE
    FE --> OFF
    BE --> EMAIL
```

### Local Development (ทดสอบก่อน)

```mermaid
graph LR
    CAM["📷 กล้อง / Video File"] --> AI["🤖 AI Engine\nlocalhost"]
    AI --> BE["⚡ FastAPI\nlocalhost:8000"]
    BE --> DB["🍃 MongoDB\nlocalhost:27017"]
    BE --> RD["⚡ Redis\nlocalhost:6379"]
    BE --> FE["🌐 Next.js\nlocalhost:3000"]
```

---

## Tech Stack (ปรับปรุงแล้ว)

| Layer | Technology | เหตุผล |
|---|---|---|
| **Frontend** | **Next.js 14** (App Router + TypeScript) | SSR, WebSocket, deploy บน Vercel ฟรี |
| **UI** | **shadcn/ui + TailwindCSS** | Dashboard สวยงาม, Dark Mode, responsive |
| **Real-time** | **WebSocket** (built-in Next.js) | แจ้งเตือนทันทีในเว็บ |
| **Backend** | **FastAPI (Python 3.10)** | ใช้ Python เหมือน AI code, async native |
| **AI Engine** | **Python process** (แยกจาก API) | รัน on-premise ใกล้กล้อง |
| **Database** | **MongoDB** (Atlas cloud / local) | Event-based, flexible schema |
| **Cache** | **Redis** (Upstash / local) | Real-time state, Pub/Sub |
| **Auth** | **JWT + bcrypt** | Stateless, ไม่พึ่ง external service |
| **Alert** | **Email via SMTP** (Gmail App Password) | ง่าย ไม่ต้องมี API key แพง |
| **Storage** | **Local FS → Cloudinary** | เก็บ video clip / thumbnail เหตุการณ์ |
| **Version Control** | **GitHub** | ทำงานร่วมกัน, CI/CD |
| **Container (optional)** | **Docker Desktop** | รัน MongoDB + Redis บน Windows ง่ายขึ้น |

---

## โครงสร้าง GitHub Repository

```
fight-detection-dashboard/          ← GitHub repo ใหม่
│
├── 📄 README.md                    # คู่มือ setup สำหรับทีม
├── 📄 .gitignore                   # ไม่ push โมเดล/ข้อมูลขนาดใหญ่
├── 📄 .env.example                 # template ตัวแปร environment
├── 📄 docker-compose.dev.yml       # MongoDB + Redis สำหรับ local dev
│
├── 📁 ai_engine/                   # AI Inference (รัน on-premise)
│   ├── detector.py                 # Core: YOLO + BiGRU pipeline
│   ├── worker.py                   # Camera worker process
│   ├── model_loader.py             # Hot-swap model
│   ├── requirements.txt            # tensorflow, ultralytics, opencv
│   ├── models/                     # ← .gitignore (ไฟล์ใหญ่)
│   │   └── .gitkeep               # โฟลเดอร์ว่าง placeholder
│   └── README.md                   # วิธี setup AI engine
│
├── 📁 backend/                     # FastAPI
│   ├── 📁 app/
│   │   ├── main.py
│   │   ├── 📁 api/
│   │   │   ├── auth.py
│   │   │   ├── cameras.py
│   │   │   ├── incidents.py
│   │   │   ├── models_api.py       # จัดการ AI model versions
│   │   │   └── websocket.py
│   │   ├── 📁 services/
│   │   │   ├── alert_service.py    # Email notifications
│   │   │   └── storage_service.py  # บันทึก video clips
│   │   ├── 📁 schemas/             # Pydantic models
│   │   └── 📁 core/
│   │       ├── config.py           # ENV settings
│   │       ├── database.py         # MongoDB
│   │       └── security.py         # JWT
│   ├── requirements.txt
│   ├── Dockerfile
│   └── README.md
│
├── 📁 frontend/                    # Next.js 14
│   ├── 📁 app/
│   │   ├── (auth)/login/page.tsx
│   │   └── (dashboard)/
│   │       ├── layout.tsx          # Sidebar + Header
│   │       ├── page.tsx            # Live Dashboard
│   │       ├── incidents/page.tsx  # ประวัติเหตุการณ์
│   │       ├── cameras/page.tsx    # จัดการกล้อง
│   │       ├── test/page.tsx       # ทดสอบวิดีโอ
│   │       └── settings/page.tsx   # ตั้งค่า (alert, model)
│   ├── 📁 components/
│   │   ├── CameraGrid.tsx
│   │   ├── CameraCard.tsx
│   │   ├── AlertBanner.tsx         # แจ้งเตือน fight บนเว็บ
│   │   ├── IncidentTable.tsx
│   │   ├── VideoUpload.tsx
│   │   └── NotificationBell.tsx    # Bell icon + dropdown
│   ├── 📁 lib/
│   │   ├── api.ts
│   │   └── useWebSocket.ts         # React Hook สำหรับ WS
│   ├── package.json
│   ├── Dockerfile
│   └── .env.local.example
│
└── 📁 .github/
    └── 📁 workflows/
        ├── frontend-deploy.yml     # Auto deploy to Vercel
        └── backend-deploy.yml      # Auto deploy to Render
```

### .gitignore ที่สำคัญ

```gitignore
# AI Models (ไฟล์ใหญ่ - ไม่ push ขึ้น GitHub)
*.keras
*.pt
*.pkl
*.npy

# ข้อมูล/วิดีโอ
data/
raw_videos/
clips/
__pycache__/
*.pyc

# Environment
.env
.env.local

# Node
node_modules/
.next/

# Python
venv/
.venv/

# IDE
.vscode/settings.json
```

> [!NOTE]
> **วิธีแชร์ model file กับทีม:**
> ใช้ script `download_model.py` ที่ดาวน์โหลดจาก Google Drive / Hugging Face Hub
> หรือแชร์ผ่าน link ใน README.md

---

## Proposed Changes (รายละเอียด Implementation)

---

### Component 1: AI Engine (on-premise)

#### [NEW] ai_engine/detector.py

ดึง logic จาก `step6_inference.py` มา refactor ให้เป็น class ที่ clean และ testable:

```python
# ai_engine/detector.py
import numpy as np, cv2, json
from collections import deque
from datetime import datetime
import tensorflow as tf
from ultralytics import YOLO
import httpx  # ส่ง event ไป FastAPI backend

SEQUENCE_LENGTH = 64
NUM_FEATURES = 9

class FightDetectionEngine:
    def __init__(self, camera_id: str, model_path: str, api_url: str, api_key: str):
        self.camera_id = camera_id
        self.api_url = api_url
        self.api_key = api_key
        self.conf_threshold = 0.50
        
        self.yolo = YOLO("models/yolo11n-pose.pt")
        self.fight_model = tf.keras.models.load_model(model_path)
        self.model_name = model_path.split("/")[-1]
        self.track_history: dict[int, deque] = {}

    def reload_model(self, new_model_path: str):
        """Hot-swap โมเดลโดยไม่ต้องรีสตาร์ท"""
        del self.fight_model
        self.fight_model = tf.keras.models.load_model(new_model_path)
        self.model_name = new_model_path.split("/")[-1]

    def process_frame(self, frame: np.ndarray) -> list:
        """ประมวลผล 1 เฟรม → คืน list of fight events"""
        results = self.yolo.track(frame, persist=True, verbose=False)[0]
        fight_events = []

        if results.boxes.id is None:
            return []

        boxes = results.boxes.xyxy.cpu().numpy()
        track_ids = results.boxes.id.int().cpu().numpy()
        keypoints = results.keypoints.data.cpu().numpy()  # (N, 17, 3)

        for box, tid, kp in zip(boxes, track_ids, keypoints):
            centroid = self._get_centroid(kp[:, :2])
            if tid not in self.track_history:
                self.track_history[tid] = deque(maxlen=SEQUENCE_LENGTH)
            self.track_history[tid].append(centroid)

        # Pairwise fight check
        active_ids = list(self.track_history.keys())
        for i in range(len(active_ids)):
            for j in range(i + 1, len(active_ids)):
                id1, id2 = active_ids[i], active_ids[j]
                h1, h2 = self.track_history[id1], self.track_history[id2]
                if len(h1) == SEQUENCE_LENGTH and len(h2) == SEQUENCE_LENGTH:
                    tensor = self._compute_features(np.array(h1), np.array(h2))
                    prob = float(self.fight_model.predict(tensor, verbose=0)[0][0])
                    if prob > self.conf_threshold:
                        fight_events.append({
                            "track_ids": [int(id1), int(id2)],
                            "confidence": round(prob, 4),
                            "model_used": self.model_name
                        })

        if fight_events:
            self._report_to_backend(fight_events, frame)

        return fight_events

    def _get_centroid(self, pts):
        target = [5, 6, 11, 12]  # ไหล่ + สะโพก
        valid = [pts[i] for i in target if i < len(pts) and not np.all(pts[i] == 0)]
        return np.mean(valid, axis=0) if valid else np.array([0.0, 0.0])

    def _compute_features(self, ca, cb) -> np.ndarray:
        """คำนวณ 9 physics features → (1, 64, 9)"""
        def physics(c):
            diff = np.vstack([[0, 0], np.diff(c, axis=0)])
            vel = np.linalg.norm(diff, axis=1)
            return vel, np.concatenate([[0], np.diff(vel)]), np.arctan2(diff[:,1], diff[:,0])
        va, aa, da = physics(ca)
        vb, ab, db = physics(cb)
        dist = np.linalg.norm(ca - cb, axis=1)
        dc = np.concatenate([[0], np.diff(dist)])
        feat = np.stack([va, aa, da, vb, ab, db, dist, dc, -dc], axis=1)
        return np.expand_dims(feat, 0)

    def _report_to_backend(self, events: list, frame: np.ndarray):
        """ส่ง fight event ไปยัง Backend API"""
        _, img_encoded = cv2.imencode('.jpg', frame)
        try:
            httpx.post(
                f"{self.api_url}/api/events/fight",
                headers={"X-API-Key": self.api_key},
                data={"camera_id": self.camera_id,
                      "events": json.dumps(events),
                      "timestamp": datetime.utcnow().isoformat()},
                files={"thumbnail": img_encoded.tobytes()},
                timeout=5.0
            )
        except Exception as e:
            print(f"[WARN] Failed to report event: {e}")
```

#### [NEW] ai_engine/worker.py

```python
# ai_engine/worker.py
import cv2, time, os, json
import redis
from detector import FightDetectionEngine

def run_camera_worker(camera: dict, model_path: str, api_url: str, api_key: str):
    rd = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))
    engine = FightDetectionEngine(camera["id"], model_path, api_url, api_key)

    while True:
        cap = cv2.VideoCapture(camera["rtsp_url"])
        if not cap.isOpened():
            print(f"[{camera['id']}] Cannot connect, retrying in 5s...")
            time.sleep(5)
            continue

        print(f"[{camera['id']}] Connected: {camera['rtsp_url']}")

        while cap.isOpened():
            # ฟัง Redis สำหรับ model reload signal
            msg = rd.lpop(f"cmd:{camera['id']}")
            if msg:
                cmd = json.loads(msg)
                if cmd.get("action") == "reload_model":
                    engine.reload_model(cmd["model_path"])

            ret, frame = cap.read()
            if not ret:
                print(f"[{camera['id']}] Stream lost, reconnecting...")
                break

            engine.process_frame(frame)
            time.sleep(0.033)  # ~30 FPS max

        cap.release()
```

---

### Component 2: Backend (FastAPI)

#### [NEW] backend/app/main.py

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.core.database import connect_db, disconnect_db
from app.api import auth, cameras, incidents, models_api, events, websocket

@asynccontextmanager
async def lifespan(app: FastAPI):
    await connect_db()
    yield
    await disconnect_db()

app = FastAPI(title="Fight Detection API", version="1.0.0", lifespan=lifespan)

app.add_middleware(CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://*.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(auth.router,      prefix="/api/auth",      tags=["Auth"])
app.include_router(cameras.router,   prefix="/api/cameras",   tags=["Cameras"])
app.include_router(incidents.router, prefix="/api/incidents", tags=["Incidents"])
app.include_router(models_api.router,prefix="/api/models",    tags=["Models"])
app.include_router(events.router,    prefix="/api/events",    tags=["Events"])  # รับ event จาก AI engine
app.include_router(websocket.router)
```

#### REST API Endpoints ทั้งหมด

| Method | Endpoint | Auth | หน้าที่ |
|---|---|---|---|
| POST | `/api/auth/login` | — | Login รับ JWT |
| POST | `/api/auth/refresh` | JWT | Refresh token |
| GET | `/api/cameras` | JWT | รายการกล้องทั้งหมด + status |
| POST | `/api/cameras` | Admin | เพิ่มกล้องใหม่ (rtsp_url, name, location) |
| PUT | `/api/cameras/{id}` | Admin | แก้ไขกล้อง (threshold, name) |
| DELETE | `/api/cameras/{id}` | Admin | ลบกล้อง |
| GET | `/api/incidents` | JWT | ประวัติ (paginated, filter by camera/date) |
| GET | `/api/incidents/{id}` | JWT | รายละเอียด + video clip path |
| POST | `/api/incidents/test` | JWT | อัปโหลดวิดีโอทดสอบ |
| GET | `/api/models` | JWT | รายการโมเดล AI ทั้งหมด |
| POST | `/api/models/upload` | Admin | อัปโหลดโมเดลใหม่ (.keras) |
| POST | `/api/models/{id}/activate` | Admin | เปิดใช้งานโมเดล + reload workers |
| POST | `/api/events/fight` | API-Key | รับ fight event จาก AI engine |
| WS | `/ws?token={jwt}` | JWT | WebSocket real-time |

#### [NEW] backend/app/api/websocket.py

```python
from fastapi import WebSocket, WebSocketDisconnect, Query
from app.core.security import verify_jwt_ws
import asyncio, json, redis.asyncio as aioredis

connected_clients: list[WebSocket] = []

@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, token: str = Query(...)):
    # ตรวจสอบ JWT ก่อน accept
    user = await verify_jwt_ws(token)
    if not user:
        await websocket.close(code=4001, reason="Unauthorized")
        return

    await websocket.accept()
    connected_clients.append(websocket)

    rd = await aioredis.from_url(settings.REDIS_URL)
    pubsub = rd.pubsub()
    await pubsub.subscribe("fight_events")

    try:
        async for message in pubsub.listen():
            if message["type"] == "message":
                # ส่ง event ไปยัง client ที่เชื่อมต่ออยู่
                await websocket.send_text(message["data"].decode())
    except WebSocketDisconnect:
        connected_clients.remove(websocket)
    finally:
        await pubsub.unsubscribe("fight_events")
```

#### [NEW] backend/app/services/alert_service.py

```python
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from app.core.config import settings

async def send_fight_alert_email(incident: dict, thumbnail_bytes: bytes = None):
    """ส่ง Email แจ้งเตือนเมื่อตรวจพบการทะเลาะ"""
    msg = MIMEMultipart("related")
    msg["Subject"] = f"🚨 แจ้งเตือน: ตรวจพบการทะเลาะวิวาท — {incident['camera_name']}"
    msg["From"] = settings.SMTP_FROM
    msg["To"] = ", ".join(settings.ALERT_EMAILS)

    html = f"""
    <html><body>
      <div style="font-family:sans-serif; max-width:600px; margin:auto">
        <div style="background:#dc2626;color:white;padding:20px;border-radius:8px 8px 0 0">
          <h2>🚨 ตรวจพบการทะเลาะวิวาท!</h2>
        </div>
        <div style="padding:20px;border:1px solid #e5e7eb">
          <table style="width:100%">
            <tr><td><b>กล้อง:</b></td><td>{incident['camera_name']}</td></tr>
            <tr><td><b>สถานที่:</b></td><td>{incident['location']}</td></tr>
            <tr><td><b>เวลา:</b></td><td>{incident['timestamp']}</td></tr>
            <tr><td><b>ความมั่นใจ:</b></td><td>{incident['confidence']*100:.1f}%</td></tr>
          </table>
          {"<img src='cid:thumbnail' style='width:100%;margin-top:16px;border-radius:4px'/>" if thumbnail_bytes else ""}
          <div style="margin-top:16px">
            <a href="{settings.DASHBOARD_URL}/incidents/{incident['id']}"
               style="background:#1d4ed8;color:white;padding:10px 20px;
                      border-radius:6px;text-decoration:none">
              ดูรายละเอียดบน Dashboard →
            </a>
          </div>
        </div>
      </div>
    </body></html>
    """

    msg.attach(MIMEText(html, "html"))
    if thumbnail_bytes:
        img = MIMEImage(thumbnail_bytes, name="thumbnail.jpg")
        img.add_header("Content-ID", "<thumbnail>")
        msg.attach(img)

    with smtplib.SMTP_SSL(settings.SMTP_HOST, settings.SMTP_PORT) as server:
        server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
        server.send_message(msg)
```

---

### Component 3: Database Schema (MongoDB)

```javascript
// collections

// users
{
  _id: ObjectId,
  username: "officer01",
  email: "officer@example.com",
  password_hash: "$2b$12$...",
  role: "admin" | "viewer",
  is_active: true,
  created_at: ISODate("2026-08-02")
}

// cameras
{
  _id: ObjectId,
  name: "ทางเข้าอาคาร A",
  rtsp_url: "rtsp://192.168.1.100:554/stream1",
  location: "ชั้น 1 อาคาร A",
  status: "online" | "offline" | "error",
  is_active: true,
  threshold: 0.50,        // ปรับแยกต่อกล้อง
  last_seen: ISODate,
  created_at: ISODate
}

// incidents (เหตุการณ์ทะเลาะ)
{
  _id: ObjectId,
  camera_id: ObjectId,
  camera_name: "ทางเข้าอาคาร A",
  location: "ชั้น 1 อาคาร A",
  confidence: 0.87,
  track_ids: [3, 7],
  clip_path: "clips/2026-08-02/abc123.mp4",   // Local FS หรือ Cloudinary URL
  thumbnail_path: "thumbnails/abc123.jpg",
  model_used: "fight_detection_final_BiGRU_20260312_011611_leatest.keras",
  alert_sent: true,
  reviewed: false,
  reviewed_by: null,
  review_note: null,
  timestamp: ISODate("2026-08-02T14:23:05Z"),
  duration_seconds: 5
}

// ai_models (จัดการเวอร์ชัน)
{
  _id: ObjectId,
  filename: "fight_detection_final_BiGRU_20260312_011611_leatest.keras",
  display_name: "BiGRU Best (Mar 12) ⭐",
  architecture: "BiGRU",
  metrics: { accuracy: 0.9596, f1_fight: 0.87, auc_roc: 0.9923, recall: 0.95 },
  sequence_length: 64,
  num_features: 9,
  is_active: true,        // โมเดลที่ใช้งานอยู่ (มีได้ 1 ตัว)
  file_size_mb: 1.37,
  uploaded_at: ISODate,
  uploaded_by: "admin"
}

// notifications (สำหรับ bell icon บนเว็บ)
{
  _id: ObjectId,
  incident_id: ObjectId,
  camera_name: "ทางเข้าอาคาร A",
  confidence: 0.87,
  read_by: [],            // array of user IDs ที่อ่านแล้ว
  timestamp: ISODate
}
```

---

### Component 4: Frontend (Next.js 14)

#### หน้า Live Dashboard (`/`)

```
┌─────────────────────────────────────────────────────────────────┐
│ 🛡️ Fight Detection Dashboard    [🔔 3] [👤 เจ้าหน้าที่]  [🌙]  │
├──────────────┬──────────────────────────────────────────────────┤
│              │  🔴 FIGHT DETECTED! ทางเข้าอาคาร A — 14:23:05  │
│ 📷 กล้อง    ├──────────────────────────────────────────────────┤
│ ————————    │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐│
│ ✅ ทางเข้า A│  │ CAM 1 🟢   │ │ CAM 2 🔴   │ │ CAM 3 🟢   ││
│ 🔴 ลานจอดรถ│  │ [LIVE Feed] │ │[FIGHT 87%] │ │ [LIVE Feed] ││
│ ✅ ล็อบบี้  │  │ Normal      │ │ ⚠️ FIGHT!  │ │ Normal      ││
│ ⚫ ชั้น 2   │  └─────────────┘ └─────────────┘ └─────────────┘│
│  (offline)  │                                                   │
│             │  ┌─────────────┐ ┌─────────────┐                 │
│ 📊 วันนี้   │  │ CAM 4 🟡   │ │    + เพิ่ม  │                 │
│ 5 เหตุการณ์ │  │ Buffering   │ │    กล้อง   │                 │
│             │  │ 43/64 frame │ │             │                 │
│ 🔔 แจ้งเตือน│  └─────────────┘ └─────────────┘                 │
│ 14:23 CAM2  │                                                   │
│ 14:10 CAM1  │  📊 สถิติ: Online 4/5 | วันนี้ 5 เหตุการณ์       │
└──────────────┴──────────────────────────────────────────────────┘
```

#### [NEW] components/AlertBanner.tsx

```tsx
// แสดง banner alert เมื่อมี fight ตรวจพบ (real-time)
"use client"
import { useEffect, useState } from "react"
import { useWebSocket } from "@/lib/useWebSocket"

export function AlertBanner() {
  const [alerts, setAlerts] = useState<Alert[]>([])
  const { lastMessage } = useWebSocket()

  useEffect(() => {
    if (lastMessage?.type === "fight_detected") {
      const alert = {
        id: Date.now(),
        camera: lastMessage.camera_name,
        confidence: lastMessage.confidence,
        time: new Date().toLocaleTimeString("th-TH"),
        incidentId: lastMessage.incident_id
      }
      setAlerts(prev => [alert, ...prev.slice(0, 4)]) // max 5

      // เสียงแจ้งเตือน
      new Audio("/alert.mp3").play().catch(() => {})

      // Auto dismiss หลัง 30 วินาที
      setTimeout(() => {
        setAlerts(prev => prev.filter(a => a.id !== alert.id))
      }, 30000)
    }
  }, [lastMessage])

  return (
    <div className="fixed top-16 right-4 z-50 space-y-2">
      {alerts.map(alert => (
        <div key={alert.id}
          className="bg-red-600 text-white p-4 rounded-lg shadow-lg
                     border border-red-400 animate-slide-in max-w-sm">
          <div className="flex items-center gap-2 font-bold">
            🚨 ตรวจพบการทะเลาะ!
          </div>
          <div className="text-sm mt-1">📷 {alert.camera}</div>
          <div className="text-sm">⚠️ ความมั่นใจ: {(alert.confidence * 100).toFixed(1)}%</div>
          <div className="text-xs text-red-200 mt-1">{alert.time}</div>
          <a href={`/incidents/${alert.incidentId}`}
             className="text-xs underline mt-1 block">
            ดูรายละเอียด →
          </a>
        </div>
      ))}
    </div>
  )
}
```

#### [NEW] app/(dashboard)/test/page.tsx (ทดสอบวิดีโอ)

```tsx
// หน้าอัปโหลดวิดีโอเพื่อทดสอบโมเดล
"use client"
export default function TestPage() {
  // Upload video → POST /api/incidents/test
  // ได้ผลลัพธ์ + video annotated กลับมา
  return (
    <div>
      <h1>🎬 ทดสอบวิดีโอ</h1>
      {/* Drag & drop upload zone */}
      {/* Model selector dropdown */}
      {/* Threshold slider */}
      {/* ผลลัพธ์: FIGHT DETECTED / NORMAL + confidence */}
      {/* Video player แสดง annotated output */}
    </div>
  )
}
```

---

### Component 5: Environment Configuration

#### [NEW] .env.example

```env
# === Backend ===
# MongoDB
MONGODB_URL=mongodb://localhost:27017/fight_detection
MONGODB_DB=fight_detection

# Redis
REDIS_URL=redis://localhost:6379

# JWT
JWT_SECRET=your-super-secret-key-change-this
JWT_EXPIRE_HOURS=24

# Email Alert (Gmail App Password)
SMTP_HOST=smtp.gmail.com
SMTP_PORT=465
SMTP_USER=your-email@gmail.com
SMTP_PASSWORD=your-app-password   # ไม่ใช่รหัสผ่านจริง!
SMTP_FROM=your-email@gmail.com
ALERT_EMAILS=officer1@example.com,officer2@example.com

# Dashboard URL (สำหรับ link ใน email)
DASHBOARD_URL=http://localhost:3000

# API Key สำหรับ AI engine → Backend
AI_ENGINE_API_KEY=change-this-random-key

# === Frontend ===
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXT_PUBLIC_WS_URL=ws://localhost:8000/ws

# === AI Engine ===
AI_BACKEND_URL=http://localhost:8000
AI_API_KEY=change-this-random-key
DEFAULT_MODEL=models/fight_detection_final_BiGRU_20260312_011611_leatest.keras
```

---

### Component 6: Docker Compose (Local Dev)

#### [NEW] docker-compose.dev.yml

```yaml
# เฉพาะ Database + Cache สำหรับ local dev
# Backend และ Frontend รัน native บน Windows
version: '3.8'

services:
  mongodb:
    image: mongo:7.0
    container_name: fight_mongodb
    ports:
      - "27017:27017"
    volumes:
      - mongo_data:/data/db
    environment:
      MONGO_INITDB_DATABASE: fight_detection

  redis:
    image: redis:7.2-alpine
    container_name: fight_redis
    ports:
      - "6379:6379"
    command: redis-server --maxmemory 256mb

volumes:
  mongo_data:
```

---

### Component 7: GitHub Actions CI/CD

#### [NEW] .github/workflows/frontend-deploy.yml

```yaml
name: Deploy Frontend to Vercel
on:
  push:
    branches: [main]
    paths: ["frontend/**"]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with: { node-version: "18" }
      - run: cd frontend && npm ci && npm run build
      - uses: amondnet/vercel-action@v25
        with:
          vercel-token: ${{ secrets.VERCEL_TOKEN }}
          vercel-org-id: ${{ secrets.VERCEL_ORG_ID }}
          vercel-project-id: ${{ secrets.VERCEL_PROJECT_ID }}
          working-directory: ./frontend
```

#### [NEW] .github/workflows/backend-deploy.yml

```yaml
name: Deploy Backend to Render
on:
  push:
    branches: [main]
    paths: ["backend/**"]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Trigger Render Deploy
        run: |
          curl -X POST ${{ secrets.RENDER_DEPLOY_HOOK_URL }}
```

---

### Component 8: README.md สำหรับทีม

#### [NEW] README.md

```markdown
# 🛡️ Fight Detection Dashboard

ระบบ AI เฝ้าระวังการทะเลาะวิวาทจากกล้อง CCTV แบบ Real-time

## 🏗️ สถาปัตยกรรม
- **Frontend**: Next.js 14 (Vercel)
- **Backend**: FastAPI (Render)
- **AI Engine**: Python (on-premise, ใกล้กล้อง)
- **Database**: MongoDB Atlas
- **Cache**: Upstash Redis

## 🚀 Quick Start (Local Dev)

### 1. Clone repo
git clone https://github.com/YOUR_ORG/fight-detection-dashboard.git
cd fight-detection-dashboard

### 2. รัน Database (Docker)
docker-compose -f docker-compose.dev.yml up -d

### 3. Setup Backend
cd backend
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
copy .env.example .env      # แก้ไขค่าให้ถูกต้อง
uvicorn app.main:app --reload --port 8000

### 4. Setup Frontend
cd frontend
npm install
copy .env.local.example .env.local
npm run dev

### 5. Setup AI Engine
cd ai_engine
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
# วางไฟล์โมเดลใน ai_engine/models/ (ดาวน์โหลดจาก link ใน MODELS.md)
python worker.py

## 📥 ดาวน์โหลดโมเดล AI
ดูวิธีดาวน์โหลดที่ ai_engine/MODELS.md
```

---

## ลำดับขั้นตอนการพัฒนา (4 Phases)

```mermaid
gantt
    title Fight Detection Dashboard — 4 Phases
    dateFormat  YYYY-MM-DD
    section Phase 1: Backend + AI Engine (1 week)
    FastAPI + MongoDB + JWT Auth    :p1a, 2026-08-02, 2d
    AI Engine detector.py           :p1b, after p1a, 2d
    WebSocket + Email Alert         :p1c, after p1b, 2d
    section Phase 2: Frontend (1 week)
    Next.js setup + Login page      :p2a, after p1c, 1d
    Live Dashboard + Camera Grid    :p2b, after p2a, 2d
    Incident History + Test Upload  :p2c, after p2b, 2d
    section Phase 3: Integration (3 days)
    Connect AI Engine → Backend     :p3a, after p2c, 1d
    Connect Backend → Frontend      :p3b, after p3a, 1d
    Alert Email test                :p3c, after p3b, 1d
    section Phase 4: GitHub + Deploy (2 days)
    GitHub repo setup + .gitignore  :p4a, after p3c, 1d
    Vercel + Render deploy          :p4b, after p4a, 1d
```

**รวม: ~15 วันทำงาน**

---

## Verification Plan

### สิ่งที่ต้อง install ก่อน (Windows)

```bash
# Python 3.10+
python --version

# Node.js 18+
node --version

# Docker Desktop สำหรับ MongoDB + Redis
docker --version

# Git
git --version
```

### Automated Tests

```bash
# Backend tests
cd backend && pytest tests/ -v --tb=short

# Frontend type check
cd frontend && npx tsc --noEmit

# Frontend lint
cd frontend && npm run lint
```

### Manual Verification Checklist

1. ✅ `http://localhost:3000/login` — Login สำเร็จ → redirect ไป dashboard
2. ✅ เพิ่มกล้อง → เห็นใน camera grid
3. ✅ อัปโหลดวิดีโอทดสอบ → ผลลัพธ์แสดงภายใน 30 วินาที
4. ✅ WebSocket เชื่อมต่อ → เมื่อ AI engine ส่ง event → alert banner ปรากฏ
5. ✅ Email alert ส่งถึงจริง (ตรวจ inbox)
6. ✅ เปลี่ยนโมเดล → workers reload (ไม่ restart server)
7. ✅ Login ด้วย viewer role → ไม่เห็นปุ่ม admin
8. ✅ `git push` → GitHub Actions deploy to Vercel/Render อัตโนมัติ

---

## สรุปการตัดสินใจสำคัญ

| หัวข้อ | การตัดสินใจ | เหตุผล |
|---|---|---|
| **Frontend** | Next.js 14 | SSR + TypeScript + deploy บน Vercel ฟรี |
| **Backend** | FastAPI | Python เหมือน AI code, async, WebSocket |
| **AI Inference** | On-premise process | ต้องอยู่ใกล้กล้อง + ต้องการทรัพยากรสูง |
| **Database** | MongoDB Atlas | Free tier 512MB, cloud, flexible |
| **Cache** | Upstash Redis | Serverless, free tier, ใช้กับ Render ได้ดี |
| **Alert** | Email SMTP | ไม่ต้องพึ่ง external API, ส่งรูปได้ |
| **Real-time** | WebSocket | แจ้งเตือนบนเว็บทันที |
| **GitHub** | แยก repo ใหม่ | ไม่ปนกับ training code, ทีมทำงานง่ายขึ้น |
| **Auth** | JWT + bcrypt | Stateless, ปลอดภัย, ไม่ซับซ้อน |
