"""
FaceLog Python Backend — FastAPI + DeepFace
===========================================
Replaces browser-side TensorFlow / @vladmandic/human with server-side
Python ML (DeepFace, OpenCV).  The frontend sends JPEG frames; this
backend returns embeddings, match results, and quality scores.

Run with:
    pip install fastapi uvicorn python-multipart deepface opencv-python pillow
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Endpoints
---------
POST /embed      – extract embedding from a base64 image
POST /match      – match a frame against stored people
POST /register   – full 8-sample augmented registration pipeline
POST /detect     – detect faces + return bounding boxes + quality
GET  /health     – liveness probe
"""

import base64
import logging
import math

import cv2
import numpy as np
from deepface import DeepFace
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("facelog")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="FaceLog AI Backend", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model config ──────────────────────────────────────────────────────────────
MODEL_NAME       = "ArcFace"       # ArcFace → 512-d, best accuracy
DETECTOR_BACKEND = "retinaface"    # most robust; use "opencv" if too slow
MATCH_THRESHOLD  = 0.40            # cosine distance above → no match
DUP_THRESHOLD    = 0.28            # below → likely duplicate during registration

# ── Helpers ───────────────────────────────────────────────────────────────────

def b64_to_np(b64: str) -> np.ndarray:
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img


def np_to_b64(img: np.ndarray, quality: int = 82) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def cosine_distance(a: list, b: list) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-9
    return float(1.0 - float(np.dot(va, vb)) / denom)


def face_quality_score(region: dict, img_h: int, img_w: int) -> int:
    x = region.get("x", 0)
    y = region.get("y", 0)
    w = region.get("w", 0)
    h = region.get("h", 0)
    if img_h == 0 or img_w == 0 or w == 0 or h == 0:
        return 0
    area_score   = min(100, int((w * h) / (img_h * img_w) * 1200))
    conf_score   = int(region.get("confidence", 0.8) * 100)
    cx, cy       = x + w / 2, y + h / 2
    dx           = abs(cx / img_w - 0.5) * 2
    dy           = abs(cy / img_h - 0.5) * 2
    center_score = int((1 - max(dx, dy)) * 100)
    return max(0, min(100, int(area_score * 0.5 + conf_score * 0.35 + center_score * 0.15)))


def extract_embedding(img: np.ndarray):
    result = DeepFace.represent(
        img_path=img,
        model_name=MODEL_NAME,
        detector_backend=DETECTOR_BACKEND,
        enforce_detection=True,
        align=True,
    )
    if not result:
        raise ValueError("No face detected")
    best     = max(result, key=lambda r: r.get("face_confidence", 0))
    emb      = best["embedding"]
    region   = best.get("facial_area", {})
    h, w     = img.shape[:2]
    quality  = face_quality_score(
        {**region, "confidence": best.get("face_confidence", 0.8)}, h, w
    )
    return emb, region, quality


def augment_image(img: np.ndarray, transform: dict) -> np.ndarray:
    h, w  = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    angle  = transform.get("rotate", 0)
    sx     = transform.get("scaleX", 1.0)
    sy     = transform.get("scaleY", 1.0)
    bx     = transform.get("brightness", 0)

    M      = cv2.getRotationMatrix2D((cx, cy), float(-angle), 1.0)
    result = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    if sx != 1.0 or sy != 1.0:
        new_w = max(1, int(w * abs(sx)))
        new_h = max(1, int(h * abs(sy)))
        resized = cv2.resize(result, (new_w, new_h))
        if sx < 0:
            resized = cv2.flip(resized, 1)
        canvas = np.zeros_like(result)
        dx = max(0, (w - new_w) // 2)
        dy = max(0, (h - new_h) // 2)
        sw = min(new_w, w - dx)
        sh = min(new_h, h - dy)
        ox = max(0, (new_w - w) // 2)
        oy = max(0, (new_h - h) // 2)
        canvas[dy:dy+sh, dx:dx+sw] = resized[oy:oy+sh, ox:ox+sw]
        result = canvas

    if bx != 0:
        result = np.clip(result.astype(np.int16) + int(bx), 0, 255).astype(np.uint8)

    return result


AUG_TRANSFORMS = [
    {"label": "Original",         "icon": "⬤",  "rotate": 0,   "scaleX": 1.0,  "scaleY": 1.0,  "brightness": 0},
    {"label": "Flip horizontal",  "icon": "↔",  "rotate": 0,   "scaleX": -1.0, "scaleY": 1.0,  "brightness": 0},
    {"label": "Rotate left 12°",  "icon": "↺",  "rotate": -12, "scaleX": 1.0,  "scaleY": 1.0,  "brightness": 0},
    {"label": "Rotate right 12°", "icon": "↻",  "rotate":  12, "scaleX": 1.0,  "scaleY": 1.0,  "brightness": 0},
    {"label": "Zoom in",          "icon": "🔍", "rotate": 0,   "scaleX": 1.18, "scaleY": 1.18, "brightness": 0},
    {"label": "Zoom out",         "icon": "🔎", "rotate": 0,   "scaleX": 0.85, "scaleY": 0.85, "brightness": 0},
    {"label": "Brighter",         "icon": "☀",  "rotate": 0,   "scaleX": 1.0,  "scaleY": 1.0,  "brightness": 40},
    {"label": "Darker",           "icon": "🌑", "rotate": 0,   "scaleX": 1.0,  "scaleY": 1.0,  "brightness": -35},
]

# ── Pydantic models ───────────────────────────────────────────────────────────

class EmbedRequest(BaseModel):
    image: str

class EmbedResponse(BaseModel):
    embedding: list
    quality: int
    face_region: dict

class DetectRequest(BaseModel):
    image: str

class FaceBox(BaseModel):
    x: float
    y: float
    w: float
    h: float
    quality: int
    confidence: float

class DetectResponse(BaseModel):
    faces: list
    image_width: int
    image_height: int

class PersonDescriptor(BaseModel):
    id: str
    name: str
    dept: str = ""
    descriptors: list

class MatchRequest(BaseModel):
    image: str
    people: list

class MatchResult(BaseModel):
    matched: bool
    person_id: str = None
    person_name: str = None
    person_dept: str = None
    distance: float = None
    confidence_pct: int = None
    embedding: list = None
    quality: int = None

class RegisterRequest(BaseModel):
    image: str
    existing_people: list = []

class SampleResult(BaseModel):
    label: str
    icon: str
    embedding: list
    photo: str
    quality: int
    ok: bool

class RegisterResponse(BaseModel):
    samples: list
    avg_quality: int
    duplicate_of: str = None

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "detector": DETECTOR_BACKEND}


@app.post("/detect")
def detect_faces(req: DetectRequest):
    try:
        img = b64_to_np(req.image)
        h, w = img.shape[:2]
    except Exception as e:
        raise HTTPException(400, f"Image decode error: {e}")

    try:
        faces_raw = DeepFace.extract_faces(
            img_path=img,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,
            align=False,
        )
    except Exception as e:
        log.warning("detect error: %s", e)
        return {"faces": [], "image_width": w, "image_height": h}

    boxes = []
    for f in faces_raw:
        reg  = f.get("facial_area", {})
        conf = float(f.get("confidence", 0))
        if conf < 0.30:
            continue
        q = face_quality_score({**reg, "confidence": conf}, h, w)
        boxes.append({
            "x": float(reg.get("x", 0)), "y": float(reg.get("y", 0)),
            "w": float(reg.get("w", 0)), "h": float(reg.get("h", 0)),
            "quality": q, "confidence": conf,
        })

    return {"faces": boxes, "image_width": w, "image_height": h}


@app.post("/embed")
def embed_face(req: EmbedRequest):
    try:
        img = b64_to_np(req.image)
    except Exception as e:
        raise HTTPException(400, f"Image decode error: {e}")
    try:
        embedding, region, quality = extract_embedding(img)
    except Exception as e:
        raise HTTPException(422, f"Face extraction failed: {e}")
    return {"embedding": embedding, "quality": quality, "face_region": region}


@app.post("/match")
def match_face(req: MatchRequest):
    try:
        img = b64_to_np(req.image)
    except Exception as e:
        raise HTTPException(400, f"Image decode error: {e}")

    people = [PersonDescriptor(**p) if isinstance(p, dict) else p for p in req.people]

    if not people:
        raise HTTPException(422, "No registered people provided")

    try:
        embedding, _, quality = extract_embedding(img)
    except Exception:
        return {"matched": False}

    MARGIN = 0.08
    scores = []
    for person in people:
        if not person.descriptors:
            continue
        dists  = [cosine_distance(embedding, d) for d in person.descriptors]
        best_d = min(dists)
        mean_d = sum(dists) / len(dists)
        score  = 0.70 * best_d + 0.30 * mean_d
        scores.append((score, person))

    if not scores:
        return {"matched": False, "embedding": embedding, "quality": quality}

    scores.sort(key=lambda x: x[0])
    best_score, best_person = scores[0]

    if best_score > MATCH_THRESHOLD:
        return {"matched": False, "embedding": embedding, "quality": quality}

    if len(scores) > 1:
        second_score = scores[1][0]
        if (second_score - best_score) < MARGIN:
            return {"matched": False, "embedding": embedding, "quality": quality}

    conf_pct = int(max(0, min(100, (1 - best_score / MATCH_THRESHOLD) * 100)))

    return {
        "matched": True,
        "person_id": best_person.id,
        "person_name": best_person.name,
        "person_dept": best_person.dept,
        "distance": round(best_score, 4),
        "confidence_pct": conf_pct,
        "embedding": embedding,
        "quality": quality,
    }


@app.post("/register")
def register_person(req: RegisterRequest):
    try:
        img = b64_to_np(req.image)
    except Exception as e:
        raise HTTPException(400, f"Image decode error: {e}")

    try:
        faces_raw = DeepFace.extract_faces(
            img_path=img,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
            align=True,
        )
    except Exception as e:
        raise HTTPException(422, f"No face detected: {e}")

    if not faces_raw:
        raise HTTPException(422, "No face detected in image")

    best_face = max(faces_raw, key=lambda f: f.get("confidence", 0))
    reg       = best_face.get("facial_area", {})
    h, w      = img.shape[:2]
    conf      = float(best_face.get("confidence", 0.8))
    quality   = face_quality_score({**reg, "confidence": conf}, h, w)

    pad = 0.40
    x1  = max(0, int(reg.get("x", 0) - reg.get("w", 0) * pad))
    y1  = max(0, int(reg.get("y", 0) - reg.get("h", 0) * pad))
    x2  = min(w, int(reg.get("x", 0) + reg.get("w", 0) * (1 + pad)))
    y2  = min(h, int(reg.get("y", 0) + reg.get("h", 0) * (1 + pad)))

    crop_size = 256
    crop_region = img[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
    if crop_region.size == 0:
        raise HTTPException(422, "Face crop failed — try again")
    crop = cv2.resize(crop_region, (crop_size, crop_size))

    samples = []
    base_emb = None

    for t in AUG_TRANSFORMS:
        aug     = augment_image(crop, t)
        aug_b64 = np_to_b64(aug)
        try:
            result = DeepFace.represent(
                img_path=aug,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=False,
                align=True,
            )
            if result:
                face_r  = max(result, key=lambda r: r.get("face_confidence", 0))
                emb     = face_r["embedding"]
                aug_q   = face_quality_score(
                    {**face_r.get("facial_area", reg),
                     "confidence": face_r.get("face_confidence", conf)},
                    crop_size, crop_size,
                )
                if base_emb is None:
                    base_emb = emb
                ok = True
            else:
                emb, aug_q, ok = (base_emb or []), quality, False
        except Exception:
            emb, aug_q, ok = (base_emb or []), quality, False

        samples.append({
            "label": t["label"], "icon": t["icon"],
            "embedding": emb, "photo": aug_b64,
            "quality": aug_q, "ok": ok,
        })

    avg_quality = int(sum(s["quality"] for s in samples) / len(samples)) if samples else 0

    # Duplicate check
    dup_of = None
    existing = [PersonDescriptor(**p) if isinstance(p, dict) else p for p in req.existing_people]
    if existing and samples:
        incoming = [s["embedding"] for s in samples if s["embedding"]]
        dup_scores = []
        for person in existing:
            if not person.descriptors:
                continue
            avg_min = sum(
                min(cosine_distance(inc, d) for d in person.descriptors)
                for inc in incoming
            ) / len(incoming)
            dup_scores.append((avg_min, person.name))

        if dup_scores:
            dup_scores.sort()
            best_d, best_name = dup_scores[0]
            if best_d <= DUP_THRESHOLD:
                if len(dup_scores) == 1 or (dup_scores[1][0] - best_d) >= 0.07:
                    dup_of = best_name

    return {"samples": samples, "avg_quality": avg_quality, "duplicate_of": dup_of}
