# FaceLog v2 — Python AI Backend

## What changed from v1

| Feature | v1 (Browser-only) | v2 (Python Backend) |
|---|---|---|
| Face detector | @vladmandic/human (BlazeFace) | **RetinaFace** (most robust) |
| Embedding model | MobileFaceNet (128-d) | **ArcFace (512-d)** — SOTA accuracy |
| Augmentation | Canvas transform + re-detect | Same pipeline, runs server-side |
| Embedding size | 128 dimensions | **512 dimensions** |
| Accuracy | Good | **Significantly better** |
| GPU | WebGL | CPU (or CUDA if available) |
| Browser load | Heavy (TF.js + models) | **Minimal** — just camera I/O |

## Quick start

### 1. Start the Python backend

```bash
cd facelog_backend
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

First run downloads ArcFace + RetinaFace model weights (~200 MB total).

### 2. Open the frontend

```bash
# In the same folder as facelog_v2.html:
python -m http.server 3000
# Then open http://localhost:3000/facelog_v2.html
```

Or host on Netlify / GitHub Pages (set backend URL in Settings ⚙ tab).

### 3. Set the backend URL

The frontend defaults to `http://localhost:8000`. If you deploy the backend
elsewhere, update it in **Settings → Python AI Backend**.

---

## Architecture

```
Browser (facelog_v2.html)
  │
  │  Camera frame (JPEG base64)
  │─────────────────────────────────────▶  Python FastAPI  (main.py)
  │                                              │
  │                                        DeepFace
  │                                              ├─ RetinaFace detector
  │                                              └─ ArcFace embedder (512-d)
  │
  │  {matched, person_name, confidence}  ◀───────┘
  │
  ▼
Firebase RTDB (people, attendance_log, present_today)
```

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check — returns model info |
| POST | `/detect` | Face detection only (boxes + quality) |
| POST | `/embed` | Single embedding extraction |
| POST | `/match` | Match frame against all registered people |
| POST | `/register` | Full 8-sample augmented registration |

## Changing the model

Edit `main.py`:

```python
MODEL_NAME       = "ArcFace"    # or "Facenet512", "VGG-Face", "SFace"
DETECTOR_BACKEND = "retinaface" # or "mtcnn", "opencv" (fastest)
MATCH_THRESHOLD  = 0.40         # lower = stricter matching
```

## Firebase

The Firebase config is unchanged from v1. People, attendance logs, and
present-today sets still sync to your existing Firebase Realtime Database.
Face embeddings are stored as plain number arrays alongside each person record.
