# SAR Sentinel — Backend API

FastAPI service for the SIH26143 project *SAR-Based Oil Spill Detection and
Classification Using Deep Learning*. It exposes the application layer (upload,
inference orchestration, visualisation artefacts, history, metrics) and is
**fully decoupled from the model-training pipeline**.

> The training scripts, dataset manifests, sampling logic and checkpoints live
> outside this folder and are **never modified** by the application. The backend
> only *reads* the exported checkpoints through a model-adapter interface.

---

## 1. Architecture overview

```
             ┌─────────────────────────────────────────────┐
  Frontend   │  React dashboard  (application/frontend)    │
             └───────────────────────┬─────────────────────┘
                                     │ REST / JSON  (CORS-enabled)
             ┌───────────────────────▼─────────────────────┐
  Backend    │  api/            routes + request models    │
             │  services/       analysis orchestration     │
             │  ml/                                                  │
             │    preprocessing/  SAR normalisation profiles        │
             │    adapters/       UNet + RandomForest + Demo        │
             │    features/       Stage-2 geometry features         │
             │    inference/      InferenceEngine (adapter factory) │
             │  storage/        uploaded images + result artefacts  │
             │  database/       Mongo repo  (in-memory fallback)    │
             └─────────────────────────────────────────────────────┘
```

### Two-stage ML pipeline (kept strictly separate)

| Stage | Model | Input | Output |
|-------|-------|-------|--------|
| **1 — Segmentation** | U-Net (`unet_deep_sar_sentinel_best.pth`) | 1-channel SAR (divide-by-255) | probability map → binary mask (threshold τ, default 0.60) |
| **2 — Classification** | Random Forest (`oil_spill_random_forest.joblib`) | 12 geometric/contrast features per candidate region | oil vs look-alike label + probability |

A U-Net *pixel probability* is **never** reported as a Random-Forest confidence
score. The API returns the two separately (`segmentation_probability` vs
`classification_probability`).

### Model adapter interface

All model interaction goes through the adapters in `app/ml/adapters/` behind the
abstract interfaces in `app/ml/interfaces/` (`SegmentationAdapter`,
`ClassificationAdapter`). `app/ml/inference/inference_engine.py` is the factory
that selects a real adapter or, when `ENABLE_INFERENCE=false` (or a checkpoint is
missing), the clearly-labelled **demonstration** adapter. Swapping the U-Net (or
the Random Forest) for another architecture only requires a new adapter — the
routes, schemas and frontend stay unchanged.

---

## 2. Requirements

- **Python 3.11+** (verified on 3.12.10)
- Windows 11 + PowerShell (commands below); Linux/macOS work with the obvious
  path substitutions.
- MongoDB **optional** — if absent the API uses an automatic in-memory store.

---

## 3. Installation (Windows PowerShell)

```powershell
# from this folder:  application\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Optional: enable live inference (real checkpoints)

Adds PyTorch + the checkpoint files. Not required for the demo.

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Then set `ENABLE_INFERENCE=true` in your `.env` (see below). Checkpoints are read
from `<PROJECT_ROOT>/models` (default `../../models`):

```
models/unet_deep_sar_sentinel_best.pth
models/oil_spill_random_forest.joblib
```

---

## 4. Configuration

```powershell
Copy-Item .env.example .env
# edit .env if you need non-default values
```

The API starts with **no `.env`** too (safe defaults). Key settings:

| Variable | Default | Purpose |
|----------|---------|---------|
| `CORS_ORIGINS` | `http://localhost:5173` | allowed frontend origins (comma-separated) |
| `MAX_UPLOAD_SIZE_MB` | `500` | upload size limit |
| `UPLOAD_DIR` / `PREDICTION_DIR` | `./storage/...` | where images & result artefacts are stored |
| `MONGO_URI` / `DB_NAME` | `mongodb://localhost:27017` / `sar_sentinel` | database (optional) |
| `PROJECT_ROOT` | `../../` | base for `<PROJECT_ROOT>/models` (checkpoint lookup) |
| `ENABLE_INFERENCE` | `false` | `true` = real adapters, `false` = demonstration adapters |

---

## 5. Running

```powershell
# from application\backend with the venv active (or use .\.venv\Scripts\python.exe)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

| Service | URL |
|---------|-----|
| API root | http://127.0.0.1:8000/ |
| Health | http://127.0.0.1:8000/health |
| Swagger docs | http://127.0.0.1:8000/docs |
| ReDoc | http://127.0.0.1:8000/redoc |

---

## 6. API endpoints

All JSON responses use the envelope
`{ "success": bool, "data": ..., "message": str, "error": str }`.
Paginated responses use
`{ items, total, page, page_size, total_pages }`.

| Method | Path | Description |
|--------|------|-------------|
| GET  | `/health` | service + database health |
| GET  | `/api/v1/config` | supported configuration (formats, thresholds, views, profiles) |
| GET  | `/api/v1/models` | list registered models |
| GET  | `/api/v1/models/status` | per-model load/execution status (no filesystem paths) |
| GET  | `/api/v1/models/{model_id}` | model detail |
| POST | `/api/v1/models/{model_id}/activate` | set the active model |
| POST | `/api/v1/analysis/upload` | upload a SAR image (query `threshold`) |
| POST | `/api/v1/analysis/{id}/predict` | run the two-stage pipeline |
| GET  | `/api/v1/analysis` | paginated analysis history |
| GET  | `/api/v1/analysis/{id}` | analysis record |
| GET  | `/api/v1/analysis/{id}/status` | progress / status |
| GET  | `/api/v1/analysis/{id}/regions` | candidate regions (+ features + labels) |
| GET  | `/api/v1/analysis/{id}/metrics` | segmentation & classification metrics (separated) |
| GET  | `/api/v1/analysis/{id}/probability-map` | PNG probability map |
| GET  | `/api/v1/analysis/{id}/overlay` | PNG SAR + mask overlay |
| GET  | `/api/v1/analysis/{id}/visualization?view_type=image\|mask\|probability\|overlay` | visualisation artefacts |
| GET  | `/api/v1/dashboard/summary` | dashboard counters |
| GET  | `/api/v1/dashboard/activity` | recent activity series |
| GET  | `/api/v1/datasets/summary` | dataset manifest summary |
| GET  | `/api/v1/experiments` | benchmark experiments (metrics) |

---

## 7. Testing

```powershell
python -m pytest -q
```

Manual smoke test of the full pipeline (needs the server running):

```powershell
# 1) health
Invoke-RestMethod http://127.0.0.1:8000/health

# 2) model status  (expect mode = "demonstration" unless live inference is on)
Invoke-RestMethod http://127.0.0.1:8000/api/v1/models/status

# 3) upload + predict (PowerShell 7 `-Form`; see README §9 note for PS 5.1)
$form = @{ file = Get-Item .\sample.png }
$up = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/analysis/upload?threshold=0.6" -Method Post -Form $form
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/analysis/$($up.data.analysis_id)/predict?threshold=0.6" -Method Post
```

### Expected: model-unavailable handling
With `ENABLE_INFERENCE=false` the backend still starts, `/health` returns
`healthy`, `/api/v1/models/status` reports `mode: "demonstration"` and
`loaded: false` for every model, and analysis endpoints return demonstration
results that are **labelled as such** — never presented as real model output.

---

## 8. Notes on the demonstration mode

`ENABLE_INFERENCE=false` (the default) selects `DemoSegmentationAdapter` and
`DemoClassificationAdapter`. They produce deterministic, clearly-labelled
demonstration output so the UI can be reviewed without a GPU/PyTorch. This is
intentional and is surfaced to the frontend via `/api/v1/models/status`
(`mode: "demonstration"`). It is **not** a real prediction.

---

## 9. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process RemoteSigned` |
| `ModuleNotFoundError: app` | run uvicorn from the `application\backend` folder |
| CORS error in browser | add your frontend origin to `CORS_ORIGINS` |
| `Invoke-RestMethod : parameter 'Form' not found` | you are on PowerShell 5.1; use `curl.exe -F "file=@sample.png" "http://127.0.0.1:8000/api/v1/analysis/upload"` or the Swagger UI at `/docs` |
| Port 8000 in use | `python -m uvicorn app.main:app --port 8001` and set the frontend `VITE_API_BASE_URL` accordingly |
| Mongo connection warnings | harmless; the in-memory fallback is active |
