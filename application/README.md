# SAR SENTINEL
### Satellite-Based Synthetic Aperture Radar Oil Spill Detection and Monitoring Platform
**Smart India Hackathon Project: SIH26143**

---

## 1. Overview & Architecture

SAR Sentinel is an independent, full-stack satellite intelligence and monitoring platform designed for marine oil spill detection and discrimination using Sentinel-1 Synthetic Aperture Radar (SAR) imagery.

### Core Problem Solved
Dark ocean patches in SAR imagery can be caused by petroleum slicks (which dampen capillary waves) or natural look-alike phenomena (low-wind zones, biogenic slicks, wind shadows, rain cells). The platform implements a **two-stage detection and filtering workflow**:
1. **Stage 1 — Pixel Semantic Segmentation:** Deep-SAR U-Net predicts binary slick masks from Sentinel-1 imagery (Reported Validation Dice: **0.8387**, IoU: **0.7223** at threshold $\tau = 0.60$).
2. **Stage 2 — Look-Alike Discrimination:** Extracts 12 geometric and backscatter contrast features to classify candidate regions via Random Forest (Reported 5-Fold Stratified Group CV ROC-AUC: **0.9917**).

---

## 2. Decoupled Architecture Guarantee

The entire application code, dependencies, and configurations are strictly isolated inside `application/`:

```
SIH26143-OilSpill/
├── src/                  <-- ML research source code (UNTOUCHED)
├── data/                 <-- Manifests and raw datasets (READ-ONLY)
├── models/               <-- Model checkpoints (READ-ONLY)
├── scripts/              <-- Training & extraction scripts (UNTOUCHED)
│
└── application/          <-- INDEPENDENT APPLICATION ROOT
    ├── backend/          <-- FastAPI backend with isolated virtual environment
    │   ├── app/
    │   │   ├── api/      <-- Dashboard, Analysis, Datasets, Models, Experiments, History
    │   │   ├── core/     <-- Configuration & structured logging
    │   │   ├── database/ <-- MongoDB repositories with automatic in-memory fallback
    │   │   ├── ml/       <-- Abstract model adapters & versioned preprocessing profiles
    │   │   ├── schemas/  <-- Pydantic models
    │   │   ├── services/ <-- Business logic & manifest reading services
    │   │   └── storage/  <-- File upload & prediction mask storage
    │   ├── tests/        <-- Pytest unit & integration test suite
    │   └── requirements.txt
    │
    └── frontend/         <-- Modern React 19 + TypeScript + Vite + Tailwind CSS app
        ├── src/
        │   ├── api/      <-- Typed Axios client & API queries
        │   ├── components/
        │   │   ├── layout/ <-- AppShell, Sidebar, TopNav
        │   │   └── ui/     <-- ImageViewer, FileUpload, DataTable, MetricCard, ChartContainer
        │   ├── pages/    <-- All 8 application modules
        │   ├── styles/   <-- Satellite-intelligence dark theme design tokens
        │   └── types/    <-- TypeScript interfaces matching backend schemas
        └── dist/         <-- Production build
```

---

## 3. Quickstart Guide

### 3.1 Backend Startup (FastAPI)

1. Navigate to the backend directory:
   ```bash
   cd application/backend
   ```
2. Activate the backend virtual environment:
   - **Windows:**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     source .venv/bin/activate
     ```
3. Start the FastAPI development server:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
4. Access interactive API documentation at:
   - Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
   - ReDoc: [http://localhost:8000/redoc](http://localhost:8000/redoc)

*Note: If MongoDB is not running locally, the backend automatically operates in in-memory fallback mode.*

### 3.2 Frontend Startup (React + Vite)

1. Navigate to the frontend directory:
   ```bash
   cd application/frontend
   ```
2. Install dependencies (if not already installed):
   ```bash
   pnpm install
   ```
3. Start the Vite development server:
   ```bash
   pnpm run dev
   ```
4. Open your browser at [http://localhost:5173](http://localhost:5173).

---

## 4. Frontend Modules Catalog

| Module | Route | Functionality |
|---|---|---|
| **Mission Dashboard** | `/` | Real-time telemetry, detection breakdown, 14-day activity chart, threshold curve, recent logs |
| **SAR Analysis Workspace** | `/analysis` | Upload GeoTIFF/PNG, configure threshold $\tau$, side-by-side & overlay viewer, zoom/pan |
| **Model Performance** | `/performance` | Empirically verified U-Net (Dice: 0.8387) and Random Forest (ROC-AUC: 0.9917) benchmarks |
| **Oil vs Look-Alike** | `/classification` | Two-stage pipeline explanation, 12 geometric features catalog, radar profile signatures |
| **Dataset Explorer** | `/dataset` | 2,567 scenes, 125,804 patches, 6 cloud batches, coverage-bin distributions from manifests |
| **Analysis History** | `/history` | Filterable and searchable record audit table with telemetry detail modal and deletion |
| **Model Registry** | `/registry` | Catalog of 5 trained checkpoints, active model activation, register future architectures |
| **System Settings** | `/settings` | Configurable API URL, default threshold, demo vs live execution mode, storage controls |

---

## 5. Model Integration & Adapter System

The application connects to models via abstract interfaces (`SegmentationAdapter` and `ClassificationAdapter`). To add or replace a model architecture:
1. Register the checkpoint in `application/backend/app/model_registry/initial_models.json` or through the **Model Registry** UI.
2. Provide the corresponding preprocessing profile (e.g. `deep_sar_png_v1` for 1-channel /255 division or `tiff_2ch_zscore_v1` for 2-channel VH+VV z-score normalization).
3. The frontend components update automatically without requiring code modifications.

---

## 6. Testing

### Run Backend Unit Tests:
```bash
cd application/backend
pytest tests/ -v
```

### Run Frontend Typecheck & Build:
```bash
cd application/frontend
pnpm run build
```
