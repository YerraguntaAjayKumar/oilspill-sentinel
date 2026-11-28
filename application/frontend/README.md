# SAR Sentinel — Frontend

React + TypeScript dashboard for the SIH26143 project *SAR-Based Oil Spill
Detection and Classification Using Deep Learning*. It is the presentation layer
only — **no ML inference happens in the browser**. All analysis is performed by
the FastAPI backend (`../backend`).

---

## 1. Stack

| Layer | Choice |
|-------|--------|
| Framework | React 19 + TypeScript |
| Build tool | Vite |
| Routing | react-router-dom v7 |
| Data fetching | axios + @tanstack/react-query |
| Styling | Tailwind CSS |
| Charts | Recharts |
| Icons | lucide-react |

---

## 2. Pages / routes

| Route | Page | Purpose |
|-------|------|---------|
| `/` | Dashboard | counters, detection distribution, activity, model/pipeline status |
| `/analysis` | Analysis | upload SAR image, run inference, view visualisations + candidate regions |
| `/performance` | Model Performance | Stage-1 segmentation metrics (Dice/IoU/Precision/Recall/F1) |
| `/classification` | Oil vs Look-alike | Stage-2 Random Forest metrics (ROC-AUC/Precision/Recall/F1) |
| `/dataset` | Dataset Explorer | dataset manifest summary |
| `/history` | History | previous analyses, reopen results |
| `/registry` | Model Registry | registered models, versions, activation |
| `/settings` | Settings | API URL, default threshold, execution profile |

The analysis workspace renders: original SAR image, predicted probability map,
binary mask, SAR+mask overlay, and candidate-region bounding boxes, with
opacity / zoom / side-by-side controls.

---

## 3. Requirements

- **Node.js 20+** (verified on v22.23.1)
- npm (or pnpm). Commands below use **pnpm**; swap to `npm install` / `npm run ...`
  if you prefer npm.

---

## 4. Installation (Windows PowerShell)

```powershell
# from this folder:  application\frontend
pnpm install
# or:  npm install
```

---

## 5. Configuration

```powershell
Copy-Item .env.example .env
```

| Variable | Default | Purpose |
|----------|---------|---------|
| `VITE_API_BASE_URL` | `http://localhost:8000` | base URL of the FastAPI backend |

If `.env` is absent the app defaults to `http://localhost:8000`.

---

## 6. Running

```powershell
pnpm dev        # dev server with HMR -> http://localhost:5173
```

Production build / preview:

```powershell
pnpm build      # type-check + bundle into dist/
pnpm preview    # serve the production build
```

| Service | URL |
|---------|-----|
| Frontend (dev) | http://localhost:5173 |
| Backend (must be running) | http://localhost:8000 |

---

## 7. Start both services

In two PowerShell terminals, from the repository root:

```powershell
# Terminal 1 — backend
cd application\backend
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — frontend
cd application\frontend
pnpm dev
```

Then open http://localhost:5173.

---

## 8. Testing / verification

There is no unit-test suite wired here; use the production build as the
type-check gate and verify connectivity manually:

```powershell
pnpm build                       # must exit 0 (tsc + vite build)
Invoke-RestMethod http://localhost:8000/health   # backend reachable
```

Then in the browser: open **Analysis**, upload a SAR image (`.tif/.tiff/.png/.jpg`),
run analysis and confirm the visualisations and candidate-region table render.
If the backend reports demonstration mode, the UI shows the results are
demonstration output — not real model predictions.

---

## 9. Troubleshooting

| Symptom | Fix |
|---------|-----|
| Blank page / network errors | ensure the backend is running and `VITE_API_BASE_URL` matches its URL |
| CORS error | add `http://localhost:5173` to the backend `CORS_ORIGINS` |
| `.env` change not picked up | Vite only reads env vars at start; restart `pnpm dev` |
| Port 5173 busy | Vite auto-selects the next free port; check the terminal output |
| Type errors on build | run `pnpm build` and fix the reported file/line |
