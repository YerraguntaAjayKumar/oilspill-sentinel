# OceanSentinel

OceanSentinel uses Sentinel-1 SAR imagery to detect suspected oil slicks, map their boundaries, and estimate where they could drift. It was developed for Smart India Hackathon 2026, problem statement SIH26143.

## What the app does

1. **Detect.** Deep-SAR U-Net assigns each pixel a score. A configurable threshold produces a candidate mask. Random Forest classifies connected regions using shape and radar contrast features.
2. **Map.** For a compatible GeoTIFF, the backend converts a selected candidate into a geographic polygon and calculates its centroid and area.
3. **Track.** Save the case with its satellite acquisition time. The backend fetches hourly wind and ocean data from Open-Meteo and estimates drift. The map distinguishes the satellite-derived boundary from modelled positions, shows playback and windage scenarios, and reports proximity to mapped shorelines.

The UI displays the original U-Net mask and coverage alongside the region-level Random Forest results. Candidate coverage is the fraction of image pixels flagged at the selected threshold. Deep-SAR can over-detect on external scenes, so review the mask and candidate regions before tracking.

## Run locally on Windows

Start MongoDB locally for persistent tracking, or configure `MONGO_URI` in the backend environment. The analysis API can use an in-memory store when MongoDB is unavailable.

**Backend** (PowerShell, from the repository root)

```powershell
cd application/backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
$env:ENABLE_INFERENCE = 'true'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Frontend** (separate PowerShell terminal, from the repository root)

```powershell
cd application/frontend
pnpm install --frozen-lockfile
pnpm run dev
```

Open [SAR Analysis](http://localhost:5173/analysis). The backend serves [API documentation](http://localhost:8000/docs) and a [health endpoint](http://localhost:8000/health).

## Analyze and track a scene

1. In **SAR Analysis**, select an image and run Deep-SAR. Inspect the original image, probability map, mask, and region classifications. The default threshold is `0.60`.
2. For tracking, upload a single-band, 8-bit SAR GeoTIFF with a valid CRS and affine transform. PNG and JPEG support pixel-level detection. Use the original TIFF file for georeferencing.
3. Select **Live track this spill** beside a candidate. Review the mapped boundary and save it with the verified acquisition time. A supported timestamp in the GeoTIFF metadata can supply this time.
4. In **Spill Tracking**, choose **Now** or a forecast date within available environmental coverage. Use playback to inspect the estimate. For historical imagery, **Show demo with live ocean data** uses a clearly labelled simulated start time.

## Models and project layout

| Path | Purpose |
| --- | --- |
| `models/unet_deep_sar_sentinel_best.pth` | Active Deep-SAR segmentation checkpoint. The original validation reported Dice 0.8387 and IoU 0.7223. |
| `models/oil_spill_random_forest.joblib` | Region-level oil versus look-alike classifier. |
| `application/frontend/` | React, TypeScript, Vite, Tailwind CSS, Leaflet, and Recharts. |
| `application/backend/` | FastAPI, PyTorch, scikit-learn, Rasterio, and MongoDB integration. |
| `src/data_pipeline/`, `scripts/data_pipeline/`, `scripts/training/` | Research pipeline for a separate two-channel U-Net. It is at the dry-run stage. |

The drift model integrates time-varying surface currents and wind sampled near the observed slick. Forecasts are limited to 72 hours from the observation and end at missing coverage. The shaded envelope shows sensitivity to windage assumptions. Shoreline screening reports proximity only. AIS correlation and backward source reconstruction are planned.

## Checks and further reading

- Backend, from `application/backend`: `.\.venv\Scripts\python.exe -m pytest tests -q`
- Frontend, from `application/frontend`: `pnpm run build`
- [Application architecture and drift methodology](application/README.md)
