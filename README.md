# OceanSentinel

**Satellite-powered oil spill detection, analysis, drift tracking, and vessel correlation.**

OceanSentinel is a long-term research and development project focused on detecting potential oil spills from satellite SAR imagery and progressively connecting those detections with spill geometry, ocean dynamics, and AIS vessel data.

## Project Pipeline

```text
Sentinel-1 SAR
      ↓
Oil Spill Segmentation
      ↓
Spill Geometry Analysis
      ↓
Look-Alike Filtering
      ↓
Ocean Drift / Hindcasting
      ↓
Probable Spill Origin
      ↓
Historical AIS Correlation
      ↓
Candidate Vessel Ranking
```

The system is designed to **rank and correlate potential vessels based on available evidence**, rather than make a definitive legal attribution of responsibility.

## Current Status

### Phase 1 — Oil Spill Segmentation ✅

A U-Net semantic segmentation model has been trained on the Sentinel-1 subset of the Deep-SAR Oil Spill dataset.

**Dataset**

* 4,193 Sentinel-1 patches
* 3,354 training images
* 839 validation images
* 256 × 256 pixels
* Single-channel Sentinel-1 VV SAR imagery
* Binary oil-spill masks

**Model**

* U-Net
* PyTorch
* BCE + Dice loss
* Adam optimizer
* Learning rate: `0.001`
* Batch size: `16`
* 10 training epochs
* Inference threshold: `0.60`

### Validation Performance

| Metric    |      Score |
| --------- | ---------: |
| Dice      | **83.87%** |
| IoU       | **72.23%** |
| Precision | **80.93%** |
| Recall    | **87.04%** |

The model produces potential oil-spill masks that are subsequently analyzed using connected-component and geometric features.

## Phase 2 — Spill Geometry ✅

The segmentation output is converted into connected regions and analyzed using features such as:

* Area
* Width and height
* Aspect ratio
* Perimeter
* Compactness
* Centroid
* Boundary contact
* SAR intensity statistics
* Local/background contrast

The current geometry pipeline operates in **pixel space** because the present 256 × 256 dataset patches do not retain the original geospatial coordinates.

## Phase 3 — Look-Alike Filtering 🚧

Dark regions in SAR imagery are not necessarily oil. Potential look-alikes can include other ocean and atmospheric phenomena.

The next stage will investigate labeled look-alike examples and develop a classifier using segmentation, geometry, SAR intensity, and texture features.

Possible approaches include:

* Random Forest
* XGBoost
* Feature-based classification
* Image-based classification

## Phase 4 — Ocean Drift Modeling 🔜

Future development will incorporate ocean currents and wind information to estimate how an observed spill could have moved through the water.

```text
Observed Spill
      ↓
Current + Wind Data
      ↓
Backward / Forward Drift Simulation
      ↓
Probable Origin Region
```

## Phase 5 — AIS Vessel Correlation 🔜

The estimated spill origin and time window will be correlated with historical AIS vessel tracks.

Candidate vessels can then be ranked using factors such as:

* Distance from probable origin
* Temporal proximity
* Track intersection
* Vessel trajectory
* Estimated drift direction
* Other available contextual evidence

## Technology Stack

* Python
* PyTorch
* U-Net
* Sentinel-1 SAR
* NumPy
* SciPy
* OpenCV / image processing
* Pandas
* Geospatial analysis
* AIS data
* Ocean-current and wind data

## Repository Structure

```text
OceanSentinel/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── models/
├── notebooks/
├── results/
├── scripts/
├── src/
├── .gitignore
└── README.md
```

Datasets, virtual environments, generated results, and large archives are intentionally excluded from version control.

## Models

The repository currently contains trained U-Net checkpoints from different experiments.

The main model for the current Deep-SAR Sentinel-1 experiment is:

```text
models/
└── unet_deep_sar_sentinel_best.pth
```

## Long-Term Vision

OceanSentinel aims to evolve from a satellite image segmentation system into an end-to-end marine intelligence pipeline:

```text
Satellite Observation
        ↓
AI Detection
        ↓
Spill Characterization
        ↓
Look-Alike Rejection
        ↓
Drift Reconstruction
        ↓
Origin Estimation
        ↓
AIS Correlation
        ↓
Vessel Candidate Ranking
```

The project is being developed incrementally, with each stage independently evaluated before being integrated into the larger system.
