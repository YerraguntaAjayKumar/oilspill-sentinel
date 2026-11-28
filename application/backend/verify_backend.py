import sys
import asyncio
from pathlib import Path

# Add backend directory to path
backend_dir = Path(__file__).resolve().parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.services.dataset_service import dataset_service
from app.services.model_registry_service import model_registry_service
from app.services.experiment_service import experiment_service
from app.services.analysis_service import analysis_service

async def main():
    print("[1/5] Testing DatasetService (Reading manifests)...")
    summary = dataset_service.get_summary()
    print(f"  -> Total Scenes: {summary.total_scenes}")
    print(f"  -> Total Patches: {summary.total_patches}")
    print(f"  -> Train Scenes: {summary.train_scenes}, Val: {summary.val_scenes}, Test: {summary.test_scenes}")
    batches = dataset_service.get_batches()
    print(f"  -> Batches loaded: {len(batches)}")

    print("[2/5] Testing Model Registry Service...")
    seeded = await model_registry_service.seed_initial_models()
    print(f"  -> Seeded models count: {seeded}")
    models = await model_registry_service.list_models()
    print(f"  -> Total models in registry: {len(models)}")
    for m in models:
        print(f"     * {m.name} (v{m.version}) - Active: {m.is_active}")

    print("[3/5] Testing Experiment Service...")
    seeded_exps = await experiment_service.seed_initial_experiments()
    print(f"  -> Seeded experiments count: {seeded_exps}")
    exps = await experiment_service.list_experiments()
    print(f"  -> Total experiments in registry: {len(exps)}")
    for e in exps:
        print(f"     * {e.name} - Metrics: {e.metrics.model_dump(exclude_none=True)}")

    print("[4/5] Testing Preprocessing Profiles...")
    from app.ml.preprocessing.profiles import PROFILES
    print(f"  -> Available preprocessing profiles: {[p['profile_id'] for p in PROFILES]}")

    print("[5/5] Testing Inference Engine (Demo & Adaptive Fallback)...")
    from app.ml.inference.inference_engine import inference_engine
    import numpy as np
    dummy_img = np.zeros((512, 512), dtype=np.float32)
    seg_res = inference_engine.run_segmentation("deep_sar_unet_v1", dummy_img, threshold=0.60)
    print(f"  -> Segmentation latency: {seg_res['processing_duration_ms']} ms")
    print(f"  -> Oil pixel count: {seg_res['oil_pixel_count']}, Coverage: {seg_res['oil_pixel_percentage']}%")

    print("\n>>> ALL BACKEND SERVICES AND ML ADAPTERS VERIFIED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    asyncio.run(main())
