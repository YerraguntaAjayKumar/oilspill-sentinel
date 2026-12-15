from pathlib import Path

import numpy as np
import pytest

from app.ml.adapters.deep_sar_unet_adapter import DeepSARUNetAdapter


@pytest.mark.parametrize("checkpoint", ["unet_deep_sar_sentinel_best.pth", "unet_baseline_best.pth"])
def test_unet_preserves_odd_image_dimensions(checkpoint):
    torch = pytest.importorskip("torch")
    adapter = DeepSARUNetAdapter()
    adapter.load(str(Path(__file__).resolve().parents[3] / "models" / checkpoint))
    assert adapter.is_loaded

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        prediction = adapter.predict(np.full((63, 79), 128, dtype=np.uint8))
    finally:
        torch.set_num_threads(previous_threads)

    assert prediction.shape == (63, 79)
    assert np.isfinite(prediction).all()


def test_large_scene_preserves_pixel_positions_across_tile_boundaries(monkeypatch):
    adapter = DeepSARUNetAdapter()
    adapter._model = object()
    monkeypatch.setattr(adapter, "_predict_patch", lambda patch: patch.copy())
    image = (np.arange(533 * 1037).reshape(533, 1037) % 251).astype(np.uint8)
    np.testing.assert_array_equal(adapter.predict(image), image.astype(np.float32) / 255)
