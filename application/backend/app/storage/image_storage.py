import io
import logging
from pathlib import Path
from typing import Optional, Tuple
import aiofiles
from PIL import Image
import numpy as np

from app.core.config import Settings

logger = logging.getLogger(__name__)


class ImageStorage:
    """Manages uploads, preview generation, and file storage."""

    def __init__(self, settings: Optional[Settings] = None):
        self._settings = settings or Settings()
        self.upload_dir = self._settings.upload_dir_path
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    async def save_upload(self, filename: str, content: bytes) -> Tuple[str, Path]:
        safe_filename = filename.replace(" ", "_").replace("/", "_").replace("\\", "_")
        dest_path = self.upload_dir / safe_filename

        # If file exists, append timestamp or unique suffix
        if dest_path.exists():
            stem = dest_path.stem
            suffix = dest_path.suffix
            import uuid
            safe_filename = f"{stem}_{uuid.uuid4().hex[:8]}{suffix}"
            dest_path = self.upload_dir / safe_filename

        async with aiofiles.open(dest_path, "wb") as f:
            await f.write(content)

        return safe_filename, dest_path

    def get_image_path(self, filename: str) -> Optional[Path]:
        p = self.upload_dir / filename
        return p if p.exists() else None

    def generate_preview_bytes(self, image_path: Path, max_dim: int = 512) -> Optional[bytes]:
        try:
            suffix = image_path.suffix.lower()
            if suffix in [".tif", ".tiff"]:
                try:
                    import rasterio
                    with rasterio.open(image_path) as src:
                        band1 = src.read(1)
                        # Normalize band to 0-255
                        p2, p98 = np.percentile(band1, (2, 98))
                        clipped = np.clip(band1, p2, p98)
                        norm = ((clipped - p2) / max(p98 - p2, 1e-6) * 255).astype(np.uint8)
                        img = Image.fromarray(norm)
                except Exception as exc:
                    logger.warning("Rasterio preview failed, attempting PIL: %s", exc)
                    img = Image.open(image_path)
            else:
                img = Image.open(image_path)

            if img.mode != "RGB":
                img = img.convert("RGB")

            img.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception as exc:
            logger.error("Failed to generate preview for %s: %s", image_path, exc)
            return None


image_storage = ImageStorage()
