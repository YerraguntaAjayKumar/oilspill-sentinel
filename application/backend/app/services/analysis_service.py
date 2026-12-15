from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid
import numpy as np
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings
from app.database.repositories.analysis_repository import analysis_repo
from app.ml.features.geometry import extract_candidate_regions
from app.ml.inference.inference_engine import inference_engine
from app.ml.preprocessing.sar_preprocessor import (
    preprocess_for_inference,
    validate_png,
    validate_tiff,
)
from app.schemas.analysis import (
    AnalysisRecord,
    AnalysisStatus,
    AnalysisStatusResponse,
    ClassificationResult,
    ClassificationSummary,
    PredictionResult,
    RegionResult,
    UploadResponse,
)
from app.services.model_registry_service import model_registry_service
from app.storage.image_storage import image_storage
from app.storage.prediction_storage import prediction_storage

logger = logging.getLogger(__name__)

# Lightweight in-process progress tracking for the current analysis run.
_PROGRESS: Dict[str, Dict[str, Any]] = {}

_SUPPORTED_EXTENSIONS = [".tif", ".tiff", ".png", ".jpg", ".jpeg"]

_STAGE_PROGRESS = {
    "queued": 5,
    "preprocessing": 25,
    "segmentation": 55,
    "candidate_extraction": 75,
    "classification": 90,
    "finalizing": 97,
}


class AnalysisService:
    """Orchestrates image upload, validation, preprocessing, prediction, and storage."""

    def __init__(self, settings: Optional[Settings] = None):
        self._settings = settings or Settings()
        self._repo = analysis_repo

    # ------------------------------------------------------------------
    def _set_progress(self, analysis_id: str, stage: str, status: AnalysisStatus) -> None:
        _PROGRESS[analysis_id] = {
            "progress_percent": _STAGE_PROGRESS.get(stage, 0),
            "stage": stage,
            "processing_status": status,
        }

    # ------------------------------------------------------------------
    async def handle_upload(
        self,
        filename: str,
        content: bytes,
        threshold: float = 0.60,
        model_id: Optional[str] = None,
        preprocessing_profile_id: Optional[str] = None,
    ) -> UploadResponse:
        suffix = Path(filename).suffix.lower()
        if suffix not in _SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {suffix}. Supported: TIFF, GeoTIFF, PNG, JPEG."
            )

        # Save to disk
        safe_name, file_path = await image_storage.save_upload(filename, content)

        # Validate and extract dimensions
        width, height, bands = 512, 512, 1
        if suffix in [".tif", ".tiff"]:
            info = validate_tiff(file_path)
            if not info["valid"]:
                logger.warning("TIFF validation warning: %s", info.get("error"))
            width = info.get("width") or 512
            height = info.get("height") or 512
            bands = info.get("bands") or 1
        else:
            info = validate_png(file_path)
            if not info.get("valid"):
                logger.warning("PNG validation warning: %s", info.get("error"))
            width = info.get("width") or 512
            height = info.get("height") or 512
            bands = info.get("bands") or 1

        analysis_id = f"anl_{uuid.uuid4().hex[:12]}"
        image_id = f"img_{uuid.uuid4().hex[:8]}"

        # Resolve the segmentation model: an explicit per-request selection wins,
        # otherwise fall back to the registry's active segmentation model.
        active_model = await model_registry_service.get_active_model("segmentation")
        if model_id:
            requested = await model_registry_service.get_model(model_id)
            if requested and requested.model_type == "segmentation":
                active_model = requested
            else:
                logger.warning("Requested segmentation model %s not found; using active model", model_id)
        resolved_model_id = active_model.model_id if active_model else "deep_sar_unet_v1"
        model_version = active_model.version if active_model else "1.0.0"
        profile_id = (
            preprocessing_profile_id
            or (active_model.preprocessing_profile_id if active_model else "deep_sar_png_v1")
        )

        stage2_model = await model_registry_service.get_active_model("classification")

        record = AnalysisRecord(
            analysis_id=analysis_id,
            image_id=image_id,
            original_filename=safe_name,
            upload_timestamp=datetime.now(timezone.utc).isoformat(),
            model_id=resolved_model_id,
            model_version=model_version,
            preprocessing_profile_id=profile_id,
            threshold=threshold,
            processing_status=AnalysisStatus.PENDING,
            image_width=width,
            image_height=height,
            image_bands=bands,
            stage2_model_id=stage2_model.model_id if stage2_model else None,
        )
        await self._repo.create(record)
        self._set_progress(analysis_id, "queued", AnalysisStatus.PENDING)

        return UploadResponse(
            analysis_id=analysis_id,
            image_id=image_id,
            filename=safe_name,
            file_size_bytes=len(content),
            width=width,
            height=height,
            bands=bands,
            message="Image uploaded successfully. Ready for inference.",
        )

    # ------------------------------------------------------------------
    async def run_prediction(
        self,
        analysis_id: str,
        threshold: float = 0.60,
        model_id: Optional[str] = None,
        preprocessing_profile_id: Optional[str] = None,
    ) -> PredictionResult:
        record = await self._repo.get_by_id(analysis_id)
        if not record:
            raise ValueError(f"Analysis record {analysis_id} not found.")

        # Resolve effective model/profile: an explicit per-request selection wins,
        # otherwise use whatever was stored on the upload record.
        effective_model_id = record.model_id
        effective_profile_id = record.preprocessing_profile_id
        if model_id:
            chosen = await model_registry_service.get_model(model_id)
            if chosen and chosen.model_type == "segmentation":
                effective_model_id = chosen.model_id
                effective_profile_id = preprocessing_profile_id or chosen.preprocessing_profile_id
            else:
                logger.warning("Requested segmentation model %s not found; using %s", model_id, effective_model_id)
        elif preprocessing_profile_id:
            effective_profile_id = preprocessing_profile_id

        if (
            effective_model_id != record.model_id
            or effective_profile_id != record.preprocessing_profile_id
        ):
            await self._repo.update(
                analysis_id,
                {"model_id": effective_model_id, "preprocessing_profile_id": effective_profile_id},
            )

        await self._repo.update(analysis_id, {"processing_status": AnalysisStatus.PROCESSING})
        self._set_progress(analysis_id, "preprocessing", AnalysisStatus.PROCESSING)

        image_path = image_storage.get_image_path(record.original_filename)
        if not image_path or not image_path.exists():
            await self._repo.update(
                analysis_id,
                {"processing_status": AnalysisStatus.FAILED, "error_message": "Image file not found on server"},
            )
            raise FileNotFoundError(f"Image for analysis {analysis_id} not found.")

        # --- Stage 1: preprocessing ---
        try:
            processed_image = await run_in_threadpool(preprocess_for_inference, image_path, effective_profile_id)
        except Exception as exc:
            logger.warning("Preprocessing failed: %s", exc)
            await self._repo.update(
                analysis_id,
                {"processing_status": AnalysisStatus.FAILED, "error_message": f"Preprocessing failed: {exc}"},
            )
            raise ValueError(f"Preprocessing failed: {exc}")

        # Feature image is the 2-D SAR intensity (first channel for multi-band input).
        feature_image = processed_image if processed_image.ndim == 2 else processed_image[0]

        model = await model_registry_service.get_model(effective_model_id)
        checkpoint_filename = model.checkpoint_filename if model else None

        # --- Stage 1: segmentation ---
        self._set_progress(analysis_id, "segmentation", AnalysisStatus.PROCESSING)
        seg_res = await run_in_threadpool(
            inference_engine.run_segmentation,
            model_id=effective_model_id,
            image=processed_image,
            threshold=threshold,
            checkpoint_filename=checkpoint_filename,
        )

        prob_map = seg_res["probability_map"]
        binary_mask = seg_res["binary_mask"]

        # Persist probability map, binary mask, and overlay visualisations.
        prob_filename = await run_in_threadpool(prediction_storage.save_probability_map, analysis_id, prob_map)
        mask_filename = await run_in_threadpool(prediction_storage.save_mask, analysis_id, binary_mask)
        await run_in_threadpool(prediction_storage.save_overlay, analysis_id, feature_image, binary_mask)

        # --- Stage 2: candidate regions + Random Forest classification ---
        self._set_progress(analysis_id, "candidate_extraction", AnalysisStatus.PROCESSING)
        raw_regions = await run_in_threadpool(
            extract_candidate_regions,
            binary_mask=binary_mask,
            image=feature_image,
            probability_map=prob_map,
            min_area=5,
        )

        stage2_model = await model_registry_service.get_active_model("classification")
        stage2_model_id = stage2_model.model_id if stage2_model else None
        stage2_checkpoint = stage2_model.checkpoint_filename if stage2_model else None

        self._set_progress(analysis_id, "classification", AnalysisStatus.PROCESSING)
        region_results, classification_available = await run_in_threadpool(
            self._classify_regions, raw_regions, stage2_model_id, stage2_checkpoint
        )

        oil_regions = sum(1 for r in region_results if r.classification_label == "oil")
        lookalike_regions = sum(
            1 for r in region_results if r.classification_label == "lookalike"
        )

        regions_filename = prediction_storage.save_regions(
            analysis_id, [r.model_dump() for r in region_results]
        )

        # --- Overall classification decision ---
        if not region_results:
            overall = ClassificationResult.NO_OIL
        elif classification_available and oil_regions > 0:
            overall = ClassificationResult.OIL
        elif classification_available:
            overall = ClassificationResult.LOOKALIKE
        else:
            # No Stage-2 classifier: report candidate regions but do not assert a class.
            overall = ClassificationResult.UNKNOWN

        # Stage-2 confidence = highest oil-region probability (NOT the U-Net pixel probability).
        classification_score: Optional[float] = None
        if classification_available and region_results:
            probs = [r.classification_probability or 0.0 for r in region_results]
            classification_score = float(max(probs)) if probs else None

        self._set_progress(analysis_id, "finalizing", AnalysisStatus.PROCESSING)
        await self._repo.update(
            analysis_id,
            {
                "processing_status": AnalysisStatus.COMPLETED,
                "threshold": threshold,
                "predicted_oil_pixel_pct": seg_res["oil_pixel_percentage"],
                "classification_result": overall.value,
                "classification_score": classification_score,
                "processing_duration_ms": seg_res["processing_duration_ms"],
                "prediction_output_path": mask_filename,
                "probability_map_path": prob_filename,
                "regions_path": regions_filename,
                "region_count": len(region_results),
                "oil_region_count": oil_regions,
                "lookalike_region_count": lookalike_regions,
                "stage2_model_id": stage2_model_id,
                "segmentation_mode": (
                    "demo" if seg_res["adapter_metadata"].get("mode") == "demonstration" else "live"
                ),
                "error_message": None,
            },
        )
        _PROGRESS[analysis_id] = {
            "progress_percent": 100,
            "stage": "completed",
            "processing_status": AnalysisStatus.COMPLETED,
        }

        warning = ""
        if region_results:
            warning = (
                "Candidate regions detected. Stage-1 outputs are statistical model "
                "predictions and are not confirmation of an actual oil spill."
            )
            if not classification_available:
                warning += (
                    " Stage-2 look-alike classifier is unavailable in this mode; "
                    "regions are reported without an oil/look-alike decision."
                )

        return PredictionResult(
            analysis_id=analysis_id,
            oil_pixel_count=seg_res["oil_pixel_count"],
            total_pixel_count=seg_res["total_pixel_count"],
            oil_pixel_percentage=seg_res["oil_pixel_percentage"],
            threshold_used=threshold,
            model_id=record.model_id,
            processing_duration_ms=seg_res["processing_duration_ms"],
            prediction_map_available=True,
            probability_map_available=True,
            binary_mask_available=True,
            overlay_available=True,
            regions_available=True,
            region_count=len(region_results),
            classification=ClassificationSummary(
                total_regions=len(region_results),
                oil_regions=oil_regions,
                lookalike_regions=lookalike_regions,
                classification_available=classification_available,
                classification_model_id=stage2_model_id,
            ),
            classification_result=overall,
            classification_score=classification_score,
            warning=warning,
        )

    # ------------------------------------------------------------------
    def _classify_regions(
        self,
        raw_regions: List[Dict[str, Any]],
        stage2_model_id: Optional[str],
        stage2_checkpoint: Optional[str],
    ) -> tuple[List[RegionResult], bool]:
        """Run Stage-2 classification on each candidate region."""
        results: List[RegionResult] = []
        classification_available = False

        for region in raw_regions:
            label = "unknown"
            probability: Optional[float] = None
            available = False

            if stage2_model_id:
                try:
                    cls = inference_engine.run_classification(
                        model_id=stage2_model_id,
                        features=region["features"],
                        checkpoint_filename=stage2_checkpoint,
                    )
                    probability = float(cls.get("probability", 0.0))
                    class_label = int(cls.get("label", 0))
                    label = "oil" if class_label == 1 else "lookalike"
                    available = True
                    classification_available = True
                except Exception as exc:
                    logger.warning(
                        "Stage-2 classification failed for region %s: %s",
                        region["region_id"],
                        exc,
                    )
                    label = "unknown"
                    available = False

            results.append(
                RegionResult(
                    region_id=region["region_id"],
                    area_pixels=region["area_pixels"],
                    bbox=region["bbox"],
                    centroid=region["centroid"],
                    segmentation_probability=region["segmentation_probability"],
                    features=region["features"],
                    classification_label=label,
                    classification_probability=probability,
                    classification_available=available,
                )
            )

        return results, classification_available

    # ------------------------------------------------------------------
    async def get_analysis(self, analysis_id: str) -> Optional[AnalysisRecord]:
        return await self._repo.get_by_id(analysis_id)

    async def get_status(self, analysis_id: str) -> Optional[AnalysisStatusResponse]:
        record = await self._repo.get_by_id(analysis_id)
        if not record:
            return None
        progress = _PROGRESS.get(analysis_id)
        if progress:
            return AnalysisStatusResponse(
                analysis_id=analysis_id,
                processing_status=progress["processing_status"],
                progress_percent=progress["progress_percent"],
                stage=progress["stage"],
                error_message=record.error_message,
            )
        # Derive a sensible default from the persisted status.
        pct = 100 if record.processing_status == AnalysisStatus.COMPLETED else 0
        return AnalysisStatusResponse(
            analysis_id=analysis_id,
            processing_status=record.processing_status,
            progress_percent=pct,
            stage=record.processing_status.value,
            error_message=record.error_message,
        )

    async def get_regions(self, analysis_id: str) -> Optional[List[Dict[str, Any]]]:
        record = await self._repo.get_by_id(analysis_id)
        if not record:
            return None
        if not record.regions_path:
            return []
        return prediction_storage.get_regions(record.regions_path)

    async def get_metrics(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        record = await self._repo.get_by_id(analysis_id)
        if not record:
            return None
        total = (record.image_width or 0) * (record.image_height or 0)
        return {
            "analysis_id": analysis_id,
            "segmentation_metrics": {
                "threshold": record.threshold,
                "oil_pixel_percentage": record.predicted_oil_pixel_pct,
                "oil_pixel_estimate": (
                    int(round((record.predicted_oil_pixel_pct or 0.0) / 100.0 * total))
                    if total
                    else None
                ),
                "total_pixels": total or None,
                "processing_duration_ms": record.processing_duration_ms,
            },
            "classification_metrics": {
                "region_count": record.region_count,
                "oil_regions": record.oil_region_count,
                "lookalike_regions": record.lookalike_region_count,
                "classification_result": record.classification_result.value,
                "classification_score": record.classification_score,
                "stage2_model_id": record.stage2_model_id,
            },
        }

    async def list_analyses(self, page: int = 1, page_size: int = 10, status: Optional[str] = None, model_id: Optional[str] = None, search: Optional[str] = None):
        return await self._repo.list_paginated(page=page, page_size=page_size, status=status, model_id=model_id, search=search)

    async def delete_analysis(self, analysis_id: str) -> bool:
        return await self._repo.delete(analysis_id)

    async def get_stats(self) -> Dict[str, int]:
        return await self._repo.get_stats()


analysis_service = AnalysisService()
