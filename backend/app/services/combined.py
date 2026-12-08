"""Keep the combined detection models available for photo review."""

import logging

from ..config import Settings

logger = logging.getLogger(__name__)


def load_combined(settings: Settings):
    from ml.scripts.combined_inference import CombinedDetector

    try:
        return CombinedDetector(settings.main_model, settings.defect_model, imgsz=settings.imgsz, use_sam=True)
    except (OSError, RuntimeError, ValueError) as error:
        logger.warning("Combined detector unavailable: %s", error)
        return None


def predict_image(detector, image, outline, **options):
    from ultralytics.data.loaders import LoadPilAndNumpy

    return detector.predict(LoadPilAndNumpy._single_check(image), outline, **options)
