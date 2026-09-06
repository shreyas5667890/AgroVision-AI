"""YOLO-based plant disease classification service."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ml.constants import MODELS_DIR

YOLO_MODEL_PATH = MODELS_DIR / "best.pt"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class DiseaseDetectionService:
    """Lazy-loaded YOLO classification for plant disease detection."""

    def __init__(self, model_path: Path = YOLO_MODEL_PATH) -> None:
        self.model_path = model_path
        self.model = None
        self._loaded = False

    @property
    def is_available(self) -> bool:
        return self.model_path.exists()

    def load(self) -> None:
        if not self.is_available:
            raise FileNotFoundError(
                f"YOLO model not found at {self.model_path}. "
                "Train with models/Yolo_model_traning.py or place best.pt in models/."
            )
        if self._loaded:
            return
        yolo_config_root = MODELS_DIR.parent / ".cache"
        yolo_config_root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_config_root))
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed. Run: pip install ultralytics"
            ) from exc

        try:
            self.model = YOLO(str(self.model_path))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO model. Ensure PyTorch is installed correctly. ({exc})"
            ) from exc
        self._loaded = True

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def predict(self, image_path: str | Path, imgsz: int = 224) -> dict[str, Any]:
        self._ensure_loaded()
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        results = self.model.predict(source=str(path), imgsz=imgsz, verbose=False)
        pred = results[0]

        if pred.probs is None:
            raise ValueError("Model did not return classification probabilities.")

        top5_indices = pred.probs.top5
        top5_confidences = pred.probs.top5conf.tolist()

        predictions = []
        for idx, conf in zip(top5_indices, top5_confidences):
            label = pred.names[int(idx)]
            predictions.append(
                {
                    "disease": label,
                    "confidence": round(float(conf), 4),
                }
            )

        top = predictions[0]
        return {
            "predicted_disease": top["disease"],
            "confidence": top["confidence"],
            "top_predictions": predictions,
            "model": {
                "name": "YOLOv8 Classification",
                "path": str(self.model_path.name),
            },
            "image": path.name,
        }


_service: DiseaseDetectionService | None = None


def get_disease_service() -> DiseaseDetectionService:
    global _service
    if _service is None:
        _service = DiseaseDetectionService()
    return _service
