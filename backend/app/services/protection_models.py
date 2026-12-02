"""Built-in local face-privacy models for Vision.

The default backend uses two independently trained FaceNet identity encoders.
The first objective attacks identity similarity; the second encourages transfer
across a different face-recognition embedding space. This is a practical
surrogate baseline, not a dedicated face-swap generator or universal shield.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

import logging

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProtectionModelBundle:
    identity_model: Any
    transfer_model: Any
    detector: Any

    def prepare_image(self, rgb: np.ndarray) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
        """Detect and crop the largest face; return a function that restores it."""
        from PIL import Image

        boxes, probabilities = self.detector.detect(Image.fromarray(rgb, mode="RGB"))
        if boxes is None or probabilities is None:
            raise ValueError("No face was detected. Use a clear, front-facing face photograph.")
        valid = [
            (box, float(probability))
            for box, probability in zip(boxes, probabilities)
            if box is not None and probability is not None and float(probability) >= 0.90
        ]
        if not valid:
            raise ValueError("No sufficiently clear face was detected in this image.")

        box, _ = max(
            valid,
            key=lambda item: max(0.0, item[0][2] - item[0][0]) * max(0.0, item[0][3] - item[0][1]),
        )
        height, width = rgb.shape[:2]
        x1, y1, x2, y2 = [float(value) for value in box]
        margin_x = max(8, int((x2 - x1) * 0.22))
        margin_y = max(8, int((y2 - y1) * 0.22))
        left = max(0, int(x1) - margin_x)
        top = max(0, int(y1) - margin_y)
        right = min(width, int(np.ceil(x2)) + margin_x)
        bottom = min(height, int(np.ceil(y2)) + margin_y)
        if right - left < 32 or bottom - top < 32:
            raise ValueError("Detected face is too small to protect reliably.")

        crop = rgb[top:bottom, left:right].copy()

        def restore(protected_crop: np.ndarray) -> np.ndarray:
            result = rgb.copy()
            result[top:bottom, left:right] = protected_crop
            return result

        return crop, restore


class _FaceNetEncoder:
    """Lazy factory wrapper is defined dynamically to keep torch optional at import."""

    @staticmethod
    def build(pretrained: str):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from facenet_pytorch import InceptionResnetV1

        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = InceptionResnetV1(pretrained=pretrained, classify=False).eval()

            def forward(self, image):
                face = F.interpolate(image, size=(160, 160), mode="bilinear", align_corners=False)
                # facenet-pytorch expects face pixels normalized to [-1, 1].
                return self.backbone(face.mul(2.0).sub(1.0))

        return Encoder()


@lru_cache(maxsize=1)
def load_protection_models() -> ProtectionModelBundle:
    """Load pretrained FaceNet weights once; first use may download weights."""
    try:
        import torch
        from facenet_pytorch import MTCNN
    except ImportError as exc:
        raise RuntimeError(
            "Built-in AI protection needs facenet-pytorch. Install "
            "backend/requirements-protection.txt, then restart Vision."
        ) from exc

    try:
        device = torch.device("cpu")
        detector = MTCNN(keep_all=True, device=device)
        identity_model = _FaceNetEncoder.build("vggface2").to(device).eval()
        transfer_model = _FaceNetEncoder.build("casia-webface").to(device).eval()
    except Exception as exc:
        logger.exception("Failed to initialize the built-in FaceNet protection models")
        raise RuntimeError(
            f"Could not load the built-in FaceNet models ({type(exc).__name__}: {exc}). "
            "If this is the first run, verify internet access so the pretrained weights can download."
        ) from exc

    return ProtectionModelBundle(identity_model, transfer_model, detector)
