"""
Face detection and 106-point landmarks that anchor the head outline.

Detector: UltraFace RFB-320 (MIT, ~1.2 MB). Landmarks: face-landmarks-2d-106 MobileNet
fp32 (Apache-2.0, 192² crop, ~5 MB; the int8 export is not accurate enough). Both
weights are cached next to the TripoSR weights and downloaded on first use.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import onnxruntime as ort
from PIL import Image

DETECTOR_URL = (
  'https://huggingface.co/wide-video/ultraface-v0.0.0/resolve/main/'
  'version-RFB-320_simplified_fixed.onnx'
)
DETECTOR_FILE = 'ultraface_rfb320.onnx'
LANDMARK_URL = (
  'https://huggingface.co/kunkunlin1221/face-landmarks-2d-106_mbv1/resolve/main/'
  'coordinate_reg_mbv1_fp32.onnx'
)
LANDMARK_FILE = 'face_landmarks_106_fp32.onnx'
CONTOUR_COUNT = 33
LANDMARK_CROP = 192
DETECTOR_MIN_SCORE = 0.85

_lock = threading.Lock()
_sessions: tuple[ort.InferenceSession, ort.InferenceSession] | None = None


@dataclass(frozen=True)
class FaceLandmarks:
  """106 points in source-image pixels, with the detector box (x1, y1, x2, y2)."""

  points: np.ndarray
  box: tuple[float, float, float, float]

  @property
  def contour(self) -> np.ndarray:
    return self.points[:CONTOUR_COUNT]


def _cache_dir() -> Path:
  return Path.home() / '.cache' / 'photo3d' / 'triposr-onnx'


def _ensure(url: str, name: str) -> Path:
  cache = _cache_dir()
  cache.mkdir(parents=True, exist_ok=True)
  dest = cache / name
  if dest.exists() and dest.stat().st_size > 0:
    return dest
  partial = dest.with_suffix(dest.suffix + '.partial')
  with httpx.stream('GET', url, follow_redirects=True, timeout=120.0) as res:
    res.raise_for_status()
    with open(partial, 'wb') as f:
      for chunk in res.iter_bytes(1024 * 256):
        f.write(chunk)
  partial.replace(dest)
  return dest


def _load() -> tuple[ort.InferenceSession, ort.InferenceSession]:
  global _sessions
  with _lock:
    if _sessions is None:
      det = ort.InferenceSession(
        str(_ensure(DETECTOR_URL, DETECTOR_FILE)), providers=['CPUExecutionProvider']
      )
      lm = ort.InferenceSession(
        str(_ensure(LANDMARK_URL, LANDMARK_FILE)), providers=['CPUExecutionProvider']
      )
      _sessions = (det, lm)
    return _sessions


def detect_face_landmarks(image: Image.Image) -> FaceLandmarks | None:
  """Most confident face, or None when no face clears the detector threshold."""
  det, lm = _load()
  rgb = image.convert('RGB')
  w, h = rgb.size
  small = np.asarray(rgb.resize((320, 240), Image.Resampling.BILINEAR), dtype=np.float32)
  x = np.transpose((small - 127.0) / 128.0, (2, 0, 1))[None].astype(np.float32)
  scores, boxes = det.run(None, {det.get_inputs()[0].name: x})
  scores = scores[0, :, 1]
  best = int(np.argmax(scores))
  if float(scores[best]) < DETECTOR_MIN_SCORE:
    return None
  bx1, by1, bx2, by2 = boxes[0, best] * np.array([w, h, w, h], dtype=np.float32)
  cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
  side = max(bx2 - bx1, by2 - by1) * 1.4
  left, top = cx - side * 0.5, cy - side * 0.5
  crop = rgb.transform(
    (LANDMARK_CROP, LANDMARK_CROP),
    Image.Transform.AFFINE,
    (side / LANDMARK_CROP, 0, left, 0, side / LANDMARK_CROP, top),
    resample=Image.Resampling.BILINEAR,
  )
  x = np.transpose(np.asarray(crop, dtype=np.float32) / 255.0, (2, 0, 1))[None].astype(np.float32)
  raw = lm.run(None, {lm.get_inputs()[0].name: x})[0].reshape(106, 2)
  crop_px = (raw + 1.0) * 0.5 * LANDMARK_CROP
  points = np.empty((106, 2), dtype=np.float32)
  points[:, 0] = left + crop_px[:, 0] * side / LANDMARK_CROP
  points[:, 1] = top + crop_px[:, 1] * side / LANDMARK_CROP
  return FaceLandmarks(
    points=points, box=(float(bx1), float(by1), float(bx2), float(by2))
  )
