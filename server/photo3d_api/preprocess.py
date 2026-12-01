"""Subject framing for TripoSR (mid-grey 0.85 composite → 512² NCHW)."""

from __future__ import annotations

import numpy as np
from PIL import Image

INPUT_SIZE = 512
SUBJECT_FRACTION = 0.85
GREY = 0.5


def _luma_alpha(rgb: np.ndarray) -> np.ndarray:
  """Heuristic soft matte when no rembg: brighter / saturated subject bias."""
  r = rgb[..., 0]
  g = rgb[..., 1]
  b = rgb[..., 2]
  luma = 0.299 * r + 0.587 * g + 0.114 * b
  alpha = np.clip((luma - 0.35) / 0.35, 0.0, 1.0)
  sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
  return np.clip(alpha + sat * 0.85, 0.0, 1.0).astype(np.float32)


def _alpha_bounds(
  alpha: np.ndarray, threshold: float = 0.12
) -> tuple[int, int, int, int] | None:
  ys, xs = np.where(alpha >= threshold)
  if xs.size == 0:
    return None
  return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def prepare_tripo_input(
  image: Image.Image,
  alpha: np.ndarray | None = None,
) -> np.ndarray:
  """
  Return float32 NCHW tensor [1,3,512,512] in 0..1.
  If alpha is None, a simple luma/sat heuristic matte is used.
  """
  rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
  h, w, _ = rgb.shape
  if alpha is None:
    alpha = _luma_alpha(rgb)
  elif alpha.shape != (h, w):
    a_img = Image.fromarray(
      (np.clip(alpha, 0, 1) * 255).astype(np.uint8), mode='L'
    )
    a_img = a_img.resize((w, h), Image.Resampling.BILINEAR)
    alpha = np.asarray(a_img, dtype=np.float32) / 255.0

  box = _alpha_bounds(alpha) or (0, 0, w - 1, h - 1)
  min_x, min_y, max_x, max_y = box
  bw = max_x - min_x + 1
  bh = max_y - min_y + 1
  side = max(bw, bh)
  framed = int(np.ceil(side / SUBJECT_FRACTION))
  cx = (min_x + max_x) / 2
  cy = (min_y + max_y) / 2
  x0 = int(round(cx - framed / 2))
  y0 = int(round(cy - framed / 2))

  yy, xx = np.mgrid[0:framed, 0:framed]
  sx = x0 + xx
  sy = y0 + yy
  inside = (sx >= 0) & (sy >= 0) & (sx < w) & (sy < h)
  cut = np.full((framed, framed, 3), GREY, dtype=np.float32)
  if np.any(inside):
    sx_i = np.clip(sx, 0, w - 1)
    sy_i = np.clip(sy, 0, h - 1)
    src = rgb[sy_i, sx_i]
    al = alpha[sy_i, sx_i][..., None]
    composited = src * al + (1.0 - al) * GREY
    cut[inside] = composited[inside]

  cut_u8 = (np.clip(cut, 0, 1) * 255).astype(np.uint8)
  cut_img = Image.fromarray(cut_u8, mode='RGB')
  resized = cut_img.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.LANCZOS)
  arr = np.asarray(resized, dtype=np.float32) / 255.0
  return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
