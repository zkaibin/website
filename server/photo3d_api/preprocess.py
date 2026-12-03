"""Subject framing for TripoSR (clean matte → mid-grey 0.85 composite → 512² NCHW)
plus foreground-bled 512² RGB + alpha for front-view vertex color projection."""

from __future__ import annotations

import numpy as np
from PIL import Image

INPUT_SIZE = 512
MAX_PROJ_SIZE = 2048
SUBJECT_FRACTION = 0.85
GREY = 0.5


def _luma_alpha(rgb: np.ndarray) -> np.ndarray:
  """Heuristic fallback matte when ML matte is unavailable."""
  r = rgb[..., 0]
  g = rgb[..., 1]
  b = rgb[..., 2]
  luma = 0.299 * r + 0.587 * g + 0.114 * b
  alpha = np.clip((luma - 0.35) / 0.35, 0.0, 1.0)
  sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
  return np.clip(alpha + sat * 0.85, 0.0, 1.0).astype(np.float32)


def clean_subject_matte(alpha: np.ndarray) -> np.ndarray:
  """
  Drop small border-touching debris (desk corners, paper shadows) and tiny stray
  specks on a 128×128 proxy, matching browser tripoPreprocess.ts.
  """
  h, w = alpha.shape
  ds = 128
  m_img = Image.fromarray(
    ((alpha >= 0.25).astype(np.uint8) * 255), mode='L'
  ).resize((ds, ds), Image.Resampling.NEAREST)
  mask = np.asarray(m_img) > 127
  vis = np.zeros((ds, ds), dtype=np.bool_)
  comps: list[tuple[list[tuple[int, int]], bool]] = []
  for y in range(ds):
    for x in range(ds):
      if mask[y, x] and not vis[y, x]:
        stack = [(y, x)]
        vis[y, x] = True
        pts: list[tuple[int, int]] = []
        border = False
        while stack:
          cy, cx = stack.pop()
          pts.append((cy, cx))
          if cy <= 1 or cy >= ds - 2 or cx <= 1 or cx >= ds - 2:
            border = True
          for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < ds and 0 <= nx < ds and mask[ny, nx] and not vis[ny, nx]:
              vis[ny, nx] = True
              stack.append((ny, nx))
        comps.append((pts, border))

  if not comps:
    return alpha

  max_area = max(len(c[0]) for c in comps)
  keep = np.zeros((ds, ds), dtype=np.bool_)
  kept_any = False
  for pts, border in comps:
    area = len(pts)
    if border and area < max_area * 0.15:
      continue
    if area < max(4, int(max_area * 0.015)):
      continue
    kept_any = True
    for cy, cx in pts:
      keep[cy, cx] = True

  if not kept_any:
    return alpha

  for _ in range(2):
    p = np.pad(keep, 1, mode='constant', constant_values=False)
    keep = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | keep

  keep_full = (
    np.asarray(
      Image.fromarray((keep.astype(np.uint8) * 255), mode='L').resize(
        (w, h), Image.Resampling.NEAREST
      )
    )
    > 127
  )
  out = np.where(keep_full, alpha, 0.0).astype(np.float32)
  out = np.where(out < 0.08, 0.0, out)
  out = np.where(out > 0.94, 1.0, out)
  return out


def _bleed_foreground_rgb(
  rgb: np.ndarray, alpha: np.ndarray, erode_px: int = 2, iters: int = 16
) -> np.ndarray:
  """
  Erode high-confidence opaque core inward (preserving thin structures) so
  anti-aliased background/paper fringes are never seeded, then dilate pure
  interior foreground RGB outward. Matches browser tripoPreprocess.ts.
  """
  h, w = alpha.shape
  core = alpha >= 0.92
  if int(core.sum()) < max(64, int(0.005 * h * w)):
    core = alpha >= 0.75

  eroded = core.copy()
  for _ in range(erode_px):
    p = np.pad(eroded, 1, mode='constant', constant_values=False)
    eroded = eroded & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]

  near_eroded = eroded.copy()
  for _ in range(erode_px + 1):
    p = np.pad(near_eroded, 1, mode='constant', constant_values=False)
    near_eroded = (
      near_eroded | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    )

  valid = eroded | (core & (~near_eroded))
  cur = rgb.copy()
  for _ in range(iters):
    if np.all(valid):
      break
    p_rgb = np.pad(cur, ((1, 1), (1, 1), (0, 0)), mode='edge')
    p_val = np.pad(valid, ((1, 1), (1, 1)), mode='constant', constant_values=False)
    acc = np.zeros_like(cur)
    cnt = np.zeros(valid.shape, dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
      v = p_val[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
      c = p_rgb[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
      acc += c * v[..., None]
      cnt += v.astype(np.float32)
    fill = (~valid) & (cnt > 0)
    if not np.any(fill):
      break
    cur[fill] = acc[fill] / cnt[fill, None]
    valid = valid | fill
  return cur


def _alpha_bounds(
  alpha: np.ndarray, threshold: float = 0.25
) -> tuple[int, int, int, int] | None:
  ys, xs = np.where(alpha >= threshold)
  if xs.size == 0:
    return None
  return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def prepare_tripo_bundle(
  image: Image.Image,
  alpha: np.ndarray | None = None,
  max_proj_size: int = MAX_PROJ_SIZE,
  return_frame: bool = False,
):
  """
  Return (tensor [1,3,512,512], proj_rgb [P,P,3], proj_alpha [P,P]) in 0..1 where
  P = min(max_proj_size, subject frame size).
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

  alpha = clean_subject_matte(alpha)

  box = _alpha_bounds(alpha, 0.25) or (0, 0, w - 1, h - 1)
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
  cut_grey = np.full((framed, framed, 3), GREY, dtype=np.float32)
  cut_raw = np.full((framed, framed, 3), GREY, dtype=np.float32)
  cut_alpha = np.zeros((framed, framed), dtype=np.float32)
  if np.any(inside):
    sx_i = np.clip(sx, 0, w - 1)
    sy_i = np.clip(sy, 0, h - 1)
    src = rgb[sy_i, sx_i]
    al = alpha[sy_i, sx_i]
    composited = src * al[..., None] + (1.0 - al[..., None]) * GREY
    cut_grey[inside] = composited[inside]
    cut_raw[inside] = src[inside]
    cut_alpha[inside] = al[inside]

  cut_img = Image.fromarray((np.clip(cut_grey, 0, 1) * 255).astype(np.uint8), mode='RGB')
  resized = cut_img.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.LANCZOS)
  arr = np.asarray(resized, dtype=np.float32) / 255.0
  tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

  proj_size = min(max_proj_size, max(INPUT_SIZE, framed))
  scale = proj_size / 1024.0
  raw_img = Image.fromarray((np.clip(cut_raw, 0, 1) * 255).astype(np.uint8), mode='RGB')
  proj_rgb = (
    np.asarray(raw_img.resize((proj_size, proj_size), Image.Resampling.LANCZOS), dtype=np.float32)
    / 255.0
  )
  alpha_img = Image.fromarray((np.clip(cut_alpha, 0, 1) * 255).astype(np.uint8), mode='L')
  proj_alpha = (
    np.asarray(alpha_img.resize((proj_size, proj_size), Image.Resampling.BILINEAR), dtype=np.float32)
    / 255.0
  )
  proj_rgb = _bleed_foreground_rgb(
    proj_rgb,
    proj_alpha,
    erode_px=max(2, round(2 * scale)),
    iters=max(16, round(16 * scale)),
  )
  if return_frame:
    return tensor, proj_rgb, proj_alpha, (x0, y0, framed)
  return tensor, proj_rgb, proj_alpha


def prepare_tripo_input(
  image: Image.Image,
  alpha: np.ndarray | None = None,
) -> np.ndarray:
  """Return float32 NCHW tensor [1,3,512,512] in 0..1."""
  tensor, _, _ = prepare_tripo_bundle(image, alpha)
  return tensor
