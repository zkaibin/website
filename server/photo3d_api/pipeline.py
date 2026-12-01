"""
Image → vertex-coloured mesh → GLB using the same TripoSR ONNX weights
as the browser Photo3D path (cgb/triposr-onnx-webgpu).

Runs on Mac Mini via onnxruntime (CoreML EP when available) or CPU.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
import trimesh
from PIL import Image

from .marching_cubes import marching_cubes
from .preprocess import prepare_tripo_input

HF = 'https://huggingface.co'
MODEL_ID = 'cgb/triposr-onnx-webgpu'
TRIPLANE_FILE = 'triplane_q8.onnx'
TRIPLANE_DATA = 'triplane_q8.onnx.data'
DECODER_FILE = 'decoder.onnx'
APPROX_MB = 485
RADIUS = 0.87
ISO = 25.0
CHANNELS = 40
PLANE_SIZE = 64

ProgressCb = Callable[[str, int, str], None]

_lock = threading.Lock()
_cache_dir: Path | None = None
_triplane_session: ort.InferenceSession | None = None
_decoder_session: ort.InferenceSession | None = None
_device_label = 'cpu'


def _default_cache() -> Path:
  env = os.environ.get('PHOTO3D_MODEL_CACHE')
  if env:
    return Path(env).expanduser()
  return Path.home() / '.cache' / 'photo3d' / 'triposr-onnx'


def _providers() -> list[str]:
  available = set(ort.get_available_providers())
  ordered: list[str] = []
  # Apple Silicon
  if 'CoreMLExecutionProvider' in available:
    ordered.append('CoreMLExecutionProvider')
  if 'CUDAExecutionProvider' in available:
    ordered.append('CUDAExecutionProvider')
  ordered.append('CPUExecutionProvider')
  return [p for p in ordered if p in available] or ['CPUExecutionProvider']


def _download(url: str, dest: Path, on_progress: ProgressCb | None) -> None:
  if dest.exists() and dest.stat().st_size > 0:
    return
  dest.parent.mkdir(parents=True, exist_ok=True)
  partial = dest.with_suffix(dest.suffix + '.partial')
  import httpx

  with httpx.stream('GET', url, follow_redirects=True, timeout=120.0) as res:
    res.raise_for_status()
    total = int(res.headers.get('content-length') or 0)
    got = 0
    with open(partial, 'wb') as f:
      for chunk in res.iter_bytes(1024 * 256):
        f.write(chunk)
        got += len(chunk)
        if on_progress and total:
          pct = min(70, int(got / total * 70))
          on_progress('download', pct, f'Downloading TripoSR… {got // (1024 * 1024)} MB')
  partial.replace(dest)


def ensure_models(on_progress: ProgressCb | None = None) -> Path:
  cache = _default_cache()
  cache.mkdir(parents=True, exist_ok=True)
  base = f'{HF}/{MODEL_ID}/resolve/main'
  files = (TRIPLANE_FILE, TRIPLANE_DATA, DECODER_FILE)
  for name in files:
    if on_progress:
      on_progress('download', 5, f'Fetching {name}…')
    _download(f'{base}/{name}', cache / name, on_progress)
  return cache


def _load_sessions(on_progress: ProgressCb | None = None) -> None:
  global _triplane_session, _decoder_session, _device_label, _cache_dir
  with _lock:
    if _triplane_session is not None and _decoder_session is not None:
      return
    cache = ensure_models(on_progress)
    _cache_dir = cache
    providers = _providers()
    _device_label = providers[0].replace('ExecutionProvider', '').lower()
    if on_progress:
      on_progress('load', 72, f'Loading TripoSR ONNX ({_device_label})…')
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _triplane_session = ort.InferenceSession(
      str(cache / TRIPLANE_FILE), sess_options=so, providers=providers
    )
    _decoder_session = ort.InferenceSession(
      str(cache / DECODER_FILE), sess_options=so, providers=providers
    )


def _sample_plane(
  plane: np.ndarray,
  u: float,
  v: float,
  out: np.ndarray,
  out_offset: int,
) -> None:
  ix = ((u + 1) * PLANE_SIZE) / 2 - 0.5
  iy = ((v + 1) * PLANE_SIZE) / 2 - 0.5
  x0 = int(np.floor(ix))
  y0 = int(np.floor(iy))
  x1 = x0 + 1
  y1 = y0 + 1
  fx = ix - x0
  fy = iy - y0

  def clamp(p: int) -> int:
    return max(0, min(PLANE_SIZE - 1, p))

  X0, X1, Y0, Y1 = clamp(x0), clamp(x1), clamp(y0), clamp(y1)
  plane_stride = PLANE_SIZE * PLANE_SIZE
  for c in range(CHANNELS):
    base = c * plane_stride
    v00 = plane[base + Y0 * PLANE_SIZE + X0]
    v10 = plane[base + Y0 * PLANE_SIZE + X1]
    v01 = plane[base + Y1 * PLANE_SIZE + X0]
    v11 = plane[base + Y1 * PLANE_SIZE + X1]
    out[out_offset + c] = (
      v00 * (1 - fx) * (1 - fy)
      + v10 * fx * (1 - fy)
      + v01 * (1 - fx) * fy
      + v11 * fx * fy
    )


def _sample_triplane_features(
  planes: list[np.ndarray],
  points: np.ndarray,
  count: int,
  out: np.ndarray,
) -> None:
  for i in range(count):
    x = points[i * 3] / RADIUS
    y = points[i * 3 + 1] / RADIUS
    z = points[i * 3 + 2] / RADIUS
    nx = float(np.clip(x, -1.05, 1.05))
    ny = float(np.clip(y, -1.05, 1.05))
    nz = float(np.clip(z, -1.05, 1.05))
    base = i * 120
    _sample_plane(planes[0], nx, ny, out, base)
    _sample_plane(planes[1], nx, nz, out, base + 40)
    _sample_plane(planes[2], ny, nz, out, base + 80)


def _split_triplane(data: np.ndarray) -> list[np.ndarray]:
  plane_elems = CHANNELS * PLANE_SIZE * PLANE_SIZE
  flat = np.asarray(data, dtype=np.float32).reshape(-1)
  if flat.size < 3 * plane_elems:
    raise ValueError(f'Unexpected triplane size: {flat.size}')
  return [
    flat[0:plane_elems].copy(),
    flat[plane_elems : plane_elems * 2].copy(),
    flat[plane_elems * 2 : plane_elems * 3].copy(),
  ]


def _decode_batch(
  features: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
  assert _decoder_session is not None
  feat = np.asarray(features[:n], dtype=np.float32)
  if feat.ndim == 1:
    feat = feat.reshape(n, 120)
  inputs = {_decoder_session.get_inputs()[0].name: feat}
  outs = _decoder_session.run(None, inputs)
  names = [o.name.lower() for o in _decoder_session.get_outputs()]
  dens_i = 0
  color_i = 1 if len(outs) > 1 else 0
  for i, name in enumerate(names):
    if 'dens' in name or 'sigma' in name or 'alpha' in name:
      dens_i = i
    if ('col' in name or 'rgb' in name) and i != dens_i:
      color_i = i
  dens = np.asarray(outs[dens_i], dtype=np.float32).reshape(n, -1)[:, 0]
  color = np.asarray(outs[color_i], dtype=np.float32).reshape(n, -1)
  if color.shape[1] < 3:
    pad = np.zeros((n, 3), dtype=np.float32)
    pad[:, : color.shape[1]] = color
    color = pad
  else:
    color = color[:, :3]
  return dens, color


def image_to_glb(
  image: Image.Image,
  *,
  resolution: int = 96,
  batch_size: int = 2048,
  on_progress: ProgressCb | None = None,
) -> bytes:
  """Run TripoSR ONNX and return binary GLB bytes."""
  resolution = int(max(48, min(160, resolution)))
  batch_size = int(max(256, min(8192, batch_size)))

  _load_sessions(on_progress)
  assert _triplane_session is not None and _decoder_session is not None

  if on_progress:
    on_progress('prep', 74, 'Framing subject on mid-grey…')
  tensor = prepare_tripo_input(image)

  if on_progress:
    on_progress('encode', 78, 'Encoding triplane features…')
  in_name = _triplane_session.get_inputs()[0].name
  triplane_out = _triplane_session.run(None, {in_name: tensor})[0]
  planes = _split_triplane(triplane_out)

  total_points = resolution ** 3
  volume = np.zeros(total_points, dtype=np.float32)
  features = np.zeros((batch_size, 120), dtype=np.float32)
  points = np.zeros(batch_size * 3, dtype=np.float32)
  denom = max(1, resolution - 1)
  decoded = 0

  if on_progress:
    on_progress('densify', 52, f'Densifying volume ({resolution}³)…')

  while decoded < total_points:
    batch_start = decoded
    n = 0
    while n < batch_size and decoded < total_points:
      zi = decoded // (resolution * resolution)
      rem = decoded - zi * resolution * resolution
      yi = rem // resolution
      xi = rem - yi * resolution
      points[n * 3] = -RADIUS + (xi / denom) * (2 * RADIUS)
      points[n * 3 + 1] = -RADIUS + (yi / denom) * (2 * RADIUS)
      points[n * 3 + 2] = -RADIUS + (zi / denom) * (2 * RADIUS)
      n += 1
      decoded += 1
    _sample_triplane_features(planes, points, n, features.reshape(-1))
    dens, _ = _decode_batch(features, n)
    volume[batch_start : batch_start + n] = dens
    if on_progress:
      pct = min(82, 52 + int((decoded / total_points) * 30))
      on_progress(
        'densify',
        pct,
        f'Densifying… {int(decoded / total_points * 100)}%',
      )

  if on_progress:
    on_progress('mesh', 84, 'Extracting mesh (marching cubes)…')
  positions, faces = marching_cubes(volume, resolution, ISO, -RADIUS, RADIUS)
  if positions.shape[0] < 3 or faces.shape[0] < 1:
    raise RuntimeError(
      'Could not extract a surface — try a clearer subject photo with a simple background.'
    )

  if on_progress:
    on_progress('color', 90, 'Colouring mesh vertices…')
  vert_count = positions.shape[0]
  colors = np.zeros((vert_count, 3), dtype=np.float32)
  for start in range(0, vert_count, batch_size):
    n = min(batch_size, vert_count - start)
    for i in range(n):
      points[i * 3 : i * 3 + 3] = positions[start + i]
    _sample_triplane_features(planes, points, n, features.reshape(-1))
    _, color = _decode_batch(features, n)
    colors[start : start + n] = color
    if on_progress:
      on_progress(
        'color',
        90 + int(start / max(1, vert_count) * 8),
        f'Colouring vertices… {int(start / max(1, vert_count) * 100)}%',
      )

  # Match browser solid viewer orientation (180° about X).
  positions = positions.copy()
  positions[:, 1] *= -1
  positions[:, 2] *= -1
  colors = np.clip(colors, 0.0, 1.0)

  mesh = trimesh.Trimesh(
    vertices=positions,
    faces=faces,
    vertex_colors=(colors * 255).astype(np.uint8),
    process=False,
  )
  glb = mesh.export(file_type='glb')
  if not isinstance(glb, (bytes, bytearray)):
    raise RuntimeError('trimesh GLB export failed.')

  if on_progress:
    on_progress('done', 100, 'GLB ready')
  return bytes(glb)


def device_label() -> str:
  _load_sessions()
  return _device_label


def model_info() -> dict:
  return {
    'modelId': f'{MODEL_ID}/{TRIPLANE_FILE}',
    'approxMb': APPROX_MB,
    'device': device_label(),
    'cacheDir': str(_default_cache()),
  }
