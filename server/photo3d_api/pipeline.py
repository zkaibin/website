"""
Image → vertex-coloured mesh → GLB using the same TripoSR ONNX weights
as the browser Photo3D path (cgb/triposr-onnx-webgpu).

Runs on Mac Mini via onnxruntime (CoreML EP when available) or CPU.
"""

from __future__ import annotations

import io
import json
import math
import os
import struct
import threading
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps

from .marching_cubes import (
  bilateral_normal_smooth,
  keep_main_components,
  marching_cubes_box,
  smooth_volume_binomial,
  taubin_smooth,
)
from .face import FaceLandmarks, detect_face_landmarks
from .preprocess import prepare_tripo_bundle

HF = 'https://huggingface.co'
MODEL_ID = 'cgb/triposr-onnx-webgpu'
TRIPLANE_FILE = 'triplane_q8.onnx'
TRIPLANE_DATA = 'triplane_q8.onnx.data'
DECODER_FILE = 'decoder.onnx'
MATTE_REPO = 'briaai/RMBG-1.4'
MATTE_REMOTE = 'onnx/model_quantized.onnx'
MATTE_FILE = 'rmbg14_q8.onnx'
MATTE_SIZE = 1024
APPROX_MB = 505
RADIUS = 0.87
ISO = 20.0
CHANNELS = 40
PLANE_SIZE = 64

ProgressCb = Callable[[str, int, str], None]

_lock = threading.Lock()
_cache_dir: Path | None = None
_triplane_session: ort.InferenceSession | None = None
_decoder_session: ort.InferenceSession | None = None
_matte_session: ort.InferenceSession | None = None
_device_label = 'cpu'


def _default_cache() -> Path:
  env = os.environ.get('PHOTO3D_MODEL_CACHE')
  if env:
    return Path(env).expanduser()
  return Path.home() / '.cache' / 'photo3d' / 'triposr-onnx'


def _providers() -> list[str]:
  available = set(ort.get_available_providers())
  ordered: list[str] = []
  # CoreML fragments triplane_q8 (int8 MatMulNBits) into 200+ partitions and stalls
  # on dynamic-batch decoder; keep opt-in via PHOTO3D_USE_COREML=1 while CPU runs ~7s.
  if (
    os.environ.get('PHOTO3D_USE_COREML', '').strip() == '1'
    and 'CoreMLExecutionProvider' in available
  ):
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
  if on_progress:
    on_progress('download', 68, f'Fetching {MATTE_FILE}…')
  try:
    _download(f'{HF}/{MATTE_REPO}/resolve/main/{MATTE_REMOTE}', cache / MATTE_FILE, on_progress)
  except Exception:
    pass
  return cache


def _load_sessions(on_progress: ProgressCb | None = None) -> None:
  global _triplane_session, _decoder_session, _matte_session, _device_label, _cache_dir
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
    matte_path = cache / MATTE_FILE
    if matte_path.exists() and matte_path.stat().st_size > 0:
      try:
        _matte_session = ort.InferenceSession(
          str(matte_path), sess_options=so, providers=providers
        )
      except Exception:
        _matte_session = None


def _estimate_matte(image: Image.Image) -> np.ndarray | None:
  if _matte_session is None:
    return None
  sq = image.convert('RGB').resize((MATTE_SIZE, MATTE_SIZE), Image.Resampling.BILINEAR)
  arr = (np.asarray(sq, dtype=np.float32) / 255.0) - 0.5
  x = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
  inp = _matte_session.get_inputs()[0]
  if 'float16' in inp.type:
    x = x.astype(np.float16)
  raw = np.asarray(_matte_session.run(None, {inp.name: x})[0], dtype=np.float32).squeeze()
  lo, hi = float(raw.min()), float(raw.max())
  return ((raw - lo) / max(1e-6, hi - lo)).astype(np.float32)


def _sample_triplane_features(
  planes: np.ndarray,
  pts: np.ndarray,
) -> np.ndarray:
  """Vectorized bilinear sample of [3, 40, 64, 64] triplane at world pts [N, 3]."""
  norm = pts / RADIUS
  out = np.empty((pts.shape[0], CHANNELS * 3), dtype=np.float32)
  pairs = ((0, 0, 1), (1, 0, 2), (2, 1, 2))
  for pi, a, b in pairs:
    u = np.clip(norm[:, a], -1.05, 1.05)
    v = np.clip(norm[:, b], -1.05, 1.05)
    ix = ((u + 1.0) * PLANE_SIZE) / 2.0 - 0.5
    iy = ((v + 1.0) * PLANE_SIZE) / 2.0 - 0.5
    x0 = np.floor(ix).astype(np.int32)
    y0 = np.floor(iy).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    fx = (ix - x0)[:, None].astype(np.float32)
    fy = (iy - y0)[:, None].astype(np.float32)
    x0c = np.clip(x0, 0, PLANE_SIZE - 1)
    x1c = np.clip(x1, 0, PLANE_SIZE - 1)
    y0c = np.clip(y0, 0, PLANE_SIZE - 1)
    y1c = np.clip(y1, 0, PLANE_SIZE - 1)
    p = planes[pi]
    v00 = p[:, y0c, x0c].T
    v10 = p[:, y0c, x1c].T
    v01 = p[:, y1c, x0c].T
    v11 = p[:, y1c, x1c].T
    out[:, pi * CHANNELS : (pi + 1) * CHANNELS] = (
      v00 * (1.0 - fx) * (1.0 - fy)
      + v10 * fx * (1.0 - fy)
      + v01 * (1.0 - fx) * fy
      + v11 * fx * fy
    )
  return out


def _split_triplane(data: np.ndarray) -> np.ndarray:
  plane_elems = CHANNELS * PLANE_SIZE * PLANE_SIZE
  flat = np.asarray(data, dtype=np.float32).reshape(-1)
  if flat.size < 3 * plane_elems:
    raise ValueError(f'Unexpected triplane size: {flat.size}')
  return np.ascontiguousarray(
    flat[: 3 * plane_elems].reshape(3, CHANNELS, PLANE_SIZE, PLANE_SIZE)
  )


def _decode_batch(
  features: np.ndarray, need_color: bool = True
) -> tuple[np.ndarray, np.ndarray | None]:
  assert _decoder_session is not None
  feat = np.ascontiguousarray(features, dtype=np.float32)
  n = feat.shape[0]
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
  if not need_color:
    return dens, None
  color = np.asarray(outs[color_i], dtype=np.float32).reshape(n, -1)
  if color.shape[1] < 3:
    pad = np.zeros((n, 3), dtype=np.float32)
    pad[:, : color.shape[1]] = color
    color = pad
  else:
    color = color[:, :3]
  return dens, color


def _dilate_mask_3d(mask: np.ndarray, radius: int) -> np.ndarray:
  cur = mask
  for _ in range(radius):
    p = np.pad(cur, 1, mode='constant', constant_values=False)
    nz, ny, nx = cur.shape
    nxt = np.zeros_like(cur)
    for dz in (0, 1, 2):
      for dy in (0, 1, 2):
        for dx in (0, 1, 2):
          nxt |= p[dz : dz + nz, dy : dy + ny, dx : dx + nx]
    cur = nxt
  return cur


def _srgb_to_linear(colors: np.ndarray) -> np.ndarray:
  c = np.clip(np.asarray(colors, dtype=np.float32), 0.0, 1.0)
  return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(
    np.float32
  )


def _compute_vertex_normals(
  positions: np.ndarray, faces: np.ndarray
) -> np.ndarray:
  normals = np.zeros_like(positions, dtype=np.float32)
  v0 = positions[faces[:, 0]]
  v1 = positions[faces[:, 1]]
  v2 = positions[faces[:, 2]]
  fn = np.cross(v1 - v0, v2 - v0)
  np.add.at(normals, faces[:, 0], fn)
  np.add.at(normals, faces[:, 1], fn)
  np.add.at(normals, faces[:, 2], fn)
  lens = np.linalg.norm(normals, axis=1, keepdims=True)
  valid = lens[:, 0] > 1e-8
  normals[valid] /= lens[valid]
  normals[~valid] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
  return normals


def _align4(n: int) -> int:
  return (n + 3) & ~3


def _encode_glb(
  positions: np.ndarray, colors_linear: np.ndarray, faces: np.ndarray
) -> bytes:
  """Encode glTF 2.0 binary with POSITION, NORMAL, linear COLOR_0, and matte PBR."""
  pos = np.ascontiguousarray(positions, dtype=np.float32)
  col = np.ascontiguousarray(colors_linear, dtype=np.float32)
  idx = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)
  norm = np.ascontiguousarray(_compute_vertex_normals(pos, faces), dtype=np.float32)

  vert_count = int(pos.shape[0])
  index_count = int(idx.size)
  pos_bytes = pos.tobytes()
  norm_bytes = norm.tobytes()
  col_bytes = col.tobytes()
  idx_bytes = idx.tobytes()

  pos_off = 0
  norm_off = _align4(pos_off + len(pos_bytes))
  col_off = _align4(norm_off + len(norm_bytes))
  idx_off = _align4(col_off + len(col_bytes))
  bin_len = _align4(idx_off + len(idx_bytes))

  bin_buf = bytearray(bin_len)
  bin_buf[pos_off : pos_off + len(pos_bytes)] = pos_bytes
  bin_buf[norm_off : norm_off + len(norm_bytes)] = norm_bytes
  bin_buf[col_off : col_off + len(col_bytes)] = col_bytes
  bin_buf[idx_off : idx_off + len(idx_bytes)] = idx_bytes

  bmin = pos.min(axis=0).astype(float).tolist()
  bmax = pos.max(axis=0).astype(float).tolist()

  doc = {
    'asset': {'version': '2.0', 'generator': 'Photo3D'},
    'scenes': [{'nodes': [0]}],
    'scene': 0,
    'nodes': [{'mesh': 0}],
    'materials': [
      {
        'name': 'TripoSRVertexColor',
        'pbrMetallicRoughness': {
          'baseColorFactor': [1, 1, 1, 1],
          'metallicFactor': 0,
          'roughnessFactor': 0.92,
        },
      }
    ],
    'meshes': [
      {
        'primitives': [
          {
            'attributes': {'POSITION': 0, 'NORMAL': 1, 'COLOR_0': 2},
            'indices': 3,
            'material': 0,
            'mode': 4,
          }
        ]
      }
    ],
    'accessors': [
      {
        'bufferView': 0,
        'componentType': 5126,
        'count': vert_count,
        'type': 'VEC3',
        'max': bmax,
        'min': bmin,
      },
      {
        'bufferView': 1,
        'componentType': 5126,
        'count': vert_count,
        'type': 'VEC3',
      },
      {
        'bufferView': 2,
        'componentType': 5126,
        'count': vert_count,
        'type': 'VEC3',
      },
      {
        'bufferView': 3,
        'componentType': 5125,
        'count': index_count,
        'type': 'SCALAR',
      },
    ],
    'bufferViews': [
      {'buffer': 0, 'byteOffset': pos_off, 'byteLength': len(pos_bytes), 'target': 34962},
      {'buffer': 0, 'byteOffset': norm_off, 'byteLength': len(norm_bytes), 'target': 34962},
      {'buffer': 0, 'byteOffset': col_off, 'byteLength': len(col_bytes), 'target': 34962},
      {'buffer': 0, 'byteOffset': idx_off, 'byteLength': len(idx_bytes), 'target': 34963},
    ],
    'buffers': [{'byteLength': bin_len}],
  }

  json_bytes = json.dumps(doc, separators=(',', ':')).encode('utf-8')
  pad = _align4(len(json_bytes)) - len(json_bytes)
  if pad:
    json_bytes += b' ' * pad

  total_len = 12 + 8 + len(json_bytes) + 8 + bin_len
  out = bytearray(total_len)
  struct.pack_into('<III', out, 0, 0x46546C67, 2, total_len)
  struct.pack_into('<II', out, 12, len(json_bytes), 0x4E4F534A)
  out[20 : 20 + len(json_bytes)] = json_bytes
  off = 20 + len(json_bytes)
  struct.pack_into('<II', out, off, bin_len, 0x004E4942)
  out[off + 8 : off + 8 + bin_len] = bin_buf
  return bytes(out)


def _encode_textured_glb(
  positions: np.ndarray,
  normals: np.ndarray,
  uvs: np.ndarray,
  faces: np.ndarray,
  atlas_srgb: np.ndarray,
  roughness: float = 0.58,
) -> bytes:
  """Encode glTF 2.0 binary with smooth NORMALs, TEXCOORD_0, embedded JPEG texture, and satin PBR."""
  atlas_pil = Image.fromarray(
    (np.clip(atlas_srgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode='RGB'
  )
  img_io = io.BytesIO()
  atlas_pil.save(img_io, format='JPEG', quality=92, optimize=True)
  img_bytes = img_io.getvalue()

  pos = np.ascontiguousarray(positions, dtype=np.float32)
  norm = np.ascontiguousarray(normals, dtype=np.float32)
  uv = np.ascontiguousarray(uvs, dtype=np.float32)
  idx = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)

  vert_count = int(pos.shape[0])
  index_count = int(idx.size)
  pos_bytes = pos.tobytes()
  norm_bytes = norm.tobytes()
  uv_bytes = uv.tobytes()
  idx_bytes = idx.tobytes()

  pos_off = 0
  norm_off = _align4(pos_off + len(pos_bytes))
  uv_off = _align4(norm_off + len(norm_bytes))
  idx_off = _align4(uv_off + len(uv_bytes))
  img_off = _align4(idx_off + len(idx_bytes))
  bin_len = _align4(img_off + len(img_bytes))

  bin_buf = bytearray(bin_len)
  bin_buf[pos_off : pos_off + len(pos_bytes)] = pos_bytes
  bin_buf[norm_off : norm_off + len(norm_bytes)] = norm_bytes
  bin_buf[uv_off : uv_off + len(uv_bytes)] = uv_bytes
  bin_buf[idx_off : idx_off + len(idx_bytes)] = idx_bytes
  bin_buf[img_off : img_off + len(img_bytes)] = img_bytes

  bmin = pos.min(axis=0).astype(float).tolist()
  bmax = pos.max(axis=0).astype(float).tolist()

  doc = {
    'asset': {'version': '2.0', 'generator': 'Photo3D'},
    'scenes': [{'nodes': [0]}],
    'scene': 0,
    'nodes': [{'mesh': 0}],
    'samplers': [
      {
        'magFilter': 9729,
        'minFilter': 9987,
        'wrapS': 33071,
        'wrapT': 33071,
      }
    ],
    'images': [{'bufferView': 4, 'mimeType': 'image/jpeg'}],
    'textures': [{'sampler': 0, 'source': 0}],
    'materials': [
      {
        'name': 'TripoSRTextured',
        'pbrMetallicRoughness': {
          'baseColorTexture': {'index': 0},
          'baseColorFactor': [1, 1, 1, 1],
          'metallicFactor': 0.0,
          'roughnessFactor': roughness,
        },
      }
    ],
    'meshes': [
      {
        'primitives': [
          {
            'attributes': {'POSITION': 0, 'NORMAL': 1, 'TEXCOORD_0': 2},
            'indices': 3,
            'material': 0,
            'mode': 4,
          }
        ]
      }
    ],
    'accessors': [
      {
        'bufferView': 0,
        'componentType': 5126,
        'count': vert_count,
        'type': 'VEC3',
        'max': bmax,
        'min': bmin,
      },
      {
        'bufferView': 1,
        'componentType': 5126,
        'count': vert_count,
        'type': 'VEC3',
      },
      {
        'bufferView': 2,
        'componentType': 5126,
        'count': vert_count,
        'type': 'VEC2',
      },
      {
        'bufferView': 3,
        'componentType': 5125,
        'count': index_count,
        'type': 'SCALAR',
      },
    ],
    'bufferViews': [
      {'buffer': 0, 'byteOffset': pos_off, 'byteLength': len(pos_bytes), 'target': 34962},
      {'buffer': 0, 'byteOffset': norm_off, 'byteLength': len(norm_bytes), 'target': 34962},
      {'buffer': 0, 'byteOffset': uv_off, 'byteLength': len(uv_bytes), 'target': 34962},
      {'buffer': 0, 'byteOffset': idx_off, 'byteLength': len(idx_bytes), 'target': 34963},
      {'buffer': 0, 'byteOffset': img_off, 'byteLength': len(img_bytes)},
    ],
    'buffers': [{'byteLength': bin_len}],
  }

  json_bytes = json.dumps(doc, separators=(',', ':')).encode('utf-8')
  pad = _align4(len(json_bytes)) - len(json_bytes)
  if pad:
    json_bytes += b' ' * pad

  total_len = 12 + 8 + len(json_bytes) + 8 + bin_len
  out = bytearray(total_len)
  struct.pack_into('<III', out, 0, 0x46546C67, 2, total_len)
  struct.pack_into('<II', out, 12, len(json_bytes), 0x4E4F534A)
  out[20 : 20 + len(json_bytes)] = json_bytes
  off = 20 + len(json_bytes)
  struct.pack_into('<II', out, off, bin_len, 0x004E4942)
  out[off + 8 : off + 8 + bin_len] = bin_buf
  return bytes(out)


def _decode_density_points(
  planes: np.ndarray,
  pts: np.ndarray,
  batch_size: int,
  on_batch: Callable[[int, int], None] | None = None,
) -> np.ndarray:
  total = pts.shape[0]
  dens = np.empty(total, dtype=np.float32)
  for start in range(0, total, batch_size):
    end = min(total, start + batch_size)
    feats = _sample_triplane_features(planes, pts[start:end])
    d, _ = _decode_batch(feats, need_color=False)
    dens[start:end] = d
    if on_batch:
      on_batch(end, total)
  return dens


def _smoothstep(e0: float, e1: float, val: np.ndarray) -> np.ndarray:
  t = np.clip((val - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
  return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _align_front_camera(
  positions: np.ndarray, proj_alpha: np.ndarray, cam_d: float = 1.9
) -> tuple[np.ndarray, np.ndarray]:
  u, v, _ = _align_front_params(positions, proj_alpha, cam_d)
  return u, v


def _project_front(
  positions: np.ndarray, params: tuple[float, float, float], cam_d: float = 1.9
) -> tuple[np.ndarray, np.ndarray]:
  sc, du, dv = params
  denom = np.maximum(0.25, cam_d - positions[:, 0])
  u_raw = positions[:, 1] / denom
  v_raw = -positions[:, 2] / denom
  return (u_raw * sc + du).astype(np.float32), (v_raw * sc + dv).astype(np.float32)


def _align_front_params(
  positions: np.ndarray, proj_alpha: np.ndarray, cam_d: float = 1.9
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
  denom = np.maximum(0.25, cam_d - positions[:, 0])
  u_raw = positions[:, 1] / denom
  v_raw = -positions[:, 2] / denom

  g = 128
  a_small = (
    np.asarray(
      Image.fromarray((np.clip(proj_alpha, 0, 1) * 255).astype(np.uint8), mode='L').resize(
        (g, g), Image.Resampling.BILINEAR
      ),
      dtype=np.float32,
    )
    / 255.0
  )
  target_mask = a_small >= 0.4
  focal0 = 0.5 / math.tan(math.radians(40.0) * 0.5)
  if not np.any(target_mask):
    return u_raw * focal0 + 0.5, v_raw * focal0 + 0.5

  stride = max(1, int(positions.shape[0] // 14000))
  u_sub = u_raw[::stride]
  v_sub = v_raw[::stride]

  def eval_iou(sc: float, du: float, dv: float) -> float:
    pu = np.round((u_sub * sc + du) * (g - 1)).astype(np.int32)
    pv = np.round((v_sub * sc + dv) * (g - 1)).astype(np.int32)
    ok = (pu >= 0) & (pu < g) & (pv >= 0) & (pv < g)
    mesh_mask = np.zeros((g, g), dtype=bool)
    mesh_mask[pv[ok], pu[ok]] = True
    p = np.pad(mesh_mask, 1, mode='constant', constant_values=False)
    mesh_mask = mesh_mask | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    inter = int(np.logical_and(mesh_mask, target_mask).sum())
    union = int(np.logical_or(mesh_mask, target_mask).sum())
    return float(inter) / max(1.0, float(union))

  best = (focal0, 0.5, 0.5)
  best_iou = eval_iou(*best)
  ay, ax = np.where(target_mask)
  a_cx = float(ax.min() + ax.max()) * 0.5 / (g - 1)
  a_cy = float(ay.min() + ay.max()) * 0.5 / (g - 1)
  a_span = float(max(ax.max() - ax.min(), ay.max() - ay.min())) / (g - 1)
  m_cx = float(u_raw.min() + u_raw.max()) * 0.5
  m_cy = float(v_raw.min() + v_raw.max()) * 0.5
  m_span = max(float(u_raw.max() - u_raw.min()), float(v_raw.max() - v_raw.min()), 1e-6)
  s0 = a_span / m_span
  cand = (s0, a_cx - m_cx * s0, a_cy - m_cy * s0)
  iou0 = eval_iou(*cand)
  if iou0 > best_iou:
    best_iou, best = iou0, cand

  for step_s, step_d in ((0.04, 0.015), (0.015, 0.006), (0.005, 0.002)):
    sc_b, du_b, dv_b = best
    for ds in (-2, -1, 0, 1, 2):
      sc = sc_b * (1.0 + ds * step_s)
      for ddu in (-2, -1, 0, 1, 2):
        for ddv in (-2, -1, 0, 1, 2):
          val = eval_iou(sc, du_b + ddu * step_d, dv_b + ddv * step_d)
          if val > best_iou:
            best_iou = val
            best = (sc, du_b + ddu * step_d, dv_b + ddv * step_d)

  sc, du, dv = best
  return (
    (u_raw * sc + du).astype(np.float32),
    (v_raw * sc + dv).astype(np.float32),
    (float(sc), float(du), float(dv)),
  )


HEAD_TARGET_RES = 512
HEAD_DEFORM_LAMBDA = 1.0
HEAD_DEFORM_MAX_MOVE = 0.05
HEAD_DEFORM_ITERS = 400


EAR_CHROMA_KEEP = 0.3


def _ear_zones(contour_uv: np.ndarray) -> list[tuple[float, float, float, float]]:
  """Ear ellipses (cx, cy, rx, ry) in projection UV, placed outward from the contour's widest points."""
  c = contour_uv[:33]
  fw = float(c[:, 0].max() - c[:, 0].min())
  if fw <= 1e-4:
    return []
  zones = []
  for idx, sgn in ((int(np.argmin(c[:, 0])), -1.0), (int(np.argmax(c[:, 0])), 1.0)):
    zones.append((
      float(c[idx, 0] + sgn * 0.06 * fw),
      float(c[idx, 1] - 0.10 * fw),
      0.10 * fw,
      0.17 * fw,
    ))
  return zones


def _ear_weight(u: np.ndarray, v: np.ndarray, zones: list[tuple[float, float, float, float]]) -> np.ndarray:
  w = np.zeros(u.shape, dtype=np.float32)
  for ex, ey, rx, ry in zones:
    d2 = ((u - ex) / rx) ** 2 + ((v - ey) / ry) ** 2
    w = np.maximum(w, np.clip((1.3 - d2) / 0.3, 0.0, 1.0).astype(np.float32))
  return w


def _temper_ear_chroma(
  proj_rgb: np.ndarray, contour_uv: np.ndarray, keep: float = EAR_CHROMA_KEEP
) -> np.ndarray:
  """
  Pull the chroma of photo pixels inside the ear zones toward luminance (lightness and
  shape are kept), so a red-lit ear reads as skin.
  """
  zones = _ear_zones(contour_uv)
  if not zones:
    return proj_rgb.copy()
  n = proj_rgb.shape[0]
  coords = (np.arange(n, dtype=np.float32) + 0.5) / n
  uu, vv = np.meshgrid(coords, coords)
  weight = _ear_weight(uu, vv, zones)[..., None]
  lum_w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
  lum = (proj_rgb @ lum_w)[..., None]
  tempered = lum + (proj_rgb - lum) * keep
  return np.clip(proj_rgb * (1.0 - weight) + tempered * weight, 0.0, 1.0).astype(np.float32)


def _smooth_head_deform(
  positions: np.ndarray,
  faces: np.ndarray,
  proj_alpha: np.ndarray,
  contour_uv: np.ndarray,
) -> np.ndarray:
  """
  Head outline to the photo. Head vertices that project outside the subject matte (or
  the landmark face contour) get a goal step toward the head axis that brings them
  inside; the goals are blended into one Laplacian-regularised displacement field, so
  neighbours move together and no streaks form. Limbs and body are untouched.
  """
  pos = positions.astype(np.float32).copy()
  _, _, params = _align_front_params(pos, proj_alpha)
  n = HEAD_TARGET_RES
  alpha_small = np.asarray(
    Image.fromarray((np.clip(proj_alpha, 0, 1) * 255).astype(np.uint8)).resize(
      (n, n), Image.Resampling.BILINEAR
    ),
    dtype=np.float32,
  ) / 255.0
  target = alpha_small >= 0.5
  contour = contour_uv[:33]
  poly = Image.new('L', (n, n), 0)
  ImageDraw.Draw(poly).polygon([(float(x) * n, float(y) * n) for x, y in contour], fill=255)
  target |= np.asarray(poly) > 0

  def inside(uu: np.ndarray, vv: np.ndarray) -> np.ndarray:
    px = np.clip(np.round(uu * (n - 1)).astype(np.int32), 0, n - 1)
    py = np.clip(np.round(vv * (n - 1)).astype(np.int32), 0, n - 1)
    return target[py, px]

  cu0, cu1 = float(contour[:, 0].min()), float(contour[:, 0].max())
  cv0, cv1 = float(contour[:, 1].min()), float(contour[:, 1].max())
  u, v = _project_front(pos, params)
  head_box = (
    (u >= cu0 - 0.10) & (u <= cu1 + 0.10)
    & (v >= cv0 - 0.18) & (v <= cv1 + 0.03)
    & (pos[:, 0] > -0.15)
  )
  in_target = inside(u, v)
  core = head_box & in_target
  if not np.any(core):
    return pos
  centre = pos[core][:, 1:3].mean(axis=0)
  outside_idx = np.where(head_box & ~in_target)[0]

  goal = np.zeros((pos.shape[0], 2), dtype=np.float32)
  weight = np.zeros(pos.shape[0], dtype=np.float32)
  if outside_idx.size:
    base = pos[outside_idx][:, 1:3]
    step_found = np.ones(outside_idx.size, dtype=np.float32)
    found = np.zeros(outside_idx.size, dtype=bool)
    for s_try in np.linspace(0.01, 1.0, 60):
      cand = pos[outside_idx].copy()
      cand[:, 1:3] = base + s_try * (centre[None, :] - base)
      uu, vv = _project_front(cand, params)
      ok = inside(uu, vv) & ~found
      step_found[ok] = s_try
      found |= ok
    goal[outside_idx] = step_found[:, None] * (centre[None, :] - base)
    weight[outside_idx] = 1.0

  f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
  adj_u = np.concatenate((f0, f1, f2, f1, f2, f0)).astype(np.int64)
  adj_v = np.concatenate((f1, f2, f0, f0, f1, f2)).astype(np.int64)
  count = pos.shape[0]
  deg = np.bincount(adj_u, minlength=count).astype(np.float32)
  denom = weight[:, None] + HEAD_DEFORM_LAMBDA * deg[:, None] + 1e-9
  d = np.zeros((count, 2), dtype=np.float32)
  for _ in range(HEAD_DEFORM_ITERS):
    acc = np.stack(
      [np.bincount(adj_u, weights=d[adj_v, k], minlength=count) for k in range(2)],
      axis=1,
    ).astype(np.float32)
    d = (weight[:, None] * goal + HEAD_DEFORM_LAMBDA * acc) / denom
  mag = np.linalg.norm(d, axis=1, keepdims=True)
  d = np.where(mag > HEAD_DEFORM_MAX_MOVE, d * HEAD_DEFORM_MAX_MOVE / np.maximum(mag, 1e-9), d)
  pos[:, 1:3] += d.astype(np.float32)
  return pos


def _rasterize_zbuf(
  u: np.ndarray, v: np.ndarray, depth: np.ndarray, faces: np.ndarray, res: int
) -> np.ndarray:
  zbuf = np.full((res, res), -1e9, dtype=np.float32)
  pu = u * (res - 1)
  pv = v * (res - 1)
  f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
  x0, y0, z0 = pu[f0], pv[f0], depth[f0]
  x1, y1, z1 = pu[f1], pv[f1], depth[f1]
  x2, y2, z2 = pu[f2], pv[f2], depth[f2]
  minx = np.maximum(0, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
  maxx = np.minimum(res - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
  miny = np.maximum(0, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
  maxy = np.minimum(res - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))
  fi = np.where((maxx >= minx) & (maxy >= miny))[0]
  for s in range(0, len(fi), 8000):
    sel = fi[s : s + 8000]
    bw = maxx[sel] - minx[sel] + 1
    bh = maxy[sel] - miny[sel] + 1
    cnt = bw * bh
    tot = int(cnt.sum())
    if tot == 0:
      continue
    tri_rep = np.repeat(np.arange(len(sel), dtype=np.int32), cnt)
    starts = np.cumsum(cnt) - cnt
    loc = np.arange(tot, dtype=np.int32) - np.repeat(starts, cnt)
    bw_r = np.repeat(bw, cnt)
    gx = np.repeat(minx[sel], cnt) + (loc % bw_r)
    gy = np.repeat(miny[sel], cnt) + (loc // bw_r)
    px = gx.astype(np.float32) + 0.5
    py = gy.astype(np.float32) + 0.5
    t = sel[tri_rep]
    denom = (x1[t] - x0[t]) * (y2[t] - y0[t]) - (y1[t] - y0[t]) * (x2[t] - x0[t])
    ok = np.abs(denom) > 1e-6
    if not np.any(ok):
      continue
    gx, gy, px, py, t, denom = gx[ok], gy[ok], px[ok], py[ok], t[ok], denom[ok]
    w0 = ((x1[t] - px) * (y2[t] - py) - (y1[t] - py) * (x2[t] - px)) / denom
    w1 = ((x2[t] - px) * (y0[t] - py) - (y2[t] - py) * (x0[t] - px)) / denom
    w2 = 1.0 - w0 - w1
    ins = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
    if not np.any(ins):
      continue
    zv = w0[ins] * z0[t[ins]] + w1[ins] * z1[t[ins]] + w2[ins] * z2[t[ins]]
    np.maximum.at(zbuf, (gy[ins], gx[ins]), zv)
  return zbuf


def _calibrate_tripo_colors(
  tripo_rgb: np.ndarray, photo_rgb: np.ndarray, weight: np.ndarray
) -> np.ndarray:
  sel = weight > 0.65
  if int(sel.sum()) < 200:
    return tripo_rgb.copy()
  src = tripo_rgb[sel]
  dst = photo_rgb[sel]
  out = tripo_rgb.copy()
  for c in range(3):
    s_lo, s_hi = np.percentile(src[:, c], [5, 95])
    d_lo, d_hi = np.percentile(dst[:, c], [5, 95])
    gain = float(np.clip((d_hi - d_lo) / max(0.08, s_hi - s_lo), 0.85, 1.50))
    gain = 1.0 + 0.80 * (gain - 1.0)
    shift = 0.80 * (d_lo - s_lo * gain)
    out[:, c] = np.clip(tripo_rgb[:, c] * gain + shift, 0.0, 1.0)
  luma_s = 0.299 * src[:, 0] + 0.587 * src[:, 1] + 0.114 * src[:, 2]
  luma_d = 0.299 * dst[:, 0] + 0.587 * dst[:, 1] + 0.114 * dst[:, 2]
  sat_s = float(np.mean(np.linalg.norm(src - luma_s[:, None], axis=1)))
  sat_d = float(np.mean(np.linalg.norm(dst - luma_d[:, None], axis=1)))
  sat_ratio = float(np.clip(sat_d / max(0.03, sat_s), 0.98, 1.35))
  sat_boost = 1.0 + 0.60 * (sat_ratio - 1.0)
  luma_o = (0.299 * out[:, 0] + 0.587 * out[:, 1] + 0.114 * out[:, 2])[:, None]
  return np.clip(luma_o + (out - luma_o) * sat_boost, 0.0, 1.0).astype(np.float32)


def _compute_crevice_ao(
  positions: np.ndarray, faces: np.ndarray, normals: np.ndarray
) -> np.ndarray:
  n = int(positions.shape[0])
  f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
  adj_u = np.concatenate((f0, f1, f2, f1, f2, f0))
  adj_v = np.concatenate((f1, f2, f0, f0, f1, f2))
  deg = np.bincount(adj_u, minlength=n).astype(np.float32)
  inv_deg = (1.0 / np.maximum(1.0, deg))[:, None]
  e_len = float(np.mean(np.linalg.norm(positions[f1] - positions[f0], axis=1)))

  def smooth_pos(p_in: np.ndarray, iters: int) -> np.ndarray:
    p = p_in.copy()
    for _ in range(iters):
      acc = np.zeros_like(p)
      np.add.at(acc, adj_u, p[adj_v])
      p = 0.5 * p + 0.5 * (acc * inv_deg)
    return p

  p_fine = smooth_pos(positions, 6)
  p_broad = smooth_pos(p_fine, 16)
  c_fine = ((p_fine - positions) * normals).sum(1) / max(1e-6, e_len)
  c_broad = ((p_broad - positions) * normals).sum(1) / max(1e-6, e_len * 2.0)
  cavity = 0.50 * c_fine + 0.50 * c_broad
  return np.clip(
    1.0 - np.maximum(0.0, cavity) * 0.45 + np.maximum(0.0, -cavity) * 0.05,
    0.72,
    1.04,
  ).astype(np.float32)


def _adjacency_mean(
  vals: np.ndarray, faces: np.ndarray, iters: int
) -> np.ndarray:
  """Iterated 1-ring neighbour average (uniform Laplacian relaxation) on per-vertex values."""
  n = int(vals.shape[0])
  f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
  adj_u = np.concatenate((f0, f1, f2, f1, f2, f0))
  adj_v = np.concatenate((f1, f2, f0, f0, f1, f2))
  deg = np.bincount(adj_u, minlength=n).astype(np.float32)
  inv_deg = (1.0 / np.maximum(1.0, deg))[:, None]
  out = vals.astype(np.float32).copy()
  for _ in range(iters):
    acc = np.zeros_like(out)
    np.add.at(acc, adj_u, out[adj_v])
    out = acc * inv_deg
  return out


# Back/side colours: harmonic extension of the front photo (chroma) over the mesh,
# with TripoSR luminance low-passed to remove hallucinated speckle.
SIDE_FILL_ITERS = 240
SIDE_LOWPASS_ITERS = 30
SIDE_DETAIL_WEIGHT = 0.2
SIDE_CHROMA_GAIN = 1.3


def _extend_front_colors(
  base_rgb: np.ndarray,
  photo_rgb: np.ndarray,
  known_w: np.ndarray,
  faces: np.ndarray,
) -> np.ndarray:
  """
  Extend the front photo colour onto back/side vertices. Front-visible vertices
  (known_w > 0.5) are clamped to the photo colour and the rest harmonically relax toward
  their neighbours; only the chroma of that fill is kept, and luminance comes from the
  low-passed TripoSR colour (plus a small detail residual). Result: the skirt, top and
  scooter keep their real hues around the body without TripoSR's speckle.
  """
  known = known_w > 0.5
  n = base_rgb.shape[0]
  if not np.any(known) or np.all(known):
    return base_rgb.copy()
  base_lp = _adjacency_mean(base_rgb, faces, SIDE_LOWPASS_ITERS)
  fill = np.where(known[:, None], photo_rgb, base_lp).astype(np.float32)
  f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
  adj_u = np.concatenate((f0, f1, f2, f1, f2, f0))
  adj_v = np.concatenate((f1, f2, f0, f0, f1, f2))
  deg = np.bincount(adj_u, minlength=n).astype(np.float32)
  inv_deg = (1.0 / np.maximum(1.0, deg))[:, None]
  unknown = ~known
  for _ in range(SIDE_FILL_ITERS):
    acc = np.zeros_like(fill)
    np.add.at(acc, adj_u, fill[adj_v])
    avg = acc * inv_deg
    fill[unknown] = avg[unknown]
  lum_w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
  lum_base = (base_lp @ lum_w)[:, None]
  lum_detail = ((base_rgb - base_lp) @ lum_w)[:, None]
  lum_fill = (fill @ lum_w)[:, None]
  chroma = (fill - lum_fill) * SIDE_CHROMA_GAIN
  out = lum_base + SIDE_DETAIL_WEIGHT * lum_detail + chroma
  return np.clip(out, 0.0, 1.0).astype(np.float32)


def _bake_textured_mesh(
  pos_native: np.ndarray,
  faces: np.ndarray,
  tripo_colors: np.ndarray,
  proj_rgb: np.ndarray,
  proj_alpha: np.ndarray,
  atlas_size: int = 1024,
  cam_d: float = 1.9,
  ear_zones: list[tuple[float, float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """
  Build Y-up normalized textured mesh with 10-chart depth-peeled 1024² UV atlas,
  front-to-back color calibration, and multi-scale crevice AO (matches browser meshPostProcess.ts).
  """
  normals_native = _compute_vertex_normals(pos_native, faces)
  u_front, v_front = _align_front_camera(pos_native, proj_alpha, cam_d)
  zbuf = _rasterize_zbuf(u_front, v_front, pos_native[:, 0], faces, 512)
  iu = np.clip(np.round(u_front * 511).astype(np.int32), 0, 511)
  iv = np.clip(np.round(v_front * 511).astype(np.int32), 0, 511)
  front_vis = np.clip(
    1.0 - np.maximum(0.0, (zbuf[iv, iu] - pos_native[:, 0]) - 0.0175) / 0.0525,
    0.0,
    1.0,
  ).astype(np.float32)

  h_p, w_p = proj_alpha.shape
  fx_v = np.clip(u_front * (w_p - 1), 0.0, w_p - 1)
  fy_v = np.clip(v_front * (h_p - 1), 0.0, h_p - 1)
  x0v, y0v = np.floor(fx_v).astype(np.int32), np.floor(fy_v).astype(np.int32)
  x1v, y1v = np.minimum(w_p - 1, x0v + 1), np.minimum(h_p - 1, y0v + 1)
  txv, tyv = (fx_v - x0v)[:, None], (fy_v - y0v)[:, None]
  photo_v = (
    proj_rgb[y0v, x0v] * (1.0 - txv) * (1.0 - tyv)
    + proj_rgb[y0v, x1v] * txv * (1.0 - tyv)
    + proj_rgb[y1v, x0v] * (1.0 - txv) * tyv
    + proj_rgb[y1v, x1v] * txv * tyv
  )
  alpha_v = (
    proj_alpha[y0v, x0v] * (1.0 - txv[:, 0]) * (1.0 - tyv[:, 0])
    + proj_alpha[y0v, x1v] * txv[:, 0] * (1.0 - tyv[:, 0])
    + proj_alpha[y1v, x0v] * (1.0 - txv[:, 0]) * tyv[:, 0]
    + proj_alpha[y1v, x1v] * txv[:, 0] * tyv[:, 0]
  )

  n_w = _smoothstep(0.15, 0.50, normals_native[:, 0])
  a_w = _smoothstep(0.45, 0.85, alpha_v)
  cal_w = n_w * front_vis * a_w
  cal_tripo = _calibrate_tripo_colors(tripo_colors, photo_v, cal_w)
  side_rgb = _extend_front_colors(cal_tripo, photo_v, cal_w, faces)
  side_mix = _smoothstep(0.05, 0.50, cal_w)[:, None]
  cal_tripo = (side_mix * cal_tripo + (1.0 - side_mix) * side_rgb).astype(np.float32)
  if ear_zones:
    ew = _ear_weight(u_front, v_front, ear_zones)[:, None]
    lum_v = (cal_tripo @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[:, None]
    cal_tripo = (
      cal_tripo * (1.0 - ew) + (lum_v + (cal_tripo - lum_v) * EAR_CHROMA_KEEP) * ew
    ).astype(np.float32)
  ao_vert = _compute_crevice_ao(pos_native, faces, normals_native)
  cal_tripo_ao = np.clip(
    cal_tripo * (1.0 - 0.85 * (1.0 - ao_vert))[:, None], 0.0, 1.0
  ).astype(np.float32)

  # Convert TripoSR (+X front, +Y right, +Z up) -> glTF Y-up (+X right, +Y up, +Z front)
  pos_yup = pos_native[:, [1, 2, 0]].astype(np.float32, copy=True)
  norm_yup = normals_native[:, [1, 2, 0]].astype(np.float32, copy=True)
  bmin, bmax = pos_yup.min(axis=0), pos_yup.max(axis=0)
  center = (bmin + bmax) * 0.5
  max_dim = float(max((bmax - bmin).max(), 1e-6))
  pos_yup = ((pos_yup - center) * (1.6 / max_dim)).astype(np.float32)

  f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
  fn = np.cross(pos_yup[f1] - pos_yup[f0], pos_yup[f2] - pos_yup[f0])
  fn /= np.maximum(1e-10, np.linalg.norm(fn, axis=1, keepdims=True))

  tri_vis_min = np.minimum(np.minimum(front_vis[f0], front_vis[f1]), front_vis[f2])
  area2_front = (u_front[f1] - u_front[f0]) * (v_front[f2] - v_front[f0]) - (
    v_front[f1] - v_front[f0]
  ) * (u_front[f2] - u_front[f0])
  is_front_hero = (fn[:, 2] > 0.12) & (tri_vis_min > 0.35) & (area2_front < -1e-7)

  base_dir = np.zeros(len(faces), dtype=np.int32)
  nx, ny, nz = fn[:, 0], fn[:, 1], fn[:, 2]
  ax, ay, az = np.abs(nx), np.abs(ny), np.abs(nz)
  non_hero = ~is_front_hero
  is_back = non_hero & (nz <= 0) & (az >= ax) & (az >= ay)
  rem = non_hero & (~is_back)
  base_dir[is_front_hero] = 0
  base_dir[is_back] = 1
  base_dir[rem & (ax >= ay) & (nx >= 0)] = 2
  base_dir[rem & (ax >= ay) & (nx < 0)] = 3
  base_dir[rem & (ax < ay) & (ny >= 0)] = 4
  base_dir[rem & (ax < ay) & (ny < 0)] = 5

  def dir_proj(d_id: int, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if d_id == 1:
      return -pts[:, 0], -pts[:, 1], -pts[:, 2]
    if d_id == 2:
      return -pts[:, 2], -pts[:, 1], pts[:, 0]
    if d_id == 3:
      return pts[:, 2], -pts[:, 1], -pts[:, 0]
    if d_id == 4:
      return pts[:, 0], pts[:, 2], pts[:, 1]
    return pts[:, 0], -pts[:, 2], -pts[:, 1]

  chart = np.zeros(len(faces), dtype=np.int32)
  chart[base_dir == 0] = 0
  chart[base_dir == 1] = 1
  dir_to_outer = {2: 2, 3: 4, 4: 6, 5: 8}
  for d_id in (2, 3, 4, 5):
    f_idx = np.where(base_dir == d_id)[0]
    if f_idx.size == 0:
      continue
    uc_all, vc_all, dc_all = dir_proj(d_id, pos_yup)
    sub_f = faces[f_idx]
    used = np.unique(sub_f)
    u0, u1 = float(uc_all[used].min()), float(uc_all[used].max())
    v0, v1 = float(vc_all[used].min()), float(vc_all[used].max())
    un = (uc_all - u0) / max(1e-6, u1 - u0)
    vn = (vc_all - v0) / max(1e-6, v1 - v0)
    zb = _rasterize_zbuf(un, vn, dc_all, sub_f, 128)
    cu = np.clip(
      np.round(((un[sub_f[:, 0]] + un[sub_f[:, 1]] + un[sub_f[:, 2]]) / 3.0) * 127).astype(np.int32),
      0,
      127,
    )
    cv = np.clip(
      np.round(((vn[sub_f[:, 0]] + vn[sub_f[:, 1]] + vn[sub_f[:, 2]]) / 3.0) * 127).astype(np.int32),
      0,
      127,
    )
    cd = (dc_all[sub_f[:, 0]] + dc_all[sub_f[:, 1]] + dc_all[sub_f[:, 2]]) / 3.0
    occluded = (zb[cv, cu] - cd) > 0.05
    outer_id = dir_to_outer[d_id]
    chart[f_idx[~occluded]] = outer_id
    chart[f_idx[occluded]] = outer_id + 1

  s = atlas_size / 1024.0
  rects = [
    (0, 0, round(640 * s), round(640 * s)),
    (round(640 * s), 0, atlas_size - round(640 * s), round(384 * s)),
    (round(640 * s), round(384 * s), round(192 * s), round(320 * s)),
    (round(832 * s), round(384 * s), atlas_size - round(832 * s), round(320 * s)),
    (round(640 * s), round(704 * s), round(192 * s), atlas_size - round(704 * s)),
    (round(832 * s), round(704 * s), atlas_size - round(832 * s), atlas_size - round(704 * s)),
    (0, round(640 * s), round(320 * s), round(192 * s)),
    (0, round(832 * s), round(320 * s), atlas_size - round(832 * s)),
    (round(320 * s), round(640 * s), round(320 * s), round(192 * s)),
    (round(320 * s), round(832 * s), round(320 * s), atlas_size - round(832 * s)),
  ]
  chart_to_dir = (0, 1, 2, 2, 3, 3, 4, 4, 5, 5)
  margin = max(3, round(6 * s))

  new_pos: list[np.ndarray] = []
  new_norm: list[np.ndarray] = []
  new_uv: list[np.ndarray] = []
  new_faces = np.empty_like(faces)
  vert_count_out = 0
  atlas = np.zeros((atlas_size, atlas_size, 3), dtype=np.float32)
  atlas_mask = np.zeros((atlas_size, atlas_size), dtype=bool)
  atlas_z = np.full((atlas_size, atlas_size), -1e9, dtype=np.float32)

  for c_id in range(10):
    f_idx = np.where(chart == c_id)[0]
    if f_idx.size == 0:
      continue
    sub_faces = faces[f_idx]
    used_v = np.unique(sub_faces)
    local_map = np.full(len(pos_yup), -1, dtype=np.int32)
    local_map[used_v] = np.arange(len(used_v), dtype=np.int32) + vert_count_out
    new_faces[f_idx] = local_map[sub_faces]

    pts = pos_yup[used_v]
    nrm = norm_yup[used_v]
    d_id = chart_to_dir[c_id]
    if d_id == 0:
      uc, vc, depth_c = u_front[used_v], v_front[used_v], pts[:, 2]
    else:
      uc, vc, depth_c = dir_proj(d_id, pts)

    rx, ry, rw, rh = rects[c_id]
    uw_avail, uh_avail = max(1, rw - 2 * margin), max(1, rh - 2 * margin)
    u0, u1 = float(uc.min()), float(uc.max())
    v0, v1 = float(vc.min()), float(vc.max())
    sc = min(uw_avail / max(1e-6, u1 - u0), uh_avail / max(1e-6, v1 - v0))
    ox = rx + margin + (uw_avail - (u1 - u0) * sc) * 0.5
    oy = ry + margin + (uh_avail - (v1 - v0) * sc) * 0.5
    px_u = ox + (uc - u0) * sc
    px_v = oy + (vc - v0) * sc

    uv_c = np.stack((px_u / atlas_size, px_v / atlas_size), axis=1).astype(np.float32)
    new_pos.append(pts)
    new_norm.append(nrm)
    new_uv.append(uv_c)

    lf = local_map[sub_faces] - vert_count_out
    a0, a1, a2 = lf[:, 0], lf[:, 1], lf[:, 2]
    x0, y0, d0 = px_u[a0], px_v[a0], depth_c[a0]
    x1, y1, d1 = px_u[a1], px_v[a1], depth_c[a1]
    x2, y2, d2 = px_u[a2], px_v[a2], depth_c[a2]

    minx = np.maximum(rx, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
    maxx = np.minimum(rx + rw - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
    miny = np.maximum(ry, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
    maxy = np.minimum(ry + rh - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))
    ti_all = np.where((maxx >= minx) & (maxy >= miny))[0]

    v_tripo = cal_tripo_ao[used_v]
    v_nz = nrm[:, 2]
    v_vis = front_vis[used_v]
    v_ao = ao_vert[used_v]

    for start in range(0, len(ti_all), 6000):
      sel = ti_all[start : start + 6000]
      bw = maxx[sel] - minx[sel] + 1
      bh = maxy[sel] - miny[sel] + 1
      cnt = bw * bh
      tot = int(cnt.sum())
      if tot == 0:
        continue
      tri_rep = np.repeat(np.arange(len(sel), dtype=np.int32), cnt)
      starts = np.cumsum(cnt) - cnt
      loc = np.arange(tot, dtype=np.int32) - np.repeat(starts, cnt)
      bw_r = np.repeat(bw, cnt)
      gx = np.repeat(minx[sel], cnt) + (loc % bw_r)
      gy = np.repeat(miny[sel], cnt) + (loc // bw_r)
      px = gx.astype(np.float32) + 0.5
      py = gy.astype(np.float32) + 0.5
      t = sel[tri_rep]
      denom = (x1[t] - x0[t]) * (y2[t] - y0[t]) - (y1[t] - y0[t]) * (x2[t] - x0[t])
      ok = np.abs(denom) > 1e-6
      if not np.any(ok):
        continue
      gx, gy, px, py, t, denom = gx[ok], gy[ok], px[ok], py[ok], t[ok], denom[ok]
      w0 = ((x1[t] - px) * (y2[t] - py) - (y1[t] - py) * (x2[t] - px)) / denom
      w1 = ((x2[t] - px) * (y0[t] - py) - (y2[t] - py) * (x0[t] - px)) / denom
      w2 = 1.0 - w0 - w1
      ins = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
      if not np.any(ins):
        continue
      gx, gy, w0, w1, w2, t = gx[ins], gy[ins], w0[ins], w1[ins], w2[ins], t[ins]
      w0c = np.clip(w0, 0.0, 1.0)
      w1c = np.clip(w1, 0.0, 1.0)
      w2c = np.clip(w2, 0.0, 1.0)
      ws = np.maximum(1e-6, w0c + w1c + w2c)
      w0c /= ws
      w1c /= ws
      w2c /= ws

      dv = w0c * d0[t] + w1c * d1[t] + w2c * d2[t]
      order = np.argsort(dv)
      gx, gy, dv = gx[order], gy[order], dv[order]
      w0c, w1c, w2c, t = w0c[order], w1c[order], w2c[order], t[order]
      closer = dv > atlas_z[gy, gx]
      if not np.any(closer):
        continue
      gx, gy, dv = gx[closer], gy[closer], dv[closer]
      w0c, w1c, w2c, t = w0c[closer], w1c[closer], w2c[closer], t[closer]
      i0, i1, i2 = a0[t], a1[t], a2[t]
      c_tripo = w0c[:, None] * v_tripo[i0] + w1c[:, None] * v_tripo[i1] + w2c[:, None] * v_tripo[i2]

      if c_id == 0:
        pu_f = w0c * uc[i0] + w1c * uc[i1] + w2c * uc[i2]
        pv_f = w0c * vc[i0] + w1c * vc[i1] + w2c * vc[i2]
        fx = np.clip(pu_f * (w_p - 1), 0.0, w_p - 1)
        fy = np.clip(pv_f * (h_p - 1), 0.0, h_p - 1)
        ix0, iy0 = np.floor(fx).astype(np.int32), np.floor(fy).astype(np.int32)
        ix1, iy1 = np.minimum(w_p - 1, ix0 + 1), np.minimum(h_p - 1, iy0 + 1)
        ftx, fty = (fx - ix0)[:, None], (fy - iy0)[:, None]
        c_photo = (
          proj_rgb[iy0, ix0] * (1.0 - ftx) * (1.0 - fty)
          + proj_rgb[iy0, ix1] * ftx * (1.0 - fty)
          + proj_rgb[iy1, ix0] * (1.0 - ftx) * fty
          + proj_rgb[iy1, ix1] * ftx * fty
        )
        a_p = (
          proj_alpha[iy0, ix0] * (1.0 - ftx[:, 0]) * (1.0 - fty[:, 0])
          + proj_alpha[iy0, ix1] * ftx[:, 0] * (1.0 - fty[:, 0])
          + proj_alpha[iy1, ix0] * (1.0 - ftx[:, 0]) * fty[:, 0]
          + proj_alpha[iy1, ix1] * ftx[:, 0] * fty[:, 0]
        )
        nz_p = w0c * v_nz[i0] + w1c * v_nz[i1] + w2c * v_nz[i2]
        vis_p = w0c * v_vis[i0] + w1c * v_vis[i1] + w2c * v_vis[i2]
        ao_p = w0c * v_ao[i0] + w1c * v_ao[i1] + w2c * v_ao[i2]
        c_photo_ao = np.clip(c_photo * (1.0 - 0.50 * (1.0 - ao_p))[:, None], 0.0, 1.0)
        nw_p = _smoothstep(0.15, 0.45, nz_p)
        aw_p = _smoothstep(0.40, 0.80, a_p)
        blend = (nw_p * vis_p * aw_p)[:, None]
        rgb_p = c_tripo * (1.0 - blend) + c_photo_ao * blend
      else:
        rgb_p = c_tripo

      atlas_z[gy, gx] = dv
      atlas[gy, gx] = rgb_p
      atlas_mask[gy, gx] = True

    vert_count_out += len(used_v)

  cur = atlas
  valid_m = atlas_mask
  for _ in range(6):
    p_rgb = np.pad(cur, ((1, 1), (1, 1), (0, 0)), mode='edge')
    p_val = np.pad(valid_m, ((1, 1), (1, 1)), mode='constant', constant_values=False)
    acc = np.zeros_like(cur)
    cnt = np.zeros(valid_m.shape, dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
      v_n = p_val[1 + dy : 1 + dy + atlas_size, 1 + dx : 1 + dx + atlas_size]
      c_n = p_rgb[1 + dy : 1 + dy + atlas_size, 1 + dx : 1 + dx + atlas_size]
      acc += c_n * v_n[..., None]
      cnt += v_n.astype(np.float32)
    fill = (~valid_m) & (cnt > 0)
    if not np.any(fill):
      break
    cur[fill] = acc[fill] / cnt[fill, None]
    valid_m = valid_m | fill

  return (
    np.concatenate(new_pos, axis=0).astype(np.float32),
    np.concatenate(new_norm, axis=0).astype(np.float32),
    np.concatenate(new_uv, axis=0).astype(np.float32),
    new_faces.astype(np.uint32),
    cur,
  )


def image_to_glb(
  image: Image.Image,
  *,
  resolution: int = 256,
  batch_size: int = 8192,
  on_progress: ProgressCb | None = None,
  proj_size: int = 2048,
  atlas_size: int = 2048,
) -> bytes:
  """Run TripoSR ONNX with RMBG matte, adaptive 3-stage densification, and UV texture baking."""
  resolution = int(max(48, min(256, resolution)))
  batch_size = int(max(256, min(16384, batch_size)))
  image = ImageOps.exif_transpose(image) or image

  _load_sessions(on_progress)
  assert _triplane_session is not None and _decoder_session is not None

  if on_progress:
    on_progress('prep', 74, 'Cutting out & framing subject on mid-grey…')
  try:
    face = detect_face_landmarks(image)
  except Exception:  # noqa: BLE001 - face model is optional; fall back to the plain outline
    face = None
  alpha = _estimate_matte(image)
  tensor, proj_rgb, proj_alpha, frame = prepare_tripo_bundle(
    image, alpha, max_proj_size=proj_size, return_frame=True
  )
  contour_uv = None
  ear_zones = None
  if face is not None:
    x0, y0, framed = frame
    contour_uv = (face.points - np.array([x0, y0], dtype=np.float32)) / float(framed)
    proj_rgb = _temper_ear_chroma(proj_rgb, contour_uv)
    ear_zones = _ear_zones(contour_uv)

  if on_progress:
    on_progress('encode', 78, 'Encoding triplane features…')
  in_name = _triplane_session.get_inputs()[0].name
  triplane_out = _triplane_session.run(None, {in_name: tensor})[0]
  planes = _split_triplane(triplane_out)

  if on_progress:
    on_progress('densify', 52, f'Probing volume ({resolution}³ adaptive)…')

  # Stage 1: coarse 32³ probe across [-R, R]³
  r1 = 32
  c1 = np.linspace(-RADIUS, RADIUS, r1, dtype=np.float32)
  z1, y1, x1 = np.meshgrid(c1, c1, c1, indexing='ij')
  pts1 = np.stack((x1.ravel(), y1.ravel(), z1.ravel()), axis=-1)
  v1 = _decode_density_points(planes, pts1, batch_size).reshape(r1, r1, r1)
  seed1 = v1 > 0.2
  if not np.any(seed1):
    raise RuntimeError(
      'Could not extract a surface — try a clearer subject photo with a simple background.'
    )
  act1 = _dilate_mask_3d(seed1, 1)

  # Stage 2: mid grid (96³) inside active coarse cells
  r2 = min(96, resolution)
  c2 = np.linspace(-RADIUS, RADIUS, r2, dtype=np.float32)
  map12 = np.round(np.arange(r2) * (r1 - 1) / max(1, r2 - 1)).astype(np.int32)
  mask2 = act1[map12[:, None, None], map12[None, :, None], map12[None, None, :]]
  z2, y2, x2 = np.where(mask2)
  pts2 = np.stack((c2[x2], c2[y2], c2[z2]), axis=-1)
  v2 = np.zeros((r2, r2, r2), dtype=np.float32)
  if pts2.shape[0] > 0:
    v2[z2, y2, x2] = _decode_density_points(
      planes,
      pts2,
      batch_size,
      (lambda done, tot: on_progress('densify', 56 + int(done / max(1, tot) * 6), f'Locating surface ({r2}³)…'))
      if on_progress
      else None,
    )

  if resolution <= r2:
    sub_vol = v2
    bnz, bny, bnx = v2.shape
    min_x = min_y = min_z = -RADIUS
    step_fine = (2.0 * RADIUS) / max(1, r2 - 1)
  else:
    inside2 = v2 > ISO
    near_in = _dilate_mask_3d(inside2, 2)
    near_out = _dilate_mask_3d(~inside2, 2)
    shell2 = _dilate_mask_3d(
      (near_in & near_out) | ((v2 > 0.5) & (v2 < 80.0)), 1
    )
    deep2 = inside2 & (~shell2)

    map23 = np.round(
      np.arange(resolution) * (r2 - 1) / max(1, resolution - 1)
    ).astype(np.int32)
    occ3 = (shell2 | deep2)[
      map23[:, None, None], map23[None, :, None], map23[None, None, :]
    ]
    oz, oy, ox = np.where(occ3)
    if oz.size == 0:
      raise RuntimeError(
        'Could not extract a surface — try a clearer subject photo with a simple background.'
      )

    min_gx = max(0, int(ox.min()) - 2)
    max_gx = min(resolution - 1, int(ox.max()) + 2)
    min_gy = max(0, int(oy.min()) - 2)
    max_gy = min(resolution - 1, int(oy.max()) + 2)
    min_gz = max(0, int(oz.min()) - 2)
    max_gz = min(resolution - 1, int(oz.max()) + 2)

    bnx = max_gx - min_gx + 1
    bny = max_gy - min_gy + 1
    bnz = max_gz - min_gz + 1
    step_fine = (2.0 * RADIUS) / max(1, resolution - 1)
    min_x = -RADIUS + min_gx * step_fine
    min_y = -RADIUS + min_gy * step_fine
    min_z = -RADIUS + min_gz * step_fine

    mz = map23[min_gz : max_gz + 1]
    my = map23[min_gy : max_gy + 1]
    mx = map23[min_gx : max_gx + 1]
    shell3 = shell2[mz[:, None, None], my[None, :, None], mx[None, None, :]]
    deep3 = deep2[mz[:, None, None], my[None, :, None], mx[None, None, :]]

    sub_vol = np.zeros((bnz, bny, bnx), dtype=np.float32)
    sub_vol[deep3] = ISO + 100.0
    fz, fy, fx = np.where(shell3)
    if fz.size > 0:
      f_pts = np.stack(
        (
          min_x + fx.astype(np.float32) * step_fine,
          min_y + fy.astype(np.float32) * step_fine,
          min_z + fz.astype(np.float32) * step_fine,
        ),
        axis=-1,
      )
      sub_vol[fz, fy, fx] = _decode_density_points(
        planes,
        f_pts,
        batch_size,
        (
          lambda done, tot: on_progress(
            'densify',
            min(82, 62 + int(done / max(1, tot) * 20)),
            f'Refining surface ({resolution}³)… {int(done / max(1, tot) * 100)}%',
          )
        )
        if on_progress
        else None,
      )

  if on_progress:
    on_progress('mesh', 84, 'Extracting & smoothing mesh…')
  sub_vol = smooth_volume_binomial(sub_vol)
  positions, faces = marching_cubes_box(
    sub_vol, bnx, bny, bnz, ISO, min_x, min_y, min_z, step_fine
  )
  if positions.shape[0] < 3 or faces.shape[0] < 1:
    raise RuntimeError(
      'Could not extract a surface — try a clearer subject photo with a simple background.'
    )

  positions, faces = keep_main_components(positions, faces, min_ratio=0.01)
  positions = taubin_smooth(positions, faces, iterations=6)
  positions = bilateral_normal_smooth(positions, faces, normal_iters=4, pos_iters=4, sigma_s=0.35)
  if contour_uv is not None:
    positions = _smooth_head_deform(positions, faces, proj_alpha, contour_uv)

  if on_progress:
    on_progress('color', 90, 'Colouring mesh vertices…')
  vert_count = positions.shape[0]
  colors = np.zeros((vert_count, 3), dtype=np.float32)
  for start in range(0, vert_count, batch_size):
    end = min(vert_count, start + batch_size)
    feats = _sample_triplane_features(planes, positions[start:end])
    _, color = _decode_batch(feats, need_color=True)
    assert color is not None
    colors[start:end] = color
    if on_progress:
      on_progress(
        'color',
        90 + int(end / max(1, vert_count) * 6),
        f'Colouring vertices… {int(end / max(1, vert_count) * 100)}%',
      )

  if on_progress:
    on_progress('color', 97, 'Baking 1024² UV texture & crevice shading…')
  pos_out, norm_out, uv_out, faces_out, atlas_srgb = _bake_textured_mesh(
    positions, faces, colors, proj_rgb, proj_alpha, atlas_size=atlas_size, ear_zones=ear_zones
  )
  glb = _encode_textured_glb(pos_out, norm_out, uv_out, faces_out, atlas_srgb, roughness=0.58)

  if on_progress:
    on_progress('done', 100, 'GLB ready')
  return glb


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
