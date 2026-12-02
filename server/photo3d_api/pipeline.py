"""
Image → vertex-coloured mesh → GLB using the same TripoSR ONNX weights
as the browser Photo3D path (cgb/triposr-onnx-webgpu).

Runs on Mac Mini via onnxruntime (CoreML EP when available) or CPU.
"""

from __future__ import annotations

import json
import os
import struct
import threading
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
from PIL import Image

from .marching_cubes import marching_cubes_box, taubin_smooth
from .preprocess import prepare_tripo_bundle

HF = 'https://huggingface.co'
MODEL_ID = 'cgb/triposr-onnx-webgpu'
TRIPLANE_FILE = 'triplane_q8.onnx'
TRIPLANE_DATA = 'triplane_q8.onnx.data'
DECODER_FILE = 'decoder.onnx'
MATTE_REPO = 'studioludens/birefnet-lite-512'
MATTE_REMOTE = 'onnx/model_fp16.onnx'
MATTE_FILE = 'birefnet_fp16.onnx'
MATTE_SIZE = 512
MATTE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
MATTE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
APPROX_MB = 485
RADIUS = 0.87
ISO = 15.0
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
  arr = (np.asarray(sq, dtype=np.float32) / 255.0 - MATTE_MEAN) / MATTE_STD
  x = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
  inp = _matte_session.get_inputs()[0]
  if 'float16' in inp.type:
    x = x.astype(np.float16)
  raw = np.asarray(_matte_session.run(None, {inp.name: x})[0], dtype=np.float32).squeeze()
  return (1.0 / (1.0 + np.exp(-np.clip(raw, -50.0, 50.0)))).astype(np.float32)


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


def _project_front_colors(
  positions: np.ndarray,
  faces: np.ndarray,
  inferred_colors: np.ndarray,
  proj_rgb: np.ndarray,
  proj_alpha: np.ndarray,
  cam_d: float = 1.9,
) -> np.ndarray:
  """
  Project front reference photo colors onto camera-facing, front-visible vertices
  in native TripoSR coordinates (+X front, +Y right, +Z up), blending smoothly into
  inferred colors on sides and back. Matches browser tripoSR.ts.
  """
  h, w = proj_alpha.shape
  normals = _compute_vertex_normals(positions, faces)
  denom = np.maximum(0.25, cam_d - positions[:, 0])
  u_raw = positions[:, 1] / denom
  v_raw = -positions[:, 2] / denom

  ay, ax = np.where(proj_alpha >= 0.35)
  if ax.size > 0 and float(u_raw.max() - u_raw.min()) > 1e-6 and float(v_raw.max() - v_raw.min()) > 1e-6:
    a_u0, a_u1 = ax.min() / max(1, w - 1), ax.max() / max(1, w - 1)
    a_v0, a_v1 = ay.min() / max(1, h - 1), ay.max() / max(1, h - 1)
    u = a_u0 + (u_raw - u_raw.min()) / (u_raw.max() - u_raw.min()) * (a_u1 - a_u0)
    v = a_v0 + (v_raw - v_raw.min()) / (v_raw.max() - v_raw.min()) * (a_v1 - a_v0)
  else:
    focal = 0.5 / np.tan(np.deg2rad(40.0) * 0.5)
    u = 0.5 + u_raw * focal
    v = 0.5 + v_raw * focal

  z_res = 256
  zbuf = np.full((z_res, z_res), -1e9, dtype=np.float32)
  pu = np.clip(u * (z_res - 1), 0.0, z_res - 1)
  pv = np.clip(v * (z_res - 1), 0.0, z_res - 1)
  iu = np.round(pu).astype(np.int32)
  iv = np.round(pv).astype(np.int32)
  np.maximum.at(zbuf, (iv, iu), positions[:, 0])
  f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
  for w0, w1, w2 in ((1 / 3, 1 / 3, 1 / 3), (0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)):
    mu = np.round(w0 * pu[f0] + w1 * pu[f1] + w2 * pu[f2]).astype(np.int32)
    mv = np.round(w0 * pv[f0] + w1 * pv[f1] + w2 * pv[f2]).astype(np.int32)
    mx = w0 * positions[f0, 0] + w1 * positions[f1, 0] + w2 * positions[f2, 0]
    np.maximum.at(zbuf, (mv, mu), mx)

  eps = 0.045
  front_x = zbuf[iv, iu]
  visible = np.clip(
    1.0 - np.maximum(0.0, (front_x - positions[:, 0]) - eps * 0.5) / (eps * 1.5),
    0.0,
    1.0,
  ).astype(np.float32)

  fx = np.clip(u * (w - 1), 0.0, w - 1)
  fy = np.clip(v * (h - 1), 0.0, h - 1)
  x0 = np.floor(fx).astype(np.int32)
  y0 = np.floor(fy).astype(np.int32)
  x1 = np.minimum(w - 1, x0 + 1)
  y1 = np.minimum(h - 1, y0 + 1)
  tx = (fx - x0)[:, None].astype(np.float32)
  ty = (fy - y0)[:, None].astype(np.float32)

  sampled_rgb = (
    proj_rgb[y0, x0] * (1.0 - tx) * (1.0 - ty)
    + proj_rgb[y0, x1] * tx * (1.0 - ty)
    + proj_rgb[y1, x0] * (1.0 - tx) * ty
    + proj_rgb[y1, x1] * tx * ty
  )
  tx1, ty1 = tx[:, 0], ty[:, 0]
  sampled_a = (
    proj_alpha[y0, x0] * (1.0 - tx1) * (1.0 - ty1)
    + proj_alpha[y0, x1] * tx1 * (1.0 - ty1)
    + proj_alpha[y1, x0] * (1.0 - tx1) * ty1
    + proj_alpha[y1, x1] * tx1 * ty1
  )

  n_weight = _smoothstep(0.10, 0.45, normals[:, 0])
  a_weight = _smoothstep(0.45, 0.85, sampled_a)
  blend = (n_weight * visible * a_weight)[:, None]
  return (inferred_colors * (1.0 - blend) + sampled_rgb * blend).astype(np.float32)


def image_to_glb(
  image: Image.Image,
  *,
  resolution: int = 256,
  batch_size: int = 8192,
  on_progress: ProgressCb | None = None,
) -> bytes:
  """Run TripoSR ONNX with BiRefNet matte, adaptive 3-stage densification, and front color projection."""
  resolution = int(max(48, min(256, resolution)))
  batch_size = int(max(256, min(16384, batch_size)))

  _load_sessions(on_progress)
  assert _triplane_session is not None and _decoder_session is not None

  if on_progress:
    on_progress('prep', 74, 'Cutting out & framing subject on mid-grey…')
  alpha = _estimate_matte(image)
  tensor, proj_rgb, proj_alpha = prepare_tripo_bundle(image, alpha)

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

    min_gx = max(0, int(ox.min()) - 1)
    max_gx = min(resolution - 1, int(ox.max()) + 1)
    min_gy = max(0, int(oy.min()) - 1)
    max_gy = min(resolution - 1, int(oy.max()) + 1)
    min_gz = max(0, int(oz.min()) - 1)
    max_gz = min(resolution - 1, int(oz.max()) + 1)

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
  positions, faces = marching_cubes_box(
    sub_vol, bnx, bny, bnz, ISO, min_x, min_y, min_z, step_fine
  )
  if positions.shape[0] < 3 or faces.shape[0] < 1:
    raise RuntimeError(
      'Could not extract a surface — try a clearer subject photo with a simple background.'
    )

  # Light non-shrinking Taubin smooth suppresses stair-stepping while keeping sharp spikes/tails.
  positions = taubin_smooth(positions, faces, iterations=2)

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
        90 + int(end / max(1, vert_count) * 8),
        f'Colouring vertices… {int(end / max(1, vert_count) * 100)}%',
      )

  colors = _project_front_colors(positions, faces, colors, proj_rgb, proj_alpha)

  # Convert TripoSR (+X front, +Y right, +Z up) -> glTF / Three.js Y-up (+Z front)
  # via cyclic proper rotation (x, y, z) -> (y, z, x) (det = +1, preserves winding),
  # then center and normalize max dimension to ~1.6 units (matching browser viewer).
  positions = positions[:, [1, 2, 0]].astype(np.float32, copy=True)
  bmin = positions.min(axis=0)
  bmax = positions.max(axis=0)
  center = (bmin + bmax) * 0.5
  max_dim = float(max((bmax - bmin).max(), 1e-6))
  positions = ((positions - center) * (1.6 / max_dim)).astype(np.float32)

  colors_linear = _srgb_to_linear(colors)
  glb = _encode_glb(positions, colors_linear, faces)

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
