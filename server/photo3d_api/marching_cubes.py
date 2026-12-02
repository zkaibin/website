"""Marching cubes + Taubin smoothing (matches the browser Photo3D path)."""

from __future__ import annotations

import numpy as np

from .mc_tables import CUBE_VERTS, EDGE_INDEX, EDGE_TABLE, TRI_TABLE


def marching_cubes_box(
  volume: np.ndarray,
  nx: int,
  ny: int,
  nz: int,
  iso: float = 25.0,
  min_x: float = -0.87,
  min_y: float = -0.87,
  min_z: float = -0.87,
  step_x: float = 0.01,
  step_y: float | None = None,
  step_z: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """
  Extract a triangle mesh from a 3D density box (nx * ny * nz), indexed
  z * (nx * ny) + y * nx + x (x fastest).
  Corners with (value - iso) > 0 are inside; emitted triangles wind outward.
  """
  nx, ny, nz = int(nx), int(ny), int(nz)
  sy = step_x if step_y is None else step_y
  sz = step_x if step_z is None else step_z
  vol = np.asarray(volume, dtype=np.float32).reshape(nz, ny, nx)

  # Pre-filter active cubes via NumPy so empty air costs ~0 Python iterations.
  inside = vol > iso
  c000 = inside[:-1, :-1, :-1]
  c100 = inside[:-1, :-1, 1:]
  c110 = inside[:-1, 1:, 1:]
  c010 = inside[:-1, 1:, :-1]
  c001 = inside[1:, :-1, :-1]
  c101 = inside[1:, :-1, 1:]
  c111 = inside[1:, 1:, 1:]
  c011 = inside[1:, 1:, :-1]
  cube_indices = (
    c000.astype(np.uint8)
    | (c100.astype(np.uint8) << 1)
    | (c110.astype(np.uint8) << 2)
    | (c010.astype(np.uint8) << 3)
    | (c001.astype(np.uint8) << 4)
    | (c101.astype(np.uint8) << 5)
    | (c111.astype(np.uint8) << 6)
    | (c011.astype(np.uint8) << 7)
  )
  az, ay, ax = np.where((cube_indices != 0) & (cube_indices != 255))
  if az.size == 0:
    return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

  positions: list[float] = []
  indices: list[int] = []
  vert_cache: dict[str, int] = {}
  grid = [0.0] * 8
  edge_verts: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(12)]

  def get_vert(key: str, p: list[float]) -> int:
    hit = vert_cache.get(key)
    if hit is not None:
      return hit
    idx = len(positions) // 3
    positions.extend(
      (
        min_x + p[0] * step_x,
        min_y + p[1] * sy,
        min_z + p[2] * sz,
      )
    )
    vert_cache[key] = idx
    return idx

  for zi, yi, xi in zip(az.tolist(), ay.tolist(), ax.tolist()):
    cube_index = int(cube_indices[zi, yi, xi])
    edge_mask = EDGE_TABLE[cube_index]
    if edge_mask == 0:
      continue

    grid[0] = float(vol[zi, yi, xi]) - iso
    grid[1] = float(vol[zi, yi, xi + 1]) - iso
    grid[2] = float(vol[zi, yi + 1, xi + 1]) - iso
    grid[3] = float(vol[zi, yi + 1, xi]) - iso
    grid[4] = float(vol[zi + 1, yi, xi]) - iso
    grid[5] = float(vol[zi + 1, yi, xi + 1]) - iso
    grid[6] = float(vol[zi + 1, yi + 1, xi + 1]) - iso
    grid[7] = float(vol[zi + 1, yi + 1, xi]) - iso

    for i in range(12):
      if edge_mask & (1 << i):
        a, b = EDGE_INDEX[i]
        va = grid[a]
        vb = grid[b]
        ax0, ay0, az0 = CUBE_VERTS[a]
        bx0, by0, bz0 = CUBE_VERTS[b]
        t = 0.0 if va - vb == 0 else va / (va - vb)
        edge_verts[i] = [
          xi + ax0 + t * (bx0 - ax0),
          yi + ay0 + t * (by0 - ay0),
          zi + az0 + t * (bz0 - az0),
        ]

    tris = TRI_TABLE[cube_index]
    for i in range(0, len(tris) - 2, 3):
      e0, e1, e2 = tris[i], tris[i + 1], tris[i + 2]
      p0, p1, p2 = edge_verts[e0], edge_verts[e1], edge_verts[e2]
      k0 = f'{round(p0[0] * 1e4)},{round(p0[1] * 1e4)},{round(p0[2] * 1e4)}'
      k1 = f'{round(p1[0] * 1e4)},{round(p1[1] * 1e4)},{round(p1[2] * 1e4)}'
      k2 = f'{round(p2[0] * 1e4)},{round(p2[1] * 1e4)},{round(p2[2] * 1e4)}'
      # Reverse TRI_TABLE winding because cube_index marks inside (value > iso),
      # so swapping (1, 2) yields outward-facing CCW triangles.
      indices.extend(
        (get_vert(k0, p0), get_vert(k2, p2), get_vert(k1, p1))
      )

  if not positions:
    return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

  pos = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
  idx = np.asarray(indices, dtype=np.uint32).reshape(-1, 3)
  return pos, idx


def marching_cubes(
  volume: np.ndarray,
  resolution: int,
  iso: float = 25.0,
  min_bound: float = -0.87,
  max_bound: float = 0.87,
) -> tuple[np.ndarray, np.ndarray]:
  """
  volume: flat float32 length >= res³, indexed z*res² + y*res + x.
  Returns (positions Nx3 float32, indices Mx3 uint32) with outward winding.
  """
  res = int(resolution)
  if volume.size < res * res * res:
    raise ValueError('Density volume is smaller than resolution³.')
  step = (max_bound - min_bound) / max(1, res - 1)
  return marching_cubes_box(
    volume[: res * res * res],
    res,
    res,
    res,
    iso,
    min_bound,
    min_bound,
    min_bound,
    step,
  )


def taubin_smooth(
  positions: np.ndarray,
  faces: np.ndarray,
  iterations: int = 4,
  lam: float = 0.5,
  mu: float = -0.53,
) -> np.ndarray:
  """
  Non-shrinking Taubin smoothing (alternating positive lambda and negative mu
  Laplacian steps) matching the browser Photo3D path.
  """
  pos = np.asarray(positions, dtype=np.float32).copy()
  if pos.shape[0] < 3 or faces.shape[0] < 1 or iterations <= 0:
    return pos

  n = pos.shape[0]
  f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
  adj_u = np.concatenate((f0, f1, f2, f1, f2, f0))
  adj_v = np.concatenate((f1, f2, f0, f0, f1, f2))
  deg = np.bincount(adj_u, minlength=n).astype(np.float32)
  valid = deg > 0
  inv_deg = np.zeros((n, 1), dtype=np.float32)
  inv_deg[valid, 0] = 1.0 / deg[valid]

  for _ in range(iterations):
    for weight in (lam, mu):
      accum = np.zeros_like(pos)
      np.add.at(accum, adj_u, pos[adj_v])
      avg = accum * inv_deg
      pos[valid] += weight * (avg[valid] - pos[valid])

  return pos
