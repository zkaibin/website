"""Marching cubes (same indexing / ISO convention as the browser Photo3D path)."""

from __future__ import annotations

import numpy as np

from .mc_tables import CUBE_VERTS, EDGE_INDEX, EDGE_TABLE, TRI_TABLE


def marching_cubes(
  volume: np.ndarray,
  resolution: int,
  iso: float = 25.0,
  min_bound: float = -0.87,
  max_bound: float = 0.87,
) -> tuple[np.ndarray, np.ndarray]:
  """
  volume: flat float32 length >= res³, indexed z*res² + y*res + x.
  Returns (positions Nx3 float32, indices Mx3 uint32).
  """
  res = int(resolution)
  res2 = res * res
  if volume.size < res * res2:
    raise ValueError('Density volume is smaller than resolution³.')

  scale = (max_bound - min_bound) / max(1, res - 1)
  positions: list[float] = []
  indices: list[int] = []
  vert_cache: dict[str, int] = {}
  grid = [0.0] * 8
  edge_verts: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(12)]

  def sample(x: int, y: int, z: int) -> float:
    return float(volume[z * res2 + y * res + x]) - iso

  def get_vert(key: str, p: list[float]) -> int:
    hit = vert_cache.get(key)
    if hit is not None:
      return hit
    idx = len(positions) // 3
    positions.extend(
      (
        min_bound + p[0] * scale,
        min_bound + p[1] * scale,
        min_bound + p[2] * scale,
      )
    )
    vert_cache[key] = idx
    return idx

  for z in range(res - 1):
    for y in range(res - 1):
      for x in range(res - 1):
        cube_index = 0
        for i in range(8):
          dx, dy, dz = CUBE_VERTS[i]
          s = sample(x + dx, y + dy, z + dz)
          grid[i] = s
          if s > 0:
            cube_index |= 1 << i
        edge_mask = EDGE_TABLE[cube_index]
        if edge_mask == 0:
          continue

        for i in range(12):
          if edge_mask & (1 << i):
            a, b = EDGE_INDEX[i]
            va = grid[a]
            vb = grid[b]
            ax, ay, az = CUBE_VERTS[a]
            bx, by, bz = CUBE_VERTS[b]
            t = 0.0 if va - vb == 0 else va / (va - vb)
            edge_verts[i] = [
              x + ax + t * (bx - ax),
              y + ay + t * (by - ay),
              z + az + t * (bz - az),
            ]

        tris = TRI_TABLE[cube_index]
        for i in range(0, len(tris) - 2, 3):
          e0, e1, e2 = tris[i], tris[i + 1], tris[i + 2]
          p0, p1, p2 = edge_verts[e0], edge_verts[e1], edge_verts[e2]
          k0 = f'{round(p0[0] * 1e4)},{round(p0[1] * 1e4)},{round(p0[2] * 1e4)}'
          k1 = f'{round(p1[0] * 1e4)},{round(p1[1] * 1e4)},{round(p1[2] * 1e4)}'
          k2 = f'{round(p2[0] * 1e4)},{round(p2[1] * 1e4)},{round(p2[2] * 1e4)}'
          indices.extend(
            (get_vert(k0, p0), get_vert(k1, p1), get_vert(k2, p2))
          )

  if not positions:
    return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

  pos = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
  idx = np.asarray(indices, dtype=np.uint32).reshape(-1, 3)
  return pos, idx
