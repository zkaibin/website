import * as THREE from 'three'
import type { PackedSplats } from '@sparkjsdev/spark'

/**
 * Deterministic PRNG (Mulberry32) so the procedural sample 3DGS virtual room
 * looks identical across runs and tests.
 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/**
 * Populate a Spark `PackedSplats` instance with a navigable ~16,000-splat
 * architectural courtyard gallery (floor tiles, colonnade pillars, skylight
 * beams, central glowing sculpture, and floating lanterns) so users can test
 * first-person WASD / touch / teleport 3DGS navigation instantly with zero
 * upload.
 */
export function populateSampleSplatSpace(splats: PackedSplats): number {
  const rand = mulberry32(20261203)
  const center = new THREE.Vector3()
  const scales = new THREE.Vector3()
  const quat = new THREE.Quaternion()
  const color = new THREE.Color()
  let count = 0

  const add = (
    x: number,
    y: number,
    z: number,
    sx: number,
    sy: number,
    sz: number,
    r: number,
    g: number,
    b: number,
    opacity = 0.92,
  ) => {
    center.set(x, y, z)
    scales.set(sx * 0.72, sy * 0.72, sz * 0.72)
    quat.identity()
    color.setRGB(
      Math.max(0, Math.min(1, r)),
      Math.max(0, Math.min(1, g)),
      Math.max(0, Math.min(1, b)),
    )
    splats.pushSplat(center, scales, quat, opacity, color)
    count++
  }

  // 1. Stone floor courtyard (12m × 12m at y = 0)
  for (let gx = -5.5; gx <= 5.5; gx += 0.22) {
    for (let gz = -5.5; gz <= 5.5; gz += 0.22) {
      const tile = ((Math.floor(gx + 6) + Math.floor(gz + 6)) & 1) === 0
      const radial = Math.hypot(gx, gz)
      const glow = Math.max(0, 1 - radial / 4.2) * 0.14
      const jitter = (rand() - 0.5) * 0.03
      const base = tile ? 0.14 : 0.19
      add(
        gx + (rand() - 0.5) * 0.04,
        (rand() - 0.5) * 0.015,
        gz + (rand() - 0.5) * 0.04,
        0.13,
        0.02,
        0.13,
        base + jitter + glow * 0.25,
        base + 0.04 + jitter + glow * 0.95,
        base + 0.08 + jitter + glow * 0.75,
        0.95,
      )
    }
  }

  // 2. Perimeter gallery walls with warm architectural wash
  const wallHalf = 5.6
  const wallHeight = 3.8
  const pushWallPanel = (
    along: number,
    h: number,
    side: 'N' | 'S' | 'E' | 'W',
  ) => {
    const t = h / wallHeight
    const warmth = 0.12 * Math.sin(along * 0.7) + 0.12
    const r = 0.12 + warmth * 0.45 + (1 - t) * 0.06
    const g = 0.18 + warmth * 0.35 + t * 0.08
    const b = 0.25 + t * 0.14
    const n = (rand() - 0.5) * 0.03
    if (side === 'N') {
      add(along, h, -wallHalf, 0.16, 0.14, 0.03, r + n, g + n, b + n, 0.9)
    } else if (side === 'S') {
      add(along, h, wallHalf, 0.16, 0.14, 0.03, r + n, g + n, b + n, 0.9)
    } else if (side === 'E') {
      add(wallHalf, h, along, 0.03, 0.14, 0.16, r + n, g + n, b + n, 0.9)
    } else {
      add(-wallHalf, h, along, 0.03, 0.14, 0.16, r + n, g + n, b + n, 0.9)
    }
  }

  for (let a = -5.4; a <= 5.4; a += 0.26) {
    for (let h = 0.15; h <= wallHeight; h += 0.24) {
      // Leave an open archway on the south wall and windows on east/west
      if (Math.abs(a) > 1.4 || h > 2.6) pushWallPanel(a, h, 'S')
      pushWallPanel(a, h, 'N')
      if (h < 1.0 || h > 2.8 || Math.abs(a % 2.4) < 0.9) {
        pushWallPanel(a, h, 'E')
        pushWallPanel(a, h, 'W')
      }
    }
  }

  // 3. Eight colonnade pillars around the courtyard
  const pillarRadius = 3.55
  for (let p = 0; p < 8; p++) {
    const angle = (p / 8) * Math.PI * 2 + Math.PI / 8
    const px = Math.cos(angle) * pillarRadius
    const pz = Math.sin(angle) * pillarRadius
    for (let y = 0.08; y <= 3.7; y += 0.12) {
      const cap = y < 0.28 || y > 3.45 ? 0.34 : 0.24
      for (let s = 0; s < 10; s++) {
        const theta = (s / 10) * Math.PI * 2 + y * 0.3
        const shade = 0.65 + 0.2 * Math.cos(theta - angle)
        add(
          px + Math.cos(theta) * cap,
          y,
          pz + Math.sin(theta) * cap,
          0.075,
          0.085,
          0.075,
          0.74 * shade,
          0.8 * shade,
          0.86 * shade,
          0.95,
        )
      }
    }
  }

  // 4. Central luminous torus-knot / ribbon sculpture on a plinth
  for (let y = 0.05; y <= 0.72; y += 0.07) {
    const rad = y < 0.16 ? 0.82 : 0.64
    for (let s = 0; s < 22; s++) {
      const theta = (s / 22) * Math.PI * 2
      add(
        Math.cos(theta) * rad,
        y,
        Math.sin(theta) * rad,
        0.065,
        0.05,
        0.065,
        0.22,
        0.28,
        0.34,
        0.96,
      )
    }
  }

  const knotSteps = 720
  for (let i = 0; i < knotSteps; i++) {
    const u = (i / knotSteps) * Math.PI * 2
    const p = 2
    const q = 3
    const rTube = 0.58 + 0.22 * Math.cos(q * u)
    const kx = rTube * Math.cos(p * u)
    const kz = rTube * Math.sin(p * u)
    const ky = 1.65 + 0.36 * Math.sin(q * u)
    const blend = 0.5 + 0.5 * Math.sin(u * 2)
    add(
      kx,
      ky,
      kz,
      0.065,
      0.065,
      0.065,
      0.24 + blend * 0.76,
      0.95 - blend * 0.23,
      0.75 - blend * 0.33,
      0.92,
    )
  }

  // 5. Four gallery art frames along the north and side walls
  const frames: Array<{
    x: number
    z: number
    axis: 'x' | 'z'
    hueA: [number, number, number]
    hueB: [number, number, number]
  }> = [
    {
      x: -2.4,
      z: -5.45,
      axis: 'x',
      hueA: [0.24, 1.0, 0.75],
      hueB: [0.1, 0.45, 0.85],
    },
    {
      x: 2.4,
      z: -5.45,
      axis: 'x',
      hueA: [1.0, 0.72, 0.42],
      hueB: [0.88, 0.3, 0.48],
    },
    {
      x: -5.45,
      z: 0,
      axis: 'z',
      hueA: [0.4, 0.85, 1.0],
      hueB: [0.55, 0.35, 0.95],
    },
    {
      x: 5.45,
      z: 0,
      axis: 'z',
      hueA: [0.95, 0.82, 0.35],
      hueB: [0.25, 0.9, 0.65],
    },
  ]

  for (const f of frames) {
    for (let u = -0.9; u <= 0.9; u += 0.11) {
      for (let v = 1.1; v <= 2.55; v += 0.11) {
        const isBorder =
          Math.abs(u) > 0.8 || v < 1.2 || v > 2.45
        const wave = 0.5 + 0.5 * Math.sin(u * 3.1 + v * 2.4)
        const r = isBorder
          ? 0.92
          : f.hueA[0] * wave + f.hueB[0] * (1 - wave)
        const g = isBorder
          ? 0.86
          : f.hueA[1] * wave + f.hueB[1] * (1 - wave)
        const b = isBorder
          ? 0.72
          : f.hueA[2] * wave + f.hueB[2] * (1 - wave)
        const px = f.axis === 'x' ? f.x + u : f.x
        const pz = f.axis === 'z' ? f.z + u : f.z
        add(px, v, pz, 0.06, 0.06, 0.03, r, g, b, 0.96)
      }
    }
  }

  // 6. Floating skylight canopy + warm ambient lanterns
  for (let i = 0; i < 420; i++) {
    const angle = rand() * Math.PI * 2
    const rad = 0.4 + Math.sqrt(rand()) * 4.8
    const y = 3.85 + (rand() - 0.5) * 0.35
    const warm = rand() > 0.45
    add(
      Math.cos(angle) * rad,
      y,
      Math.sin(angle) * rad,
      0.16,
      0.04,
      0.16,
      warm ? 1.0 : 0.3,
      warm ? 0.76 : 0.95,
      warm ? 0.45 : 0.85,
      0.42,
    )
  }

  return count
}
