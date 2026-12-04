/**
 * Face-anchored head outline: pulls head vertices that project outside the subject matte
 * (or the landmark face contour) toward the head axis, blended through one Laplacian-
 * regularised displacement field so neighbours move together. Mirrors
 * server/photo3d_api/pipeline.py::_smooth_head_deform.
 */

import {
  alignFrontCamera,
  EAR_CHROMA_KEEP,
  earWeight,
  earZonesFor,
  type FrontCameraParams,
} from './meshPostProcess'

export interface HeadDeformInput {
  /** First 33 landmark contour points, interleaved (u, v) in projection UV space */
  contourUv: Float32Array
  /** Projection alpha [projSize²] in 0..255 */
  projAlpha: Uint8Array
  projSize: number
}

const TARGET_RES = 512
const LAMBDA = 1.0
const MAX_MOVE = 0.05
const ITERS = 400
const CAM_DIST = 1.9

/** Triangle-filter (bilinear antialias) downscale of the projection alpha to TARGET_RES². */
function downsampleAlphaTent(alpha: Uint8Array, size: number, n: number): Float32Array {
  const scale = size / n
  const radius = scale
  const taps: Array<{ idx: number[]; w: number[] }> = []
  for (let o = 0; o < n; o++) {
    const centre = (o + 0.5) * scale
    const lo = Math.max(0, Math.floor(centre - radius))
    const hi = Math.min(size - 1, Math.ceil(centre + radius))
    const idx: number[] = []
    const w: number[] = []
    let sum = 0
    for (let i = lo; i <= hi; i++) {
      const d = Math.abs(i + 0.5 - centre) / radius
      const wi = Math.max(0, 1 - d)
      if (wi > 0) {
        idx.push(i)
        w.push(wi)
        sum += wi
      }
    }
    for (let k = 0; k < w.length; k++) w[k] = w[k]! / sum
    taps.push({ idx, w })
  }
  const tmp = new Float32Array(size * n)
  for (let y = 0; y < size; y++) {
    for (let ox = 0; ox < n; ox++) {
      const t = taps[ox]!
      let acc = 0
      for (let k = 0; k < t.idx.length; k++) acc += alpha[y * size + t.idx[k]!]! * t.w[k]!
      tmp[y * n + ox] = acc
    }
  }
  const out = new Float32Array(n * n)
  for (let oy = 0; oy < n; oy++) {
    const t = taps[oy]!
    for (let x = 0; x < n; x++) {
      let acc = 0
      for (let k = 0; k < t.idx.length; k++) acc += tmp[t.idx[k]! * n + x]! * t.w[k]!
      out[oy * n + x] = acc / 255
    }
  }
  return out
}

/**
 * Deform head vertices (in place) so their front projection follows the subject matte
 * and the landmark face contour. contourUv holds the first 33 landmark points as
 * interleaved (u, v) in projection UV space.
 */
export function smoothHeadDeform(
  positions: Float32Array,
  indices: Uint32Array,
  projAlpha: Uint8Array,
  projSize: number,
  contourUv: Float32Array,
): void {
  const vertCount = positions.length / 3
  if (vertCount < 3 || indices.length < 3) return
  const { params } = alignFrontCamera(positions, projAlpha, projSize, CAM_DIST)
  const camDist = params.camDist
  const n = TARGET_RES
  const alphaSmall = downsampleAlphaTent(projAlpha, projSize, n)
  const target = new Uint8Array(n * n)
  for (let i = 0; i < n * n; i++) target[i] = alphaSmall[i]! >= 0.5 ? 1 : 0
  rasterizePolygonInto(target, contourUv, n)

  const project = (sc: number, du: number, dv: number, x: number, y: number, z: number) => {
    const denom = Math.max(0.25, camDist - x)
    return [(y / denom) * sc + du, (-z / denom) * sc + dv] as const
  }
  const inside = (uu: number, vv: number): boolean => {
    const px = clampIndex(Math.round(uu * (n - 1)), n)
    const py = clampIndex(Math.round(vv * (n - 1)), n)
    return target[py * n + px] === 1
  }

  const contourCount = contourUv.length / 2
  let cu0 = Infinity
  let cu1 = -Infinity
  let cv0 = Infinity
  let cv1 = -Infinity
  for (let k = 0; k < contourCount; k++) {
    const x = contourUv[k * 2]!
    const y = contourUv[k * 2 + 1]!
    if (x < cu0) cu0 = x
    if (x > cu1) cu1 = x
    if (y < cv0) cv0 = y
    if (y > cv1) cv1 = y
  }

  const headBox = new Uint8Array(vertCount)
  const inTarget = new Uint8Array(vertCount)
  let coreSumY = 0
  let coreSumZ = 0
  let coreCount = 0
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    const [uu, vv] = project(params.sc, params.du, params.dv, positions[o]!, positions[o + 1]!, positions[o + 2]!)
    const box =
      uu >= cu0 - 0.1 && uu <= cu1 + 0.1 && vv >= cv0 - 0.18 && vv <= cv1 + 0.03 && positions[o]! > -0.15
    if (!box) continue
    headBox[i] = 1
    if (inside(uu, vv)) {
      inTarget[i] = 1
      coreSumY += positions[o + 1]!
      coreSumZ += positions[o + 2]!
      coreCount++
    }
  }
  if (coreCount === 0) return
  const cy = coreSumY / coreCount
  const cz = coreSumZ / coreCount

  const weight = new Float32Array(vertCount)
  const goalY = new Float64Array(vertCount)
  const goalZ = new Float64Array(vertCount)
  for (let i = 0; i < vertCount; i++) {
    if (!headBox[i] || inTarget[i]) continue
    const o = i * 3
    const by = positions[o + 1]!
    const bz = positions[o + 2]!
    let stepFound = 1
    let found = false
    for (let k = 0; k < 60; k++) {
      const s = 0.01 + (k * (1.0 - 0.01)) / 59
      const ty = by + s * (cy - by)
      const tz = bz + s * (cz - bz)
      const [uu, vv] = project(params.sc, params.du, params.dv, positions[o]!, ty, tz)
      if (inside(uu, vv)) {
        stepFound = s
        found = true
        break
      }
    }
    if (!found) stepFound = 1
    goalY[i] = stepFound * (cy - by)
    goalZ[i] = stepFound * (cz - bz)
    weight[i] = 1
  }

  const deg = new Float64Array(vertCount)
  const adjU = new Uint32Array(indices.length * 2)
  const adjV = new Uint32Array(indices.length * 2)
  let m = 0
  for (let f = 0; f + 2 < indices.length; f += 3) {
    const a = indices[f]!
    const b = indices[f + 1]!
    const c = indices[f + 2]!
    adjU[m] = a
    adjV[m++] = b
    adjU[m] = a
    adjV[m++] = c
    adjU[m] = b
    adjV[m++] = a
    adjU[m] = b
    adjV[m++] = c
    adjU[m] = c
    adjV[m++] = a
    adjU[m] = c
    adjV[m++] = b
  }
  for (let e = 0; e < m; e++) deg[adjU[e]!] = deg[adjU[e]!]! + 1

  const dY = new Float64Array(vertCount)
  const dZ = new Float64Array(vertCount)
  const nY = new Float64Array(vertCount)
  const nZ = new Float64Array(vertCount)
  for (let it = 0; it < ITERS; it++) {
    nY.fill(0)
    nZ.fill(0)
    for (let e = 0; e < m; e++) {
      const u = adjU[e]!
      const v = adjV[e]!
      nY[u] = nY[u]! + dY[v]!
      nZ[u] = nZ[u]! + dZ[v]!
    }
    for (let i = 0; i < vertCount; i++) {
      const denom = weight[i]! + LAMBDA * deg[i]! + 1e-9
      dY[i] = (weight[i]! * goalY[i]! + LAMBDA * nY[i]!) / denom
      dZ[i] = (weight[i]! * goalZ[i]! + LAMBDA * nZ[i]!) / denom
    }
  }
  for (let i = 0; i < vertCount; i++) {
    let dy = dY[i]!
    let dz = dZ[i]!
    const mag = Math.hypot(dy, dz)
    if (mag > MAX_MOVE) {
      dy *= MAX_MOVE / mag
      dz *= MAX_MOVE / mag
    }
    positions[i * 3 + 1] = positions[i * 3 + 1]! + dy
    positions[i * 3 + 2] = positions[i * 3 + 2]! + dz
  }
}

function clampIndex(v: number, n: number): number {
  return v < 0 ? 0 : v > n - 1 ? n - 1 : v
}

function rasterizePolygonInto(target: Uint8Array, contourUv: Float32Array, n: number): void {
  const count = Math.min(33, contourUv.length / 2)
  if (count < 3) return
  for (let y = 0; y < n; y++) {
    const py = y + 0.5
    const xs: number[] = []
    for (let k = 0; k < count; k++) {
      const x0 = contourUv[k * 2]! * n
      const y0 = contourUv[k * 2 + 1]! * n
      const k2 = (k + 1) % count
      const x1 = contourUv[k2 * 2]! * n
      const y1 = contourUv[k2 * 2 + 1]! * n
      if ((y0 <= py && y1 > py) || (y1 <= py && y0 > py)) {
        xs.push(x0 + ((py - y0) / (y1 - y0)) * (x1 - x0))
      }
    }
    xs.sort((a, b) => a - b)
    for (let j = 0; j + 1 < xs.length; j += 2) {
      const from = Math.max(0, Math.ceil(xs[j]! - 0.5))
      const to = Math.min(n - 1, Math.floor(xs[j + 1]! - 0.5))
      for (let x = from; x <= to; x++) target[y * n + x] = 1
    }
  }
}

/**
 * Pull the chroma of projection photo pixels inside the ear zones toward luminance, in
 * place (8-bit RGB). Mirrors _temper_ear_chroma in server/photo3d_api/pipeline.py.
 */
export function temperEarChromaU8(projRgb: Uint8Array, projSize: number, contourUv: Float32Array): void {
  const zones = earZonesFor(contourUv)
  if (zones.length === 0) return
  const n = projSize
  for (let y = 0; y < n; y++) {
    const v = (y + 0.5) / n
    for (let x = 0; x < n; x++) {
      const w = earWeight((x + 0.5) / n, v, zones)
      if (w <= 0) continue
      const o = (y * n + x) * 3
      const r = projRgb[o]!
      const g = projRgb[o + 1]!
      const b = projRgb[o + 2]!
      const lum = 0.299 * r + 0.587 * g + 0.114 * b
      const k = EAR_CHROMA_KEEP
      projRgb[o] = Math.round(r * (1 - w) + (lum + (r - lum) * k) * w)
      projRgb[o + 1] = Math.round(g * (1 - w) + (lum + (g - lum) * k) * w)
      projRgb[o + 2] = Math.round(b * (1 - w) + (lum + (b - lum) * k) * w)
    }
  }
}

export type { FrontCameraParams }
