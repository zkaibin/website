/**
 * High-resolution mesh post-processing for TripoSR solid meshes:
 *   1) Silhouette-IoU front camera alignment (aspect-preserving, robust to clipped tips)
 *   2) Exact scanline front triangle Z-buffer for airtight occlusion gating
 *   3) Front-to-back color calibration (5th-95th percentile + chroma matching)
 *   4) Multi-scale geometric crevice ambient occlusion (sculpted 3D depth)
 *   5) 10-chart depth-peeled 1024² UV texture atlas baking (Front-Hero sampled directly
 *      from the crisp 1024² photo + 2-layer side/top/bottom charts + gutter dilation)
 *
 * Pure typed-array math (no DOM dependency) so it is unit-testable in Node and
 * runs at ~0 MB WASM resident after TripoSR workers terminate.
 */

export interface BakedTexturedMesh {
  /** Y-up centered & normalized positions (max extent 1.6, +Z front, +Y up) */
  positions: Float32Array
  /** Smooth pre-seam-split vertex normals in Y-up coordinates */
  normals: Float32Array
  /** Per-vertex UV coordinates [0..1] into the baked atlas */
  uvs: Float32Array
  /** Linear-or-sRGB fallback vertex colors (sRGB 0..1) aligned with positions */
  colors: Float32Array
  /** Triangle indices referencing the seam-split vertex arrays */
  indices: Uint32Array
  /** Baked sRGB RGBA texture atlas [atlasSize * atlasSize * 4] */
  atlasRgba: Uint8Array
  /** Atlas side in pixels (default 1024) */
  atlasSize: number
  /** Silhouette IoU achieved by front camera alignment */
  alignmentIoU: number
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / Math.max(1e-6, e1 - e0)))
  return t * t * (3 - 2 * t)
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v
}

export function computeSmoothVertexNormals(
  positions: Float32Array,
  indices: Uint32Array,
): Float32Array {
  const normals = new Float32Array(positions.length)
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i]! * 3
    const b = indices[i + 1]! * 3
    const c = indices[i + 2]! * 3
    const abx = positions[b]! - positions[a]!
    const aby = positions[b + 1]! - positions[a + 1]!
    const abz = positions[b + 2]! - positions[a + 2]!
    const acx = positions[c]! - positions[a]!
    const acy = positions[c + 1]! - positions[a + 1]!
    const acz = positions[c + 2]! - positions[a + 2]!
    const nx = aby * acz - abz * acy
    const ny = abz * acx - abx * acz
    const nz = abx * acy - aby * acx
    normals[a]! += nx
    normals[a + 1]! += ny
    normals[a + 2]! += nz
    normals[b]! += nx
    normals[b + 1]! += ny
    normals[b + 2]! += nz
    normals[c]! += nx
    normals[c + 1]! += ny
    normals[c + 2]! += nz
  }
  for (let i = 0; i < normals.length; i += 3) {
    const x = normals[i]!
    const y = normals[i + 1]!
    const z = normals[i + 2]!
    const len = Math.hypot(x, y, z)
    if (len > 1e-8) {
      normals[i] = x / len
      normals[i + 1] = y / len
      normals[i + 2] = z / len
    } else {
      normals[i + 1] = 1
    }
  }
  return normals
}

export interface FrontCameraParams {
  sc: number
  du: number
  dv: number
}

/**
 * Find the optimal aspect-preserving front camera projection (uniform scale + du, dv)
 * maximizing 2D silhouette IoU against the subject matte on a 128² grid.
 * Operates in TripoSR native coords (+X front, +Y right, +Z up).
 */
export function alignFrontCamera(
  positionsNative: Float32Array,
  projAlpha: Uint8Array,
  projSize: number,
  camDist = 1.9,
): { u: Float32Array; v: Float32Array; iou: number; params: FrontCameraParams } {
  const vertCount = positionsNative.length / 3
  const uRaw = new Float32Array(vertCount)
  const vRaw = new Float32Array(vertCount)
  let mU0 = Infinity
  let mU1 = -Infinity
  let mV0 = Infinity
  let mV1 = -Infinity

  for (let i = 0; i < vertCount; i++) {
    const x = positionsNative[i * 3]!
    const y = positionsNative[i * 3 + 1]!
    const z = positionsNative[i * 3 + 2]!
    const denom = Math.max(0.25, camDist - x)
    const ur = y / denom
    const vr = -z / denom
    uRaw[i] = ur
    vRaw[i] = vr
    if (ur < mU0) mU0 = ur
    if (ur > mU1) mU1 = ur
    if (vr < mV0) mV0 = vr
    if (vr > mV1) mV1 = vr
  }

  const G = 128
  const targetMask = new Uint8Array(G * G)
  let aMinX = G
  let aMaxX = -1
  let aMinY = G
  let aMaxY = -1
  for (let y = 0; y < G; y++) {
    const sy = Math.min(projSize - 1, Math.floor(((y + 0.5) * projSize) / G))
    const sRow = sy * projSize
    const dRow = y * G
    for (let x = 0; x < G; x++) {
      const sx = Math.min(projSize - 1, Math.floor(((x + 0.5) * projSize) / G))
      if (projAlpha[sRow + sx]! >= 102) {
        targetMask[dRow + x] = 1
        if (x < aMinX) aMinX = x
        if (x > aMaxX) aMaxX = x
        if (y < aMinY) aMinY = y
        if (y > aMaxY) aMaxY = y
      }
    }
  }

  const focal0 = 0.5 / Math.tan((40 * Math.PI) / 360)
  if (aMaxX < aMinX || aMaxY < aMinY) {
    const u = new Float32Array(vertCount)
    const v = new Float32Array(vertCount)
    for (let i = 0; i < vertCount; i++) {
      u[i] = uRaw[i]! * focal0 + 0.5
      v[i] = vRaw[i]! * focal0 + 0.5
    }
    return { u, v, iou: 0, params: { sc: focal0, du: 0.5, dv: 0.5 } }
  }

  // Subsample vertices for ultra-fast IoU scoring (~12k points saturate a 128² mask).
  const stride = Math.max(1, Math.floor(vertCount / 14000))
  const meshMask = new Uint8Array(G * G)
  const dilMask = new Uint8Array(G * G)

  const evalIoU = (sc: number, du: number, dv: number): number => {
    meshMask.fill(0)
    const gScale = G - 1
    for (let i = 0; i < vertCount; i += stride) {
      const pu = Math.round((uRaw[i]! * sc + du) * gScale)
      const pv = Math.round((vRaw[i]! * sc + dv) * gScale)
      if (pu >= 0 && pu < G && pv >= 0 && pv < G) {
        meshMask[pv * G + pu] = 1
      }
    }
    dilMask.set(meshMask)
    for (let y = 0; y < G; y++) {
      const row = y * G
      for (let x = 0; x < G; x++) {
        if (!meshMask[row + x]) continue
        if (x > 0) dilMask[row + x - 1] = 1
        if (x + 1 < G) dilMask[row + x + 1] = 1
        if (y > 0) dilMask[row - G + x] = 1
        if (y + 1 < G) dilMask[row + G + x] = 1
      }
    }
    let inter = 0
    let union = 0
    for (let i = 0; i < G * G; i++) {
      const a = dilMask[i]!
      const b = targetMask[i]!
      if (a & b) inter++
      if (a | b) union++
    }
    return union > 0 ? inter / union : 0
  }

  let bestSc = focal0
  let bestDu = 0.5
  let bestDv = 0.5
  let bestIou = evalIoU(bestSc, bestDu, bestDv)

  const aCx = ((aMinX + aMaxX) * 0.5) / (G - 1)
  const aCy = ((aMinY + aMaxY) * 0.5) / (G - 1)
  const aSpan = Math.max(aMaxX - aMinX, aMaxY - aMinY) / (G - 1)
  const mCx = (mU0 + mU1) * 0.5
  const mCy = (mV0 + mV1) * 0.5
  const mSpan = Math.max(mU1 - mU0, mV1 - mV0, 1e-6)
  const s0 = aSpan / mSpan
  const du0 = aCx - mCx * s0
  const dv0 = aCy - mCy * s0
  const iou0 = evalIoU(s0, du0, dv0)
  if (iou0 > bestIou) {
    bestIou = iou0
    bestSc = s0
    bestDu = du0
    bestDv = dv0
  }

  const levels: Array<[number, number]> = [
    [0.04, 0.015],
    [0.015, 0.006],
    [0.005, 0.002],
  ]
  for (const [stepS, stepD] of levels) {
    const baseSc = bestSc
    const baseDu = bestDu
    const baseDv = bestDv
    for (let ds = -2; ds <= 2; ds++) {
      const sc = baseSc * (1 + ds * stepS)
      for (let ddu = -2; ddu <= 2; ddu++) {
        const du = baseDu + ddu * stepD
        for (let ddv = -2; ddv <= 2; ddv++) {
          const dv = baseDv + ddv * stepD
          const iou = evalIoU(sc, du, dv)
          if (iou > bestIou) {
            bestIou = iou
            bestSc = sc
            bestDu = du
            bestDv = dv
          }
        }
      }
    }
  }

  const u = new Float32Array(vertCount)
  const v = new Float32Array(vertCount)
  for (let i = 0; i < vertCount; i++) {
    u[i] = uRaw[i]! * bestSc + bestDu
    v[i] = vRaw[i]! * bestSc + bestDv
  }
  return { u, v, iou: bestIou, params: { sc: bestSc, du: bestDu, dv: bestDv } }
}

/** Exact scanline triangle depth rasterizer (keeps maximum depth per pixel). */
function rasterizeMaxZBuffer(
  u: Float32Array,
  v: Float32Array,
  depth: Float32Array,
  indices: Uint32Array,
  faceList: Int32Array | null,
  res: number,
): Float32Array {
  const zbuf = new Float32Array(res * res)
  zbuf.fill(-1e9)
  const scale = res - 1
  const count = faceList ? faceList.length : Math.floor(indices.length / 3)

  for (let k = 0; k < count; k++) {
    const f = faceList ? faceList[k]! : k
    const ia = indices[f * 3]!
    const ib = indices[f * 3 + 1]!
    const ic = indices[f * 3 + 2]!
    const x0 = u[ia]! * scale
    const y0 = v[ia]! * scale
    const z0 = depth[ia]!
    const x1 = u[ib]! * scale
    const y1 = v[ib]! * scale
    const z1 = depth[ib]!
    const x2 = u[ic]! * scale
    const y2 = v[ic]! * scale
    const z2 = depth[ic]!

    const denom = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    if (Math.abs(denom) < 1e-6) continue
    const invDenom = 1 / denom

    const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)))
    const maxX = Math.min(res - 1, Math.ceil(Math.max(x0, x1, x2)))
    const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)))
    const maxY = Math.min(res - 1, Math.ceil(Math.max(y0, y1, y2)))

    for (let gy = minY; gy <= maxY; gy++) {
      const py = gy + 0.5
      const row = gy * res
      for (let gx = minX; gx <= maxX; gx++) {
        const px = gx + 0.5
        const w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * invDenom
        if (w0 < -1e-3) continue
        const w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * invDenom
        if (w1 < -1e-3) continue
        const w2 = 1 - w0 - w1
        if (w2 < -1e-3) continue
        const zv = w0 * z0 + w1 * z1 + w2 * z2
        if (zv > zbuf[row + gx]!) zbuf[row + gx] = zv
      }
    }
  }
  return zbuf
}

function samplePhotoBilinear(
  projRgb: Uint8Array,
  projAlpha: Uint8Array,
  size: number,
  u: number,
  v: number,
  out: Float32Array,
  outOffset: number,
): number {
  const maxIdx = size - 1
  const fx = Math.max(0, Math.min(maxIdx, u * maxIdx))
  const fy = Math.max(0, Math.min(maxIdx, v * maxIdx))
  const x0 = Math.floor(fx)
  const y0 = Math.floor(fy)
  const x1 = x0 < maxIdx ? x0 + 1 : maxIdx
  const y1 = y0 < maxIdx ? y0 + 1 : maxIdx
  const tx = fx - x0
  const ty = fy - y0
  const w00 = (1 - tx) * (1 - ty)
  const w10 = tx * (1 - ty)
  const w01 = (1 - tx) * ty
  const w11 = tx * ty

  const i00 = y0 * size + x0
  const i10 = y0 * size + x1
  const i01 = y1 * size + x0
  const i11 = y1 * size + x1
  const inv255 = 1 / 255

  out[outOffset] =
    (projRgb[i00 * 3]! * w00 +
      projRgb[i10 * 3]! * w10 +
      projRgb[i01 * 3]! * w01 +
      projRgb[i11 * 3]! * w11) *
    inv255
  out[outOffset + 1] =
    (projRgb[i00 * 3 + 1]! * w00 +
      projRgb[i10 * 3 + 1]! * w10 +
      projRgb[i01 * 3 + 1]! * w01 +
      projRgb[i11 * 3 + 1]! * w11) *
    inv255
  out[outOffset + 2] =
    (projRgb[i00 * 3 + 2]! * w00 +
      projRgb[i10 * 3 + 2]! * w10 +
      projRgb[i01 * 3 + 2]! * w01 +
      projRgb[i11 * 3 + 2]! * w11) *
    inv255

  return (
    (projAlpha[i00]! * w00 +
      projAlpha[i10]! * w10 +
      projAlpha[i01]! * w01 +
      projAlpha[i11]! * w11) *
    inv255
  )
}

const SIDE_FILL_ITERS = 240
const SIDE_LOWPASS_ITERS = 30
const SIDE_DETAIL_WEIGHT = 0.2
const SIDE_CHROMA_GAIN = 1.3

/** Uniform 1-ring relaxation of an RGB per-vertex field (Jacobi, `iters` passes). */
function adjacencyMeanRgb(
  vals: Float32Array,
  indices: Uint32Array,
  vertCount: number,
  iters: number,
): Float32Array {
  const deg = new Float32Array(vertCount)
  for (let i = 0; i < indices.length; i++) deg[indices[i]!]! += 2
  let cur = Float32Array.from(vals)
  let next = new Float32Array(vals.length)
  for (let it = 0; it < iters; it++) {
    next.fill(0)
    for (let f = 0; f + 2 < indices.length; f += 3) {
      const a = indices[f]! * 3
      const b = indices[f + 1]! * 3
      const c = indices[f + 2]! * 3
      for (let k = 0; k < 3; k++) {
        next[a + k]! += cur[b + k]! + cur[c + k]!
        next[b + k]! += cur[a + k]! + cur[c + k]!
        next[c + k]! += cur[a + k]! + cur[b + k]!
      }
    }
    for (let v = 0; v < vertCount; v++) {
      const inv = 1 / Math.max(1, deg[v]!)
      const o = v * 3
      next[o]! *= inv
      next[o + 1]! *= inv
      next[o + 2]! *= inv
    }
    const swap = cur
    cur = next
    next = swap
  }
  return cur
}

/**
 * Extend the front photo colour onto back/side vertices. Front-visible vertices
 * (knownW > 0.5) are clamped to the photo colour and the rest harmonically relax toward
 * their neighbours; only the chroma of that fill is kept, and luminance comes from the
 * low-passed TripoSR colour plus a small detail residual.
 */
export function extendFrontColors(
  baseRgb: Float32Array,
  photoRgb: Float32Array,
  knownW: Float32Array,
  indices: Uint32Array,
  vertCount: number,
): Float32Array {
  let knownCount = 0
  for (let i = 0; i < vertCount; i++) if (knownW[i]! > 0.5) knownCount++
  if (knownCount === 0 || knownCount === vertCount) return Float32Array.from(baseRgb)

  const baseLp = adjacencyMeanRgb(baseRgb, indices, vertCount, SIDE_LOWPASS_ITERS)
  const known = new Uint8Array(vertCount)
  let cur = new Float32Array(vertCount * 3)
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    known[i] = knownW[i]! > 0.5 ? 1 : 0
    const src = known[i] ? photoRgb : baseLp
    cur[o] = src[o]!
    cur[o + 1] = src[o + 1]!
    cur[o + 2] = src[o + 2]!
  }
  let next = new Float32Array(vertCount * 3)
  const deg = new Float32Array(vertCount)
  for (let i = 0; i < indices.length; i++) deg[indices[i]!]! += 2

  for (let it = 0; it < SIDE_FILL_ITERS; it++) {
    next.fill(0)
    for (let f = 0; f + 2 < indices.length; f += 3) {
      const a = indices[f]! * 3
      const b = indices[f + 1]! * 3
      const c = indices[f + 2]! * 3
      for (let k = 0; k < 3; k++) {
        next[a + k]! += cur[b + k]! + cur[c + k]!
        next[b + k]! += cur[a + k]! + cur[c + k]!
        next[c + k]! += cur[a + k]! + cur[b + k]!
      }
    }
    for (let v = 0; v < vertCount; v++) {
      const o = v * 3
      if (known[v]) {
        next[o] = photoRgb[o]!
        next[o + 1] = photoRgb[o + 1]!
        next[o + 2] = photoRgb[o + 2]!
      } else {
        const inv = 1 / Math.max(1, deg[v]!)
        next[o]! *= inv
        next[o + 1]! *= inv
        next[o + 2]! *= inv
      }
    }
    const swap = cur
    cur = next
    next = swap
  }

  const out = new Float32Array(vertCount * 3)
  for (let v = 0; v < vertCount; v++) {
    const o = v * 3
    const lumBase =
      0.299 * baseLp[o]! + 0.587 * baseLp[o + 1]! + 0.114 * baseLp[o + 2]!
    const lumDetail =
      0.299 * (baseRgb[o]! - baseLp[o]!) +
      0.587 * (baseRgb[o + 1]! - baseLp[o + 1]!) +
      0.114 * (baseRgb[o + 2]! - baseLp[o + 2]!)
    const lumFill = 0.299 * cur[o]! + 0.587 * cur[o + 1]! + 0.114 * cur[o + 2]!
    const base = lumBase + SIDE_DETAIL_WEIGHT * lumDetail
    for (let k = 0; k < 3; k++) {
      const chroma = (cur[o + k]! - lumFill) * SIDE_CHROMA_GAIN
      out[o + k] = clamp01(base + chroma)
    }
  }
  return out
}

function percentileFromHistogram(hist: Uint32Array, total: number, p: number): number {
  const target = Math.max(0, Math.min(total - 1, Math.floor(total * p)))
  let acc = 0
  for (let b = 0; b < 256; b++) {
    acc += hist[b]!
    if (acc > target) return b / 255
  }
  return 1
}

/**
 * Calibrate TripoSR's inferred vertex colors using the front-visible reference
 * photo (5th–95th percentile gain/bias per channel + saturation ratio), so sides
 * and back match the photo's black-point, highlights, and vibrancy seamlessly.
 */
export function calibrateTripoColors(
  tripoColors: Float32Array,
  photoColors: Float32Array,
  weights: Float32Array,
): Float32Array {
  const vertCount = weights.length
  const out = new Float32Array(tripoColors)

  const srcHists = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)]
  const dstHists = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)]
  let selCount = 0
  let satSrcSum = 0
  let satDstSum = 0

  for (let i = 0; i < vertCount; i++) {
    if (weights[i]! <= 0.65) continue
    selCount++
    const o = i * 3
    const sr = clamp01(tripoColors[o]!)
    const sg = clamp01(tripoColors[o + 1]!)
    const sb = clamp01(tripoColors[o + 2]!)
    const dr = clamp01(photoColors[o]!)
    const dg = clamp01(photoColors[o + 1]!)
    const db = clamp01(photoColors[o + 2]!)

    srcHists[0]![Math.round(sr * 255)]!++
    srcHists[1]![Math.round(sg * 255)]!++
    srcHists[2]![Math.round(sb * 255)]!++
    dstHists[0]![Math.round(dr * 255)]!++
    dstHists[1]![Math.round(dg * 255)]!++
    dstHists[2]![Math.round(db * 255)]!++

    const ls = 0.299 * sr + 0.587 * sg + 0.114 * sb
    const ld = 0.299 * dr + 0.587 * dg + 0.114 * db
    satSrcSum += Math.hypot(sr - ls, sg - ls, sb - ls)
    satDstSum += Math.hypot(dr - ld, dg - ld, db - ld)
  }

  if (selCount < 200) return out

  const gains = [1, 1, 1]
  const shifts = [0, 0, 0]
  for (let c = 0; c < 3; c++) {
    const sLo = percentileFromHistogram(srcHists[c]!, selCount, 0.05)
    const sHi = percentileFromHistogram(srcHists[c]!, selCount, 0.95)
    const dLo = percentileFromHistogram(dstHists[c]!, selCount, 0.05)
    const dHi = percentileFromHistogram(dstHists[c]!, selCount, 0.95)
    const rawGain = Math.max(0.85, Math.min(1.5, (dHi - dLo) / Math.max(0.08, sHi - sLo)))
    const gain = 1 + 0.8 * (rawGain - 1)
    const shift = 0.8 * (dLo - sLo * gain)
    gains[c] = gain
    shifts[c] = shift
  }

  const satSrc = satSrcSum / selCount
  const satDst = satDstSum / selCount
  const satRatio = Math.max(0.98, Math.min(1.35, satDst / Math.max(0.03, satSrc)))
  const satBoost = 1 + 0.6 * (satRatio - 1)

  const g0 = gains[0]!
  const g1 = gains[1]!
  const g2 = gains[2]!
  const s0 = shifts[0]!
  const s1 = shifts[1]!
  const s2 = shifts[2]!

  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    let r = clamp01(tripoColors[o]! * g0 + s0)
    let g = clamp01(tripoColors[o + 1]! * g1 + s1)
    let b = clamp01(tripoColors[o + 2]! * g2 + s2)
    const luma = 0.299 * r + 0.587 * g + 0.114 * b
    r = clamp01(luma + (r - luma) * satBoost)
    g = clamp01(luma + (g - luma) * satBoost)
    b = clamp01(luma + (b - luma) * satBoost)
    out[o] = r
    out[o + 1] = g
    out[o + 2] = b
  }
  return out
}

/**
 * Multi-scale geometric crevice ambient occlusion via Laplacian concavity along
 * vertex normals. Gently darkens recesses/folds (down to 0.72) and pops convex
 * ridges slightly (up to 1.04) for immediate sculpted 3D depth.
 */
export function computeCreviceAo(
  positions: Float32Array,
  indices: Uint32Array,
  normals: Float32Array,
): Float32Array {
  const vertCount = positions.length / 3
  const ao = new Float32Array(vertCount)
  ao.fill(1)
  if (vertCount < 3 || indices.length < 3) return ao

  // Mean edge length for scale-invariant cavity measurement.
  let edgeSum = 0
  let edgeCnt = 0
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i]! * 3
    const b = indices[i + 1]! * 3
    edgeSum += Math.hypot(
      positions[b]! - positions[a]!,
      positions[b + 1]! - positions[a + 1]!,
      positions[b + 2]! - positions[a + 2]!,
    )
    edgeCnt++
  }
  const meanEdge = Math.max(1e-6, edgeSum / Math.max(1, edgeCnt))

  const accum = new Float32Array(positions.length)
  const counts = new Uint32Array(vertCount)
  for (let i = 0; i + 2 < indices.length; i += 3) {
    counts[indices[i]!]! += 2
    counts[indices[i + 1]!]! += 2
    counts[indices[i + 2]!]! += 2
  }

  const smoothStep = (buf: Float32Array) => {
    accum.fill(0)
    for (let i = 0; i + 2 < indices.length; i += 3) {
      const a = indices[i]! * 3
      const b = indices[i + 1]! * 3
      const c = indices[i + 2]! * 3
      const ax = buf[a]!
      const ay = buf[a + 1]!
      const az = buf[a + 2]!
      const bx = buf[b]!
      const by = buf[b + 1]!
      const bz = buf[b + 2]!
      const cx = buf[c]!
      const cy = buf[c + 1]!
      const cz = buf[c + 2]!
      accum[a]! += bx + cx
      accum[a + 1]! += by + cy
      accum[a + 2]! += bz + cz
      accum[b]! += ax + cx
      accum[b + 1]! += ay + cy
      accum[b + 2]! += az + cz
      accum[c]! += ax + bx
      accum[c + 1]! += ay + by
      accum[c + 2]! += az + bz
    }
    for (let v = 0; v < vertCount; v++) {
      const c = counts[v]!
      if (c === 0) continue
      const inv = 0.5 / c
      const o = v * 3
      buf[o] = 0.5 * buf[o]! + accum[o]! * inv
      buf[o + 1] = 0.5 * buf[o + 1]! + accum[o + 1]! * inv
      buf[o + 2] = 0.5 * buf[o + 2]! + accum[o + 2]! * inv
    }
  }

  const pFine = new Float32Array(positions)
  for (let it = 0; it < 6; it++) smoothStep(pFine)
  const pBroad = new Float32Array(pFine)
  for (let it = 0; it < 16; it++) smoothStep(pBroad)

  const invFine = 1 / meanEdge
  const invBroad = 1 / (meanEdge * 2)
  for (let v = 0; v < vertCount; v++) {
    const o = v * 3
    const nx = normals[o]!
    const ny = normals[o + 1]!
    const nz = normals[o + 2]!
    const cFine =
      ((pFine[o]! - positions[o]!) * nx +
        (pFine[o + 1]! - positions[o + 1]!) * ny +
        (pFine[o + 2]! - positions[o + 2]!) * nz) *
      invFine
    const cBroad =
      ((pBroad[o]! - positions[o]!) * nx +
        (pBroad[o + 1]! - positions[o + 1]!) * ny +
        (pBroad[o + 2]! - positions[o + 2]!) * nz) *
      invBroad
    const cavity = 0.5 * cFine + 0.5 * cBroad
    const val =
      1 - Math.max(0, cavity) * 0.45 + Math.max(0, -cavity) * 0.05
    ao[v] = Math.max(0.72, Math.min(1.04, val))
  }
  return ao
}

function projectDirection(
  dirId: number,
  x: number,
  y: number,
  z: number,
): [number, number, number] {
  switch (dirId) {
    case 1:
      return [-x, -y, -z] // -Z Back
    case 2:
      return [-z, -y, x] // +X Right
    case 3:
      return [z, -y, -x] // -X Left
    case 4:
      return [x, z, y] // +Y Top
    default:
      return [x, -z, -y] // -Y Bottom
  }
}

/**
 * Full post-processing + 10-chart depth-peeled 1024² UV texture atlas bake.
 * Takes TripoSR native-coordinate mesh (+X front, +Y right, +Z up), raw inferred
 * vertex colors, and edge-decontaminated high-res projection photo, returning a
 * Y-up centered & normalized textured mesh ready for Three.js viewing and GLB export.
 */
export const EAR_CHROMA_KEEP = 0.3

export type EarZone = [cx: number, cy: number, rx: number, ry: number]

/** Ear ellipses in projection UV, placed outward from the contour's widest points. */
export function earZonesFor(contourUv: Float32Array): EarZone[] {
  const count = Math.min(33, contourUv.length / 2)
  if (count < 3) return []
  let minX = Infinity
  let maxX = -Infinity
  let iMin = 0
  let iMax = 0
  for (let k = 0; k < count; k++) {
    const x = contourUv[k * 2]!
    if (x < minX) {
      minX = x
      iMin = k
    }
    if (x > maxX) {
      maxX = x
      iMax = k
    }
  }
  const fw = maxX - minX
  if (fw <= 1e-4) return []
  const left: EarZone = [
    contourUv[iMin * 2]! - 0.06 * fw,
    contourUv[iMin * 2 + 1]! - 0.1 * fw,
    0.1 * fw,
    0.17 * fw,
  ]
  const right: EarZone = [
    contourUv[iMax * 2]! + 0.06 * fw,
    contourUv[iMax * 2 + 1]! - 0.1 * fw,
    0.1 * fw,
    0.17 * fw,
  ]
  return [left, right]
}

/** Smooth ear weight (0..1) at projection UV (u, v). */
export function earWeight(u: number, v: number, zones: EarZone[]): number {
  let w = 0
  for (const [cx, cy, rx, ry] of zones) {
    const d2 = ((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2
    const wi = Math.max(0, Math.min(1, (1.3 - d2) / 0.3))
    if (wi > w) w = wi
  }
  return w
}

export function buildTexturedMesh(params: {
  positionsNative: Float32Array
  indices: Uint32Array
  tripoColors: Float32Array
  projRgb: Uint8Array
  projAlpha: Uint8Array
  projSize: number
  atlasSize?: number
  camDist?: number
  earZones?: EarZone[]
}): BakedTexturedMesh {
  const {
    positionsNative,
    indices,
    tripoColors,
    projRgb,
    projAlpha,
    projSize,
    atlasSize = 1024,
    camDist = 1.9,
    earZones = [],
  } = params

  const vertCount = positionsNative.length / 3
  const faceCount = Math.floor(indices.length / 3)
  const normalsNative = computeSmoothVertexNormals(positionsNative, indices)

  // 1) Silhouette-IoU front camera alignment
  const { u: uFront, v: vFront, iou: alignmentIoU } = alignFrontCamera(
    positionsNative,
    projAlpha,
    projSize,
    camDist,
  )

  // 2) Exact 512² front depth buffer for occlusion gating
  const zRes = 512
  const xDepth = new Float32Array(vertCount)
  for (let i = 0; i < vertCount; i++) xDepth[i] = positionsNative[i * 3]!
  const frontZBuf = rasterizeMaxZBuffer(uFront, vFront, xDepth, indices, null, zRes)

  const frontVis = new Float32Array(vertCount)
  const photoVerts = new Float32Array(vertCount * 3)
  const calWeights = new Float32Array(vertCount)
  const eps = 0.035

  for (let i = 0; i < vertCount; i++) {
    const iu = Math.max(0, Math.min(zRes - 1, Math.round(uFront[i]! * (zRes - 1))))
    const iv = Math.max(0, Math.min(zRes - 1, Math.round(vFront[i]! * (zRes - 1))))
    const depthDiff = frontZBuf[iv * zRes + iu]! - xDepth[i]!
    const vis = Math.max(
      0,
      Math.min(1, 1 - Math.max(0, depthDiff - eps * 0.5) / (eps * 1.5)),
    )
    frontVis[i] = vis
    const aSample = samplePhotoBilinear(
      projRgb,
      projAlpha,
      projSize,
      uFront[i]!,
      vFront[i]!,
      photoVerts,
      i * 3,
    )
    const nw = smoothstep(0.15, 0.5, normalsNative[i * 3]!)
    const aw = smoothstep(0.45, 0.85, aSample)
    calWeights[i] = nw * vis * aw
  }

  // 3) Front-to-back color calibration + multi-scale crevice AO
  const calibrated = calibrateTripoColors(tripoColors, photoVerts, calWeights)
  const sideRgb = extendFrontColors(calibrated, photoVerts, calWeights, indices, vertCount)
  const calTripo = new Float32Array(vertCount * 3)
  for (let i = 0; i < vertCount; i++) {
    const mix = smoothstep(0.05, 0.5, calWeights[i]!)
    const o = i * 3
    for (let k = 0; k < 3; k++) {
      calTripo[o + k] = mix * calibrated[o + k]! + (1 - mix) * sideRgb[o + k]!
    }
  }
  if (earZones.length > 0) {
    for (let i = 0; i < vertCount; i++) {
      const w = earWeight(uFront[i]!, vFront[i]!, earZones)
      if (w <= 0) continue
      const o = i * 3
      const lum =
        0.299 * calTripo[o]! + 0.587 * calTripo[o + 1]! + 0.114 * calTripo[o + 2]!
      for (let k = 0; k < 3; k++) {
        const c = calTripo[o + k]!
        calTripo[o + k] = c * (1 - w) + (lum + (c - lum) * EAR_CHROMA_KEEP) * w
      }
    }
  }
  const aoVert = computeCreviceAo(positionsNative, indices, normalsNative)
  const calTripoAo = new Float32Array(vertCount * 3)
  const fallbackVertColors = new Float32Array(vertCount * 3)

  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    const ao = aoVert[i]!
    const sideAo = 1 - 0.85 * (1 - ao)
    const frontAo = 1 - 0.5 * (1 - ao)
    const tr = clamp01(calTripo[o]! * sideAo)
    const tg = clamp01(calTripo[o + 1]! * sideAo)
    const tb = clamp01(calTripo[o + 2]! * sideAo)
    calTripoAo[o] = tr
    calTripoAo[o + 1] = tg
    calTripoAo[o + 2] = tb
    const w = calWeights[i]!
    fallbackVertColors[o] = tr * (1 - w) + clamp01(photoVerts[o]! * frontAo) * w
    fallbackVertColors[o + 1] = tg * (1 - w) + clamp01(photoVerts[o + 1]! * frontAo) * w
    fallbackVertColors[o + 2] = tb * (1 - w) + clamp01(photoVerts[o + 2]! * frontAo) * w
  }

  // 4) Rotate to glTF Y-up (+X right, +Y up, +Z front), center, and normalize max extent to 1.6
  const posYup = new Float32Array(positionsNative.length)
  const normYup = new Float32Array(normalsNative.length)
  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    const x = positionsNative[o + 1]!
    const y = positionsNative[o + 2]!
    const z = positionsNative[o]!
    posYup[o] = x
    posYup[o + 1] = y
    posYup[o + 2] = z
    normYup[o] = normalsNative[o + 1]!
    normYup[o + 1] = normalsNative[o + 2]!
    normYup[o + 2] = normalsNative[o]!
    if (x < minX) minX = x
    if (x > maxX) maxX = x
    if (y < minY) minY = y
    if (y > maxY) maxY = y
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  const cx = (minX + maxX) * 0.5
  const cy = (minY + maxY) * 0.5
  const cz = (minZ + maxZ) * 0.5
  const normScale = 1.6 / Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6)
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    posYup[o] = (posYup[o]! - cx) * normScale
    posYup[o + 1] = (posYup[o + 1]! - cy) * normScale
    posYup[o + 2] = (posYup[o + 2]! - cz) * normScale
  }

  // 5) Classify triangles into 10 charts (Front-Hero, -Z Back, and 2-layer depth-peeled ±X, ±Y)
  const baseDir = new Uint8Array(faceCount)
  const dirCounts = new Int32Array(6)

  for (let f = 0; f < faceCount; f++) {
    const ia = indices[f * 3]!
    const ib = indices[f * 3 + 1]!
    const ic = indices[f * 3 + 2]!
    const a = ia * 3
    const b = ib * 3
    const c = ic * 3
    const abx = posYup[b]! - posYup[a]!
    const aby = posYup[b + 1]! - posYup[a + 1]!
    const abz = posYup[b + 2]! - posYup[a + 2]!
    const acx = posYup[c]! - posYup[a]!
    const acy = posYup[c + 1]! - posYup[a + 1]!
    const acz = posYup[c + 2]! - posYup[a + 2]!
    let nx = aby * acz - abz * acy
    let ny = abz * acx - abx * acz
    let nz = abx * acy - aby * acx
    const len = Math.hypot(nx, ny, nz)
    if (len > 1e-10) {
      nx /= len
      ny /= len
      nz /= len
    }

    const visMin = Math.min(frontVis[ia]!, frontVis[ib]!, frontVis[ic]!)
    const area2Front =
      (uFront[ib]! - uFront[ia]!) * (vFront[ic]! - vFront[ia]!) -
      (vFront[ib]! - vFront[ia]!) * (uFront[ic]! - uFront[ia]!)

    let d = 1
    if (nz > 0.12 && visMin > 0.35 && area2Front < -1e-7) {
      d = 0
    } else {
      const ax = Math.abs(nx)
      const ay = Math.abs(ny)
      const az = Math.abs(nz)
      if (nz <= 0 && az >= ax && az >= ay) d = 1
      else if (ax >= ay) d = nx >= 0 ? 2 : 3
      else d = ny >= 0 ? 4 : 5
    }
    baseDir[f] = d
    dirCounts[d]!++
  }

  const chartOfFace = new Uint8Array(faceCount)
  for (let f = 0; f < faceCount; f++) {
    const d = baseDir[f]!
    if (d === 0) chartOfFace[f] = 0
    else if (d === 1) chartOfFace[f] = 1
  }

  // Depth-peel side/top/bottom charts (dirs 2..5) into Outer + Inner (occluded) sub-charts
  const dirToOuter = [0, 1, 2, 4, 6, 8]
  const tmpU = new Float32Array(vertCount)
  const tmpV = new Float32Array(vertCount)
  const tmpD = new Float32Array(vertCount)

  for (let d = 2; d <= 5; d++) {
    const fCnt = dirCounts[d]!
    if (fCnt === 0) continue
    const fList = new Int32Array(fCnt)
    let fw = 0
    let u0 = Infinity
    let u1 = -Infinity
    let v0 = Infinity
    let v1 = -Infinity
    for (let f = 0; f < faceCount; f++) {
      if (baseDir[f] !== d) continue
      fList[fw++] = f
      for (let k = 0; k < 3; k++) {
        const vi = indices[f * 3 + k]!
        const o = vi * 3
        const [pu, pv, pd] = projectDirection(d, posYup[o]!, posYup[o + 1]!, posYup[o + 2]!)
        tmpU[vi] = pu
        tmpV[vi] = pv
        tmpD[vi] = pd
        if (pu < u0) u0 = pu
        if (pu > u1) u1 = pu
        if (pv < v0) v0 = pv
        if (pv > v1) v1 = pv
      }
    }
    const invU = 1 / Math.max(1e-6, u1 - u0)
    const invV = 1 / Math.max(1e-6, v1 - v0)
    for (let k = 0; k < fCnt; k++) {
      const f = fList[k]!
      for (let j = 0; j < 3; j++) {
        const vi = indices[f * 3 + j]!
        const o = vi * 3
        const [pu, pv, pd] = projectDirection(d, posYup[o]!, posYup[o + 1]!, posYup[o + 2]!)
        tmpU[vi] = (pu - u0) * invU
        tmpV[vi] = (pv - v0) * invV
        tmpD[vi] = pd
      }
    }
    const zb = rasterizeMaxZBuffer(tmpU, tmpV, tmpD, indices, fList, 128)
    const outerId = dirToOuter[d]!
    for (let k = 0; k < fCnt; k++) {
      const f = fList[k]!
      const ia = indices[f * 3]!
      const ib = indices[f * 3 + 1]!
      const ic = indices[f * 3 + 2]!
      const cu = Math.max(0, Math.min(127, Math.round(((tmpU[ia]! + tmpU[ib]! + tmpU[ic]!) / 3) * 127)))
      const cv = Math.max(0, Math.min(127, Math.round(((tmpV[ia]! + tmpV[ib]! + tmpV[ic]!) / 3) * 127)))
      const cd = (tmpD[ia]! + tmpD[ib]! + tmpD[ic]!) / 3
      chartOfFace[f] = zb[cv * 128 + cu]! - cd > 0.05 ? outerId + 1 : outerId
    }
  }

  // Scale atlas rects proportionally to atlasSize (designed for 1024²)
  const s = atlasSize / 1024
  const rects: Array<[number, number, number, number]> = [
    [0, 0, Math.round(640 * s), Math.round(640 * s)], // 0: Front-Hero
    [Math.round(640 * s), 0, atlasSize - Math.round(640 * s), Math.round(384 * s)], // 1: -Z Back
    [Math.round(640 * s), Math.round(384 * s), Math.round(192 * s), Math.round(320 * s)], // 2: +X Outer
    [Math.round(832 * s), Math.round(384 * s), atlasSize - Math.round(832 * s), Math.round(320 * s)], // 3: +X Inner
    [Math.round(640 * s), Math.round(704 * s), Math.round(192 * s), atlasSize - Math.round(704 * s)], // 4: -X Outer
    [Math.round(832 * s), Math.round(704 * s), atlasSize - Math.round(832 * s), atlasSize - Math.round(704 * s)], // 5: -X Inner
    [0, Math.round(640 * s), Math.round(320 * s), Math.round(192 * s)], // 6: +Y Outer
    [0, Math.round(832 * s), Math.round(320 * s), atlasSize - Math.round(832 * s)], // 7: +Y Inner
    [Math.round(320 * s), Math.round(640 * s), Math.round(320 * s), Math.round(192 * s)], // 8: -Y Outer
    [Math.round(320 * s), Math.round(832 * s), Math.round(320 * s), atlasSize - Math.round(832 * s)], // 9: -Y Inner
  ]
  const chartToDir = [0, 1, 2, 2, 3, 3, 4, 4, 5, 5]
  const margin = Math.max(3, Math.round(6 * s))

  // Count faces per chart and split vertices per chart
  const chartFaceCounts = new Int32Array(10)
  for (let f = 0; f < faceCount; f++) chartFaceCounts[chartOfFace[f]!]!++

  const localMap = new Int32Array(vertCount)
  const chartVertLists: Int32Array[] = []
  let totalOutVerts = 0

  for (let cId = 0; cId < 10; cId++) {
    if (chartFaceCounts[cId]! === 0) {
      chartVertLists.push(new Int32Array(0))
      continue
    }
    localMap.fill(-1)
    let uCnt = 0
    for (let f = 0; f < faceCount; f++) {
      if (chartOfFace[f] !== cId) continue
      for (let k = 0; k < 3; k++) {
        const vi = indices[f * 3 + k]!
        if (localMap[vi] === -1) localMap[vi] = uCnt++
      }
    }
    const used = new Int32Array(uCnt)
    for (let vi = 0; vi < vertCount; vi++) {
      const li = localMap[vi]!
      if (li >= 0) used[li] = vi
    }
    chartVertLists.push(used)
    totalOutVerts += uCnt
  }

  const outPos = new Float32Array(totalOutVerts * 3)
  const outNorm = new Float32Array(totalOutVerts * 3)
  const outUv = new Float32Array(totalOutVerts * 2)
  const outCol = new Float32Array(totalOutVerts * 3)
  const outIndices = new Uint32Array(indices.length)

  const atlasRgb = new Uint8Array(atlasSize * atlasSize * 3)
  const atlasMask = new Uint8Array(atlasSize * atlasSize)
  const atlasZ = new Float32Array(atlasSize * atlasSize)
  atlasZ.fill(-1e9)
  const photoSampleTmp = new Float32Array(3)

  let vOffset = 0
  for (let cId = 0; cId < 10; cId++) {
    const used = chartVertLists[cId]!
    const uCnt = used.length
    if (uCnt === 0) continue

    localMap.fill(-1)
    const uc = new Float32Array(uCnt)
    const vc = new Float32Array(uCnt)
    const dc = new Float32Array(uCnt)
    const dId = chartToDir[cId]!

    let u0 = Infinity
    let u1 = -Infinity
    let v0 = Infinity
    let v1 = -Infinity

    for (let li = 0; li < uCnt; li++) {
      const vi = used[li]!
      localMap[vi] = li
      const o = vi * 3
      const outO = (vOffset + li) * 3
      outPos[outO] = posYup[o]!
      outPos[outO + 1] = posYup[o + 1]!
      outPos[outO + 2] = posYup[o + 2]!
      outNorm[outO] = normYup[o]!
      outNorm[outO + 1] = normYup[o + 1]!
      outNorm[outO + 2] = normYup[o + 2]!
      outCol[outO] = fallbackVertColors[o]!
      outCol[outO + 1] = fallbackVertColors[o + 1]!
      outCol[outO + 2] = fallbackVertColors[o + 2]!

      let pu: number
      let pv: number
      let pd: number
      if (dId === 0) {
        pu = uFront[vi]!
        pv = vFront[vi]!
        pd = posYup[o + 2]!
      } else {
        ;[pu, pv, pd] = projectDirection(dId, posYup[o]!, posYup[o + 1]!, posYup[o + 2]!)
      }
      uc[li] = pu
      vc[li] = pv
      dc[li] = pd
      if (pu < u0) u0 = pu
      if (pu > u1) u1 = pu
      if (pv < v0) v0 = pv
      if (pv > v1) v1 = pv
    }

    const [rx, ry, rw, rh] = rects[cId]!
    const uwAvail = Math.max(1, rw - 2 * margin)
    const uhAvail = Math.max(1, rh - 2 * margin)
    const sc = Math.min(uwAvail / Math.max(1e-6, u1 - u0), uhAvail / Math.max(1e-6, v1 - v0))
    const ox = rx + margin + (uwAvail - (u1 - u0) * sc) * 0.5
    const oy = ry + margin + (uhAvail - (v1 - v0) * sc) * 0.5

    const pxU = new Float32Array(uCnt)
    const pxV = new Float32Array(uCnt)
    const invAtlas = 1 / atlasSize
    for (let li = 0; li < uCnt; li++) {
      const x = ox + (uc[li]! - u0) * sc
      const y = oy + (vc[li]! - v0) * sc
      pxU[li] = x
      pxV[li] = y
      const uo = (vOffset + li) * 2
      outUv[uo] = x * invAtlas
      outUv[uo + 1] = y * invAtlas
    }

    // Rasterize all triangles of this chart into the atlas
    const maxRx = rx + rw - 1
    const maxRy = ry + rh - 1
    for (let f = 0; f < faceCount; f++) {
      if (chartOfFace[f] !== cId) continue
      const ga = indices[f * 3]!
      const gb = indices[f * 3 + 1]!
      const gc = indices[f * 3 + 2]!
      const la = localMap[ga]!
      const lb = localMap[gb]!
      const lc = localMap[gc]!
      outIndices[f * 3] = vOffset + la
      outIndices[f * 3 + 1] = vOffset + lb
      outIndices[f * 3 + 2] = vOffset + lc

      const x0 = pxU[la]!
      const y0 = pxV[la]!
      const d0 = dc[la]!
      const x1 = pxU[lb]!
      const y1 = pxV[lb]!
      const d1 = dc[lb]!
      const x2 = pxU[lc]!
      const y2 = pxV[lc]!
      const d2 = dc[lc]!

      const denom = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
      if (Math.abs(denom) < 1e-6) continue
      const invDenom = 1 / denom

      const minX = Math.max(rx, Math.floor(Math.min(x0, x1, x2)))
      const maxX = Math.min(maxRx, Math.ceil(Math.max(x0, x1, x2)))
      const minY = Math.max(ry, Math.floor(Math.min(y0, y1, y2)))
      const maxY = Math.min(maxRy, Math.ceil(Math.max(y0, y1, y2)))

      const tr0 = calTripoAo[ga * 3]!
      const tg0 = calTripoAo[ga * 3 + 1]!
      const tb0 = calTripoAo[ga * 3 + 2]!
      const tr1 = calTripoAo[gb * 3]!
      const tg1 = calTripoAo[gb * 3 + 1]!
      const tb1 = calTripoAo[gb * 3 + 2]!
      const tr2 = calTripoAo[gc * 3]!
      const tg2 = calTripoAo[gc * 3 + 1]!
      const tb2 = calTripoAo[gc * 3 + 2]!

      const nz0 = normYup[ga * 3 + 2]!
      const nz1 = normYup[gb * 3 + 2]!
      const nz2 = normYup[gc * 3 + 2]!
      const vis0 = frontVis[ga]!
      const vis1 = frontVis[gb]!
      const vis2 = frontVis[gc]!
      const ao0 = aoVert[ga]!
      const ao1 = aoVert[gb]!
      const ao2 = aoVert[gc]!
      const uf0 = uc[la]!
      const vf0 = vc[la]!
      const uf1 = uc[lb]!
      const vf1 = vc[lb]!
      const uf2 = uc[lc]!
      const vf2 = vc[lc]!

      for (let gy = minY; gy <= maxY; gy++) {
        const py = gy + 0.5
        const row = gy * atlasSize
        for (let gx = minX; gx <= maxX; gx++) {
          const px = gx + 0.5
          const w0Raw = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * invDenom
          if (w0Raw < -0.02) continue
          const w1Raw = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * invDenom
          if (w1Raw < -0.02) continue
          const w2Raw = 1 - w0Raw - w1Raw
          if (w2Raw < -0.02) continue

          let w0 = w0Raw < 0 ? 0 : w0Raw
          let w1 = w1Raw < 0 ? 0 : w1Raw
          let w2 = w2Raw < 0 ? 0 : w2Raw
          const wSum = w0 + w1 + w2
          if (wSum > 1e-6) {
            const invW = 1 / wSum
            w0 *= invW
            w1 *= invW
            w2 *= invW
          }

          const dv = w0 * d0 + w1 * d1 + w2 * d2
          const pIdx = row + gx
          if (dv <= atlasZ[pIdx]!) continue

          let r = w0 * tr0 + w1 * tr1 + w2 * tr2
          let g = w0 * tg0 + w1 * tg1 + w2 * tg2
          let b = w0 * tb0 + w1 * tb1 + w2 * tb2

          if (cId === 0) {
            const puF = w0 * uf0 + w1 * uf1 + w2 * uf2
            const pvF = w0 * vf0 + w1 * vf1 + w2 * vf2
            const aP = samplePhotoBilinear(
              projRgb,
              projAlpha,
              projSize,
              puF,
              pvF,
              photoSampleTmp,
              0,
            )
            const nzP = w0 * nz0 + w1 * nz1 + w2 * nz2
            const visP = w0 * vis0 + w1 * vis1 + w2 * vis2
            const aoP = w0 * ao0 + w1 * ao1 + w2 * ao2
            const frontAo = 1 - 0.5 * (1 - aoP)
            const blend = smoothstep(0.15, 0.45, nzP) * visP * smoothstep(0.4, 0.8, aP)
            const pr = clamp01(photoSampleTmp[0]! * frontAo)
            const pg = clamp01(photoSampleTmp[1]! * frontAo)
            const pb = clamp01(photoSampleTmp[2]! * frontAo)
            r = r * (1 - blend) + pr * blend
            g = g * (1 - blend) + pg * blend
            b = b * (1 - blend) + pb * blend
          }

          atlasZ[pIdx] = dv
          atlasMask[pIdx] = 1
          const po = pIdx * 3
          atlasRgb[po] = Math.round(clamp01(r) * 255)
          atlasRgb[po + 1] = Math.round(clamp01(g) * 255)
          atlasRgb[po + 2] = Math.round(clamp01(b) * 255)
        }
      }
    }

    vOffset += uCnt
  }

  // 6) Dilate painted pixels 6px outward into unpainted gutters (zero mipmap/seam bleed!)
  let curRgb = atlasRgb
  let nextRgb = new Uint8Array(atlasRgb.length)
  let curMask = atlasMask
  let nextMask = new Uint8Array(atlasMask.length)
  for (let pass = 0; pass < 6; pass++) {
    nextRgb.set(curRgb)
    nextMask.set(curMask)
    let changed = false
    for (let y = 0; y < atlasSize; y++) {
      const row = y * atlasSize
      for (let x = 0; x < atlasSize; x++) {
        const idx = row + x
        if (curMask[idx]) continue
        let r = 0
        let g = 0
        let b = 0
        let cnt = 0
        if (x > 0 && curMask[idx - 1]) {
          const o = (idx - 1) * 3
          r += curRgb[o]!
          g += curRgb[o + 1]!
          b += curRgb[o + 2]!
          cnt++
        }
        if (x + 1 < atlasSize && curMask[idx + 1]) {
          const o = (idx + 1) * 3
          r += curRgb[o]!
          g += curRgb[o + 1]!
          b += curRgb[o + 2]!
          cnt++
        }
        if (y > 0 && curMask[idx - atlasSize]) {
          const o = (idx - atlasSize) * 3
          r += curRgb[o]!
          g += curRgb[o + 1]!
          b += curRgb[o + 2]!
          cnt++
        }
        if (y + 1 < atlasSize && curMask[idx + atlasSize]) {
          const o = (idx + atlasSize) * 3
          r += curRgb[o]!
          g += curRgb[o + 1]!
          b += curRgb[o + 2]!
          cnt++
        }
        if (cnt > 0) {
          const o = idx * 3
          nextRgb[o] = Math.round(r / cnt)
          nextRgb[o + 1] = Math.round(g / cnt)
          nextRgb[o + 2] = Math.round(b / cnt)
          nextMask[idx] = 1
          changed = true
        }
      }
    }
    const sr = curRgb
    curRgb = nextRgb
    nextRgb = sr
    const sm = curMask
    curMask = nextMask
    nextMask = sm
    if (!changed) break
  }

  // Pack RGBA buffer for Three.js DataTexture & HTMLCanvasElement JPEG encoding
  const atlasRgba = new Uint8Array(atlasSize * atlasSize * 4)
  for (let i = 0; i < atlasSize * atlasSize; i++) {
    atlasRgba[i * 4] = curRgb[i * 3]!
    atlasRgba[i * 4 + 1] = curRgb[i * 3 + 1]!
    atlasRgba[i * 4 + 2] = curRgb[i * 3 + 2]!
    atlasRgba[i * 4 + 3] = 255
  }

  return {
    positions: outPos,
    normals: outNorm,
    uvs: outUv,
    colors: outCol,
    indices: outIndices,
    atlasRgba,
    atlasSize,
    alignmentIoU,
  }
}
