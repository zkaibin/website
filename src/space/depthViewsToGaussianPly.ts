/**
 * Multi-view Depth + Camera Pose → Surface-Aligned 2DGS / 3DGS Splat Synthesizer (.ply).
 *
 * Implements the exact Depth Anything 3 camera convention:
 * - `extrinsics[v]` is a 3×4 world-to-camera matrix `[R | t]` in OpenCV convention
 *   (+X right, +Y down, +Z forward).
 * - `intrinsics[v]` is a 3×3 pixel-space camera matrix `K`.
 * - `depths[v]` is positive scene depth `Z` in camera coordinates.
 *
 * Key quality improvements for Live Photo & video-to-3D-space:
 * 1. Exact Hero View-0 alignment (`M @ w2c0`, `M = diag(1, -1, -1, 1)`), exporting
 *    reconstructed `heroFovY`, `heroPosition`, `heroLookTarget`, and `baselineRatio`.
 * 2. Hero Z-buffer visibility & dynamic-subject ghost gating: secondary video frames
 *    only emit high-res surfels for disoccluded background, out-of-frustum regions,
 *    Hero silhouette tear gaps, and wide-angle backup surfaces — never muddying or
 *    ghosting the primary Hero view.
 * 3. Depth-adaptive octree-band deduplication (fine cells in foreground, coarse in
 *    background) + sharpest-view color winner (no blurry averaging across misaligned
 *    frames) + importance-ranked budget capping with scale compensation.
 * 4. True oriented 2D Gaussian Surfels (`scale_2 = -32 < -30`, Spark `enable2DGS: true`)
 *    with tight pixel-matched tangent radii (`0.58×`).
 */

import type { PackedSplats } from '@sparkjsdev/spark'
import { sampleGridBilinear } from '../lib/depthTiling'
import type { NormalizedIntrinsics } from './heroSurface'
import type { SynthesizedBackgroundLayer } from './heroDisocclusionFill'

const SH_C0 = 0.28209479177387814
/** Spark's LN_SCALE_ZERO threshold is -30; writing -32 activates true 2DGS surfels */
export const LN_SCALE_2DGS_ZERO = -32.0

export interface MultiViewGaussianInput {
  numViews: number
  width: number
  height: number
  /** [numViews * height * width] positive depth values */
  depths: Float32Array
  /** [numViews * height * width] per-pixel confidence values */
  confidences: Float32Array
  /** [numViews * 12] row-major 3×4 world-to-camera matrices */
  extrinsics: Float32Array
  /** [numViews * 9] row-major 3×3 camera intrinsics matrices */
  intrinsics: Float32Array
  /** [numViews * height * width * 3] sRGB uint8 colors */
  rgbFrames: Uint8Array
  /** Optional per-view sharpness scores for sharpest-view color winner */
  viewSharpness?: readonly number[]
  /** Drop bottom fraction of confidence scores on secondary views (default 0.12) */
  confDropPercentile?: number
  /** Cap total output splats (default 220_000) */
  maxSplats?: number
  /** Emit flat 2DGS surfels (`scale_2 = -32`) for Spark `enable2DGS: true` (default true) */
  use2DGS?: boolean
}

export interface SynthesizedGaussianSpace {
  plyBytes: Uint8Array
  splatCount: number
  cameraTrajectory: Array<[number, number, number]>
  sceneRadius: number
  heroFovY: number
  heroPosition: [number, number, number]
  heroLookTarget: [number, number, number]
  medianDepth: number
  baselineRatio: number
  medOffset: [number, number, number]
  heroIntrinsicsNorm: NormalizedIntrinsics
}

export type SecondaryPointClass =
  | 'behind-camera'
  | 'out-of-frustum'
  | 'hero-tear-fill'
  | 'disoccluded'
  | 'dynamic-ghost'
  | 'hero-visible'

export interface ViewCameraModel {
  camToAligned: Float64Array
  camCenter: [number, number, number]
  invFx: number
  invFy: number
  cx: number
  cy: number
  focal: number
  intrinsicsNorm: NormalizedIntrinsics
}

export interface AlignedSceneGeometry {
  viewCameras: ViewCameraModel[]
  rawCamCenters: Array<[number, number, number]>
  cameraTrajectory: Array<[number, number, number]>
  medOffset: [number, number, number]
  heroPosition: [number, number, number]
  heroLookTarget: [number, number, number]
  heroFovY: number
  heroIntrinsicsNorm: NormalizedIntrinsics
  medianDepth: number
  minDepth: number
  maxDepth: number
  avgFocal: number
  sceneRadius: number
  baselineRatio: number
  /** Max horizontal camera arc around the Hero look target (degrees) */
  angularSpanDeg: number
  confThreshold: number
}

type Mat4 = Float64Array // 16 elements, row-major

function asHomogeneous44(ext34: Float32Array, offset: number): Mat4 {
  const m = new Float64Array(16)
  m[0] = ext34[offset + 0]!
  m[1] = ext34[offset + 1]!
  m[2] = ext34[offset + 2]!
  m[3] = ext34[offset + 3]!
  m[4] = ext34[offset + 4]!
  m[5] = ext34[offset + 5]!
  m[6] = ext34[offset + 6]!
  m[7] = ext34[offset + 7]!
  m[8] = ext34[offset + 8]!
  m[9] = ext34[offset + 9]!
  m[10] = ext34[offset + 10]!
  m[11] = ext34[offset + 11]!
  m[15] = 1
  return m
}

function mulMat4(a: Mat4, b: Mat4): Mat4 {
  const out = new Float64Array(16)
  for (let r = 0; r < 4; r++) {
    const r4 = r * 4
    for (let c = 0; c < 4; c++) {
      out[r4 + c] =
        a[r4]! * b[c]! +
        a[r4 + 1]! * b[4 + c]! +
        a[r4 + 2]! * b[8 + c]! +
        a[r4 + 3]! * b[12 + c]!
    }
  }
  return out
}

/** Exact inverse of an affine 4×4 matrix (`[A | t; 0 0 0 1]`). */
export function invertAffine44(m: Mat4): Mat4 {
  const a00 = m[0]!, a01 = m[1]!, a02 = m[2]!, tx = m[3]!
  const a10 = m[4]!, a11 = m[5]!, a12 = m[6]!, ty = m[7]!
  const a20 = m[8]!, a21 = m[9]!, a22 = m[10]!, tz = m[11]!

  const c00 = a11 * a22 - a12 * a21
  const c01 = -(a10 * a22 - a12 * a20)
  const c02 = a10 * a21 - a11 * a20
  const det = a00 * c00 + a01 * c01 + a02 * c02

  const inv = new Float64Array(16)
  inv[15] = 1

  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) {
    inv[0] = a00; inv[1] = a10; inv[2] = a20
    inv[4] = a01; inv[5] = a11; inv[6] = a21
    inv[8] = a02; inv[9] = a12; inv[10] = a22
  } else {
    const invDet = 1 / det
    inv[0] = c00 * invDet
    inv[1] = -(a01 * a22 - a02 * a21) * invDet
    inv[2] = (a01 * a12 - a02 * a11) * invDet
    inv[4] = c01 * invDet
    inv[5] = (a00 * a22 - a02 * a20) * invDet
    inv[6] = -(a00 * a12 - a02 * a10) * invDet
    inv[8] = c02 * invDet
    inv[9] = -(a00 * a21 - a01 * a20) * invDet
    inv[10] = (a00 * a11 - a01 * a10) * invDet
  }

  inv[3] = -(inv[0] * tx + inv[1] * ty + inv[2] * tz)
  inv[7] = -(inv[4] * tx + inv[5] * ty + inv[6] * tz)
  inv[11] = -(inv[8] * tx + inv[9] * ty + inv[10] * tz)
  return inv
}

/**
 * Convert an orthonormal 3×3 rotation matrix with columns `(t1, t2, n)`
 * into a unit quaternion `(w, x, y, z)` in INRIA 3DGS convention (`rot_0..3`).
 */
export function basisToQuaternion(
  t1x: number, t1y: number, t1z: number,
  t2x: number, t2y: number, t2z: number,
  nx: number, ny: number, nz: number,
): [number, number, number, number] {
  const m00 = t1x, m01 = t2x, m02 = nx
  const m10 = t1y, m11 = t2y, m12 = ny
  const m20 = t1z, m21 = t2z, m22 = nz

  const trace = m00 + m11 + m22
  let w: number, x: number, y: number, z: number
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0)
    w = 0.25 / s
    x = (m21 - m12) * s
    y = (m02 - m20) * s
    z = (m10 - m01) * s
  } else if (m00 > m11 && m00 > m22) {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + m00 - m11 - m22))
    w = (m21 - m12) / s
    x = 0.25 * s
    y = (m01 + m10) / s
    z = (m02 + m20) / s
  } else if (m11 > m22) {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + m11 - m00 - m22))
    w = (m02 - m20) / s
    x = (m01 + m10) / s
    y = 0.25 * s
    z = (m12 + m21) / s
  } else {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + m22 - m00 - m11))
    w = (m10 - m01) / s
    x = (m02 + m20) / s
    y = (m12 + m21) / s
    z = 0.25 * s
  }

  const norm = Math.hypot(w, x, y, z) || 1
  return [w / norm, x / norm, y / norm, z / norm]
}

function percentileSorted(sorted: Float32Array, p: number): number {
  if (sorted.length === 0) return 0
  const idx = Math.min(
    sorted.length - 1,
    Math.max(0, Math.floor(p * (sorted.length - 1))),
  )
  return sorted[idx]!
}

/**
 * Compute vertical FOV in degrees from camera focal length `fy` and image height,
 * clamped to a sensible photographic range `[25°, 80°]`.
 */
export function computeHeroFovY(fy: number, height: number): number {
  if (!Number.isFinite(fy) || Math.abs(fy) < 1 || !Number.isFinite(height) || height <= 0) {
    return 54
  }
  const rad = 2 * Math.atan(height / (2 * Math.abs(fy)))
  const deg = (rad * 180) / Math.PI
  return Math.max(25, Math.min(80, deg))
}

/**
 * Compute normalized camera baseline span relative to median scene depth.
 * Small-baseline Live Photos typically have `baselineRatio < 0.25`; wide
 * panning room walks have `baselineRatio >= 0.25`.
 */
export function computeBaselineRatio(
  cameraTrajectory: readonly [number, number, number][],
  medianDepth: number,
): number {
  if (cameraTrajectory.length < 2) return 0
  let maxDist = 0
  for (let i = 0; i < cameraTrajectory.length; i++) {
    const a = cameraTrajectory[i]!
    for (let j = i + 1; j < cameraTrajectory.length; j++) {
      const b = cameraTrajectory[j]!
      const d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
      if (d > maxDist) maxDist = d
    }
  }
  return maxDist / Math.max(0.1, medianDepth)
}

/**
 * Horizontal yaw (degrees) of a camera around a look-at target, measured in the
 * XZ plane. 0° is the Hero optical-axis side (camera sits at higher Z than the
 * look target, viewing along -Z); +90° is camera to the +X side of the subject.
 */
export function computeCameraYawDegrees(
  camCenter: readonly [number, number, number],
  lookTarget: readonly [number, number, number] = [0, 0, 0],
): number {
  const dx = camCenter[0] - lookTarget[0]
  const dz = camCenter[2] - lookTarget[2]
  return (Math.atan2(dx, dz) * 180) / Math.PI
}

/**
 * Horizontal angular span (degrees) of cameras around a look-at target.
 * Multi-angle photo bursts that walk around a playground / room typically
 * exceed ~45° even when baselineRatio is only moderate.
 *
 * Uses the open yaw arc for ordinary walk-arounds. When cameras surround the
 * subject (wrap-around gap no larger than the open arc), reports the covered
 * ring `360 - maxGap` so full orbits score near 360°.
 */
export function computeAngularSpanDegrees(
  camCenters: readonly (readonly [number, number, number])[],
  lookTarget: readonly [number, number, number] = [0, 0, 0],
): number {
  if (camCenters.length < 2) return 0
  const yaws = camCenters
    .map((c) => computeCameraYawDegrees(c, lookTarget))
    .sort((a, b) => a - b)
  const openArc = yaws[yaws.length - 1]! - yaws[0]!
  if (yaws.length < 3) return Math.max(0, Math.min(360, openArc))

  let maxGap = 0
  for (let i = 0; i < yaws.length - 1; i++) {
    maxGap = Math.max(maxGap, yaws[i + 1]! - yaws[i]!)
  }
  const wrapGap = 360 - openArc
  maxGap = Math.max(maxGap, wrapGap)
  const covered = 360 - maxGap
  // Surrounding ring: empty sector is not dominant → use covered span
  if (wrapGap <= openArc * 0.65 && covered >= openArc) {
    return Math.max(0, Math.min(360, covered))
  }
  return Math.max(0, Math.min(360, openArc))
}

/**
 * Keep Hero at slot 0; sort secondary views by yaw so fusion + auto-tour
 * walk around the scene instead of following arbitrary file order.
 */
export function orderSecondaryViewIndicesByYaw(
  camCenters: readonly (readonly [number, number, number])[],
  lookTarget: readonly [number, number, number] = [0, 0, 0],
): number[] {
  const n = camCenters.length
  if (n <= 1) return n === 1 ? [0] : []
  if (n === 2) return [0, 1]
  const secondary = Array.from({ length: n - 1 }, (_, i) => i + 1)
  secondary.sort((a, b) => {
    const ya = computeCameraYawDegrees(camCenters[a]!, lookTarget)
    const yb = computeCameraYawDegrees(camCenters[b]!, lookTarget)
    return ya - yb
  })
  return [0, ...secondary]
}

/**
 * Reorder multi-view DA3 buffers so View 0 stays Hero and secondary slots
 * follow `order` (a permutation of `[0..numViews)` with `order[0] === 0`).
 */
export function permuteMultiViewDa3Buffers(params: {
  order: readonly number[]
  pixelsPerView: number
  depths: Float32Array
  confidences: Float32Array
  extrinsics: Float32Array
  intrinsics: Float32Array
}): {
  depths: Float32Array
  confidences: Float32Array
  extrinsics: Float32Array
  intrinsics: Float32Array
} {
  const { order, pixelsPerView, depths, confidences, extrinsics, intrinsics } =
    params
  const n = order.length
  if (n <= 1 || (order[0] === 0 && order.every((v, i) => v === i))) {
    return { depths, confidences, extrinsics, intrinsics }
  }

  const outDepths = new Float32Array(n * pixelsPerView)
  const outConf = new Float32Array(n * pixelsPerView)
  const outExt = new Float32Array(n * 12)
  const outInt = new Float32Array(n * 9)
  for (let dst = 0; dst < n; dst++) {
    const src = order[dst]!
    outDepths.set(
      depths.subarray(src * pixelsPerView, (src + 1) * pixelsPerView),
      dst * pixelsPerView,
    )
    outConf.set(
      confidences.subarray(src * pixelsPerView, (src + 1) * pixelsPerView),
      dst * pixelsPerView,
    )
    outExt.set(extrinsics.subarray(src * 12, (src + 1) * 12), dst * 12)
    outInt.set(intrinsics.subarray(src * 9, (src + 1) * 9), dst * 9)
  }
  return {
    depths: outDepths,
    confidences: outConf,
    extrinsics: outExt,
    intrinsics: outInt,
  }
}

/**
 * True when the capture spans enough angle / baseline for side-view 2DGS
 * backup surfaces (multi-photo walk-arounds and wide pans).
 */
export function shouldEnableWideCoverage(params: {
  baselineRatio: number
  angularSpanDeg: number
  numViews: number
  isPhotoBurst?: boolean
}): boolean {
  const { baselineRatio, angularSpanDeg, numViews, isPhotoBurst } = params
  if (numViews < 2) return false
  if (baselineRatio >= 0.25) return true
  if (angularSpanDeg >= 40) return true
  if (isPhotoBurst && numViews >= 4 && (baselineRatio >= 0.14 || angularSpanDeg >= 28)) {
    return true
  }
  return false
}

/**
 * Pick default navigation mode from camera baseline:
 * - Narrow-baseline Live Photos (`baselineRatio < 0.25`): `'orbit'` (Parallax / Orbit
 *   centered on Hero subject so users immediately enjoy crisp 3D depth without
 *   flying into void; Walk remains one tap away).
 * - Wide-baseline panning clips (`baselineRatio >= 0.25`): `'walk'`.
 * - Multi-photo bursts with large angular span also default to `'walk'`.
 */
export function recommendedNavModeForBaseline(
  baselineRatio: number,
  angularSpanDeg = 0,
): 'orbit' | 'walk' {
  if (baselineRatio >= 0.25 || angularSpanDeg >= 45) return 'walk'
  return 'orbit'
}

/**
 * Depth-adaptive spatial hash key (octree depth bands).
 * Cell size scales proportionally to distance `r` from Hero camera (`~0.82 * r / focal`),
 * preserving fine detail on close foreground subjects while cleanly deduplicating
 * redundant background splats across views.
 */
export function computeDepthAdaptiveCellKey(
  wx: number,
  wy: number,
  wz: number,
  medianDepth: number,
  avgFocal: number,
  densityScale = 0.82,
): string {
  const r = Math.max(medianDepth * 0.1, Math.hypot(wx, wy, wz))
  const band = Math.max(-4, Math.min(6, Math.floor(Math.log2(r / Math.max(1e-3, medianDepth)))))
  const bandDepth = Math.max(1e-3, medianDepth * Math.pow(2, band))
  const cellSize = Math.max(1e-4, (bandDepth / Math.max(30, avgFocal)) * densityScale)
  const invCell = 1 / cellSize
  const vx = Math.round(wx * invCell)
  const vy = Math.round(wy * invCell)
  const vz = Math.round(wz * invCell)
  return `${band}:${vx},${vy},${vz}`
}

/**
 * Classify a 3D point unprojected from a secondary view against Hero View 0's
 * depth buffer & silhouette tear mask (in uncentered aligned OpenGL coordinates,
 * where Hero camera sits at origin `(0, 0, 0)` looking along `-Z`).
 */
export function classifySecondaryPointAgainstHero(params: {
  wx: number
  wy: number
  wz: number
  heroDepth: Float32Array
  heroTearMask: Uint8Array
  heroWidth: number
  heroHeight: number
  heroIntrinsicsNorm: NormalizedIntrinsics
}): SecondaryPointClass {
  const {
    wx,
    wy,
    wz,
    heroDepth,
    heroTearMask,
    heroWidth,
    heroHeight,
    heroIntrinsicsNorm,
  } = params

  const zProj = -wz
  if (!Number.isFinite(zProj) || zProj <= 1e-4) {
    return 'behind-camera'
  }

  const u = (wx / zProj) * heroIntrinsicsNorm.fxNorm + heroIntrinsicsNorm.cxNorm
  const v = (-wy / zProj) * heroIntrinsicsNorm.fyNorm + heroIntrinsicsNorm.cyNorm

  if (u < 0 || u >= 1 || v < 0 || v >= 1) {
    return 'out-of-frustum'
  }

  const px = Math.min(heroWidth - 1, Math.max(0, Math.round(u * (heroWidth - 1))))
  const py = Math.min(heroHeight - 1, Math.max(0, Math.round(v * (heroHeight - 1))))
  const heroZ = sampleGridBilinear(heroDepth, heroWidth, heroHeight, u, v)
  if (!Number.isFinite(heroZ) || heroZ <= 1e-4) {
    return 'hero-tear-fill'
  }

  // Strictly floating in front of Hero geometry → likely moving subject in Live Photo
  if (zProj < heroZ * 0.92) {
    return 'dynamic-ghost'
  }

  // Behind a Hero depth discontinuity tear edge → allow filling silhouette cracks
  if (heroTearMask[py * heroWidth + px] === 1 && zProj >= heroZ * 0.95) {
    return 'hero-tear-fill'
  }

  // True disocclusion behind Hero foreground surface
  if (zProj > heroZ * 1.055) {
    return 'disoccluded'
  }

  return 'hero-visible'
}

/**
 * Build aligned View-0 OpenGL camera models, median scene center, hero framing,
 * and baseline metrics from DA3 outputs + refined Hero depth.
 */
export function buildAlignedSceneGeometry(params: {
  numViews: number
  da3Width: number
  da3Height: number
  depths: Float32Array
  confidences: Float32Array
  extrinsics: Float32Array
  intrinsics: Float32Array
  heroDepth?: Float32Array
  heroDepthWidth?: number
  heroDepthHeight?: number
  confDropPercentile?: number
}): AlignedSceneGeometry {
  const {
    numViews,
    da3Width,
    da3Height,
    depths,
    confidences,
    extrinsics,
    intrinsics,
  } = params
  const confDropPercentile = params.confDropPercentile ?? 0.12
  const pixelsPerView = da3Width * da3Height
  const totalPixels = numViews * pixelsPerView

  // 1. Global confidence floor (used for secondary views) & depth range
  const sampleStride = Math.max(1, Math.floor(totalPixels / 16_384))
  const confSamples: number[] = []
  const depthSamples: number[] = []
  for (let i = 0; i < totalPixels; i += sampleStride) {
    const d = depths[i]!
    const c = confidences[i]!
    if (Number.isFinite(d) && d > 1e-4 && Number.isFinite(c)) {
      confSamples.push(c)
      depthSamples.push(d)
    }
  }
  if (depthSamples.length === 0) {
    throw new Error('Depth model returned no finite depth values.')
  }
  const confArr = Float32Array.from(confSamples).sort()
  const depthArr = Float32Array.from(depthSamples).sort()
  const confThreshold = percentileSorted(confArr, confDropPercentile)
  const medianDepth = Math.max(1e-3, percentileSorted(depthArr, 0.5))
  const maxDepth = Math.max(
    medianDepth * 4.5,
    percentileSorted(depthArr, 0.985) * 1.35,
  )
  const minDepth = Math.max(1e-3, percentileSorted(depthArr, 0.005) * 0.5)

  // 2. Camera-0 OpenGL alignment: alignNoCenter = diag(1, -1, -1, 1) @ w2c0
  const w2c0 = asHomogeneous44(extrinsics, 0)
  const cvToGl = new Float64Array(16)
  cvToGl[0] = 1
  cvToGl[5] = -1
  cvToGl[10] = -1
  cvToGl[15] = 1
  const alignNoCenter = mulMat4(cvToGl, w2c0)

  const viewCameras: ViewCameraModel[] = []
  const rawCamCenters: Array<[number, number, number]> = []

  for (let v = 0; v < numViews; v++) {
    const w2c = asHomogeneous44(extrinsics, v * 12)
    const c2w = invertAffine44(w2c)
    const camToAligned = mulMat4(alignNoCenter, c2w)
    const camCenter: [number, number, number] = [
      camToAligned[3]!,
      camToAligned[7]!,
      camToAligned[11]!,
    ]
    rawCamCenters.push(camCenter)

    const kOff = v * 9
    const fxRaw = intrinsics[kOff + 0]!
    const fyRaw = intrinsics[kOff + 4]!
    const cxRaw = intrinsics[kOff + 2]!
    const cyRaw = intrinsics[kOff + 5]!
    const rawValid =
      Number.isFinite(fxRaw) &&
      Math.abs(fxRaw) > 1 &&
      Number.isFinite(fyRaw) &&
      Math.abs(fyRaw) > 1
    // Keep fx/fy consistent with the valid photographic FOV range [25°, 80°]
    // so Hero mesh unprojection and PerspectiveCamera FOV match 1:1 even on
    // low-parallax or flat synthetic inputs.
    const minFy = da3Height / (2 * Math.tan((40 * Math.PI) / 180)) // 80° max FOV
    const maxFy = da3Height / (2 * Math.tan((12.5 * Math.PI) / 180)) // 25° min FOV
    const fyUnclamped = rawValid ? Math.abs(fyRaw) : da3Height * 0.9
    const fy = Math.max(minFy, Math.min(maxFy, fyUnclamped))
    const focalScale = fy / Math.max(1e-4, fyUnclamped)
    const fx = rawValid ? Math.abs(fxRaw) * focalScale : da3Width * 0.9
    const cx = Number.isFinite(cxRaw) && cxRaw > 0 && cxRaw < da3Width ? cxRaw : da3Width * 0.5
    const cy = Number.isFinite(cyRaw) && cyRaw > 0 && cyRaw < da3Height ? cyRaw : da3Height * 0.5

    viewCameras.push({
      camToAligned,
      camCenter,
      invFx: 1 / fx,
      invFy: 1 / fy,
      cx,
      cy,
      focal: 0.5 * (fx + fy),
      intrinsicsNorm: {
        fxNorm: fx / da3Width,
        fyNorm: fy / da3Height,
        cxNorm: cx / da3Width,
        cyNorm: cy / da3Height,
      },
    })
  }

  const avgFocal =
    viewCameras.reduce((acc, c) => acc + c.focal, 0) / Math.max(1, numViews)
  const heroCam = viewCameras[0]!
  const heroIntrinsicsNorm = heroCam.intrinsicsNorm
  const heroFovY = computeHeroFovY(1 / heroCam.invFy, da3Height)

  // 3. Estimate scene median coordinate & radius from Hero view unprojection
  const hDepth = params.heroDepth ?? depths.subarray(0, pixelsPerView)
  const hW = params.heroDepthWidth ?? da3Width
  const hH = params.heroDepthHeight ?? da3Height
  const statStep = Math.max(1, Math.floor(Math.sqrt((hW * hH) / 2048)))
  const xs: number[] = []
  const ys: number[] = []
  const zs: number[] = []
  const invFxN = 1 / heroIntrinsicsNorm.fxNorm
  const invFyN = 1 / heroIntrinsicsNorm.fyNorm

  for (let y = 0; y < hH; y += statStep) {
    const v = hH <= 1 ? 0.5 : y / (hH - 1)
    const rayY = (v - heroIntrinsicsNorm.cyNorm) * invFyN
    for (let x = 0; x < hW; x += statStep) {
      const d = hDepth[y * hW + x]!
      if (!Number.isFinite(d) || d < minDepth || d > maxDepth) continue
      const u = hW <= 1 ? 0.5 : x / (hW - 1)
      xs.push((u - heroIntrinsicsNorm.cxNorm) * invFxN * d)
      ys.push(-rayY * d)
      zs.push(-d)
    }
  }

  const sxArr = Float32Array.from(xs).sort()
  const syArr = Float32Array.from(ys).sort()
  const szArr = Float32Array.from(zs).sort()
  const medX = sxArr.length > 0 ? percentileSorted(sxArr, 0.5) : 0
  const medY = syArr.length > 0 ? percentileSorted(syArr, 0.5) : 0
  const medZ = szArr.length > 0 ? percentileSorted(szArr, 0.5) : -medianDepth
  const extentX = sxArr.length > 1 ? Math.max(1e-3, percentileSorted(sxArr, 0.95) - percentileSorted(sxArr, 0.05)) : medianDepth
  const extentY = syArr.length > 1 ? Math.max(1e-3, percentileSorted(syArr, 0.95) - percentileSorted(syArr, 0.05)) : medianDepth
  const extentZ = szArr.length > 1 ? Math.max(1e-3, percentileSorted(szArr, 0.95) - percentileSorted(szArr, 0.05)) : medianDepth
  const sceneRadius = Math.max(0.25, Math.hypot(extentX, extentY, extentZ) * 0.5)

  const cameraTrajectory: Array<[number, number, number]> = rawCamCenters.map(
    ([cx, cy, cz]) => [cx - medX, cy - medY, cz - medZ],
  )
  const heroPosition: [number, number, number] = cameraTrajectory[0] ?? [-medX, -medY, -medZ]
  // Strictly along Hero Camera 0's optical axis (-Z in aligned OpenGL world) at medianDepth
  const heroLookTarget: [number, number, number] = [
    heroPosition[0],
    heroPosition[1],
    heroPosition[2] - medianDepth,
  ]
  const baselineRatio = computeBaselineRatio(cameraTrajectory, medianDepth)
  const angularSpanDeg = computeAngularSpanDegrees(
    cameraTrajectory,
    heroLookTarget,
  )

  return {
    viewCameras,
    rawCamCenters,
    cameraTrajectory,
    medOffset: [medX, medY, medZ],
    heroPosition,
    heroLookTarget,
    heroFovY,
    heroIntrinsicsNorm,
    medianDepth,
    minDepth,
    maxDepth,
    avgFocal,
    sceneRadius,
    baselineRatio,
    angularSpanDeg,
    confThreshold,
  }
}

/**
 * Edge-preserving bilinear depth sample: if the 4 surrounding DA3 depth texels
 * cross a sharp discontinuity (>10% jump), falls back to nearest texel so
 * upsampled secondary pixels never float in mid-air across silhouettes.
 */
function sampleDepthEdgePreserving(
  depth: Float32Array,
  width: number,
  height: number,
  u: number,
  v: number,
): number {
  const x = Math.min(width - 1, Math.max(0, u * (width - 1)))
  const y = Math.min(height - 1, Math.max(0, v * (height - 1)))
  const x0 = Math.floor(x)
  const y0 = Math.floor(y)
  const x1 = Math.min(width - 1, x0 + 1)
  const y1 = Math.min(height - 1, y0 + 1)
  const tx = x - x0
  const ty = y - y0

  const d00 = depth[y0 * width + x0]!
  const d10 = depth[y0 * width + x1]!
  const d01 = depth[y1 * width + x0]!
  const d11 = depth[y1 * width + x1]!
  const minD = Math.min(d00, d10, d01, d11)
  const maxD = Math.max(d00, d10, d01, d11)

  if (minD <= 1e-4 || maxD / minD > 1.1) {
    const nx = tx < 0.5 ? x0 : x1
    const ny = ty < 0.5 ? y0 : y1
    return depth[ny * width + nx]!
  }

  return (
    (d00 * (1 - tx) + d10 * tx) * (1 - ty) +
    (d01 * (1 - tx) + d11 * tx) * ty
  )
}

interface EncodedSplatBuffers {
  count: number
  /** Optional per-splat unit tangent along local +u (aligns scale_0 with the surface) */
  vTan?: Float32Array
  vPos: Float32Array
  vCol: Float32Array
  vNorm: Float32Array
  vScale: Float32Array
  vOpacity: Float32Array
  vScore: Float32Array
}

export interface PlyCameraMeta {
  heroPosition?: [number, number, number]
  heroLookTarget?: [number, number, number]
  heroFovY?: number
  baselineRatio?: number
  heroAspect?: number
}

/** Invisible (opacity ≈ 0) splat whose position carries Hero camera values; survives SPZ. */
export interface CameraAnchor {
  position: [number, number, number]
  /** Identifies the anchor role: 0 = Hero position, 1 = look target, 2 = fov/aspect/baseline */
  role: 0 | 1 | 2
}

export const CAMERA_ANCHOR_LOG_SCALE_BASE = -10

export function cameraAnchorsFromMeta(meta: PlyCameraMeta): CameraAnchor[] {
  if (!meta.heroPosition || !meta.heroLookTarget) return []
  return [
    { position: meta.heroPosition, role: 0 },
    { position: meta.heroLookTarget, role: 1 },
    {
      position: [
        meta.heroFovY ?? 0,
        meta.heroAspect ?? 0,
        meta.baselineRatio ?? 0,
      ],
      role: 2,
    },
  ]
}

function encodePlyFromBuffers(params: {
  buffers: EncodedSplatBuffers
  medOffset: [number, number, number]
  sceneRadius: number
  maxSplats: number
  use2DGS: boolean
  cameraMeta?: PlyCameraMeta
  anchors?: CameraAnchor[]
}): { plyBytes: Uint8Array; splatCount: number } {
  const { buffers, medOffset, sceneRadius, maxSplats, use2DGS, cameraMeta } = params
  const anchors = params.anchors ?? []
  const { count, vPos, vCol, vNorm, vScale, vOpacity, vScore, vTan } = buffers

  // Importance-ranked selection with scale compensation when over budget
  let selectedIndices: Uint32Array
  let scaleBoost = 1.0
  if (count <= maxSplats) {
    selectedIndices = new Uint32Array(count)
    for (let i = 0; i < count; i++) selectedIndices[i] = i
  } else {
    // Score quantile filter + deterministic hash tie-breaker (avoids scanline stripe holes!)
    const sampleN = Math.min(count, 8192)
    const sampleScores = new Float32Array(sampleN)
    for (let i = 0; i < sampleN; i++) {
      sampleScores[i] = vScore[Math.floor((i * count) / sampleN)]!
    }
    sampleScores.sort()
    const keepFrac = maxSplats / count
    const scoreCutoff = percentileSorted(sampleScores, Math.max(0, 1 - keepFrac * 1.08))

    const picked = new Uint32Array(maxSplats)
    let outIdx = 0
    // First pass: keep highest-score splats with deterministic Knuth hash mixing
    const step = count / maxSplats
    for (let i = 0; i < count && outIdx < maxSplats; i++) {
      if (vScore[i]! > scoreCutoff) {
        picked[outIdx++] = i
      }
    }
    // Fill remaining slots evenly across hash-shuffled indices if ties left room
    if (outIdx < maxSplats) {
      const needed = maxSplats - outIdx
      const fillStride = count / needed
      for (let k = 0; k < needed && outIdx < maxSplats; k++) {
        const idx = Math.min(count - 1, Math.floor((k + 0.5) * fillStride))
        if (vScore[idx]! <= scoreCutoff) {
          picked[outIdx++] = idx
        }
      }
    }
    selectedIndices = picked.subarray(0, outIdx)
    scaleBoost = Math.min(1.45, Math.sqrt(step))
  }

  const outCount = selectedIndices.length
  const metaComments: string[] = []
  if (cameraMeta?.heroPosition) {
    const [hx, hy, hz] = cameraMeta.heroPosition
    metaComments.push(
      `comment photo3d_hero_pos ${hx.toFixed(5)} ${hy.toFixed(5)} ${hz.toFixed(5)}`,
    )
  }
  if (cameraMeta?.heroLookTarget) {
    const [tx, ty, tz] = cameraMeta.heroLookTarget
    metaComments.push(
      `comment photo3d_hero_target ${tx.toFixed(5)} ${ty.toFixed(5)} ${tz.toFixed(5)}`,
    )
  }
  if (typeof cameraMeta?.heroFovY === 'number' && Number.isFinite(cameraMeta.heroFovY)) {
    metaComments.push(`comment photo3d_hero_fov ${cameraMeta.heroFovY.toFixed(3)}`)
  }
  if (
    typeof cameraMeta?.baselineRatio === 'number' &&
    Number.isFinite(cameraMeta.baselineRatio)
  ) {
    metaComments.push(
      `comment photo3d_baseline_ratio ${cameraMeta.baselineRatio.toFixed(5)}`,
    )
  }
  if (typeof cameraMeta?.heroAspect === 'number' && Number.isFinite(cameraMeta.heroAspect)) {
    metaComments.push(`comment photo3d_hero_aspect ${cameraMeta.heroAspect.toFixed(5)}`)
  }
  const headerText = [
    'ply',
    'format binary_little_endian 1.0',
    'comment coordinate_system opengl_y_up',
    ...metaComments,
    `element vertex ${outCount + anchors.length}`,
    'property float x',
    'property float y',
    'property float z',
    'property float f_dc_0',
    'property float f_dc_1',
    'property float f_dc_2',
    'property float opacity',
    'property float scale_0',
    'property float scale_1',
    'property float scale_2',
    'property float rot_0',
    'property float rot_1',
    'property float rot_2',
    'property float rot_3',
    'end_header',
    '',
  ].join('\n')

  const headerBytes = new TextEncoder().encode(headerText)
  const bytesPerSplat = 14 * 4
  const plyBytes = new Uint8Array(
    headerBytes.byteLength + (outCount + anchors.length) * bytesPerSplat,
  )
  plyBytes.set(headerBytes, 0)

  const outView = new DataView(
    plyBytes.buffer,
    plyBytes.byteOffset + headerBytes.byteLength,
    (outCount + anchors.length) * bytesPerSplat,
  )

  const [medX, medY, medZ] = medOffset
  const scaleMin = Math.max(1e-4, sceneRadius * 0.0005)
  const scaleMax = Math.max(0.02, sceneRadius * 0.09)

  for (let i = 0; i < outCount; i++) {
    const src = selectedIndices[i]!
    const x = vPos[src * 3]! - medX
    const y = vPos[src * 3 + 1]! - medY
    const z = vPos[src * 3 + 2]! - medZ

    const r = vCol[src * 3]!
    const g = vCol[src * 3 + 1]!
    const b = vCol[src * 3 + 2]!

    let nx = vNorm[src * 3]!
    let ny = vNorm[src * 3 + 1]!
    let nz = vNorm[src * 3 + 2]!
    const nLen = Math.hypot(nx, ny, nz)
    if (nLen > 1e-6) {
      nx /= nLen
      ny /= nLen
      nz /= nLen
    } else {
      nx = 0
      ny = 0
      nz = 1
    }

    let t1x = 0
    let t1y = 0
    let t1z = 0
    let haveTangent = false
    if (vTan) {
      const tx = vTan[src * 3]!
      const ty = vTan[src * 3 + 1]!
      const tz = vTan[src * 3 + 2]!
      const dot = tx * nx + ty * ny + tz * nz
      t1x = tx - dot * nx
      t1y = ty - dot * ny
      t1z = tz - dot * nz
      const t1Len = Math.hypot(t1x, t1y, t1z)
      if (t1Len > 1e-6) {
        t1x /= t1Len
        t1y /= t1Len
        t1z /= t1Len
        haveTangent = true
      }
    }
    if (!haveTangent) {
      const refX = Math.abs(ny) < 0.9 ? 0 : 1
      const refY = Math.abs(ny) < 0.9 ? 1 : 0
      const refZ = 0
      t1x = refY * nz - refZ * ny
      t1y = refZ * nx - refX * nz
      t1z = refX * ny - refY * nx
      const t1Len = Math.hypot(t1x, t1y, t1z) || 1
      t1x /= t1Len
      t1y /= t1Len
      t1z /= t1Len
    }

    const t2x = ny * t1z - nz * t1y
    const t2y = nz * t1x - nx * t1z
    const t2z = nx * t1y - ny * t1x

    const [qw, qx, qy, qz] = basisToQuaternion(
      t1x, t1y, t1z,
      t2x, t2y, t2z,
      nx, ny, nz,
    )

    const s1 = Math.max(scaleMin, Math.min(scaleMax, vScale[src * 2]! * scaleBoost))
    const s2 = Math.max(scaleMin, Math.min(scaleMax, vScale[src * 2 + 1]! * scaleBoost))
    const logSn = use2DGS
      ? LN_SCALE_2DGS_ZERO
      : Math.log(Math.max(scaleMin * 0.3, Math.min(s1, s2) * 0.2))

    const op = Math.max(0.1, Math.min(0.99, vOpacity[src]!))
    const logitOp = Math.log(op / (1 - op))

    const off = i * bytesPerSplat
    outView.setFloat32(off + 0, x, true)
    outView.setFloat32(off + 4, y, true)
    outView.setFloat32(off + 8, z, true)
    outView.setFloat32(off + 12, (r - 0.5) / SH_C0, true)
    outView.setFloat32(off + 16, (g - 0.5) / SH_C0, true)
    outView.setFloat32(off + 20, (b - 0.5) / SH_C0, true)
    outView.setFloat32(off + 24, logitOp, true)
    outView.setFloat32(off + 28, Math.log(s1), true)
    outView.setFloat32(off + 32, Math.log(s2), true)
    outView.setFloat32(off + 36, logSn, true)
    outView.setFloat32(off + 40, qw, true)
    outView.setFloat32(off + 44, qx, true)
    outView.setFloat32(off + 48, qy, true)
    outView.setFloat32(off + 52, qz, true)
  }

  anchors.forEach((anchor, k) => {
    const off = (outCount + k) * bytesPerSplat
    const [ax, ay, az] = anchor.position
    outView.setFloat32(off + 0, ax, true)
    outView.setFloat32(off + 4, ay, true)
    outView.setFloat32(off + 8, az, true)
    outView.setFloat32(off + 12, 0, true)
    outView.setFloat32(off + 16, 0, true)
    outView.setFloat32(off + 20, 0, true)
    // logit(1e-4) ≈ -9.2: fully transparent, invisible in any renderer
    outView.setFloat32(off + 24, -9.2, true)
    const logScale = CAMERA_ANCHOR_LOG_SCALE_BASE + anchor.role
    outView.setFloat32(off + 28, logScale, true)
    outView.setFloat32(off + 32, logScale, true)
    outView.setFloat32(off + 36, logScale, true)
    outView.setFloat32(off + 40, 1, true)
    outView.setFloat32(off + 44, 0, true)
    outView.setFloat32(off + 48, 0, true)
    outView.setFloat32(off + 52, 0, true)
  })

  return { plyBytes, splatCount: outCount }
}

export const PHOTOMETRIC_MIN_PAIRS = 200
const PHOTOMETRIC_SAMPLE_TARGET = 4096

function clampUnit(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v
}

/**
 * Per-channel exposure / white-balance gain that maps a secondary frame onto the
 * Hero photo. Uses the median Hero/view ratio over well-exposed correspondences so
 * a few mis-projected pixels cannot pull the fit, and clamps to a plausible range.
 * `hero` and `view` are interleaved RGB in 0..1 with `count` matched pixel pairs.
 */
export function fitPhotometricGain(
  hero: Float32Array,
  view: Float32Array,
  count: number,
): [number, number, number] {
  const gain: [number, number, number] = [1, 1, 1]
  if (count < PHOTOMETRIC_MIN_PAIRS) return gain
  const ratios = new Float32Array(count)
  for (let c = 0; c < 3; c++) {
    let n = 0
    for (let i = 0; i < count; i++) {
      const h = hero[i * 3 + c]!
      const s = view[i * 3 + c]!
      if (s < 0.08 || h < 0.08 || s > 0.92 || h > 0.92) continue
      ratios[n++] = h / s
    }
    if (n < PHOTOMETRIC_MIN_PAIRS / 4) continue
    const median = ratios.subarray(0, n).sort()[n >> 1]!
    gain[c] = Math.min(1.4, Math.max(0.7, median))
  }
  return gain
}

/** L1 RGB residual (0..3) after photometric gain that marks a moved subject */
const COLOR_GHOST_L1 = 0.55

/**
 * Streaming, memory-safe accumulator for secondary video frames in
 * Hero-Anchored Hybrid 3D Space. Processes ONE high-resolution secondary frame
 * at a time, gating every pixel against Hero View 0's depth buffer + tear mask
 * to eliminate primary-view blurring and dynamic-subject ghosting.
 *
 * Multi-photo / wide-coverage mode additionally emits side-angle backup
 * surfaces so the space remains viewable when orbiting away from the Hero
 * camera, while colour-inconsistent Hero overlaps are rejected as ghosts
 * (kids / people who moved between stills).
 */
export class StreamingDisocclusionAccumulator {
  private readonly geometry: AlignedSceneGeometry
  private readonly heroDepth: Float32Array
  private readonly heroTearMask: Uint8Array
  private readonly heroWidth: number
  private readonly heroHeight: number
  private readonly heroRgba: Uint8ClampedArray | null
  private readonly maxSplats: number
  private readonly use2DGS: boolean
  private readonly capacity: number
  private readonly wideCoverageMode: boolean
  private readonly rejectColorInconsistentGhosts: boolean

  private readonly vPos: Float32Array
  private readonly vCol: Float32Array
  private readonly vNorm: Float32Array
  private readonly vTan: Float32Array
  private readonly vScale: Float32Array
  private readonly vOpacity: Float32Array
  private readonly vScore: Float32Array
  private readonly cellIndex = new Map<string, number>()
  private fusedCount = 0

  public stats = {
    outOfFrustum: 0,
    disoccluded: 0,
    tearFill: 0,
    wideAngleBackup: 0,
    synthesizedBackground: 0,
    rejectedHeroVisible: 0,
    rejectedDynamicGhost: 0,
    rejectedColorGhost: 0,
    /** Gain applied to the most recently ingested secondary view (RGB) */
    photometricGain: [1, 1, 1] as [number, number, number],
  }

  constructor(params: {
    geometry: AlignedSceneGeometry
    heroDepth: Float32Array
    heroTearMask: Uint8Array
    heroWidth: number
    heroHeight: number
    maxSplats: number
    use2DGS?: boolean
    /** Hero RGBA at heroWidth × heroHeight, used for photometric matching */
    heroRgba?: Uint8ClampedArray
    /**
     * Emit denser side-angle / out-of-frustum surfels for multi-photo
     * walk-arounds so the space stays filled when orbiting off Hero.
     */
    wideCoverageMode?: boolean
    /**
     * Reject Hero-overlapping secondary pixels whose colour disagrees with
     * the Hero photo after photometric matching (moved people / objects).
     */
    rejectColorInconsistentGhosts?: boolean
  }) {
    this.geometry = params.geometry
    this.heroRgba = params.heroRgba ?? null
    this.heroDepth = params.heroDepth
    this.heroTearMask = params.heroTearMask
    this.heroWidth = params.heroWidth
    this.heroHeight = params.heroHeight
    this.maxSplats = Math.max(2_000, params.maxSplats)
    this.use2DGS = params.use2DGS ?? true
    this.wideCoverageMode = Boolean(params.wideCoverageMode)
    this.rejectColorInconsistentGhosts =
      params.rejectColorInconsistentGhosts ?? this.wideCoverageMode
    this.capacity = Math.round(this.maxSplats * (this.wideCoverageMode ? 1.55 : 1.35))

    this.vPos = new Float32Array(this.capacity * 3)
    this.vCol = new Float32Array(this.capacity * 3)
    this.vNorm = new Float32Array(this.capacity * 3)
    this.vTan = new Float32Array(this.capacity * 3)
    this.vScale = new Float32Array(this.capacity * 2)
    this.vOpacity = new Float32Array(this.capacity)
    this.vScore = new Float32Array(this.capacity)
  }

  /**
   * Sample Hero-visible correspondences for one secondary view and fit its colour gain.
   * Only points that project inside the Hero frustum and pass the Hero visibility gate
   * are used, so the gain compares the same surface seen from two cameras.
   */
  private estimateViewPhotometricGain(
    frameRgba: Uint8ClampedArray,
    frameWidth: number,
    frameHeight: number,
    cam: ViewCameraModel,
    da3Depth: Float32Array,
    da3Conf: Float32Array,
    da3Width: number,
    da3Height: number,
  ): [number, number, number] {
    const heroRgba = this.heroRgba
    if (!heroRgba) return [1, 1, 1]
    const { minDepth, maxDepth, confThreshold, heroIntrinsicsNorm } = this.geometry
    const T = cam.camToAligned
    const fxHi = cam.intrinsicsNorm.fxNorm * frameWidth
    const fyHi = cam.intrinsicsNorm.fyNorm * frameHeight
    const cxHi = cam.intrinsicsNorm.cxNorm * frameWidth
    const cyHi = cam.intrinsicsNorm.cyNorm * frameHeight
    const invFxHi = 1 / Math.max(1, fxHi)
    const invFyHi = 1 / Math.max(1, fyHi)

    const stride = Math.max(
      1,
      Math.round(Math.sqrt((frameWidth * frameHeight) / PHOTOMETRIC_SAMPLE_TARGET)),
    )
    const capacity =
      Math.ceil(frameWidth / stride) * Math.ceil(frameHeight / stride)
    const hero = new Float32Array(capacity * 3)
    const view = new Float32Array(capacity * 3)
    let count = 0

    for (let y = 0; y < frameHeight; y += stride) {
      const v = frameHeight <= 1 ? 0.5 : y / (frameHeight - 1)
      const rayY = (y - cyHi) * invFyHi
      for (let x = 0; x < frameWidth; x += stride) {
        const u = frameWidth <= 1 ? 0.5 : x / (frameWidth - 1)
        const d = sampleDepthEdgePreserving(da3Depth, da3Width, da3Height, u, v)
        const c = sampleGridBilinear(da3Conf, da3Width, da3Height, u, v)
        if (
          !Number.isFinite(d) ||
          d < minDepth ||
          d > maxDepth ||
          !Number.isFinite(c) ||
          c < confThreshold
        ) {
          continue
        }

        const xc = (x - cxHi) * invFxHi * d
        const yc = rayY * d
        const zc = d
        const wx = T[0]! * xc + T[1]! * yc + T[2]! * zc + T[3]!
        const wy = T[4]! * xc + T[5]! * yc + T[6]! * zc + T[7]!
        const wz = T[8]! * xc + T[9]! * yc + T[10]! * zc + T[11]!

        const cls = classifySecondaryPointAgainstHero({
          wx,
          wy,
          wz,
          heroDepth: this.heroDepth,
          heroTearMask: this.heroTearMask,
          heroWidth: this.heroWidth,
          heroHeight: this.heroHeight,
          heroIntrinsicsNorm,
        })
        if (cls !== 'hero-visible') continue

        const zProj = -wz
        const hu = (wx / zProj) * heroIntrinsicsNorm.fxNorm + heroIntrinsicsNorm.cxNorm
        const hv = (-wy / zProj) * heroIntrinsicsNorm.fyNorm + heroIntrinsicsNorm.cyNorm
        if (hu < 0 || hu >= 1 || hv < 0 || hv >= 1) continue
        const hx = Math.min(this.heroWidth - 1, Math.max(0, Math.round(hu * (this.heroWidth - 1))))
        const hy = Math.min(this.heroHeight - 1, Math.max(0, Math.round(hv * (this.heroHeight - 1))))

        const ho = (hy * this.heroWidth + hx) * 4
        const so = (y * frameWidth + x) * 4
        const p = count * 3
        hero[p] = heroRgba[ho]! / 255
        hero[p + 1] = heroRgba[ho + 1]! / 255
        hero[p + 2] = heroRgba[ho + 2]! / 255
        view[p] = frameRgba[so]! / 255
        view[p + 1] = frameRgba[so + 1]! / 255
        view[p + 2] = frameRgba[so + 2]! / 255
        count++
      }
    }

    return fitPhotometricGain(hero, view, count)
  }

  /**
   * Compare a secondary RGB sample (already gain-corrected) against the Hero
   * photo at the same projected pixel. Large residuals imply a dynamic subject
   * that moved between stills rather than a stable side-angle surface.
   */
  private isColorInconsistentWithHero(
    wx: number,
    wy: number,
    wz: number,
    r: number,
    g: number,
    b: number,
  ): boolean {
    const heroRgba = this.heroRgba
    if (!heroRgba) return false
    const zProj = -wz
    if (zProj <= 1e-4) return false
    const K = this.geometry.heroIntrinsicsNorm
    const hu = (wx / zProj) * K.fxNorm + K.cxNorm
    const hv = (-wy / zProj) * K.fyNorm + K.cyNorm
    if (hu < 0 || hu >= 1 || hv < 0 || hv >= 1) return false
    const hx = Math.min(
      this.heroWidth - 1,
      Math.max(0, Math.round(hu * (this.heroWidth - 1))),
    )
    const hy = Math.min(
      this.heroHeight - 1,
      Math.max(0, Math.round(hv * (this.heroHeight - 1))),
    )
    const ho = (hy * this.heroWidth + hx) * 4
    const hr = heroRgba[ho]! / 255
    const hg = heroRgba[ho + 1]! / 255
    const hb = heroRgba[ho + 2]! / 255
    return Math.abs(hr - r) + Math.abs(hg - g) + Math.abs(hb - b) > COLOR_GHOST_L1
  }

  private pushSplat(
    wx: number,
    wy: number,
    wz: number,
    r: number,
    g: number,
    b: number,
    nx: number,
    ny: number,
    nz: number,
    s1: number,
    s2: number,
    opacity: number,
    score: number,
    cellFocal: number,
    onlyIfEmpty = false,
    tan?: readonly [number, number, number],
  ): boolean {
    const key = computeDepthAdaptiveCellKey(
      wx,
      wy,
      wz,
      this.geometry.medianDepth,
      cellFocal,
      0.85,
    )
    const existing = this.cellIndex.get(key)

    if (existing !== undefined) {
      if (onlyIfEmpty) return false
      const oldScore = this.vScore[existing]!
      const colorDiff =
        Math.abs(this.vCol[existing * 3]! - r) +
        Math.abs(this.vCol[existing * 3 + 1]! - g) +
        Math.abs(this.vCol[existing * 3 + 2]! - b)

      if (colorDiff < 0.2) {
        // Consistent views: gently stabilize position/normal & lightly denoise color
        const wNew = oldScore + score
        const a = oldScore / wNew
        const wB = score / wNew
        this.vPos[existing * 3] = this.vPos[existing * 3]! * a + wx * wB
        this.vPos[existing * 3 + 1] = this.vPos[existing * 3 + 1]! * a + wy * wB
        this.vPos[existing * 3 + 2] = this.vPos[existing * 3 + 2]! * a + wz * wB
        this.vCol[existing * 3] = this.vCol[existing * 3]! * a + r * wB
        this.vCol[existing * 3 + 1] = this.vCol[existing * 3 + 1]! * a + g * wB
        this.vCol[existing * 3 + 2] = this.vCol[existing * 3 + 2]! * a + b * wB
        this.vNorm[existing * 3] = this.vNorm[existing * 3]! * a + nx * wB
        this.vNorm[existing * 3 + 1] = this.vNorm[existing * 3 + 1]! * a + ny * wB
        this.vNorm[existing * 3 + 2] = this.vNorm[existing * 3 + 2]! * a + nz * wB
        this.vScale[existing * 2] = Math.min(this.vScale[existing * 2]!, s1) * 0.65 + s1 * 0.35
        this.vScale[existing * 2 + 1] = Math.min(this.vScale[existing * 2 + 1]!, s2) * 0.65 + s2 * 0.35
        this.vOpacity[existing] = Math.max(this.vOpacity[existing]!, opacity)
        this.vScore[existing] = Math.max(oldScore, score)
        return true
      } else if (score > oldScore) {
        // Sharpest / highest-confidence winner takes color (never averages misaligned edges!)
        this.vPos[existing * 3] = wx
        this.vPos[existing * 3 + 1] = wy
        this.vPos[existing * 3 + 2] = wz
        this.vCol[existing * 3] = r
        this.vCol[existing * 3 + 1] = g
        this.vCol[existing * 3 + 2] = b
        this.vNorm[existing * 3] = nx
        this.vNorm[existing * 3 + 1] = ny
        this.vNorm[existing * 3 + 2] = nz
        this.vTan[existing * 3] = tan ? tan[0] : 0
        this.vTan[existing * 3 + 1] = tan ? tan[1] : 0
        this.vTan[existing * 3 + 2] = tan ? tan[2] : 0
        this.vScale[existing * 2] = s1
        this.vScale[existing * 2 + 1] = s2
        this.vOpacity[existing] = opacity
        this.vScore[existing] = score
        return true
      }
      return false
    } else if (this.fusedCount < this.capacity) {
      const slot = this.fusedCount++
      this.cellIndex.set(key, slot)
      this.vPos[slot * 3] = wx
      this.vPos[slot * 3 + 1] = wy
      this.vPos[slot * 3 + 2] = wz
      this.vCol[slot * 3] = r
      this.vCol[slot * 3 + 1] = g
      this.vCol[slot * 3 + 2] = b
      this.vNorm[slot * 3] = nx
      this.vNorm[slot * 3 + 1] = ny
      this.vNorm[slot * 3 + 2] = nz
      this.vTan[slot * 3] = tan ? tan[0] : 0
      this.vTan[slot * 3 + 1] = tan ? tan[1] : 0
      this.vTan[slot * 3 + 2] = tan ? tan[2] : 0
      this.vScale[slot * 2] = s1
      this.vScale[slot * 2 + 1] = s2
      this.vOpacity[slot] = opacity
      this.vScore[slot] = score
      return true
    }
    return false
  }

  /**
   * Stream a single high-resolution secondary video frame through the Hero
   * visibility & ghost gate and accumulate surviving 2DGS surfels.
   */
  public ingestSecondaryFrame(params: {
    viewIndex: number
    /** High-res RGBA pixels [frameHeight * frameWidth * 4] */
    frameRgba: Uint8ClampedArray
    frameWidth: number
    frameHeight: number
    da3Depth: Float32Array
    da3Conf: Float32Array
    da3Width: number
    da3Height: number
    /** Normalized sharpness weight in [0.25..2.0] */
    sharpnessWeight: number
  }): void {
    const {
      viewIndex,
      frameRgba,
      frameWidth,
      frameHeight,
      da3Depth,
      da3Conf,
      da3Width,
      da3Height,
      sharpnessWeight,
    } = params

    const cam = this.geometry.viewCameras[viewIndex]
    if (!cam) return

    const T = cam.camToAligned
    const [camX, camY, camZ] = cam.camCenter
    const {
      minDepth,
      maxDepth,
      confThreshold,
      heroIntrinsicsNorm,
      baselineRatio,
      angularSpanDeg,
    } = this.geometry

    // Normalized intrinsics for this secondary frame's high-res pixel grid
    const fxHi = cam.intrinsicsNorm.fxNorm * frameWidth
    const fyHi = cam.intrinsicsNorm.fyNorm * frameHeight
    const cxHi = cam.intrinsicsNorm.cxNorm * frameWidth
    const cyHi = cam.intrinsicsNorm.cyNorm * frameHeight
    const invFxHi = 1 / Math.max(1, fxHi)
    const invFyHi = 1 / Math.max(1, fyHi)
    const focalHi = 0.5 * (fxHi + fyHi)

    // Angle between Hero view and this camera around median depth point (0, 0, -medianDepth)
    const targetZ = -this.geometry.medianDepth
    const vx0 = 0
    const vy0 = 0
    const vz0 = -targetZ // (0, 0, +medianDepth)
    const vxv = camX
    const vyv = camY
    const vzv = camZ - targetZ
    const lenV = Math.hypot(vxv, vyv, vzv) || 1
    const cosCamAngle = Math.max(-1, Math.min(1, (vx0 * vxv + vy0 * vyv + vz0 * vzv) / (Math.abs(vz0) * lenV)))
    const camAngleDeg = (Math.acos(cosCamAngle) * 180) / Math.PI
    const coverageEnabled =
      this.wideCoverageMode ||
      shouldEnableWideCoverage({
        baselineRatio,
        angularSpanDeg,
        numViews: this.geometry.viewCameras.length,
      })
    // Multi-photo walk-arounds: start emitting side backups earlier (~12°) so
    // orbiting off Hero reveals real secondary-view surfaces instead of voids.
    const wideAngleFloor = coverageEnabled ? 12 : 18
    const allowWideBackup =
      coverageEnabled && camAngleDeg > wideAngleFloor

    // Sample grid step: keep per-frame work snappy while retaining high-res pixels.
    // Wide-coverage photo bursts keep denser sampling so side angles stay crisp.
    const denseCap = coverageEnabled ? 720_000 : 450_000
    const pixelStep = frameWidth * frameHeight > denseCap ? 2 : 1
    const footprintFactor = pixelStep === 1 ? 0.62 : 1.12

    const [gainR, gainG, gainB] = this.estimateViewPhotometricGain(
      frameRgba,
      frameWidth,
      frameHeight,
      cam,
      da3Depth,
      da3Conf,
      da3Width,
      da3Height,
    )
    this.stats.photometricGain = [gainR, gainG, gainB]

    for (let y = 0; y < frameHeight; y += pixelStep) {
      const v = frameHeight <= 1 ? 0.5 : y / (frameHeight - 1)
      const rayY = (y - cyHi) * invFyHi
      const rowOff = y * frameWidth
      for (let x = 0; x < frameWidth; x += pixelStep) {
        const u = frameWidth <= 1 ? 0.5 : x / (frameWidth - 1)
        const d = sampleDepthEdgePreserving(da3Depth, da3Width, da3Height, u, v)
        const c = sampleGridBilinear(da3Conf, da3Width, da3Height, u, v)
        if (
          !Number.isFinite(d) ||
          d < minDepth ||
          d > maxDepth ||
          !Number.isFinite(c) ||
          c < confThreshold
        ) {
          continue
        }

        // 4-neighbor cliff check in DA3 grid so secondary views never emit
        // foreground-colored flying ramp pixels behind the Hero silhouette
        const stepU = 1 / da3Width
        const stepV = 1 / da3Height
        const dRight = sampleDepthEdgePreserving(da3Depth, da3Width, da3Height, Math.min(1, u + stepU), v)
        const dLeft = sampleDepthEdgePreserving(da3Depth, da3Width, da3Height, Math.max(0, u - stepU), v)
        const dDown = sampleDepthEdgePreserving(da3Depth, da3Width, da3Height, u, Math.min(1, v + stepV))
        const dUp = sampleDepthEdgePreserving(da3Depth, da3Width, da3Height, u, Math.max(0, v - stepV))
        const jumpR = dRight > 1e-4 ? Math.abs(dRight - d) / d : 0
        const jumpL = dLeft > 1e-4 ? Math.abs(dLeft - d) / d : 0
        const jumpD = dDown > 1e-4 ? Math.abs(dDown - d) / d : 0
        const jumpU = dUp > 1e-4 ? Math.abs(dUp - d) / d : 0
        const maxJump = Math.max(jumpR, jumpL, jumpD, jumpU)
        if (maxJump > 0.12) continue

        const xc = (x - cxHi) * invFxHi * d
        const yc = rayY * d
        const zc = d
        let wx = T[0]! * xc + T[1]! * yc + T[2]! * zc + T[3]!
        let wy = T[4]! * xc + T[5]! * yc + T[6]! * zc + T[7]!
        let wz = T[8]! * xc + T[9]! * yc + T[10]! * zc + T[11]!

        const cls = classifySecondaryPointAgainstHero({
          wx,
          wy,
          wz,
          heroDepth: this.heroDepth,
          heroTearMask: this.heroTearMask,
          heroWidth: this.heroWidth,
          heroHeight: this.heroHeight,
          heroIntrinsicsNorm,
        })

        if (cls === 'behind-camera') continue
        if (cls === 'dynamic-ghost') {
          this.stats.rejectedDynamicGhost++
          continue
        }

        const rgbaOff = (rowOff + x) * 4
        const r = clampUnit((frameRgba[rgbaOff]! / 255) * gainR)
        const g = clampUnit((frameRgba[rgbaOff + 1]! / 255) * gainG)
        const b = clampUnit((frameRgba[rgbaOff + 2]! / 255) * gainB)

        if (cls === 'hero-visible') {
          if (!allowWideBackup) {
            this.stats.rejectedHeroVisible++
            continue
          }
          // Moved subjects (kids, scooters) that still land near Hero depth but
          // disagree in colour after photometric matching → reject as ghosts.
          if (
            this.rejectColorInconsistentGhosts &&
            this.heroRgba &&
            this.isColorInconsistentWithHero(wx, wy, wz, r, g, b)
          ) {
            this.stats.rejectedColorGhost++
            continue
          }
          // Slightly recess backup splat behind Hero mesh so it never z-fights on primary view,
          // while immediately appearing when Hero triangles discard at steep side angles.
          const recess = 1.008
          wx *= recess
          wy *= recess
          wz *= recess
          this.stats.wideAngleBackup++
        } else if (cls === 'out-of-frustum') {
          this.stats.outOfFrustum++
        } else if (cls === 'disoccluded') {
          this.stats.disoccluded++
        } else if (cls === 'hero-tear-fill') {
          this.stats.tearFill++
        }

        // Estimate local tangent vectors & camera-facing normal
        const rx = (x + pixelStep - cxHi) * invFxHi * (jumpR < 0.08 ? dRight : d)
        const ry = rayY * (jumpR < 0.08 ? dRight : d)
        const rz = jumpR < 0.08 ? dRight : d
        const dux = T[0]! * rx + T[1]! * ry + T[2]! * rz + T[3]! - wx
        const duy = T[4]! * rx + T[5]! * ry + T[6]! * rz + T[7]! - wy
        const duz = T[8]! * rx + T[9]! * ry + T[10]! * rz + T[11]! - wz

        const dx2 = (x - cxHi) * invFxHi * (jumpD < 0.08 ? dDown : d)
        const dy2 = (y + pixelStep - cyHi) * invFyHi * (jumpD < 0.08 ? dDown : d)
        const dz2 = jumpD < 0.08 ? dDown : d
        const dvx = T[0]! * dx2 + T[1]! * dy2 + T[2]! * dz2 + T[3]! - wx
        const dvy = T[4]! * dx2 + T[5]! * dy2 + T[6]! * dz2 + T[7]! - wy
        const dvz = T[8]! * dx2 + T[9]! * dy2 + T[10]! * dz2 + T[11]! - wz

        let nx = duy * dvz - duz * dvy
        let ny = duz * dvx - dux * dvz
        let nz = dux * dvy - duy * dvx
        const nLen = Math.hypot(nx, ny, nz)
        const toCamX = camX - wx
        const toCamY = camY - wy
        const toCamZ = camZ - wz
        if (nLen > 1e-8) {
          nx /= nLen
          ny /= nLen
          nz /= nLen
          if (nx * toCamX + ny * toCamY + nz * toCamZ < 0) {
            nx = -nx
            ny = -ny
            nz = -nz
          }
        } else {
          const tcLen = Math.hypot(toCamX, toCamY, toCamZ) || 1
          nx = toCamX / tcLen
          ny = toCamY / tcLen
          nz = toCamZ / tcLen
        }

        const baseRadius = (d / Math.max(30, focalHi)) * footprintFactor
        const duLen = Math.hypot(dux, duy, duz)
        const dvLen = Math.hypot(dvx, dvy, dvz)
        const s1 =
          duLen > 1e-6
            ? Math.max(baseRadius * 0.55, Math.min(baseRadius * 1.45, duLen * 0.65))
            : baseRadius
        const s2 =
          dvLen > 1e-6
            ? Math.max(baseRadius * 0.55, Math.min(baseRadius * 1.45, dvLen * 0.65))
            : baseRadius

        const opacity = cls === 'hero-tear-fill' ? 0.96 : maxJump > 0.08 ? 0.84 : 0.96
        const noveltyBoost =
          cls === 'out-of-frustum'
            ? coverageEnabled
              ? 1.55
              : 1.35
            : cls === 'disoccluded'
              ? coverageEnabled
                ? 1.4
                : 1.25
              : cls === 'hero-visible'
                ? coverageEnabled
                  ? 1.2
                  : 1.0
                : 1.0
        const score = Math.max(0.05, c) * sharpnessWeight * noveltyBoost

        this.pushSplat(
          wx,
          wy,
          wz,
          r,
          g,
          b,
          nx,
          ny,
          nz,
          s1,
          s2,
          opacity,
          score,
          focalHi,
          false,
          [dux, duy, duz],
        )
      }
    }
  }

  /**
   * Append clean background-only 2DGS surfels synthesized behind Hero occlusion
   * cliffs. Only fills cells not already observed by real multi-view secondary
   * frames so genuine multi-view observations always take precedence.
   */
  public ingestSynthesizedBackgroundSurfels(
    layer: SynthesizedBackgroundLayer,
  ): void {
    if (layer.count <= 0) return
    const heroFocal =
      0.5 *
      (this.geometry.heroIntrinsicsNorm.fxNorm * this.heroWidth +
        this.geometry.heroIntrinsicsNorm.fyNorm * this.heroHeight)
    // Lower priority than real observed multi-view splats (which have score >= 0.5)
    const synthScore = 0.25

    for (let i = 0; i < layer.count; i++) {
      const inserted = this.pushSplat(
        layer.positions[i * 3]!,
        layer.positions[i * 3 + 1]!,
        layer.positions[i * 3 + 2]!,
        layer.colors[i * 3]!,
        layer.colors[i * 3 + 1]!,
        layer.colors[i * 3 + 2]!,
        layer.normals[i * 3]!,
        layer.normals[i * 3 + 1]!,
        layer.normals[i * 3 + 2]!,
        layer.scales[i * 2]!,
        layer.scales[i * 2 + 1]!,
        layer.opacities[i]!,
        synthScore,
        heroFocal,
        true,
        [layer.tangents[i * 3]!, layer.tangents[i * 3 + 1]!, layer.tangents[i * 3 + 2]!],
      )
      if (inserted) {
        this.stats.synthesizedBackground++
      }
    }
  }

  /**
   * Finalize the Hybrid disocclusion/side-view 2DGS PLY for live Spark viewing.
   * If zero secondary splats survived (e.g. single still photo), emits a minimal
   * recessed fallback so Spark's SplatMesh always initializes cleanly.
   */
  public finalizeHybridPly(): { plyBytes: Uint8Array; splatCount: number } {
    this.cellIndex.clear()

    if (this.fusedCount === 0) {
      // Single-photo or zero-parallax fallback: emit 1 tiny transparent sentinel splat
      // behind the Hero surface so Spark initializes cleanly with zero visual clutter.
      const vPos = new Float32Array([0, 0, -this.geometry.medianDepth * 1.02])
      const vCol = new Float32Array([0.05, 0.07, 0.1])
      const vNorm = new Float32Array([0, 0, 1])
      const vScale = new Float32Array([1e-4, 1e-4])
      const vOpacity = new Float32Array([0.1])
      const vScore = new Float32Array([1])
      return encodePlyFromBuffers({
        buffers: { count: 1, vPos, vCol, vNorm, vScale, vOpacity, vScore },
        medOffset: this.geometry.medOffset,
        sceneRadius: this.geometry.sceneRadius,
        maxSplats: 1,
        use2DGS: this.use2DGS,
      })
    }

    return encodePlyFromBuffers({
      buffers: {
        count: this.fusedCount,
        vPos: this.vPos,
        vCol: this.vCol,
        vNorm: this.vNorm,
        vTan: this.vTan,
        vScale: this.vScale,
        vOpacity: this.vOpacity,
        vScore: this.vScore,
      },
      medOffset: this.geometry.medOffset,
      sceneRadius: this.geometry.sceneRadius,
      maxSplats: this.maxSplats,
      use2DGS: this.use2DGS,
    })
  }

  /**
   * Build a complete standalone Pure-2DGS `.ply` combining crisp high-res Hero
   * surfels (sampled directly from the Hero canvas + refined Hero depth with
   * zero confidence drop) + the accumulated secondary disocclusion surfels.
   * Called lazily on Download PLY / Download SPZ so live viewing stays lean.
   */
  public buildPure2DgsExportPly(params: {
    heroRgba: Uint8ClampedArray
    heroRgbWidth: number
    heroRgbHeight: number
    maxExportSplats: number
  }): { plyBytes: Uint8Array; splatCount: number } {
    const { heroRgba, heroRgbWidth, heroRgbHeight, maxExportSplats } = params
    const cameraMeta: PlyCameraMeta = {
      heroPosition: this.geometry.heroPosition,
      heroLookTarget: this.geometry.heroLookTarget,
      heroFovY: this.geometry.heroFovY,
      baselineRatio: this.geometry.baselineRatio,
      heroAspect: heroRgbWidth / Math.max(1, heroRgbHeight),
    }
    const heroCap = Math.min(
      heroRgbWidth * heroRgbHeight,
      Math.max(1, maxExportSplats - this.fusedCount),
    )
    const step = Math.max(1, Math.ceil(Math.sqrt((heroRgbWidth * heroRgbHeight) / Math.max(1, heroCap))))
    const heroCols = Math.ceil(heroRgbWidth / step)
    const heroRows = Math.ceil(heroRgbHeight / step)
    const maxTotal = heroCols * heroRows + this.fusedCount

    const vPos = new Float32Array(maxTotal * 3)
    const vCol = new Float32Array(maxTotal * 3)
    const vNorm = new Float32Array(maxTotal * 3)
    const vTan = new Float32Array(maxTotal * 3)
    const vScale = new Float32Array(maxTotal * 2)
    const vOpacity = new Float32Array(maxTotal)
    const vScore = new Float32Array(maxTotal)
    let count = 0

    const { heroIntrinsicsNorm } = this.geometry
    const fx = heroIntrinsicsNorm.fxNorm * heroRgbWidth
    const fy = heroIntrinsicsNorm.fyNorm * heroRgbHeight
    const cx = heroIntrinsicsNorm.cxNorm * heroRgbWidth
    const cy = heroIntrinsicsNorm.cyNorm * heroRgbHeight
    const invFx = 1 / Math.max(1, fx)
    const invFy = 1 / Math.max(1, fy)
    const focal = 0.5 * (fx + fy)
    // Full-pixel Hero grids need a footprint of at least one pixel so grazing
    // floor/ceiling surfels overlap instead of leaving scanline gaps.
    const footprintFactor = Math.max(step * 0.62, 0.95)

    // 1. High-res Hero surfels (never confidence-dropped!)
    for (let y = 0; y < heroRgbHeight; y += step) {
      const v = heroRgbHeight <= 1 ? 0.5 : y / (heroRgbHeight - 1)
      const rayY = (y - cy) * invFy
      const rowOff = y * heroRgbWidth
      for (let x = 0; x < heroRgbWidth; x += step) {
        const u = heroRgbWidth <= 1 ? 0.5 : x / (heroRgbWidth - 1)
        const d = sampleDepthEdgePreserving(
          this.heroDepth,
          this.heroWidth,
          this.heroHeight,
          u,
          v,
        )
        if (!Number.isFinite(d) || d <= 1e-4) continue

        const wx = (x - cx) * invFx * d
        const wy = -rayY * d
        const wz = -d

        // Estimate Hero surface normal from refined depth
        const uR = Math.min(1, (x + step) / Math.max(1, heroRgbWidth - 1))
        const vD = Math.min(1, (y + step) / Math.max(1, heroRgbHeight - 1))
        const dR = sampleDepthEdgePreserving(this.heroDepth, this.heroWidth, this.heroHeight, uR, v)
        const dD = sampleDepthEdgePreserving(this.heroDepth, this.heroWidth, this.heroHeight, u, vD)
        const useR = dR > 1e-4 && Math.abs(dR - d) / d < 0.1 ? dR : d
        const useD = dD > 1e-4 && Math.abs(dD - d) / d < 0.1 ? dD : d

        const dux = (x + step - cx) * invFx * useR - wx
        const duy = -rayY * useR - wy
        const duz = -useR - wz
        const dvx = (x - cx) * invFx * useD - wx
        const dvy = -(y + step - cy) * invFy * useD - wy
        const dvz = -useD - wz

        let nx = duy * dvz - duz * dvy
        let ny = duz * dvx - dux * dvz
        let nz = dux * dvy - duy * dvx
        const nLen = Math.hypot(nx, ny, nz)
        if (nLen > 1e-8) {
          nx /= nLen
          ny /= nLen
          nz /= nLen
          if (nx * -wx + ny * -wy + nz * -wz < 0) {
            nx = -nx
            ny = -ny
            nz = -nz
          }
        } else {
          nx = 0
          ny = 0
          nz = 1
        }

        const baseRadius = (d / Math.max(30, focal)) * footprintFactor
        const duLen = Math.hypot(dux, duy, duz)
        const dvLen = Math.hypot(dvx, dvy, dvz)
        const s1 =
          duLen > 1e-6
            ? Math.max(baseRadius * 0.72, Math.min(baseRadius * 2.4, duLen * 0.76))
            : baseRadius
        const s2 =
          dvLen > 1e-6
            ? Math.max(baseRadius * 0.72, Math.min(baseRadius * 2.4, dvLen * 0.76))
            : baseRadius
        const rgbaOff = (rowOff + x) * 4
        const slot = count++
        vPos[slot * 3] = wx
        vPos[slot * 3 + 1] = wy
        vPos[slot * 3 + 2] = wz
        vCol[slot * 3] = heroRgba[rgbaOff]! / 255
        vCol[slot * 3 + 1] = heroRgba[rgbaOff + 1]! / 255
        vCol[slot * 3 + 2] = heroRgba[rgbaOff + 2]! / 255
        vNorm[slot * 3] = nx
        vNorm[slot * 3 + 1] = ny
        vNorm[slot * 3 + 2] = nz
        vTan[slot * 3] = dux
        vTan[slot * 3 + 1] = duy
        vTan[slot * 3 + 2] = duz
        vScale[slot * 2] = s1
        vScale[slot * 2 + 1] = s2
        vOpacity[slot] = 0.99
        // Give Hero surfels high priority score so they survive budget capping
        vScore[slot] = 100
      }
    }

    // 2. Append disocclusion & side-view surfels
    for (let i = 0; i < this.fusedCount; i++) {
      const slot = count++
      vPos[slot * 3] = this.vPos[i * 3]!
      vPos[slot * 3 + 1] = this.vPos[i * 3 + 1]!
      vPos[slot * 3 + 2] = this.vPos[i * 3 + 2]!
      vCol[slot * 3] = this.vCol[i * 3]!
      vCol[slot * 3 + 1] = this.vCol[i * 3 + 1]!
      vCol[slot * 3 + 2] = this.vCol[i * 3 + 2]!
      vNorm[slot * 3] = this.vNorm[i * 3]!
      vNorm[slot * 3 + 1] = this.vNorm[i * 3 + 1]!
      vNorm[slot * 3 + 2] = this.vNorm[i * 3 + 2]!
      vTan[slot * 3] = this.vTan[i * 3]!
      vTan[slot * 3 + 1] = this.vTan[i * 3 + 1]!
      vTan[slot * 3 + 2] = this.vTan[i * 3 + 2]!
      vScale[slot * 2] = this.vScale[i * 2]!
      vScale[slot * 2 + 1] = this.vScale[i * 2 + 1]!
      vOpacity[slot] = this.vOpacity[i]!
      vScore[slot] = this.vScore[i]!
    }

    return encodePlyFromBuffers({
      buffers: { count, vPos, vCol, vNorm, vTan, vScale, vOpacity, vScore },
      medOffset: this.geometry.medOffset,
      sceneRadius: this.geometry.sceneRadius,
      maxSplats: maxExportSplats,
      use2DGS: this.use2DGS,
      cameraMeta,
      anchors: cameraAnchorsFromMeta(cameraMeta),
    })
  }
}

/**
 * Build a navigable, surface-aligned 2DGS / 3DGS `.ply` directly from
 * multi-view DA3 predictions (`predicted_depth`, `confidence`, `extrinsics`,
 * `intrinsics`) and the corresponding RGB keyframes.
 *
 * Upgraded with:
 * - Zero confidence drop on Hero View 0
 * - Depth-adaptive octree-band deduplication
 * - Sharpest-view color winner (no blurry multi-view edge averaging)
 * - Tight 2DGS oriented surfels + exact Hero camera metadata
 */
export function depthViewsToGaussianPly(
  input: MultiViewGaussianInput,
): SynthesizedGaussianSpace {
  const {
    numViews,
    width,
    height,
    depths,
    confidences,
    extrinsics,
    intrinsics,
    rgbFrames,
  } = input
  const confDropPercentile = input.confDropPercentile ?? 0.12
  const maxSplats = Math.max(2_000, input.maxSplats ?? 220_000)
  const use2DGS = input.use2DGS ?? true

  const pixelsPerView = width * height
  const totalPixels = numViews * pixelsPerView
  if (numViews <= 0 || pixelsPerView <= 0) {
    throw new Error('No depth views to synthesize.')
  }

  const sceneGeo = buildAlignedSceneGeometry({
    numViews,
    da3Width: width,
    da3Height: height,
    depths,
    confidences,
    extrinsics,
    intrinsics,
    confDropPercentile,
  })

  const { minDepth, maxDepth, confThreshold, avgFocal, medianDepth } = sceneGeo

  const initialCap = Math.min(totalPixels, Math.round(maxSplats * 1.45))
  const vPos = new Float32Array(initialCap * 3)
  const vCol = new Float32Array(initialCap * 3)
  const vNorm = new Float32Array(initialCap * 3)
  const vScale = new Float32Array(initialCap * 2)
  const vOpacity = new Float32Array(initialCap)
  const vScore = new Float32Array(initialCap)
  const cellIndex = new Map<string, number>()
  let fusedCount = 0

  const pixelStep = totalPixels > maxSplats * 2.8 ? 2 : 1
  const viewPts = new Float32Array(pixelsPerView * 3)
  const viewValid = new Uint8Array(pixelsPerView)

  // Normalize optional per-view sharpness scores
  const maxSharp = input.viewSharpness
    ? Math.max(1e-3, ...input.viewSharpness)
    : 1

  for (let v = 0; v < numViews; v++) {
    const cam = sceneGeo.viewCameras[v]!
    const T = cam.camToAligned
    const [camX, camY, camZ] = cam.camCenter
    const { invFx, invFy, cx, cy, focal } = cam
    const dBase = v * pixelsPerView
    const rgbBase = dBase * 3
    const isHeroView = v === 0
    const sharpWeight = input.viewSharpness?.[v]
      ? 0.5 + 1.5 * (input.viewSharpness[v]! / maxSharp)
      : isHeroView
        ? 1.5
        : 1.0

    for (let y = 0; y < height; y++) {
      const rayY = (y - cy) * invFy
      const rowOff = y * width
      for (let x = 0; x < width; x++) {
        const idx = rowOff + x
        const d = depths[dBase + idx]!
        const c = confidences[dBase + idx]!
        if (
          !Number.isFinite(d) ||
          d < minDepth ||
          d > maxDepth ||
          !Number.isFinite(c) ||
          (!isHeroView && c < confThreshold)
        ) {
          viewValid[idx] = 0
          continue
        }
        const xc = (x - cx) * invFx * d
        const yc = rayY * d
        const zc = d
        viewPts[idx * 3] = T[0]! * xc + T[1]! * yc + T[2]! * zc + T[3]!
        viewPts[idx * 3 + 1] = T[4]! * xc + T[5]! * yc + T[6]! * zc + T[7]!
        viewPts[idx * 3 + 2] = T[8]! * xc + T[9]! * yc + T[10]! * zc + T[11]!
        viewValid[idx] = 1
      }
    }

    const footprintFactor = pixelStep === 1 ? 0.62 : 1.15
    for (let y = 0; y < height; y += pixelStep) {
      const rowOff = y * width
      for (let x = 0; x < width; x += pixelStep) {
        const idx = rowOff + x
        if (!viewValid[idx]) continue

        const d = depths[dBase + idx]!
        let maxRelJump = 0
        if (x > 0 && viewValid[idx - 1]) {
          maxRelJump = Math.max(maxRelJump, Math.abs(depths[dBase + idx - 1]! - d) / d)
        }
        if (x + 1 < width && viewValid[idx + 1]) {
          maxRelJump = Math.max(maxRelJump, Math.abs(depths[dBase + idx + 1]! - d) / d)
        }
        if (y > 0 && viewValid[idx - width]) {
          maxRelJump = Math.max(maxRelJump, Math.abs(depths[dBase + idx - width]! - d) / d)
        }
        if (y + 1 < height && viewValid[idx + width]) {
          maxRelJump = Math.max(maxRelJump, Math.abs(depths[dBase + idx + width]! - d) / d)
        }
        // Keep Hero view silhouettes intact; prune harsh flying cliffs on secondary views
        if (!isHeroView && maxRelJump > 0.15) continue

        const wx = viewPts[idx * 3]!
        const wy = viewPts[idx * 3 + 1]!
        const wz = viewPts[idx * 3 + 2]!

        const leftOk = x > 0 && viewValid[idx - 1] && Math.abs(depths[dBase + idx - 1]! - d) / d < 0.08
        const rightOk = x + 1 < width && viewValid[idx + 1] && Math.abs(depths[dBase + idx + 1]! - d) / d < 0.08
        const upOk = y > 0 && viewValid[idx - width] && Math.abs(depths[dBase + idx - width]! - d) / d < 0.08
        const downOk = y + 1 < height && viewValid[idx + width] && Math.abs(depths[dBase + idx + width]! - d) / d < 0.08

        let dux = 0, duy = 0, duz = 0
        let dvx = 0, dvy = 0, dvz = 0
        if (leftOk && rightOk) {
          dux = (viewPts[(idx + 1) * 3]! - viewPts[(idx - 1) * 3]!) * 0.5
          duy = (viewPts[(idx + 1) * 3 + 1]! - viewPts[(idx - 1) * 3 + 1]!) * 0.5
          duz = (viewPts[(idx + 1) * 3 + 2]! - viewPts[(idx - 1) * 3 + 2]!) * 0.5
        } else if (rightOk) {
          dux = viewPts[(idx + 1) * 3]! - wx
          duy = viewPts[(idx + 1) * 3 + 1]! - wy
          duz = viewPts[(idx + 1) * 3 + 2]! - wz
        } else if (leftOk) {
          dux = wx - viewPts[(idx - 1) * 3]!
          duy = wy - viewPts[(idx - 1) * 3 + 1]!
          duz = wz - viewPts[(idx - 1) * 3 + 2]!
        }

        if (upOk && downOk) {
          dvx = (viewPts[(idx + width) * 3]! - viewPts[(idx - width) * 3]!) * 0.5
          dvy = (viewPts[(idx + width) * 3 + 1]! - viewPts[(idx - width) * 3 + 1]!) * 0.5
          dvz = (viewPts[(idx + width) * 3 + 2]! - viewPts[(idx - width) * 3 + 2]!) * 0.5
        } else if (downOk) {
          dvx = viewPts[(idx + width) * 3]! - wx
          dvy = viewPts[(idx + width) * 3 + 1]! - wy
          dvz = viewPts[(idx + width) * 3 + 2]! - wz
        } else if (upOk) {
          dvx = wx - viewPts[(idx - width) * 3]!
          dvy = wy - viewPts[(idx - width) * 3 + 1]!
          dvz = wz - viewPts[(idx - width) * 3 + 2]!
        }

        let nx = duy * dvz - duz * dvy
        let ny = duz * dvx - dux * dvz
        let nz = dux * dvy - duy * dvx
        const nLen = Math.hypot(nx, ny, nz)
        const toCamX = camX - wx
        const toCamY = camY - wy
        const toCamZ = camZ - wz
        if (nLen > 1e-8) {
          nx /= nLen
          ny /= nLen
          nz /= nLen
          if (nx * toCamX + ny * toCamY + nz * toCamZ < 0) {
            nx = -nx
            ny = -ny
            nz = -nz
          }
        } else {
          const tcLen = Math.hypot(toCamX, toCamY, toCamZ) || 1
          nx = toCamX / tcLen
          ny = toCamY / tcLen
          nz = toCamZ / tcLen
        }

        const baseRadius = (d / Math.max(30, focal)) * footprintFactor
        const duLen = Math.hypot(dux, duy, duz)
        const dvLen = Math.hypot(dvx, dvy, dvz)
        const s1 =
          duLen > 1e-6
            ? Math.max(baseRadius * 0.55, Math.min(baseRadius * 1.45, duLen * 0.65))
            : baseRadius
        const s2 =
          dvLen > 1e-6
            ? Math.max(baseRadius * 0.55, Math.min(baseRadius * 1.45, dvLen * 0.65))
            : baseRadius

        const opacity = isHeroView ? 0.99 : maxRelJump > 0.08 ? 0.8 : 0.96
        const score = Math.max(0.05, confidences[dBase + idx]!) * sharpWeight * (isHeroView ? 2.5 : 1.0)
        const r = rgbFrames[rgbBase + idx * 3]! / 255
        const g = rgbFrames[rgbBase + idx * 3 + 1]! / 255
        const b = rgbFrames[rgbBase + idx * 3 + 2]! / 255

        const key = computeDepthAdaptiveCellKey(wx, wy, wz, medianDepth, avgFocal, 0.82)
        const existing = cellIndex.get(key)

        if (existing !== undefined) {
          const oldScore = vScore[existing]!
          const colorDiff =
            Math.abs(vCol[existing * 3]! - r) +
            Math.abs(vCol[existing * 3 + 1]! - g) +
            Math.abs(vCol[existing * 3 + 2]! - b)

          if (colorDiff < 0.2) {
            const wNew = oldScore + score
            const a = oldScore / wNew
            const wB = score / wNew
            vPos[existing * 3] = vPos[existing * 3]! * a + wx * wB
            vPos[existing * 3 + 1] = vPos[existing * 3 + 1]! * a + wy * wB
            vPos[existing * 3 + 2] = vPos[existing * 3 + 2]! * a + wz * wB
            vCol[existing * 3] = vCol[existing * 3]! * a + r * wB
            vCol[existing * 3 + 1] = vCol[existing * 3 + 1]! * a + g * wB
            vCol[existing * 3 + 2] = vCol[existing * 3 + 2]! * a + b * wB
            vNorm[existing * 3] = vNorm[existing * 3]! * a + nx * wB
            vNorm[existing * 3 + 1] = vNorm[existing * 3 + 1]! * a + ny * wB
            vNorm[existing * 3 + 2] = vNorm[existing * 3 + 2]! * a + nz * wB
            vScale[existing * 2] = Math.min(vScale[existing * 2]!, s1) * 0.65 + s1 * 0.35
            vScale[existing * 2 + 1] = Math.min(vScale[existing * 2 + 1]!, s2) * 0.65 + s2 * 0.35
            vOpacity[existing] = Math.max(vOpacity[existing]!, opacity)
            vScore[existing] = Math.max(oldScore, score)
          } else if (score > oldScore) {
            vPos[existing * 3] = wx
            vPos[existing * 3 + 1] = wy
            vPos[existing * 3 + 2] = wz
            vCol[existing * 3] = r
            vCol[existing * 3 + 1] = g
            vCol[existing * 3 + 2] = b
            vNorm[existing * 3] = nx
            vNorm[existing * 3 + 1] = ny
            vNorm[existing * 3 + 2] = nz
            vScale[existing * 2] = s1
            vScale[existing * 2 + 1] = s2
            vOpacity[existing] = opacity
            vScore[existing] = score
          }
        } else if (fusedCount < initialCap) {
          const slot = fusedCount++
          cellIndex.set(key, slot)
          vPos[slot * 3] = wx
          vPos[slot * 3 + 1] = wy
          vPos[slot * 3 + 2] = wz
          vCol[slot * 3] = r
          vCol[slot * 3 + 1] = g
          vCol[slot * 3 + 2] = b
          vNorm[slot * 3] = nx
          vNorm[slot * 3 + 1] = ny
          vNorm[slot * 3 + 2] = nz
          vScale[slot * 2] = s1
          vScale[slot * 2 + 1] = s2
          vOpacity[slot] = opacity
          vScore[slot] = score
        }
      }
    }
  }

  cellIndex.clear()

  if (fusedCount === 0) {
    throw new Error(
      'No valid 3D Gaussian splats survived filtering. Try a clip with more texture or better lighting.',
    )
  }

  const encoded = encodePlyFromBuffers({
    buffers: { count: fusedCount, vPos, vCol, vNorm, vScale, vOpacity, vScore },
    medOffset: sceneGeo.medOffset,
    sceneRadius: sceneGeo.sceneRadius,
    maxSplats,
    use2DGS,
    cameraMeta: {
      heroPosition: sceneGeo.heroPosition,
      heroLookTarget: sceneGeo.heroLookTarget,
      heroFovY: sceneGeo.heroFovY,
      baselineRatio: sceneGeo.baselineRatio,
    },
  })

  return {
    plyBytes: encoded.plyBytes,
    splatCount: encoded.splatCount,
    cameraTrajectory: sceneGeo.cameraTrajectory,
    sceneRadius: sceneGeo.sceneRadius,
    heroFovY: sceneGeo.heroFovY,
    heroPosition: sceneGeo.heroPosition,
    heroLookTarget: sceneGeo.heroLookTarget,
    medianDepth: sceneGeo.medianDepth,
    baselineRatio: sceneGeo.baselineRatio,
    medOffset: sceneGeo.medOffset,
    heroIntrinsicsNorm: sceneGeo.heroIntrinsicsNorm,
  }
}

/**
 * Parse the `element vertex <N>` count from a binary or ASCII PLY header.
 */
export function parsePlyVertexCount(bytes: Uint8Array): number | undefined {
  const headerSlice = bytes.subarray(0, Math.min(bytes.length, 4096))
  const text = new TextDecoder('ascii', { fatal: false }).decode(headerSlice)
  if (!text.startsWith('ply')) return undefined
  const match = text.match(/element\s+vertex\s+(\d+)/)
  if (!match) return undefined
  const count = Number(match[1])
  return Number.isFinite(count) && count > 0 ? count : undefined
}

/**
 * Check whether a PLY header explicitly declares OpenGL +Y-up coordinates
 * (e.g. files exported by Photo3D Space) so we don't flip them upside down.
 */
export function isPlyOpenGlYUp(bytes: Uint8Array): boolean {
  const headerSlice = bytes.subarray(0, Math.min(bytes.length, 4096))
  const text = new TextDecoder('ascii', { fatal: false }).decode(headerSlice)
  return /comment\s+coordinate_system\s+opengl_y_up/i.test(text)
}

/**
 * Parse optional Photo3D Space Hero camera metadata comments from a saved `.ply`
 * header so reloading a previously exported space restores its original framing.
 */
export function parsePlyCameraMeta(bytes: Uint8Array): PlyCameraMeta | undefined {
  const headerSlice = bytes.subarray(0, Math.min(bytes.length, 4096))
  const text = new TextDecoder('ascii', { fatal: false }).decode(headerSlice)
  if (!text.startsWith('ply')) return undefined

  const parseVec3 = (tag: string): [number, number, number] | undefined => {
    const m = text.match(
      new RegExp(
        `comment\\s+${tag}\\s+([-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?)\\s+([-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?)\\s+([-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?)`,
      ),
    )
    if (!m) return undefined
    const x = Number(m[1])
    const y = Number(m[2])
    const z = Number(m[3])
    return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)
      ? [x, y, z]
      : undefined
  }

  const parseNum = (tag: string): number | undefined => {
    const m = text.match(
      new RegExp(
        `comment\\s+${tag}\\s+([-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?)`,
      ),
    )
    if (!m) return undefined
    const v = Number(m[1])
    return Number.isFinite(v) ? v : undefined
  }

  const heroPosition = parseVec3('photo3d_hero_pos')
  const heroLookTarget = parseVec3('photo3d_hero_target')
  const heroFovY = parseNum('photo3d_hero_fov')
  const baselineRatio = parseNum('photo3d_baseline_ratio')
  const heroAspect = parseNum('photo3d_hero_aspect')

  if (
    !heroPosition &&
    !heroLookTarget &&
    heroFovY === undefined &&
    baselineRatio === undefined &&
    heroAspect === undefined
  ) {
    return undefined
  }

  return { heroPosition, heroLookTarget, heroFovY, baselineRatio, heroAspect }
}

export interface DetectedHeroCamera {
  heroPosition: [number, number, number]
  heroLookTarget: [number, number, number]
  heroFovY?: number
  heroAspect?: number
  baselineRatio: number
}

const ANCHOR_LOG_SCALE_BASE = -10
const ANCHOR_TOLERANCE = 0.25

/**
 * Recover the Hero camera from invisible anchor splats written by Photo3D Space
 * exports (see `cameraAnchorsFromMeta`). Works for `.spz` files, which cannot
 * carry PLY header comments.
 */
export function readDetectedHeroCamera(
  packed: PackedSplats,
): DetectedHeroCamera | null {
  const roles: Partial<Record<0 | 1 | 2, [number, number, number]>> = {}
  packed.forEachSplat((_index, center, scales, _quat, opacity) => {
    if (opacity > 0.004) return
    const logS = Math.log(Math.max(1e-12, scales.x))
    for (const role of [0, 1, 2] as const) {
      if (Math.abs(logS - (ANCHOR_LOG_SCALE_BASE + role)) < ANCHOR_TOLERANCE) {
        if (!roles[role]) roles[role] = [center.x, center.y, center.z]
      }
    }
  })
  const pos = roles[0]
  const target = roles[1]
  if (!pos || !target) return null
  const cfg = roles[2]
  const fov = cfg?.[0]
  const aspect = cfg?.[1]
  return {
    heroPosition: pos,
    heroLookTarget: target,
    heroFovY: fov && fov > 1 ? fov : undefined,
    heroAspect: aspect && aspect > 0 ? aspect : undefined,
    baselineRatio: cfg?.[2] ?? 0,
  }
}
