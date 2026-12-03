/**
 * High-resolution Hero depth refinement for Live Photo / Video → 3D Space.
 *
 * Bridges two complementary on-device models:
 * 1. Multi-view Depth Anything 3 (DA3 Small) gives metric-consistent camera poses,
 *    intrinsics, and global 3D layout across all video frames, but at ViT-constrained
 *    resolution (336–448px).
 * 2. Monocular Depth Anything V2 Base (q8) gives razor-sharp 518px silhouettes
 *    (hair, faces, poles, furniture) via serialized iPhone-safe tiling, but only
 *    outputs relative disparity (higher = closer).
 *
 * This module aligns DA2 disparity to DA3 View-0 metric-relative depth in
 * physically linear inverse-depth space (`1 / Z`), preserves DA3's global metric
 * layout via a smooth low-frequency residual correction, snaps object boundaries
 * to exact Hero photo pixels with a fast 5×5 joint bilateral filter, and builds
 * a foreground-preserving depth-tear mask for visibility gating.
 */

import { sampleGridBilinear } from '../lib/depthTiling'

export interface InverseDepthAffineFit {
  scale: number
  shift: number
  inlierCount: number
  valid: boolean
}

export interface RefinedHeroDepthResult {
  /** Positive camera-space depth Z matching DA3 View-0 scale */
  depth: Float32Array
  width: number
  height: number
  fit: InverseDepthAffineFit
  usedDa2: boolean
}

function percentile(sorted: Float32Array, p: number): number {
  if (sorted.length === 0) return 0
  const idx = Math.min(
    sorted.length - 1,
    Math.max(0, Math.floor(p * (sorted.length - 1))),
  )
  return sorted[idx]!
}

/**
 * Separable 2-pass box blur (approximates Gaussian when run twice) on a small
 * Float32Array grid. Used strictly for low-frequency metric residual transfer.
 */
function separableSmooth(
  src: Float32Array,
  width: number,
  height: number,
  radius: number,
): Float32Array {
  const r = Math.max(1, Math.min(24, Math.round(radius)))
  const tmp = new Float32Array(width * height)
  const dst = new Float32Array(width * height)

  const pass = (inp: Float32Array, out: Float32Array) => {
    // Horizontal
    for (let y = 0; y < height; y++) {
      const row = y * width
      let sum = 0
      let count = 0
      for (let x = 0; x <= Math.min(width - 1, r); x++) {
        sum += inp[row + x]!
        count++
      }
      for (let x = 0; x < width; x++) {
        tmp[row + x] = sum / Math.max(1, count)
        const addX = x + r + 1
        if (addX < width) {
          sum += inp[row + addX]!
          count++
        }
        const remX = x - r
        if (remX >= 0) {
          sum -= inp[row + remX]!
          count--
        }
      }
    }
    // Vertical
    for (let x = 0; x < width; x++) {
      let sum = 0
      let count = 0
      for (let y = 0; y <= Math.min(height - 1, r); y++) {
        sum += tmp[y * width + x]!
        count++
      }
      for (let y = 0; y < height; y++) {
        out[y * width + x] = sum / Math.max(1, count)
        const addY = y + r + 1
        if (addY < height) {
          sum += tmp[addY * width + x]!
          count++
        }
        const remY = y - r
        if (remY >= 0) {
          sum -= tmp[remY * width + x]!
          count--
        }
      }
    }
  }

  pass(src, dst)
  pass(dst, dst)
  return dst
}

/**
 * Robustly fit `1 / Z_da3 ≈ scale * da2Disparity + shift` using confidence-weighted
 * least squares followed by an outlier-trimmed IRLS pass.
 */
export function fitDa2DisparityToDa3InverseDepth(params: {
  da2Disparity: Float32Array
  da2Width: number
  da2Height: number
  da3Depth: Float32Array
  da3Confidence: Float32Array
  da3Width: number
  da3Height: number
}): InverseDepthAffineFit {
  const {
    da2Disparity,
    da2Width,
    da2Height,
    da3Depth,
    da3Confidence,
    da3Width,
    da3Height,
  } = params

  const nPix = da3Width * da3Height
  if (nPix <= 0 || da2Width <= 0 || da2Height <= 0) {
    return { scale: 0, shift: 0, inlierCount: 0, valid: false }
  }

  // Subsample up to ~4096 pixels for fast robust fitting
  const step = Math.max(1, Math.floor(Math.sqrt(nPix / 4096)))
  const xs: number[] = []
  const ys: number[] = []
  const ws: number[] = []
  const confList: number[] = []
  const depthList: number[] = []

  for (let y = 0; y < da3Height; y += step) {
    for (let x = 0; x < da3Width; x += step) {
      const idx = y * da3Width + x
      const d = da3Depth[idx]!
      const c = da3Confidence[idx]!
      if (Number.isFinite(d) && d > 1e-4 && Number.isFinite(c)) {
        confList.push(c)
        depthList.push(d)
      }
    }
  }
  if (depthList.length < 16) {
    return { scale: 0, shift: 0, inlierCount: 0, valid: false }
  }

  const confSorted = Float32Array.from(confList).sort()
  const depthSorted = Float32Array.from(depthList).sort()
  const confFloor = percentile(confSorted, 0.25)
  const zLow = Math.max(1e-3, percentile(depthSorted, 0.02))
  const zHigh = Math.max(zLow * 1.1, percentile(depthSorted, 0.98))

  for (let y = 0; y < da3Height; y += step) {
    const v = da3Height <= 1 ? 0.5 : y / (da3Height - 1)
    for (let x = 0; x < da3Width; x += step) {
      const idx = y * da3Width + x
      const d = da3Depth[idx]!
      const c = da3Confidence[idx]!
      if (
        !Number.isFinite(d) ||
        d < zLow ||
        d > zHigh ||
        !Number.isFinite(c) ||
        c < confFloor
      ) {
        continue
      }
      const u = da3Width <= 1 ? 0.5 : x / (da3Width - 1)
      const disp = sampleGridBilinear(da2Disparity, da2Width, da2Height, u, v)
      if (!Number.isFinite(disp)) continue
      xs.push(disp)
      ys.push(1 / d)
      ws.push(Math.max(0.1, c - confFloor + 0.1))
    }
  }

  if (xs.length < 16) {
    return { scale: 0, shift: 0, inlierCount: 0, valid: false }
  }

  const solveWeighted = (weights: number[]) => {
    let sw = 0
    let sx = 0
    let sy = 0
    let sxx = 0
    let sxy = 0
    for (let i = 0; i < xs.length; i++) {
      const w = weights[i]!
      if (w <= 0) continue
      const x = xs[i]!
      const y = ys[i]!
      sw += w
      sx += w * x
      sy += w * y
      sxx += w * x * x
      sxy += w * x * y
    }
    if (sw < 1e-8) return null
    const mx = sx / sw
    const my = sy / sw
    const vx = sxx / sw - mx * mx
    const cov = sxy / sw - mx * my
    if (vx < 1e-7) return null
    const scale = cov / vx
    const shift = my - scale * mx
    return { scale, shift }
  }

  const fit1 = solveWeighted(ws)
  if (!fit1 || !Number.isFinite(fit1.scale) || fit1.scale <= 1e-6) {
    return { scale: 0, shift: 0, inlierCount: 0, valid: false }
  }

  // IRLS Huber pass: reject residuals > 2.5 * MAD
  const absRes = new Float32Array(xs.length)
  for (let i = 0; i < xs.length; i++) {
    absRes[i] = Math.abs(ys[i]! - (fit1.scale * xs[i]! + fit1.shift))
  }
  const sortedRes = Float32Array.from(absRes).sort()
  const mad = Math.max(1e-5, percentile(sortedRes, 0.5))
  const cutoff = mad * 2.5

  const refinedWeights = new Array<number>(xs.length)
  let inlierCount = 0
  for (let i = 0; i < xs.length; i++) {
    const r = absRes[i]!
    if (r <= cutoff) {
      refinedWeights[i] = ws[i]! / (1 + (r / mad) * 0.5)
      inlierCount++
    } else {
      refinedWeights[i] = 0
    }
  }

  const fit2 = inlierCount >= 16 ? solveWeighted(refinedWeights) : fit1
  if (!fit2 || !Number.isFinite(fit2.scale) || fit2.scale <= 1e-6) {
    return {
      scale: fit1.scale,
      shift: fit1.shift,
      inlierCount: xs.length,
      valid: true,
    }
  }

  return {
    scale: fit2.scale,
    shift: fit2.shift,
    inlierCount,
    valid: true,
  }
}

/**
 * Align a high-resolution monocular DA2 disparity map into DA3 View-0's metric
 * depth coordinate frame, preserving DA3's low-frequency 3D geometry while
 * keeping DA2's crisp 518px object boundaries.
 */
export function alignDa2ToDa3Depth(params: {
  da2Disparity: Float32Array
  da2Width: number
  da2Height: number
  da3Depth: Float32Array
  da3Confidence: Float32Array
  da3Width: number
  da3Height: number
  /** Strength of low-frequency DA3 metric residual transfer (default 0.75) */
  residualWeight?: number
}): RefinedHeroDepthResult {
  const {
    da2Disparity,
    da2Width,
    da2Height,
    da3Depth,
    da3Confidence,
    da3Width,
    da3Height,
  } = params
  const residualWeight = params.residualWeight ?? 0.75

  // Compute safe positive depth bounds from DA3 View 0
  const da3Samples: number[] = []
  const da3N = da3Width * da3Height
  const stride = Math.max(1, Math.floor(da3N / 4096))
  for (let i = 0; i < da3N; i += stride) {
    const d = da3Depth[i]!
    if (Number.isFinite(d) && d > 1e-4) da3Samples.push(d)
  }
  const sortedZ = Float32Array.from(da3Samples).sort()
  const minZ = Math.max(1e-3, percentile(sortedZ, 0.005) * 0.85)
  const maxZ = Math.max(minZ * 2, percentile(sortedZ, 0.995) * 1.25)
  const minInvZ = 1 / maxZ
  const maxInvZ = 1 / minZ

  const fit = fitDa2DisparityToDa3InverseDepth({
    da2Disparity,
    da2Width,
    da2Height,
    da3Depth,
    da3Confidence,
    da3Width,
    da3Height,
  })

  // Fallback if DA2 correlation is degenerate: smoothly upsample DA3 directly.
  if (!fit.valid) {
    const fallback = new Float32Array(da2Width * da2Height)
    for (let y = 0; y < da2Height; y++) {
      const v = da2Height <= 1 ? 0.5 : y / (da2Height - 1)
      for (let x = 0; x < da2Width; x++) {
        const u = da2Width <= 1 ? 0.5 : x / (da2Width - 1)
        const z = sampleGridBilinear(da3Depth, da3Width, da3Height, u, v)
        fallback[y * da2Width + x] = Math.min(maxZ, Math.max(minZ, z))
      }
    }
    return {
      depth: fallback,
      width: da2Width,
      height: da2Height,
      fit,
      usedDa2: false,
    }
  }

  // Low-frequency residual on DA3 grid: r = invZ_da3 - (scale * disp_da2 + shift)
  let smoothResidual: Float32Array | null = null
  if (residualWeight > 0) {
    const rawResidual = new Float32Array(da3N)
    const invSpan = maxInvZ - minInvZ
    for (let y = 0; y < da3Height; y++) {
      const v = da3Height <= 1 ? 0.5 : y / (da3Height - 1)
      const row = y * da3Width
      for (let x = 0; x < da3Width; x++) {
        const u = da3Width <= 1 ? 0.5 : x / (da3Width - 1)
        const d = da3Depth[row + x]!
        if (!Number.isFinite(d) || d <= 1e-4) {
          rawResidual[row + x] = 0
          continue
        }
        const invDa3 = Math.min(maxInvZ, Math.max(minInvZ, 1 / d))
        const disp = sampleGridBilinear(da2Disparity, da2Width, da2Height, u, v)
        const predInv = fit.scale * disp + fit.shift
        // Clamp per-pixel residual so silhouette edge mismatches never pollute the smooth field
        rawResidual[row + x] = Math.max(
          -invSpan * 0.35,
          Math.min(invSpan * 0.35, invDa3 - predInv),
        )
      }
    }
    const smoothRadius = Math.max(4, Math.round(Math.max(da3Width, da3Height) / 22))
    smoothResidual = separableSmooth(rawResidual, da3Width, da3Height, smoothRadius)
  }

  const out = new Float32Array(da2Width * da2Height)
  for (let y = 0; y < da2Height; y++) {
    const v = da2Height <= 1 ? 0.5 : y / (da2Height - 1)
    const row = y * da2Width
    for (let x = 0; x < da2Width; x++) {
      const u = da2Width <= 1 ? 0.5 : x / (da2Width - 1)
      let invZ = fit.scale * da2Disparity[row + x]! + fit.shift
      if (smoothResidual) {
        const corr = sampleGridBilinear(smoothResidual, da3Width, da3Height, u, v)
        invZ += residualWeight * corr
      }
      const clampedInvZ = Math.min(maxInvZ, Math.max(minInvZ, invZ))
      out[row + x] = 1 / clampedInvZ
    }
  }

  return {
    depth: out,
    width: da2Width,
    height: da2Height,
    fit,
    usedDa2: true,
  }
}

/**
 * Fast 5×5 Joint Bilateral Filter in inverse-depth space guided by the Hero
 * photo's normalized luminance `[0..1]`. Snaps depth discontinuities cleanly
 * to exact photo edges (hair, faces, furniture) while smoothing noise inside
 * uniform surfaces.
 */
export function jointBilateralRefineDepth(params: {
  depth: Float32Array
  width: number
  height: number
  /** Grayscale luminance [0..1] of Hero photo at (width, height) */
  guideLuma: Float32Array
  sigmaSpatial?: number
  sigmaRange?: number
}): Float32Array {
  const { depth, width, height, guideLuma } = params
  const sigmaS = params.sigmaSpatial ?? 1.6
  const sigmaR = params.sigmaRange ?? 0.075
  const inv2SigS2 = 1 / (2 * sigmaS * sigmaS)
  const inv2SigR2 = 1 / (2 * sigmaR * sigmaR)
  const radius = 2

  const n = width * height
  const invDepth = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const d = depth[i]!
    invDepth[i] = Number.isFinite(d) && d > 1e-4 ? 1 / d : 0
  }

  // Precompute 5×5 spatial kernel weights
  const spatialKernel = new Float32Array((2 * radius + 1) * (2 * radius + 1))
  let k = 0
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      spatialKernel[k++] = Math.exp(-(dx * dx + dy * dy) * inv2SigS2)
    }
  }

  const out = new Float32Array(n)
  for (let y = 0; y < height; y++) {
    const row = y * width
    for (let x = 0; x < width; x++) {
      const centerIdx = row + x
      const centerL = guideLuma[centerIdx]!
      const centerInv = invDepth[centerIdx]!
      if (centerInv <= 0) {
        out[centerIdx] = depth[centerIdx]!
        continue
      }

      let wSum = 0
      let valSum = 0
      let ki = 0
      for (let dy = -radius; dy <= radius; dy++) {
        const ny = y + dy
        if (ny < 0 || ny >= height) {
          ki += 2 * radius + 1
          continue
        }
        const nRow = ny * width
        for (let dx = -radius; dx <= radius; dx++) {
          const wS = spatialKernel[ki++]!
          const nx = x + dx
          if (nx < 0 || nx >= width) continue
          const nIdx = nRow + nx
          const nInv = invDepth[nIdx]!
          if (nInv <= 0) continue
          const dl = guideLuma[nIdx]! - centerL
          const w = wS * Math.exp(-(dl * dl) * inv2SigR2)
          wSum += w
          valSum += w * nInv
        }
      }

      const refinedInv = wSum > 1e-8 ? valSum / wSum : centerInv
      out[centerIdx] = refinedInv > 1e-6 ? 1 / refinedInv : depth[centerIdx]!
    }
  }

  return out
}

/**
 * Mark pixels adjacent to true depth discontinuities (`maxZ / minZ > ratioThreshold`)
 * dilated by 1 pixel so secondary-view disocclusion splats are always allowed to
 * fill behind Hero depth-tear edges without leaving dark silhouette cracks.
 */
export function buildHeroTearMask(
  depth: Float32Array,
  width: number,
  height: number,
  ratioThreshold = 1.12,
): Uint8Array {
  const raw = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) {
    const row = y * width
    for (let x = 0; x < width; x++) {
      const idx = row + x
      const d = depth[idx]!
      if (!Number.isFinite(d) || d <= 1e-4) {
        raw[idx] = 1
        continue
      }
      let torn = false
      if (x + 1 < width) {
        const dn = depth[idx + 1]!
        if (dn > 1e-4 && Math.max(d, dn) / Math.min(d, dn) > ratioThreshold) {
          torn = true
        }
      }
      if (!torn && y + 1 < height) {
        const dn = depth[idx + width]!
        if (dn > 1e-4 && Math.max(d, dn) / Math.min(d, dn) > ratioThreshold) {
          torn = true
        }
      }
      if (torn) {
        raw[idx] = 1
        if (x + 1 < width) raw[idx + 1] = 1
        if (y + 1 < height) raw[idx + width] = 1
      }
    }
  }

  // Dilate by 1 pixel so behind-edge splats overlap cleanly under foreground rims
  const dilated = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) {
    const row = y * width
    for (let x = 0; x < width; x++) {
      const idx = row + x
      if (
        raw[idx] ||
        (x > 0 && raw[idx - 1]) ||
        (x + 1 < width && raw[idx + 1]) ||
        (y > 0 && raw[idx - width]) ||
        (y + 1 < height && raw[idx + width])
      ) {
        dilated[idx] = 1
      }
    }
  }
  return dilated
}

/** Extract normalized grayscale luminance [0..1] from an RGBA buffer. */
export function rgbaToLuma(rgba: Uint8ClampedArray, width: number, height: number): Float32Array {
  const n = width * height
  const out = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const o = i * 4
    out[i] =
      (0.299 * rgba[o]! + 0.587 * rgba[o + 1]! + 0.114 * rgba[o + 2]!) / 255
  }
  return out
}
