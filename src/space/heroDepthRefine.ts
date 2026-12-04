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

  // Low-frequency residual on DA3 grid: r = invZ_da3 - (scale * disp_da2 + shift).
  // Use confidence-weighted, discontinuity-masked normalized convolution so coarse
  // DA3 silhouette offsets never smear a depth bulge onto foreground subjects.
  let smoothResidual: Float32Array | null = null
  if (residualWeight > 0) {
    const weightedRes = new Float32Array(da3N)
    const weightMap = new Float32Array(da3N)
    const invSpan = Math.max(1e-6, maxInvZ - minInvZ)

    const da3Inv = new Float32Array(da3N)
    for (let i = 0; i < da3N; i++) {
      const d = da3Depth[i]!
      da3Inv[i] =
        Number.isFinite(d) && d > 1e-4
          ? Math.min(maxInvZ, Math.max(minInvZ, 1 / d))
          : 0
    }

    for (let y = 0; y < da3Height; y++) {
      const v = da3Height <= 1 ? 0.5 : y / (da3Height - 1)
      const row = y * da3Width
      for (let x = 0; x < da3Width; x++) {
        const idx = row + x
        const invDa3 = da3Inv[idx]!
        if (invDa3 <= 0) continue

        // Suppress residual weight across depth cliffs so FG/BG never contaminate each other
        let maxLocalJump = 0
        if (x > 0 && da3Inv[idx - 1]! > 0) {
          maxLocalJump = Math.max(maxLocalJump, Math.abs(da3Inv[idx - 1]! - invDa3))
        }
        if (x + 1 < da3Width && da3Inv[idx + 1]! > 0) {
          maxLocalJump = Math.max(maxLocalJump, Math.abs(da3Inv[idx + 1]! - invDa3))
        }
        if (y > 0 && da3Inv[idx - da3Width]! > 0) {
          maxLocalJump = Math.max(maxLocalJump, Math.abs(da3Inv[idx - da3Width]! - invDa3))
        }
        if (y + 1 < da3Height && da3Inv[idx + da3Width]! > 0) {
          maxLocalJump = Math.max(maxLocalJump, Math.abs(da3Inv[idx + da3Width]! - invDa3))
        }
        if (maxLocalJump > invDa3 * 0.14) continue

        const u = da3Width <= 1 ? 0.5 : x / (da3Width - 1)
        const disp = sampleGridBilinear(da2Disparity, da2Width, da2Height, u, v)
        const predInv = fit.scale * disp + fit.shift
        const diff = invDa3 - predInv
        // Reject large local silhouette mismatches between coarse DA3 and crisp DA2
        if (Math.abs(diff) > invSpan * 0.28) continue

        const conf = da3Confidence[idx]!
        const w = Number.isFinite(conf) && conf > 0 ? Math.min(10, Math.max(0.1, conf)) : 0.25
        weightedRes[idx] = diff * w
        weightMap[idx] = w
      }
    }

    const smoothRadius = Math.max(4, Math.round(Math.max(da3Width, da3Height) / 22))
    const numSmooth = separableSmooth(weightedRes, da3Width, da3Height, smoothRadius)
    const denSmooth = separableSmooth(weightMap, da3Width, da3Height, smoothRadius)
    smoothResidual = new Float32Array(da3N)
    for (let i = 0; i < da3N; i++) {
      const den = denSmooth[i]!
      smoothResidual[i] = den > 1e-5 ? numSmooth[i]! / den : 0
    }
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
 * Fast 5×5 Depth-Preserving (Trilateral) Joint Bilateral Filter in inverse-depth
 * space guided by the Hero photo's RGB color (or grayscale luminance fallback)
 * AND relative inverse-depth proximity.
 *
 * Adding the inverse-depth range kernel prevents blurring across foreground /
 * background cliffs even when both sides share similar color or brightness
 * (e.g. a white shirt in front of a white wall, or dark hair over dark wood).
 */
export function jointBilateralRefineDepth(params: {
  depth: Float32Array
  width: number
  height: number
  /** Grayscale luminance [0..1] of Hero photo at (width, height) */
  guideLuma?: Float32Array
  /** Optional full RGBA [0..255] of Hero photo at (width, height) — preferred over luma */
  guideRgba?: Uint8ClampedArray
  sigmaSpatial?: number
  sigmaRange?: number
  /** Relative inverse-depth sigma to preserve sharp occlusion cliffs (default 0.14) */
  sigmaRelInvDepth?: number
}): Float32Array {
  const { depth, width, height, guideLuma, guideRgba } = params
  const sigmaS = params.sigmaSpatial ?? 1.5
  const sigmaR = params.sigmaRange ?? 0.08
  const sigmaRelInv = params.sigmaRelInvDepth ?? 0.14
  const inv2SigS2 = 1 / (2 * sigmaS * sigmaS)
  const inv2SigR2 = 1 / (2 * sigmaR * sigmaR)
  const inv2SigD2 = 1 / (2 * sigmaRelInv * sigmaRelInv)
  const radius = 2

  const n = width * height
  const invDepth = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const d = depth[i]!
    invDepth[i] = Number.isFinite(d) && d > 1e-4 ? 1 / d : 0
  }

  const useRgb = Boolean(guideRgba && guideRgba.length >= n * 4)
  const luma = !useRgb ? (guideLuma ?? new Float32Array(n).fill(0.5)) : null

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
      const centerInv = invDepth[centerIdx]!
      if (centerInv <= 0) {
        out[centerIdx] = depth[centerIdx]!
        continue
      }

      const invCenterInv = 1 / centerInv
      const cOff = centerIdx * 4
      const cR = useRgb ? guideRgba![cOff]! / 255 : 0
      const cG = useRgb ? guideRgba![cOff + 1]! / 255 : 0
      const cB = useRgb ? guideRgba![cOff + 2]! / 255 : 0
      const centerL = luma ? luma[centerIdx]! : 0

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

          // Depth-range weight: hard-protects cliffs even on matching colors
          const relDiff = (nInv - centerInv) * invCenterInv
          const wD = Math.exp(-(relDiff * relDiff) * inv2SigD2)

          let colorDistSq: number
          if (useRgb) {
            const nOff = nIdx * 4
            const dr = guideRgba![nOff]! / 255 - cR
            const dg = guideRgba![nOff + 1]! / 255 - cG
            const db = guideRgba![nOff + 2]! / 255 - cB
            // Perceptual RGB distance (normalized so white-to-black = 1.0)
            colorDistSq = 0.3 * dr * dr + 0.59 * dg * dg + 0.11 * db * db + 0.25 * ((dr - dg) * (dr - dg) + (dg - db) * (dg - db)) * 0.25
          } else {
            const dl = luma![nIdx]! - centerL
            colorDistSq = dl * dl
          }

          const w = wS * wD * Math.exp(-colorDistSq * inv2SigR2)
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
 * Collapse soft 2–4px monocular depth transition ramps along occlusion cliffs
 * into razor-sharp 1-pixel step edges aligned to the Hero photo's RGB pixels.
 *
 * Strictly checks local bimodality (`zFar / zNear > minJumpRatio` inside a 5×5
 * window, with the center pixel sitting strictly inside the intermediate ramp
 * band), leaving smooth receding floors, ceilings, and walls untouched while
 * eliminating floating mid-air fringe triangles and preserving 100% of
 * observable foreground silhouettes (hair, face, arms, shoes, pillars, signs).
 */
export function snapDepthTransitionPixels(params: {
  depth: Float32Array
  guideRgba: Uint8ClampedArray
  width: number
  height: number
  /** Minimum local far/near ratio to treat a 5×5 patch as an occlusion cliff (default 1.18) */
  minJumpRatio?: number
  /** Number of sharpening passes (default 3) */
  passes?: number
}): Float32Array {
  const { guideRgba, width, height } = params
  const minJumpRatio = params.minJumpRatio ?? 1.18
  const passes = Math.max(1, Math.min(5, params.passes ?? 3))
  const n = width * height
  let cur = Float32Array.from(params.depth)
  if (n <= 0 || width < 5 || height < 5) return cur

  const windowVals = new Float32Array(25)

  for (let pass = 0; pass < passes; pass++) {
    const next = Float32Array.from(cur)

    for (let y = 2; y < height - 2; y++) {
      const row = y * width
      for (let x = 2; x < width - 2; x++) {
        const idx = row + x
        const cD = cur[idx]!
        if (!Number.isFinite(cD) || cD <= 1e-4) continue

        // Quick 3×3 gradient pre-check so smooth regions cost almost nothing
        const dL = cur[idx - 1]!
        const dR = cur[idx + 1]!
        const dU = cur[idx - width]!
        const dB = cur[idx + width]!
        const min4 = Math.min(cD, dL, dR, dU, dB)
        const max4 = Math.max(cD, dL, dR, dU, dB)
        if (min4 <= 1e-4 || max4 / min4 < 1.05) continue

        // Gather 5×5 depths to test true bimodal foreground/background separation
        let wCnt = 0
        for (let dy = -2; dy <= 2; dy++) {
          const nRow = (y + dy) * width
          for (let dx = -2; dx <= 2; dx++) {
            const v = cur[nRow + x + dx]!
            if (Number.isFinite(v) && v > 1e-4) {
              windowVals[wCnt++] = v
            }
          }
        }
        if (wCnt < 12) continue

        const slice = windowVals.subarray(0, wCnt).sort()
        const zNear = slice[Math.floor(wCnt * 0.14)]!
        const zFar = slice[Math.floor(wCnt * 0.86)]!
        if (zNear <= 1e-4 || zFar / zNear < minJumpRatio) continue

        const invNear = 1 / zNear
        const invFar = 1 / zFar
        const invSpan = invNear - invFar
        if (invSpan <= 1e-6) continue

        // Check if center pixel sits strictly in the intermediate transition ramp
        const cInv = 1 / cD
        const t = (cInv - invFar) / invSpan
        if (t <= 0.06 || t >= 0.94) continue

        // Guard against smooth tilted planes: require genuine near & far clusters
        let nearCount = 0
        let farCount = 0
        let nearInvSum = 0
        let farInvSum = 0
        let bestNearDist = Infinity
        let bestFarDist = Infinity
        let bestNearInv = invNear
        let bestFarInv = invFar

        const cOff = idx * 4
        const cR = guideRgba[cOff]! / 255
        const cG = guideRgba[cOff + 1]! / 255
        const cB = guideRgba[cOff + 2]! / 255

        for (let dy = -2; dy <= 2; dy++) {
          const nRow = (y + dy) * width
          for (let dx = -2; dx <= 2; dx++) {
            if (dx === 0 && dy === 0) continue
            const nIdx = nRow + x + dx
            const nd = cur[nIdx]!
            if (!Number.isFinite(nd) || nd <= 1e-4) continue
            const nInv = 1 / nd
            const nt = (nInv - invFar) / invSpan

            if (nt >= 0.85) {
              nearCount++
              nearInvSum += nInv
              const nOff = nIdx * 4
              const dr = guideRgba[nOff]! / 255 - cR
              const dg = guideRgba[nOff + 1]! / 255 - cG
              const db = guideRgba[nOff + 2]! / 255 - cB
              const dist = 0.3 * dr * dr + 0.59 * dg * dg + 0.11 * db * db
              if (dist < bestNearDist) {
                bestNearDist = dist
                bestNearInv = nInv
              }
            } else if (nt <= 0.15) {
              farCount++
              farInvSum += nInv
              const nOff = nIdx * 4
              const dr = guideRgba[nOff]! / 255 - cR
              const dg = guideRgba[nOff + 1]! / 255 - cG
              const db = guideRgba[nOff + 2]! / 255 - cB
              const dist = 0.3 * dr * dr + 0.59 * dg * dg + 0.11 * db * db
              if (dist < bestFarDist) {
                bestFarDist = dist
                bestFarInv = nInv
              }
            }
          }
        }

        // Require true bimodal separation (more than half of the 24 neighbors
        // clustered at the near & far modes) so smooth linear planes like
        // receding floors and ceilings are never altered.
        if (nearCount < 4 || farCount < 4 || nearCount + farCount < 13) continue

        // Snap ramp pixel cleanly to whichever side matches its RGB color best
        // (with a mild tie-breaker toward its existing depth proximity)
        const nearScore = bestNearDist + (1 - t) * 0.002
        const farScore = bestFarDist + t * 0.002
        if (nearScore <= farScore) {
          const snapInv = 0.5 * bestNearInv + 0.5 * (nearInvSum / nearCount)
          next[idx] = 1 / snapInv
        } else {
          const snapInv = 0.5 * bestFarInv + 0.5 * (farInvSum / farCount)
          next[idx] = 1 / snapInv
        }
      }
    }

    cur = next
  }

  // Final isolated-speckle pass: remove any 1-pixel floating orphan depth spikes
  // (where at least 3 of 4 cardinal neighbors disagree with center by > 12%)
  const cleaned = Float32Array.from(cur)
  for (let y = 1; y < height - 1; y++) {
    const row = y * width
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x
      const d = cur[idx]!
      if (!Number.isFinite(d) || d <= 1e-4) continue
      const n0 = cur[idx - 1]!
      const n1 = cur[idx + 1]!
      const n2 = cur[idx - width]!
      const n3 = cur[idx + width]!
      let diffCount = 0
      if (Math.max(d, n0) / Math.min(d, n0) > 1.12) diffCount++
      if (Math.max(d, n1) / Math.min(d, n1) > 1.12) diffCount++
      if (Math.max(d, n2) / Math.min(d, n2) > 1.12) diffCount++
      if (Math.max(d, n3) / Math.min(d, n3) > 1.12) diffCount++
      if (diffCount >= 3) {
        const sorted4 = [n0, n1, n2, n3].sort((a, b) => a - b)
        cleaned[idx] = 0.5 * (sorted4[1]! + sorted4[2]!)
      }
    }
  }

  return cleaned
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
