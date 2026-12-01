/**
 * Depth discontinuity masks, dilation, and canvas expansion for layered fill.
 * G0+: matte-aware silhouette + fuller body invent; G2 mid-layer clustering.
 */

export interface OcclusionMasks {
  /** 0..1, high at depth jumps (raw gradient strength) */
  edge: Float32Array
  /** 1 = fill / invent (subject body + pads), 0 = keep */
  fill: Float32Array
  /** 1 = solid foreground subject (matte or near depth body) */
  foreground: Float32Array
  /**
   * Soft band around the FG silhouette — use for FG mesh drop / tear.
   * Excludes internal depth edges (windows, body panel noise).
   */
  silhouette: Float32Array
  /** Soft alpha 0..1 for FG compositing (matte when available) */
  softAlpha: Float32Array
  width: number
  height: number
}

/** G2: mid-layer mask (furniture / second plane between FG and far BG). */
export interface MidLayerMasks {
  /** 1 = mid-plane pixels (not FG, not far BG) */
  mid: Float32Array
  /** Fill invent on mid plate where FG occludes mid */
  midFill: Float32Array
  /** Softened mid depth (FG holes pulled from neighbors) */
  midDepth: Float32Array
  width: number
  height: number
  /** Fraction of non-FG pixels classified as mid — low → skip mid mesh */
  midCoverage: number
}

export interface ExpandResult {
  canvas: HTMLCanvasElement
  mask: Float32Array
  /** Original content placed at this pixel offset */
  offsetX: number
  offsetY: number
  /** Pad as fraction of original short side */
  padFraction: number
  origWidth: number
  origHeight: number
}

/** Sample bilinear depth in 0..1 UV space. */
export function sampleDepth(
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
  const d00 = depth[y0 * width + x0]
  const d10 = depth[y0 * width + x1]
  const d01 = depth[y1 * width + x0]
  const d11 = depth[y1 * width + x1]
  return (d00 * (1 - tx) + d10 * tx) * (1 - ty) + (d01 * (1 - tx) + d11 * tx) * ty
}

/** Light separable box blur — kills speckles that become false tears. */
export function smoothDepth(
  depth: Float32Array,
  width: number,
  height: number,
  radius = 1,
): Float32Array {
  const r = Math.max(0, Math.round(radius))
  if (r === 0) return new Float32Array(depth)
  const tmp = new Float32Array(depth.length)
  const out = new Float32Array(depth.length)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sum = 0
      let n = 0
      const x0 = Math.max(0, x - r)
      const x1 = Math.min(width - 1, x + r)
      const row = y * width
      for (let xx = x0; xx <= x1; xx++) {
        sum += depth[row + xx]
        n++
      }
      tmp[row + x] = sum / n
    }
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sum = 0
      let n = 0
      const y0 = Math.max(0, y - r)
      const y1 = Math.min(height - 1, y + r)
      for (let yy = y0; yy <= y1; yy++) {
        sum += tmp[yy * width + x]
        n++
      }
      out[y * width + x] = sum / n
    }
  }
  return out
}

function percentileOf(values: Float32Array, p: number): number {
  const copy = Float32Array.from(values)
  copy.sort()
  const idx = Math.min(
    copy.length - 1,
    Math.max(0, Math.floor(p * (copy.length - 1))),
  )
  return copy[idx]
}

/**
 * Build edge + solid FG + silhouette + fill masks from a relative depth map
 * (higher = closer). Fill invents behind the subject; silhouette drives mesh tear.
 */
export function buildOcclusionMasks(
  depth: Float32Array,
  width: number,
  height: number,
  options?: {
    /** Relative jump threshold (fraction of depth range ≈ 1); adaptive floor */
    edgeThreshold?: number
    /** Dilation radius in pixels for fill region */
    dilateRadius?: number
    /** Pre-blur radius before gradients (reduces body-panel false edges) */
    smoothRadius?: number
  },
): OcclusionMasks {
  const edgeThresholdFloor = options?.edgeThreshold ?? 0.085
  const dilateRadius =
    options?.dilateRadius ??
    Math.max(8, Math.round(Math.min(width, height) * 0.045))
  const smoothRadius = options?.smoothRadius ?? 1

  const smoothed = smoothDepth(depth, width, height, smoothRadius)
  const n = width * height
  const edge = new Float32Array(n)
  const grad = new Float32Array(n)

  // Sobel-ish gradient magnitude (smoother than raw neighbor jumps).
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x
      const xm = Math.max(0, x - 1)
      const xp = Math.min(width - 1, x + 1)
      const ym = Math.max(0, y - 1)
      const yp = Math.min(height - 1, y + 1)
      const dx =
        -smoothed[ym * width + xm] -
        2 * smoothed[y * width + xm] -
        smoothed[yp * width + xm] +
        smoothed[ym * width + xp] +
        2 * smoothed[y * width + xp] +
        smoothed[yp * width + xp]
      const dy =
        -smoothed[ym * width + xm] -
        2 * smoothed[ym * width + x] -
        smoothed[ym * width + xp] +
        smoothed[yp * width + xm] +
        2 * smoothed[yp * width + x] +
        smoothed[yp * width + xp]
      const mag = Math.hypot(dx, dy) / 8
      grad[i] = mag
    }
  }

  // Adaptive threshold: ignore weak noise edges inside flat panels.
  const gThr = Math.max(edgeThresholdFloor, percentileOf(grad, 0.9) * 0.85)
  for (let i = 0; i < n; i++) {
    edge[i] = grad[i] >= gThr ? Math.min(1, grad[i] / (gThr * 2.2)) : 0
  }

  // Suppress isolated edge speckles (need a neighbor).
  const edgeClean = new Float32Array(n)
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x
      if (edge[i] < 0.15) continue
      let support = 0
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue
          if (edge[(y + dy) * width + (x + dx)] > 0.15) support++
        }
      }
      if (support >= 2) edgeClean[i] = edge[i]
    }
  }

  // Solid FG body from depth — not only thin discontinuity pixels.
  let sum = 0
  let sumSq = 0
  for (let i = 0; i < n; i++) {
    const d = smoothed[i]
    sum += d
    sumSq += d * d
  }
  const mean = sum / n
  const variance = Math.max(0, sumSq / n - mean * mean)
  const std = Math.sqrt(variance)
  const nearCut = Math.min(0.78, Math.max(mean + 0.06, mean + 0.35 * std))

  const foreground = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    if (smoothed[i] >= nearCut) foreground[i] = 1
  }

  // Keep FG only where it touches a strong edge (subject vs background),
  // plus a light dilate so the body stays solid — drops sky/ground flats.
  const nearEdge = dilateBinary(edgeClean, width, height, Math.max(3, Math.round(Math.min(width, height) * 0.02)))
  for (let i = 0; i < n; i++) {
    if (nearEdge[i] < 0.5) foreground[i] = 0
  }
  // Re-grow body inside the edge shell from remaining seeds via morph close.
  const bodySeed = new Float32Array(foreground)
  // Also mark near-side of strong discontinuities as FG seeds.
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x
      const d = smoothed[i]
      if (x + 1 < width && Math.abs(smoothed[i + 1] - d) >= gThr) {
        if (d > smoothed[i + 1]) bodySeed[i] = 1
        else bodySeed[i + 1] = 1
      }
      if (y + 1 < height && Math.abs(smoothed[i + width] - d) >= gThr) {
        if (d > smoothed[i + width]) bodySeed[i] = 1
        else bodySeed[i + width] = 1
      }
    }
  }

  // Flood FG into near-depth pixels from seeds (bounded by far depth).
  const flooded = floodForeground(
    smoothed,
    bodySeed,
    width,
    height,
    nearCut - 0.04,
  )
  // Morphological close fills windshield / roof holes in the subject mask.
  const closeR = Math.max(2, Math.round(Math.min(width, height) * 0.018))
  const foregroundSolid = erodeBinary(
    dilateBinary(flooded, width, height, closeR),
    width,
    height,
    closeR,
  )

  // Silhouette band only — smooth ring around FG, not internal edges.
  const silOuter = Math.max(2, Math.round(Math.min(width, height) * 0.014))
  const silInner = Math.max(1, Math.round(silOuter * 0.55))
  const outer = dilateBinary(foregroundSolid, width, height, silOuter)
  const inner = erodeBinary(foregroundSolid, width, height, silInner)
  const silhouette = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    silhouette[i] = outer[i] > 0.5 && inner[i] < 0.5 ? 1 : 0
  }
  // Close the ring slightly so mesh holes aren't sawtooth speckles.
  const silhouetteSmooth = erodeBinary(
    dilateBinary(silhouette, width, height, 1),
    width,
    height,
    1,
  )

  // G1 fuller invent: mask most of the subject body (not ring-only).
  // Light outer dilate gives LaMa context around the silhouette; side pads
  // are added later in expandForSideFill.
  const fill = dilateBinary(foregroundSolid, width, height, dilateRadius)
  const softAlpha = new Float32Array(n)
  for (let i = 0; i < n; i++) softAlpha[i] = foregroundSolid[i]

  return {
    edge: edgeClean,
    fill,
    foreground: foregroundSolid,
    silhouette: silhouetteSmooth,
    softAlpha,
    width,
    height,
  }
}

/**
 * G0+G1: build occlusion masks from a soft subject matte, with depth as a
 * secondary near/far hint (avoids inventing into obvious near panels wrongly).
 */
export function buildMatteOcclusionMasks(
  depth: Float32Array,
  width: number,
  height: number,
  matte: Float32Array,
  options?: {
    dilateRadius?: number
    /** Soft alpha above this counts as FG body */
    fgThreshold?: number
    /** Soft band width for mesh drop (fraction of short side) */
    silhouetteFrac?: number
    /**
     * H1 clean-hole: stronger morph-close + invent dilate so LaMa sees a
     * solid person hole (not a noisy depth flood / speckled torso).
     */
    cleanHole?: boolean
  },
): OcclusionMasks {
  const cleanHole = Boolean(options?.cleanHole)
  const dilateRadius =
    options?.dilateRadius ??
    Math.max(8, Math.round(Math.min(width, height) * 0.045))
  const inventDilate = cleanHole
    ? Math.max(dilateRadius, Math.round(dilateRadius * 1.15))
    : dilateRadius
  const fgThreshold =
    options?.fgThreshold ?? (cleanHole ? 0.38 : 0.42)
  const silhouetteFrac =
    options?.silhouetteFrac ?? (cleanHole ? 0.018 : 0.016)
  const n = width * height

  // Depth-only edge map (secondary tear hint / mid clustering helper).
  const depthMasks = buildOcclusionMasks(depth, width, height, {
    dilateRadius: Math.max(4, Math.round(dilateRadius * 0.45)),
    smoothRadius: 1,
  })

  const softAlpha = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    softAlpha[i] = Math.min(1, Math.max(0, matte[i]))
  }

  const foreground = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    foreground[i] = softAlpha[i] >= fgThreshold ? 1 : 0
  }
  // Morph-close so hair/fur speckles don't punch holes in the invent body.
  // H1 clean-hole: stronger close so torso invent is a solid plate.
  const closeR = Math.max(
    2,
    Math.round(
      Math.min(width, height) * (cleanHole ? 0.022 : 0.014),
    ),
  )
  const foregroundSolid = erodeBinary(
    dilateBinary(foreground, width, height, closeR),
    width,
    height,
    Math.max(1, closeR - (cleanHole ? 1 : 1)),
  )

  // Soft silhouette band from matte gradient + morph ring.
  const silOuter = Math.max(
    2,
    Math.round(Math.min(width, height) * silhouetteFrac),
  )
  const silInner = Math.max(1, Math.round(silOuter * 0.55))
  const outer = dilateBinary(foregroundSolid, width, height, silOuter)
  const inner = erodeBinary(foregroundSolid, width, height, silInner)
  const silhouette = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const ring = outer[i] > 0.5 && inner[i] < 0.5 ? 1 : 0
    // Also mark soft matte fringe (hair/fur) as drop-worthy.
    const fringe =
      softAlpha[i] > 0.12 && softAlpha[i] < fgThreshold + 0.18 ? 1 : 0
    silhouette[i] = ring > 0.5 || fringe > 0.5 ? 1 : 0
  }
  const silhouetteSmooth = erodeBinary(
    dilateBinary(silhouette, width, height, 1),
    width,
    height,
    1,
  )

  // Fuller body invent: dilated matte subject (most of silhouette).
  // Clean-hole path invents from matte body only — no depth-flood OR into fill.
  const fill = dilateBinary(foregroundSolid, width, height, inventDilate)

  return {
    edge: depthMasks.edge,
    fill,
    foreground: foregroundSolid,
    silhouette: silhouetteSmooth,
    softAlpha,
    width,
    height,
  }
}

/**
 * G2: cluster non-FG depth into mid vs far BG. Returns null-ish coverage
 * when there is no meaningful mid plane (caller skips mid mesh).
 */
export function clusterMidLayer(
  depth: Float32Array,
  width: number,
  height: number,
  foreground: Float32Array,
  options?: {
    /** Minimum mid coverage of non-FG pixels to keep a mid layer */
    minCoverage?: number
  },
): MidLayerMasks {
  const minCoverage = options?.minCoverage ?? 0.08
  const n = width * height
  const smoothed = smoothDepth(depth, width, height, 1)

  const bgSamples: number[] = []
  for (let i = 0; i < n; i++) {
    if (foreground[i] < 0.5) bgSamples.push(smoothed[i])
  }
  bgSamples.sort((a, b) => a - b)
  const mid: Float32Array = new Float32Array(n)
  if (bgSamples.length < 16) {
    return {
      mid,
      midFill: new Float32Array(n),
      midDepth: new Float32Array(smoothed),
      width,
      height,
      midCoverage: 0,
    }
  }

  // Mid = closer half of non-FG; far BG = farther half.
  const midCut = bgSamples[Math.floor(bgSamples.length * 0.55)] ?? 0.45
  const farCut = bgSamples[Math.floor(bgSamples.length * 0.28)] ?? 0.25
  for (let i = 0; i < n; i++) {
    if (foreground[i] > 0.5) continue
    if (smoothed[i] >= midCut && smoothed[i] > farCut + 0.04) {
      mid[i] = 1
    }
  }

  const nonFg = Math.max(1, bgSamples.length)

  // Morph-open tiny speckles; close small gaps in furniture silhouettes.
  const openR = Math.max(1, Math.round(Math.min(width, height) * 0.008))
  const midClean = dilateBinary(
    erodeBinary(mid, width, height, openR),
    width,
    height,
    openR + 1,
  )
  let cleaned = 0
  for (let i = 0; i < n; i++) {
    mid[i] = midClean[i]
    if (mid[i] > 0.5) cleaned++
  }
  const coverage = cleaned / nonFg

  // Mid plate invents where FG covers (and a light dilate around FG).
  const fgDilate = dilateBinary(
    foreground,
    width,
    height,
    Math.max(4, Math.round(Math.min(width, height) * 0.03)),
  )
  const midFill = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    midFill[i] = fgDilate[i] > 0.5 ? 1 : 0
  }

  // Mid depth: keep mid pixels; fill FG holes toward mid/far neighbors.
  const midDepth = inpaintDepthBackground(smoothed, width, height, midFill)
  // Bias mid plate slightly closer than far BG.
  for (let i = 0; i < n; i++) {
    if (mid[i] > 0.5) {
      midDepth[i] = Math.max(midDepth[i], smoothed[i])
    } else if (foreground[i] < 0.5) {
      midDepth[i] = Math.min(midDepth[i], farCut + 0.08)
    }
  }

  return {
    mid,
    midFill,
    midDepth,
    width,
    height,
    midCoverage: coverage < minCoverage ? 0 : coverage,
  }
}

/** Grow FG seeds into connected near-depth pixels (stops at far background). */
function floodForeground(
  depth: Float32Array,
  seeds: Float32Array,
  width: number,
  height: number,
  minDepth: number,
): Float32Array {
  const out = new Float32Array(seeds.length)
  const stack: number[] = []
  for (let i = 0; i < seeds.length; i++) {
    if (seeds[i] > 0.5 && depth[i] >= minDepth) {
      out[i] = 1
      stack.push(i)
    }
  }
  while (stack.length) {
    const i = stack.pop()!
    const x = i % width
    const y = (i / width) | 0
    const neighbors = [
      x > 0 ? i - 1 : -1,
      x + 1 < width ? i + 1 : -1,
      y > 0 ? i - width : -1,
      y + 1 < height ? i + width : -1,
    ]
    for (const j of neighbors) {
      if (j < 0 || out[j] > 0.5) continue
      if (depth[j] < minDepth) continue
      out[j] = 1
      stack.push(j)
    }
  }
  return out
}

export function dilateBinary(
  src: Float32Array,
  width: number,
  height: number,
  radius: number,
): Float32Array {
  if (radius <= 0) return new Float32Array(src)
  const out = new Float32Array(src.length)
  const r = Math.max(1, Math.round(radius))
  // Separable box dilate via horizontal then vertical max
  const tmp = new Float32Array(src.length)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let m = 0
      const x0 = Math.max(0, x - r)
      const x1 = Math.min(width - 1, x + r)
      const row = y * width
      for (let xx = x0; xx <= x1; xx++) {
        if (src[row + xx] > 0.5) {
          m = 1
          break
        }
      }
      tmp[row + x] = m
    }
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let m = 0
      const y0 = Math.max(0, y - r)
      const y1 = Math.min(height - 1, y + r)
      for (let yy = y0; yy <= y1; yy++) {
        if (tmp[yy * width + x] > 0.5) {
          m = 1
          break
        }
      }
      out[y * width + x] = m
    }
  }
  return out
}

export function erodeBinary(
  src: Float32Array,
  width: number,
  height: number,
  radius: number,
): Float32Array {
  if (radius <= 0) return new Float32Array(src)
  const r = Math.max(1, Math.round(radius))
  // Erode = invert → dilate → invert
  const inv = new Float32Array(src.length)
  for (let i = 0; i < src.length; i++) inv[i] = src[i] > 0.5 ? 0 : 1
  const dilated = dilateBinary(inv, width, height, r)
  const out = new Float32Array(src.length)
  for (let i = 0; i < src.length; i++) out[i] = dilated[i] > 0.5 ? 0 : 1
  return out
}

/**
 * Expand canvas with side/top/bottom pad for outpainting larger orbits.
 * Mask covers pads + upscaled fill mask from original resolution.
 */
export function expandForSideFill(
  source: HTMLCanvasElement,
  fillMask: Float32Array,
  maskW: number,
  maskH: number,
  padFraction = 0.2,
): ExpandResult {
  const ow = source.width
  const oh = source.height
  const pad = Math.round(Math.min(ow, oh) * padFraction)
  const nw = ow + pad * 2
  const nh = oh + pad * 2

  const canvas = document.createElement('canvas')
  canvas.width = nw
  canvas.height = nh
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('2D canvas unavailable for expand.')

  // Mirror-edge seed in pad (helps LaMa; still masked for rewrite)
  ctx.imageSmoothingEnabled = true
  // Fill with edge-stretched clone
  ctx.drawImage(source, 0, 0, ow, oh, pad, pad, ow, oh)
  // Left / right strips
  ctx.drawImage(source, 0, 0, 1, oh, 0, pad, pad, oh)
  ctx.drawImage(source, ow - 1, 0, 1, oh, pad + ow, pad, pad, oh)
  // Top / bottom
  ctx.drawImage(source, 0, 0, ow, 1, pad, 0, ow, pad)
  ctx.drawImage(source, 0, oh - 1, ow, 1, pad, pad + oh, ow, pad)
  // Corners
  ctx.drawImage(source, 0, 0, 1, 1, 0, 0, pad, pad)
  ctx.drawImage(source, ow - 1, 0, 1, 1, pad + ow, 0, pad, pad)
  ctx.drawImage(source, 0, oh - 1, 1, 1, 0, pad + oh, pad, pad)
  ctx.drawImage(source, ow - 1, oh - 1, 1, 1, pad + ow, pad + oh, pad, pad)
  // Re-draw original on top
  ctx.drawImage(source, pad, pad)

  const mask = new Float32Array(nw * nh)
  // Pads = fill
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const inOrig =
        x >= pad && x < pad + ow && y >= pad && y < pad + oh
      if (!inOrig) {
        mask[y * nw + x] = 1
      } else {
        const u = (x - pad) / Math.max(1, ow - 1)
        const v = (y - pad) / Math.max(1, oh - 1)
        const mx = Math.min(maskW - 1, Math.max(0, Math.round(u * (maskW - 1))))
        const my = Math.min(maskH - 1, Math.max(0, Math.round(v * (maskH - 1))))
        mask[y * nw + x] = fillMask[my * maskW + mx] > 0.5 ? 1 : 0
      }
    }
  }

  return {
    canvas,
    mask,
    offsetX: pad,
    offsetY: pad,
    padFraction,
    origWidth: ow,
    origHeight: oh,
  }
}

/** Soft push-pull / telea-like clone fill (F0 heuristic, no ML). */
export function heuristicInpaint(
  canvas: HTMLCanvasElement,
  mask: Float32Array,
  passes = 48,
): HTMLCanvasElement {
  const w = canvas.width
  const h = canvas.height
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('2D canvas unavailable.')
  const img = ctx.getImageData(0, 0, w, h)
  const data = img.data
  // Two reusable hole buffers — avoid allocating a new Float32Array every pass.
  let m = new Float32Array(mask)
  let next = new Float32Array(mask.length)
  next.set(m)

  for (let pass = 0; pass < passes; pass++) {
    let changed = 0
    next.set(m)
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x
        if (m[i] < 0.5) continue
        let r = 0
        let g = 0
        let b = 0
        let n = 0
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue
            const j = (y + dy) * w + (x + dx)
            if (m[j] < 0.5) {
              const p = j * 4
              r += data[p]
              g += data[p + 1]
              b += data[p + 2]
              n++
            }
          }
        }
        if (n > 0) {
          const p = i * 4
          data[p] = Math.round(r / n)
          data[p + 1] = Math.round(g / n)
          data[p + 2] = Math.round(b / n)
          next[i] = 0
          changed++
        }
      }
    }
    const swap = m
    m = next
    next = swap
    if (changed === 0) break
  }
  ctx.putImageData(img, 0, 0)
  return canvas
}

/**
 * Soften hard mask boundaries in-place: blend inpainted pixels near the
 * keep/fill edge toward neighboring kept colors (reduces blocky seams).
 */
export function featherInpaintSeams(
  canvas: HTMLCanvasElement,
  mask: Float32Array,
  radius = 2,
): HTMLCanvasElement {
  const w = canvas.width
  const h = canvas.height
  const r = Math.max(1, Math.round(radius))
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) return canvas
  const img = ctx.getImageData(0, 0, w, h)
  const data = img.data
  const copy = new Uint8ClampedArray(data)

  for (let y = r; y < h - r; y++) {
    for (let x = r; x < w - r; x++) {
      const i = y * w + x
      if (mask[i] < 0.5) continue
      // Only feather near the boundary (has a kept neighbor in radius).
      let hasKeep = false
      for (let dy = -r; dy <= r && !hasKeep; dy++) {
        for (let dx = -r; dx <= r; dx++) {
          if (mask[(y + dy) * w + (x + dx)] < 0.5) {
            hasKeep = true
            break
          }
        }
      }
      if (!hasKeep) continue

      let rSum = 0
      let gSum = 0
      let bSum = 0
      let wSum = 0
      for (let dy = -r; dy <= r; dy++) {
        for (let dx = -r; dx <= r; dx++) {
          const j = (y + dy) * w + (x + dx)
          const keep = mask[j] < 0.5
          const weight = keep ? 2.2 : 0.65
          const p = j * 4
          rSum += copy[p] * weight
          gSum += copy[p + 1] * weight
          bSum += copy[p + 2] * weight
          wSum += weight
        }
      }
      const p = i * 4
      const t = 0.55
      data[p] = Math.round(copy[p] * (1 - t) + (rSum / wSum) * t)
      data[p + 1] = Math.round(copy[p + 1] * (1 - t) + (gSum / wSum) * t)
      data[p + 2] = Math.round(copy[p + 2] * (1 - t) + (bSum / wSum) * t)
    }
  }
  ctx.putImageData(img, 0, 0)
  return canvas
}

/** Inpaint depth holes: replace FG / fill regions with farther neighboring depth. */
export function inpaintDepthBackground(
  depth: Float32Array,
  width: number,
  height: number,
  fillMask: Float32Array,
): Float32Array {
  const out = new Float32Array(depth)
  const hole = Float32Array.from(fillMask)
  for (let pass = 0; pass < 64; pass++) {
    let changed = 0
    const nextHole = new Float32Array(hole)
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const i = y * width + x
        if (hole[i] < 0.5) continue
        let sum = 0
        let n = 0
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const j = (y + dy) * width + (x + dx)
            if (hole[j] < 0.5) {
              sum += out[j]
              n++
            }
          }
        }
        if (n > 0) {
          // Bias toward farther (lower disparity)
          out[i] = Math.min(...[sum / n, out[i]]) * 0.35 + (sum / n) * 0.65
          // Prefer background: pull toward min of neighbors
          let minD = 1
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const j = (y + dy) * width + (x + dx)
              if (hole[j] < 0.5) minD = Math.min(minD, out[j])
            }
          }
          out[i] = minD * 0.85 + (sum / n) * 0.15
          nextHole[i] = 0
          changed++
        }
      }
    }
    hole.set(nextHole)
    if (changed === 0) break
  }
  // Soften remaining holes toward global far percentile
  let far = 0
  const sorted = Float32Array.from(depth)
  sorted.sort()
  far = sorted[Math.floor(sorted.length * 0.15)] ?? 0.2
  for (let i = 0; i < out.length; i++) {
    if (fillMask[i] > 0.5) {
      out[i] = Math.min(out[i], far + 0.05)
    }
  }
  return out
}

/** Upsample / resize a float mask to target size (nearest). */
export function resizeMaskNearest(
  mask: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
): Float32Array {
  const out = new Float32Array(dstW * dstH)
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(srcH - 1, Math.floor((y / dstH) * srcH))
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(srcW - 1, Math.floor((x / dstW) * srcW))
      out[y * dstW + x] = mask[sy * srcW + sx]
    }
  }
  return out
}

/** Debug preview of fill mask over image. */
export function maskPreviewCanvas(
  source: HTMLCanvasElement,
  mask: Float32Array,
  maskW: number,
  maskH: number,
): HTMLCanvasElement {
  const c = document.createElement('canvas')
  c.width = source.width
  c.height = source.height
  const ctx = c.getContext('2d')
  if (!ctx) return c
  ctx.drawImage(source, 0, 0)
  const img = ctx.getImageData(0, 0, c.width, c.height)
  for (let y = 0; y < c.height; y++) {
    for (let x = 0; x < c.width; x++) {
      const mx = Math.min(maskW - 1, Math.floor((x / c.width) * maskW))
      const my = Math.min(maskH - 1, Math.floor((y / c.height) * maskH))
      if (mask[my * maskW + mx] > 0.5) {
        const i = (y * c.width + x) * 4
        img.data[i] = Math.min(255, img.data[i] * 0.45 + 61)
        img.data[i + 1] = Math.min(255, img.data[i + 1] * 0.45 + 255)
        img.data[i + 2] = Math.min(255, img.data[i + 2] * 0.45 + 192)
      }
    }
  }
  ctx.putImageData(img, 0, 0)
  return c
}
