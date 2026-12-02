/**
 * Seamless tiled depth estimation helpers for constrained devices (iPhone Safari).
 *
 * Strategy:
 *   1. Run one coarse global depth pass at <= maxTileEdge to lock global scene scale/layout.
 *   2. Partition the target desktop-detail canvas (e.g. 518px) into overlapping tiles
 *      where each tile is <= maxTileEdge (keeping ViT self-attention memory ~5× smaller).
 *   3. Align each fine tile to the global coarse depth via least-squares affine
 *      scale + shift (`a * tile + b`), guarding against flat/low-variance tiles.
 *   4. Blend aligned tiles with 2D raised-cosine feather weights across interior overlaps
 *      (keeping weight = 1 on outer image boundaries) for zero visible tile seams.
 */

export interface DepthTileSpec {
  index: number
  total: number
  /** Pixel origin & dimensions in target depth coordinate space */
  x: number
  y: number
  width: number
  height: number
  tx: number
  ty: number
  tilesX: number
  tilesY: number
  hasLeft: boolean
  hasRight: boolean
  hasTop: boolean
  hasBottom: boolean
}

export interface AffineDepthFit {
  scale: number
  shift: number
}

/** Snap a dimension to a positive multiple of `multiple` (ViT patch size = 14). */
export function snapToPatchMultiple(value: number, multiple = 14): number {
  return Math.max(multiple, Math.round(value / multiple) * multiple)
}

/**
 * Plan overlapping tiles covering `[0, targetW) × [0, targetH)` where each tile's
 * width and height do not exceed `maxTileEdge`.
 */
export function planDepthTiles(
  targetW: number,
  targetH: number,
  maxTileEdge: number,
  overlapFraction = 0.25,
): DepthTileSpec[] {
  const tw = Math.min(targetW, maxTileEdge)
  const th = Math.min(targetH, maxTileEdge)
  const overlap = Math.max(0.05, Math.min(0.45, overlapFraction))

  const calcAxis = (total: number, tileLen: number): number[] => {
    if (total <= tileLen) return [0]
    const minStride = Math.max(1, Math.floor(tileLen * (1 - overlap)))
    const count = Math.max(2, Math.ceil((total - tileLen) / minStride) + 1)
    const starts: number[] = []
    const span = total - tileLen
    for (let i = 0; i < count; i++) {
      starts.push(Math.round((i * span) / (count - 1)))
    }
    return starts
  }

  const xs = calcAxis(targetW, tw)
  const ys = calcAxis(targetH, th)
  const tilesX = xs.length
  const tilesY = ys.length
  const total = tilesX * tilesY
  const tiles: DepthTileSpec[] = []

  let index = 0
  for (let ty = 0; ty < tilesY; ty++) {
    for (let tx = 0; tx < tilesX; tx++) {
      const x = xs[tx]!
      const y = ys[ty]!
      tiles.push({
        index: index++,
        total,
        x,
        y,
        width: Math.min(tw, targetW - x),
        height: Math.min(th, targetH - y),
        tx,
        ty,
        tilesX,
        tilesY,
        hasLeft: tx > 0,
        hasRight: tx + 1 < tilesX,
        hasTop: ty > 0,
        hasBottom: ty + 1 < tilesY,
      })
    }
  }
  return tiles
}

/** Bilinear sample a 2D depth grid in normalized [0, 1] coordinates. */
export function sampleGridBilinear(
  grid: Float32Array,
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
  const d00 = grid[y0 * width + x0]!
  const d10 = grid[y0 * width + x1]!
  const d01 = grid[y1 * width + x0]!
  const d11 = grid[y1 * width + x1]!
  return (
    (d00 * (1 - tx) + d10 * tx) * (1 - ty) +
    (d01 * (1 - tx) + d11 * tx) * ty
  )
}

/**
 * Fit optimal affine mapping `aligned = scale * tile + shift` aligning a fine
 * tile's relative disparity to the global coarse depth map over `tile`.
 */
export function fitAffineScaleShift(
  tileDepth: Float32Array,
  tileW: number,
  tileH: number,
  coarseDepth: Float32Array,
  coarseW: number,
  coarseH: number,
  tile: Pick<DepthTileSpec, 'x' | 'y' | 'width' | 'height'>,
  targetW: number,
  targetH: number,
): AffineDepthFit {
  // Subsample evenly if tile is large (fast + immune to tiny noise).
  const stepX = Math.max(1, Math.floor(tileW / 48))
  const stepY = Math.max(1, Math.floor(tileH / 48))

  let n = 0
  let sumX = 0
  let sumY = 0
  let sumXX = 0
  let sumXY = 0

  for (let ty = 0; ty < tileH; ty += stepY) {
    const vLocal = tileH <= 1 ? 0.5 : ty / (tileH - 1)
    const vGlobal =
      targetH <= 1 ? 0.5 : (tile.y + vLocal * (tile.height - 1)) / (targetH - 1)
    const row = ty * tileW
    for (let tx = 0; tx < tileW; tx += stepX) {
      const uLocal = tileW <= 1 ? 0.5 : tx / (tileW - 1)
      const uGlobal =
        targetW <= 1 ? 0.5 : (tile.x + uLocal * (tile.width - 1)) / (targetW - 1)
      const xVal = tileDepth[row + tx]!
      const yVal = sampleGridBilinear(coarseDepth, coarseW, coarseH, uGlobal, vGlobal)
      if (!Number.isFinite(xVal) || !Number.isFinite(yVal)) continue
      sumX += xVal
      sumY += yVal
      sumXX += xVal * xVal
      sumXY += xVal * yVal
      n++
    }
  }

  if (n < 4) return { scale: 1, shift: 0 }

  const meanX = sumX / n
  const meanY = sumY / n
  const varX = sumXX / n - meanX * meanX
  const covXY = sumXY / n - meanX * meanY

  // Flat/uniform tile (e.g. plain sky or wall): avoid amplifying noise; align offset only.
  if (varX < 1e-5) {
    return { scale: 1, shift: meanY - meanX }
  }

  let scale = covXY / varX
  // Depth Anything disparity is always positively correlated with coarse disparity.
  if (!Number.isFinite(scale) || scale < 0.25) scale = 0.25
  else if (scale > 4.0) scale = 4.0

  const shift = meanY - scale * meanX
  return { scale, shift }
}

/**
 * Raised-cosine 2D feather weight in (0, 1] across interior tile overlap borders.
 * Outer image boundaries stay at 1.0 so edge pixels retain full weight.
 */
export function featherWeight2D(
  localX: number,
  localY: number,
  tileW: number,
  tileH: number,
  neighbors: Pick<DepthTileSpec, 'hasLeft' | 'hasRight' | 'hasTop' | 'hasBottom'>,
  featherFraction = 0.25,
): number {
  const ramp = (dist: number, band: number): number => {
    if (band <= 0 || dist >= band) return 1
    const t = Math.max(0, Math.min(1, (dist + 0.5) / band))
    // Smooth raised cosine with tiny positive floor so weights never hit 0.
    return Math.max(1e-3, 0.5 - 0.5 * Math.cos(Math.PI * t))
  }

  const bandX = Math.max(2, tileW * featherFraction)
  const bandY = Math.max(2, tileH * featherFraction)

  let wx = 1
  if (neighbors.hasLeft) wx = Math.min(wx, ramp(localX, bandX))
  if (neighbors.hasRight) wx = Math.min(wx, ramp(tileW - 1 - localX, bandX))

  let wy = 1
  if (neighbors.hasTop) wy = Math.min(wy, ramp(localY, bandY))
  if (neighbors.hasBottom) wy = Math.min(wy, ramp(tileH - 1 - localY, bandY))

  return wx * wy
}

/**
 * Resample an affine-aligned fine tile into `(accumSum, accumWeight)` at target resolution.
 */
export function blendAlignedTileIntoBuffer(
  accumSum: Float32Array,
  accumWeight: Float32Array,
  targetW: number,
  targetH: number,
  tileDepth: Float32Array,
  tileW: number,
  tileH: number,
  tile: DepthTileSpec,
  fit: AffineDepthFit,
  featherFraction = 0.25,
): void {
  for (let ly = 0; ly < tile.height; ly++) {
    const gy = tile.y + ly
    if (gy < 0 || gy >= targetH) continue
    const vLocal = tile.height <= 1 ? 0.5 : ly / (tile.height - 1)
    const rowOff = gy * targetW
    for (let lx = 0; lx < tile.width; lx++) {
      const gx = tile.x + lx
      if (gx < 0 || gx >= targetW) continue
      const uLocal = tile.width <= 1 ? 0.5 : lx / (tile.width - 1)
      const raw = sampleGridBilinear(tileDepth, tileW, tileH, uLocal, vLocal)
      const aligned = raw * fit.scale + fit.shift
      const w = featherWeight2D(
        lx,
        ly,
        tile.width,
        tile.height,
        tile,
        featherFraction,
      )
      const idx = rowOff + gx
      accumSum[idx] = accumSum[idx]! + aligned * w
      accumWeight[idx] = accumWeight[idx]! + w
    }
  }
}

/** Resolve weighted tile accumulation into a normalized [0, 1] depth map. */
export function finalizeTiledDepth(
  accumSum: Float32Array,
  accumWeight: Float32Array,
): Float32Array {
  const n = accumSum.length
  const out = new Float32Array(n)
  let min = Infinity
  let max = -Infinity
  for (let i = 0; i < n; i++) {
    const w = accumWeight[i]!
    const v = w > 1e-6 ? accumSum[i]! / w : 0
    out[i] = v
    if (v < min) min = v
    if (v > max) max = v
  }
  const range = Math.max(1e-6, max - min)
  for (let i = 0; i < n; i++) {
    out[i] = (out[i]! - min) / range
  }
  return out
}
