/**
 * Optional document look applied after handwriting cleanup:
 * enhanced (flatten shadows, hold paper white, keep ink color) or black & white.
 */

export type DocumentFilter = 'color' | 'enhance' | 'bw'

export function applyDocumentFilter(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  filter: DocumentFilter,
): Uint8ClampedArray {
  if (filter === 'color' || width < 2 || height < 2) return rgba
  if (filter === 'enhance') return enhanceDocument(rgba, width, height)
  return blackAndWhiteDocument(rgba, width, height)
}

function enhanceDocument(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Uint8ClampedArray {
  const luma = lumaOf(rgba, width, height)
  const radius = Math.max(8, Math.round(Math.min(width, height) / 18))
  const illum = boxMean(luma, width, height, radius)
  const out = new Uint8ClampedArray(rgba.length)
  for (let i = 0; i < luma.length; i++) {
    const local = Math.max(28, illum[i]!)
    // Lift the local paper toward white without blowing out ink.
    let gain = 236 / local
    if (gain > 2.6) gain = 2.6
    if (gain < 0.85) gain = 0.85
    const o = i * 4
    const r = contrast((rgba[o]! * gain))
    const g = contrast((rgba[o + 1]! * gain))
    const b = contrast((rgba[o + 2]! * gain))
    out[o] = r
    out[o + 1] = g
    out[o + 2] = b
    out[o + 3] = 255
  }
  return unsharp(out, width, height, 0.35)
}

function blackAndWhiteDocument(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Uint8ClampedArray {
  const enhanced = enhanceDocument(rgba, width, height)
  const luma = lumaOf(enhanced, width, height)
  const radius = Math.max(6, Math.round(Math.min(width, height) / 36))
  const { sum, sumSq } = integrals(luma, width, height)
  const out = new Uint8ClampedArray(enhanced.length)
  const k = 0.18
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - radius)
    const y1 = Math.min(height - 1, y + radius)
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - radius)
      const x1 = Math.min(width - 1, x + radius)
      const n = (x1 - x0 + 1) * (y1 - y0 + 1)
      const s = rect(sum, width, x0, y0, x1, y1)
      const sq = rect(sumSq, width, x0, y0, x1, y1)
      const mean = s / n
      const variance = Math.max(0, sq / n - mean * mean)
      const std = Math.sqrt(variance)
      // Sauvola: blank paper (low std) stays white; strokes fall under the threshold.
      const t = mean * (1 + k * (std / 128 - 1))
      const v = luma[y * width + x]! < t ? 22 : 250
      const o = (y * width + x) * 4
      out[o] = v
      out[o + 1] = v
      out[o + 2] = v
      out[o + 3] = 255
    }
  }
  return out
}

function contrast(v: number): number {
  const x = v / 255
  const y = (x - 0.52) * 1.18 + 0.52
  return y <= 0 ? 0 : y >= 1 ? 255 : (y * 255 + 0.5) | 0
}

function lumaOf(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Float32Array {
  const luma = new Float32Array(width * height)
  for (let i = 0; i < luma.length; i++) {
    const o = i * 4
    luma[i] = 0.299 * rgba[o]! + 0.587 * rgba[o + 1]! + 0.114 * rgba[o + 2]!
  }
  return luma
}

function boxMean(
  src: Float32Array,
  width: number,
  height: number,
  radius: number,
): Float32Array {
  const { sum } = integrals(src, width, height)
  const out = new Float32Array(src.length)
  // Sample on a coarse grid and bilinear-fill so a 12MP-capped page stays cheap.
  const step = Math.max(2, Math.round(radius / 3))
  const gw = Math.ceil(width / step)
  const gh = Math.ceil(height / step)
  const grid = new Float32Array(gw * gh)
  for (let gy = 0; gy < gh; gy++) {
    const y = Math.min(height - 1, gy * step)
    const y0 = Math.max(0, y - radius)
    const y1 = Math.min(height - 1, y + radius)
    for (let gx = 0; gx < gw; gx++) {
      const x = Math.min(width - 1, gx * step)
      const x0 = Math.max(0, x - radius)
      const x1 = Math.min(width - 1, x + radius)
      const n = (x1 - x0 + 1) * (y1 - y0 + 1)
      grid[gy * gw + gx] = rect(sum, width, x0, y0, x1, y1) / n
    }
  }
  for (let y = 0; y < height; y++) {
    const gy = y / step
    const y0 = Math.min(gh - 1, Math.floor(gy))
    const y1 = Math.min(gh - 1, y0 + 1)
    const ty = gy - y0
    for (let x = 0; x < width; x++) {
      const gx = x / step
      const x0 = Math.min(gw - 1, Math.floor(gx))
      const x1 = Math.min(gw - 1, x0 + 1)
      const tx = gx - x0
      const v =
        grid[y0 * gw + x0]! * (1 - tx) * (1 - ty) +
        grid[y0 * gw + x1]! * tx * (1 - ty) +
        grid[y1 * gw + x0]! * (1 - tx) * ty +
        grid[y1 * gw + x1]! * tx * ty
      out[y * width + x] = v
    }
  }
  return out
}

function unsharp(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  amount: number,
): Uint8ClampedArray {
  const luma = lumaOf(rgba, width, height)
  const blur = boxMean(luma, width, height, 1)
  const out = new Uint8ClampedArray(rgba.length)
  for (let i = 0; i < luma.length; i++) {
    const delta = (luma[i]! - blur[i]!) * amount
    const o = i * 4
    out[o] = clampByte(rgba[o]! + delta)
    out[o + 1] = clampByte(rgba[o + 1]! + delta)
    out[o + 2] = clampByte(rgba[o + 2]! + delta)
    out[o + 3] = 255
  }
  return out
}

function integrals(
  src: Float32Array,
  width: number,
  height: number,
): { sum: Float64Array; sumSq: Float64Array } {
  const stride = width + 1
  const sum = new Float64Array(stride * (height + 1))
  const sumSq = new Float64Array(stride * (height + 1))
  for (let y = 1; y <= height; y++) {
    let row = 0
    let rowSq = 0
    const srcRow = (y - 1) * width
    for (let x = 1; x <= width; x++) {
      const v = src[srcRow + x - 1]!
      row += v
      rowSq += v * v
      const idx = y * stride + x
      sum[idx] = sum[(y - 1) * stride + x]! + row
      sumSq[idx] = sumSq[(y - 1) * stride + x]! + rowSq
    }
  }
  return { sum, sumSq }
}

function rect(
  ii: Float64Array,
  width: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): number {
  const stride = width + 1
  return (
    ii[(y1 + 1) * stride + (x1 + 1)]! -
    ii[y0 * stride + (x1 + 1)]! -
    ii[(y1 + 1) * stride + x0]! +
    ii[y0 * stride + x0]!
  )
}

function clampByte(v: number): number {
  return v <= 0 ? 0 : v >= 255 ? 255 : (v + 0.5) | 0
}
