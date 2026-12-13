/**
 * Perspective-rectify a photographed page to a flat, upright rectangle.
 * Output resolution follows the detected edges (about one source pixel per
 * output pixel on the long side), capped for mobile memory, and snaps to
 * A4 or US Letter when the sheet is already close.
 */

import type { PdfPageSize } from './pdfExport'
import type { ScanPoint } from './pageDetect'

export interface WarpedPage {
  rgba: Uint8ClampedArray
  width: number
  height: number
  suggestedPageSize: PdfPageSize
}

const A4_RATIO = 210 / 297
const LETTER_RATIO = 8.5 / 11

export function suggestPdfPageSize(width: number, height: number): PdfPageSize {
  const short = Math.min(width, height)
  const long = Math.max(width, height)
  if (long < 1) return 'fit'
  const ratio = short / long
  const dA4 = Math.abs(ratio - A4_RATIO)
  const dLetter = Math.abs(ratio - LETTER_RATIO)
  if (dA4 <= dLetter && dA4 < 0.055) return 'a4'
  if (dLetter < 0.05) return 'letter'
  return 'fit'
}

/** Pixel size of the flattened page before the print-size snap. */
export function quadPixelSize(corners: readonly ScanPoint[]): {
  width: number
  height: number
} {
  const top = Math.hypot(corners[1]!.x - corners[0]!.x, corners[1]!.y - corners[0]!.y)
  const bottom = Math.hypot(corners[2]!.x - corners[3]!.x, corners[2]!.y - corners[3]!.y)
  const left = Math.hypot(corners[3]!.x - corners[0]!.x, corners[3]!.y - corners[0]!.y)
  const right = Math.hypot(corners[2]!.x - corners[1]!.x, corners[2]!.y - corners[1]!.y)
  return {
    width: Math.max(2, top, bottom),
    height: Math.max(2, left, right),
  }
}

export function warpPerspective(
  src: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  corners: readonly [ScanPoint, ScanPoint, ScanPoint, ScanPoint],
  maxEdge = 2000,
): WarpedPage {
  const measured = quadPixelSize(corners)
  const sized = snapAndCap(measured.width, measured.height, maxEdge)
  const rgba = new Uint8ClampedArray(sized.width * sized.height * 4)

  // Map output pixels back into the photo.
  const dest = [
    { x: 0, y: 0 },
    { x: sized.width - 1, y: 0 },
    { x: sized.width - 1, y: sized.height - 1 },
    { x: 0, y: sized.height - 1 },
  ]
  const h = solveHomography(dest, corners)

  const w = sized.width
  const ht = sized.height
  for (let y = 0; y < ht; y++) {
    for (let x = 0; x < w; x++) {
      const den = h[6]! * x + h[7]! * y + 1
      const sx = (h[0]! * x + h[1]! * y + h[2]!) / den
      const sy = (h[3]! * x + h[4]! * y + h[5]!) / den
      const o = (y * w + x) * 4
      sampleBilinear(src, srcW, srcH, sx, sy, rgba, o)
    }
  }

  return {
    rgba,
    width: w,
    height: ht,
    suggestedPageSize: sized.pageSize,
  }
}

/** Homography that maps `from` (4 points) onto `to`. Returns 8 coefficients. */
export function solveHomography(
  from: readonly ScanPoint[],
  to: readonly ScanPoint[],
): number[] {
  const m: number[][] = []
  for (let i = 0; i < 4; i++) {
    const x = from[i]!.x
    const y = from[i]!.y
    const xp = to[i]!.x
    const yp = to[i]!.y
    m.push([x, y, 1, 0, 0, 0, -x * xp, -y * xp, xp])
    m.push([0, 0, 0, x, y, 1, -x * yp, -y * yp, yp])
  }
  return gaussianSolve(m)
}

function snapAndCap(
  width: number,
  height: number,
  maxEdge: number,
): { width: number; height: number; pageSize: PdfPageSize } {
  let w = width
  let h = height
  const portrait = h >= w
  const long = Math.max(w, h)
  const short = Math.min(w, h)
  const ratio = long > 0 ? short / long : 1
  const dA4 = Math.abs(ratio - A4_RATIO)
  const dLetter = Math.abs(ratio - LETTER_RATIO)
  let pageSize: PdfPageSize = 'fit'
  if (dA4 <= dLetter && dA4 < 0.06) {
    pageSize = 'a4'
    if (portrait) {
      h = long
      w = long * A4_RATIO
    } else {
      w = long
      h = long * A4_RATIO
    }
  } else if (dLetter < 0.05) {
    pageSize = 'letter'
    if (portrait) {
      h = long
      w = long * LETTER_RATIO
    } else {
      w = long
      h = long * LETTER_RATIO
    }
  }

  const edge = Math.max(w, h)
  if (edge > maxEdge) {
    const s = maxEdge / edge
    w *= s
    h *= s
  }
  return {
    width: Math.max(32, Math.round(w)),
    height: Math.max(32, Math.round(h)),
    pageSize,
  }
}

function sampleBilinear(
  src: Uint8ClampedArray,
  sw: number,
  sh: number,
  x: number,
  y: number,
  dst: Uint8ClampedArray,
  o: number,
): void {
  if (x < 0 || y < 0 || x > sw - 1 || y > sh - 1) {
    dst[o] = 255
    dst[o + 1] = 255
    dst[o + 2] = 255
    dst[o + 3] = 255
    return
  }
  const x0 = Math.floor(x)
  const y0 = Math.floor(y)
  const x1 = x0 + 1 < sw ? x0 + 1 : x0
  const y1 = y0 + 1 < sh ? y0 + 1 : y0
  const tx = x - x0
  const ty = y - y0
  const i00 = (y0 * sw + x0) * 4
  const i10 = (y0 * sw + x1) * 4
  const i01 = (y1 * sw + x0) * 4
  const i11 = (y1 * sw + x1) * 4
  const w00 = (1 - tx) * (1 - ty)
  const w10 = tx * (1 - ty)
  const w01 = (1 - tx) * ty
  const w11 = tx * ty
  dst[o] = (src[i00]! * w00 + src[i10]! * w10 + src[i01]! * w01 + src[i11]! * w11 + 0.5) | 0
  dst[o + 1] =
    (src[i00 + 1]! * w00 + src[i10 + 1]! * w10 + src[i01 + 1]! * w01 + src[i11 + 1]! * w11 + 0.5) | 0
  dst[o + 2] =
    (src[i00 + 2]! * w00 + src[i10 + 2]! * w10 + src[i01 + 2]! * w01 + src[i11 + 2]! * w11 + 0.5) | 0
  dst[o + 3] = 255
}

function gaussianSolve(rows: number[][]): number[] {
  const n = rows.length
  const a = rows.map((row) => row.slice())
  for (let col = 0; col < n; col++) {
    let pivot = col
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(a[r]![col]!) > Math.abs(a[pivot]![col]!)) pivot = r
    }
    const tmp = a[col]!
    a[col] = a[pivot]!
    a[pivot] = tmp
    const div = a[col]![col] || 1e-12
    for (let c = col; c <= n; c++) a[col]![c] = a[col]![c]! / div
    for (let r = 0; r < n; r++) {
      if (r === col) continue
      const f = a[r]![col]!
      if (f === 0) continue
      for (let c = col; c <= n; c++) a[r]![c] = a[r]![c]! - f * a[col]![c]!
    }
  }
  return a.map((row) => row[n]!)
}
