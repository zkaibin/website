/**
 * TripoSR subject framing: clean matte → square → 0.85 frame → mid-grey composite → 512².
 * Also exports edge-decontaminated foreground-bled raw RGB + alpha at up to 1024² (compact
 * Uint8Array, ~4 MB) for crisp high-resolution UV texture baking. Explicitly releases all
 * intermediate canvases before returning.
 */

import { releaseCanvas } from './memory'

const INPUT_SIZE = 512
const MAX_PROJ_SIZE = 1024
export const MAX_PROJ_SIZE_DESKTOP = 2048
const SUBJECT_FRACTION = 0.85
const GREY = 0.5

export interface TripoPreparedImage {
  /** NCHW float32 RGB in 0..1, shape [1,3,512,512] */
  tensor: Float32Array
  /** Edge-decontaminated foreground-bled sRGB [projSize*projSize*3] in 0..255 */
  projRgb: Uint8Array
  /** Soft foreground alpha [projSize*projSize] in 0..255 aligned with projRgb */
  projAlpha: Uint8Array
  /** Encoder tensor side (512) */
  width: number
  height: number
  /** Projection photo side (512..1024) */
  projSize: number
  /** Subject crop in source pixels: top-left (x0, y0) and square side */
  frame: { x0: number; y0: number; framed: number }
}

/**
 * Remove disconnected border-touching debris (desk corners, paper shadows) and
 * tiny stray specks on a 128×128 proxy, then suppress faint background haze.
 */
function cleanSubjectMatte(
  alpha: Float32Array,
  width: number,
  height: number,
): Float32Array {
  const ds = 128
  const mask = new Uint8Array(ds * ds)
  for (let y = 0; y < ds; y++) {
    const sy = Math.min(height - 1, Math.floor(((y + 0.5) * height) / ds))
    for (let x = 0; x < ds; x++) {
      const sx = Math.min(width - 1, Math.floor(((x + 0.5) * width) / ds))
      if (alpha[sy * width + sx]! >= 0.25) mask[y * ds + x] = 1
    }
  }

  const visited = new Uint8Array(ds * ds)
  const comps: Array<{ cells: number[]; border: boolean }> = []
  const stack: number[] = []
  for (let i = 0; i < ds * ds; i++) {
    if (!mask[i] || visited[i]) continue
    visited[i] = 1
    stack.length = 0
    stack.push(i)
    const cells: number[] = []
    let border = false
    while (stack.length > 0) {
      const cur = stack.pop()!
      cells.push(cur)
      const cy = Math.floor(cur / ds)
      const cx = cur - cy * ds
      if (cy <= 1 || cy >= ds - 2 || cx <= 1 || cx >= ds - 2) border = true
      if (cx > 0 && mask[cur - 1] && !visited[cur - 1]) {
        visited[cur - 1] = 1
        stack.push(cur - 1)
      }
      if (cx + 1 < ds && mask[cur + 1] && !visited[cur + 1]) {
        visited[cur + 1] = 1
        stack.push(cur + 1)
      }
      if (cy > 0 && mask[cur - ds] && !visited[cur - ds]) {
        visited[cur - ds] = 1
        stack.push(cur - ds)
      }
      if (cy + 1 < ds && mask[cur + ds] && !visited[cur + ds]) {
        visited[cur + ds] = 1
        stack.push(cur + ds)
      }
    }
    comps.push({ cells, border })
  }

  if (comps.length === 0) return alpha

  let maxArea = 0
  for (const c of comps) {
    if (c.cells.length > maxArea) maxArea = c.cells.length
  }

  let keep = new Uint8Array(ds * ds)
  let keptAny = false
  for (const c of comps) {
    const area = c.cells.length
    if (c.border && area < maxArea * 0.15) continue
    if (area < Math.max(4, Math.floor(maxArea * 0.015))) continue
    keptAny = true
    for (const idx of c.cells) keep[idx] = 1
  }
  if (!keptAny) return alpha

  // Dilate kept proxy mask by 2px so soft borders / fine hair tips stay intact.
  let nextKeep = new Uint8Array(ds * ds)
  for (let step = 0; step < 2; step++) {
    nextKeep.set(keep)
    for (let y = 0; y < ds; y++) {
      for (let x = 0; x < ds; x++) {
        if (!keep[y * ds + x]) continue
        if (x > 0) nextKeep[y * ds + x - 1] = 1
        if (x + 1 < ds) nextKeep[y * ds + x + 1] = 1
        if (y > 0) nextKeep[(y - 1) * ds + x] = 1
        if (y + 1 < ds) nextKeep[(y + 1) * ds + x] = 1
      }
    }
    const swap = keep
    keep = nextKeep
    nextKeep = swap
  }

  const out = new Float32Array(width * height)
  for (let y = 0; y < height; y++) {
    const py = Math.min(ds - 1, Math.floor(((y + 0.5) * ds) / height))
    for (let x = 0; x < width; x++) {
      const px = Math.min(ds - 1, Math.floor(((x + 0.5) * ds) / width))
      let v = keep[py * ds + px] ? alpha[y * width + x]! : 0
      if (v < 0.08) v = 0
      else if (v > 0.94) v = 1
      out[y * width + x] = v
    }
  }
  return out
}

function alphaBounds(
  alpha: Float32Array,
  width: number,
  height: number,
  threshold = 0.25,
): { minX: number; minY: number; maxX: number; maxY: number } | null {
  let minX = width
  let minY = height
  let maxX = -1
  let maxY = -1
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (alpha[y * width + x]! >= threshold) {
        if (x < minX) minX = x
        if (y < minY) minY = y
        if (x > maxX) maxX = x
        if (y > maxY) maxY = y
      }
    }
  }
  if (maxX < minX || maxY < minY) return null
  return { minX, minY, maxX, maxY }
}

/**
 * Erode high-confidence opaque core inward by `erodePx` (while preserving thin
 * structures that vanish under erosion) so anti-aliased background/paper fringe
 * pixels are never seeded, then dilate pure interior foreground RGB outward.
 */
function bleedForegroundRgb(
  rgb: Uint8Array,
  alpha: Uint8Array,
  size: number,
  erodePx = 2,
  iters = 16,
): void {
  const n = size * size
  const core = new Uint8Array(n)
  let coreCount = 0
  for (let i = 0; i < n; i++) {
    if (alpha[i]! >= 235) {
      core[i] = 1
      coreCount++
    }
  }
  if (coreCount < Math.max(64, Math.floor(n * 0.005))) {
    for (let i = 0; i < n; i++) {
      core[i] = alpha[i]! >= 190 ? 1 : 0
    }
  }

  let eroded = core.slice()
  let scratch = new Uint8Array(n)
  for (let step = 0; step < erodePx; step++) {
    scratch.fill(0)
    for (let y = 1; y < size - 1; y++) {
      const row = y * size
      for (let x = 1; x < size - 1; x++) {
        const idx = row + x
        if (
          eroded[idx] &&
          eroded[idx - 1] &&
          eroded[idx + 1] &&
          eroded[idx - size] &&
          eroded[idx + size]
        ) {
          scratch[idx] = 1
        }
      }
    }
    const tmp = eroded
    eroded = scratch
    scratch = tmp
  }

  // Dilate eroded back outward to detect thin structures (e.g. staffs, whiskers)
  // that have alpha >= 0.92 but no eroded core within erodePx+1 pixels.
  let nearEroded = eroded.slice()
  for (let step = 0; step <= erodePx; step++) {
    scratch.set(nearEroded)
    for (let y = 0; y < size; y++) {
      const row = y * size
      for (let x = 0; x < size; x++) {
        const idx = row + x
        if (!nearEroded[idx]) continue
        if (x > 0) scratch[idx - 1] = 1
        if (x + 1 < size) scratch[idx + 1] = 1
        if (y > 0) scratch[idx - size] = 1
        if (y + 1 < size) scratch[idx + size] = 1
      }
    }
    const tmp = nearEroded
    nearEroded = scratch
    scratch = tmp
  }

  let curValid = new Uint8Array(n)
  for (let i = 0; i < n; i++) {
    if (eroded[i] || (core[i] && !nearEroded[i])) curValid[i] = 1
  }
  let nextValid = scratch
  let curRgb: Uint8Array = rgb
  let nextRgb: Uint8Array = new Uint8Array(rgb.length)

  for (let it = 0; it < iters; it++) {
    nextRgb.set(curRgb)
    nextValid.set(curValid)
    let changed = false
    for (let y = 0; y < size; y++) {
      const row = y * size
      for (let x = 0; x < size; x++) {
        const idx = row + x
        if (curValid[idx]) continue
        let r = 0
        let g = 0
        let b = 0
        let cnt = 0
        if (x > 0 && curValid[idx - 1]) {
          const o = (idx - 1) * 3
          r += curRgb[o]!
          g += curRgb[o + 1]!
          b += curRgb[o + 2]!
          cnt++
        }
        if (x + 1 < size && curValid[idx + 1]) {
          const o = (idx + 1) * 3
          r += curRgb[o]!
          g += curRgb[o + 1]!
          b += curRgb[o + 2]!
          cnt++
        }
        if (y > 0 && curValid[idx - size]) {
          const o = (idx - size) * 3
          r += curRgb[o]!
          g += curRgb[o + 1]!
          b += curRgb[o + 2]!
          cnt++
        }
        if (y + 1 < size && curValid[idx + size]) {
          const o = (idx + size) * 3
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
          nextValid[idx] = 1
          changed = true
        }
      }
    }
    const swapRgb = curRgb
    curRgb = nextRgb
    nextRgb = swapRgb
    const swapValid = curValid
    curValid = nextValid
    nextValid = swapValid
    if (!changed) break
  }
  if (curRgb !== rgb) rgb.set(curRgb)
}

/**
 * Build the TripoSR encoder input from a photo canvas + soft alpha matte.
 */
export function prepareTripoInput(
  source: HTMLCanvasElement,
  alpha: Float32Array,
  alphaWidth: number,
  alphaHeight: number,
  maxProjSize = MAX_PROJ_SIZE,
): TripoPreparedImage {
  const sw = source.width
  const sh = source.height
  const srcCtx = source.getContext('2d', { willReadFrequently: true })
  if (!srcCtx) throw new Error('2D canvas unavailable for TripoSR prep.')
  const srcImg = srcCtx.getImageData(0, 0, sw, sh)

  // Upsample / align alpha to source pixels if needed.
  let a: Float32Array = new Float32Array(sw * sh)
  if (alphaWidth === sw && alphaHeight === sh) {
    a.set(alpha)
  } else {
    for (let y = 0; y < sh; y++) {
      const sy = ((y + 0.5) * alphaHeight) / sh - 0.5
      const y0 = Math.max(0, Math.min(alphaHeight - 1, Math.floor(sy)))
      const y1 = Math.min(alphaHeight - 1, y0 + 1)
      const fy = Math.min(1, Math.max(0, sy - y0))
      for (let x = 0; x < sw; x++) {
        const sx = ((x + 0.5) * alphaWidth) / sw - 0.5
        const x0 = Math.max(0, Math.min(alphaWidth - 1, Math.floor(sx)))
        const x1 = Math.min(alphaWidth - 1, x0 + 1)
        const fx = Math.min(1, Math.max(0, sx - x0))
        const v00 = alpha[y0 * alphaWidth + x0]!
        const v10 = alpha[y0 * alphaWidth + x1]!
        const v01 = alpha[y1 * alphaWidth + x0]!
        const v11 = alpha[y1 * alphaWidth + x1]!
        a[y * sw + x] =
          v00 * (1 - fx) * (1 - fy) +
          v10 * fx * (1 - fy) +
          v01 * (1 - fx) * fy +
          v11 * fx * fy
      }
    }
  }

  a = cleanSubjectMatte(a, sw, sh)

  const bounds = alphaBounds(a, sw, sh, 0.25)
  const box = bounds ?? { minX: 0, minY: 0, maxX: sw - 1, maxY: sh - 1 }
  const bw = box.maxX - box.minX + 1
  const bh = box.maxY - box.minY + 1
  const side = Math.max(bw, bh)
  // Pad to square around subject, then expand so subject is SUBJECT_FRACTION of frame.
  const framed = Math.ceil(side / SUBJECT_FRACTION)
  const cx = (box.minX + box.maxX) / 2
  const cy = (box.minY + box.maxY) / 2
  const x0 = Math.round(cx - framed / 2)
  const y0 = Math.round(cy - framed / 2)

  const cut = document.createElement('canvas')
  const rawCut = document.createElement('canvas')
  const resizeCanvas = document.createElement('canvas')
  const projCanvas = document.createElement('canvas')

  try {
    cut.width = framed
    cut.height = framed
    const cutCtx = cut.getContext('2d', { willReadFrequently: true })
    if (!cutCtx) throw new Error('2D canvas unavailable for TripoSR cutout.')
    const cutImg = cutCtx.createImageData(framed, framed)
    const cd = cutImg.data

    rawCut.width = framed
    rawCut.height = framed
    const rawCtx = rawCut.getContext('2d', { willReadFrequently: true })
    if (!rawCtx) throw new Error('2D canvas unavailable for TripoSR projection.')
    const rawImg = rawCtx.createImageData(framed, framed)
    const rd = rawImg.data

    for (let y = 0; y < framed; y++) {
      const sy = y0 + y
      for (let x = 0; x < framed; x++) {
        const sx = x0 + x
        const di = (y * framed + x) * 4
        if (sx < 0 || sy < 0 || sx >= sw || sy >= sh) {
          cd[di] = Math.round(GREY * 255)
          cd[di + 1] = Math.round(GREY * 255)
          cd[di + 2] = Math.round(GREY * 255)
          cd[di + 3] = 255
          rd[di] = 128
          rd[di + 1] = 128
          rd[di + 2] = 128
          rd[di + 3] = 0
          continue
        }
        const si = (sy * sw + sx) * 4
        const al = a[sy * sw + sx]!
        const r = srcImg.data[si]! / 255
        const g = srcImg.data[si + 1]! / 255
        const b = srcImg.data[si + 2]! / 255
        const outR = r * al + (1 - al) * GREY
        const outG = g * al + (1 - al) * GREY
        const outB = b * al + (1 - al) * GREY
        cd[di] = Math.round(outR * 255)
        cd[di + 1] = Math.round(outG * 255)
        cd[di + 2] = Math.round(outB * 255)
        cd[di + 3] = 255
        rd[di] = srcImg.data[si]!
        rd[di + 1] = srcImg.data[si + 1]!
        rd[di + 2] = srcImg.data[si + 2]!
        rd[di + 3] = Math.round(al * 255)
      }
    }
    cutCtx.putImageData(cutImg, 0, 0)
    rawCtx.putImageData(rawImg, 0, 0)

    resizeCanvas.width = INPUT_SIZE
    resizeCanvas.height = INPUT_SIZE
    const ctx = resizeCanvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw new Error('2D canvas unavailable for TripoSR resize.')
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.fillStyle = `rgb(${Math.round(GREY * 255)},${Math.round(GREY * 255)},${Math.round(GREY * 255)})`
    ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE)
    ctx.drawImage(cut, 0, 0, INPUT_SIZE, INPUT_SIZE)
    releaseCanvas(cut)

    const img = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE)
    const plane = INPUT_SIZE * INPUT_SIZE
    const tensor = new Float32Array(3 * plane)
    for (let i = 0; i < plane; i++) {
      const p = i * 4
      tensor[i] = img.data[p]! / 255
      tensor[plane + i] = img.data[p + 1]! / 255
      tensor[plane * 2 + i] = img.data[p + 2]! / 255
    }
    releaseCanvas(resizeCanvas)

    const projSize = Math.min(maxProjSize, Math.max(INPUT_SIZE, framed))
    const projScale = projSize / 1024
    projCanvas.width = projSize
    projCanvas.height = projSize
    const projCtx = projCanvas.getContext('2d', { willReadFrequently: true })
    if (!projCtx) throw new Error('2D canvas unavailable for projection resize.')
    projCtx.imageSmoothingEnabled = true
    projCtx.imageSmoothingQuality = 'high'
    projCtx.clearRect(0, 0, projSize, projSize)
    projCtx.drawImage(rawCut, 0, 0, projSize, projSize)
    releaseCanvas(rawCut)

    const projImg = projCtx.getImageData(0, 0, projSize, projSize)
    const projPlane = projSize * projSize
    const projRgb = new Uint8Array(projPlane * 3)
    const projAlpha = new Uint8Array(projPlane)
    for (let i = 0; i < projPlane; i++) {
      const p = i * 4
      projRgb[i * 3] = projImg.data[p]!
      projRgb[i * 3 + 1] = projImg.data[p + 1]!
      projRgb[i * 3 + 2] = projImg.data[p + 2]!
      projAlpha[i] = projImg.data[p + 3]!
    }
    bleedForegroundRgb(
      projRgb,
      projAlpha,
      projSize,
      Math.max(2, Math.round(2 * projScale)),
      Math.max(16, Math.round(16 * projScale)),
    )

    return {
      tensor,
      projRgb,
      projAlpha,
      width: INPUT_SIZE,
      height: INPUT_SIZE,
      projSize,
      frame: { x0, y0, framed },
    }
  } finally {
    releaseCanvas(cut)
    releaseCanvas(rawCut)
    releaseCanvas(resizeCanvas)
    releaseCanvas(projCanvas)
  }
}

export const TRIPO_INPUT_SIZE = INPUT_SIZE
