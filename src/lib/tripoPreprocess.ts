/**
 * TripoSR subject framing: cut-out → square → 0.85 frame → mid-grey composite → 512².
 * Wrong background (white) invents phantom sheets; wrong framing warps proportions.
 */

const INPUT_SIZE = 512
const SUBJECT_FRACTION = 0.85
const GREY = 0.5

export interface TripoPreparedImage {
  /** NCHW float32 RGB in 0..1, shape [1,3,512,512] */
  tensor: Float32Array
  /** Preview canvas (512²) for debugging */
  canvas: HTMLCanvasElement
  width: number
  height: number
}

function alphaBounds(
  alpha: Float32Array,
  width: number,
  height: number,
  threshold = 0.12,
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
 * Build the TripoSR encoder input from a photo canvas + soft alpha matte
 * (same resolution as the canvas pixels, or will be sampled via drawImage).
 */
export function prepareTripoInput(
  source: HTMLCanvasElement,
  alpha: Float32Array,
  alphaWidth: number,
  alphaHeight: number,
): TripoPreparedImage {
  const sw = source.width
  const sh = source.height
  const srcCtx = source.getContext('2d', { willReadFrequently: true })
  if (!srcCtx) throw new Error('2D canvas unavailable for TripoSR prep.')
  const srcImg = srcCtx.getImageData(0, 0, sw, sh)

  // Upsample / align alpha to source pixels if needed.
  const a = new Float32Array(sw * sh)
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

  const bounds = alphaBounds(a, sw, sh)
  // Fallback: use full frame if matte is empty.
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
  cut.width = framed
  cut.height = framed
  const cutCtx = cut.getContext('2d', { willReadFrequently: true })
  if (!cutCtx) throw new Error('2D canvas unavailable for TripoSR cutout.')
  const cutImg = cutCtx.createImageData(framed, framed)
  const cd = cutImg.data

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
    }
  }
  cutCtx.putImageData(cutImg, 0, 0)

  const canvas = document.createElement('canvas')
  canvas.width = INPUT_SIZE
  canvas.height = INPUT_SIZE
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('2D canvas unavailable for TripoSR resize.')
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.fillStyle = `rgb(${Math.round(GREY * 255)},${Math.round(GREY * 255)},${Math.round(GREY * 255)})`
  ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE)
  ctx.drawImage(cut, 0, 0, INPUT_SIZE, INPUT_SIZE)

  const img = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE)
  const plane = INPUT_SIZE * INPUT_SIZE
  const tensor = new Float32Array(3 * plane)
  for (let i = 0; i < plane; i++) {
    const p = i * 4
    tensor[i] = img.data[p]! / 255
    tensor[plane + i] = img.data[p + 1]! / 255
    tensor[plane * 2 + i] = img.data[p + 2]! / 255
  }

  cut.width = 0
  cut.height = 0

  return {
    tensor,
    canvas,
    width: INPUT_SIZE,
    height: INPUT_SIZE,
  }
}

export const TRIPO_INPUT_SIZE = INPUT_SIZE
