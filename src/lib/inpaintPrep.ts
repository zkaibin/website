/**
 * Pure preprocessing for the on-device MI-GAN (MIT, Picsart) inpainting pass that fills
 * the occluded Hero background behind foreground subjects. No DOM or ONNX dependency,
 * so the tensor layout and mask polarity are unit-testable in Node.
 *
 * Model contract (verified against anyisalin/migan-onnx `migan_pipeline.onnx`):
 *   image  uint8 [1, 3, H, W]  RGB, channel-major
 *   mask   uint8 [1, 1, H, W]  255 = known pixel kept as-is, 0 = hole to synthesize
 *   output uint8 [1, 3, H, W]  full image; known pixels are returned unchanged
 * Any H and W are accepted, so no padding is required.
 */

export const MIGAN_MODEL_URL =
  'https://huggingface.co/anyisalin/migan-onnx/resolve/main/onnx/migan_pipeline.onnx'
export const MIGAN_APPROX_MB = 28
/** Inference long edge. Holes are synthesized at this scale and upsampled to Hero resolution. */
export const INPAINT_MAX_EDGE = 512

export interface InpaintModelInput {
  image: Uint8Array
  mask: Uint8Array
  width: number
  height: number
}

/**
 * Downscale the Hero RGBA photo (box-averaged) to the inference size and build the model
 * mask. A low-res cell is treated as hole when at least half of its source pixels are hole.
 */
export function prepareInpaintInput(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  holeMask: Uint8Array,
  maxEdge = INPAINT_MAX_EDGE,
): InpaintModelInput {
  const scale = Math.min(1, maxEdge / Math.max(width, height, 1))
  const w = Math.max(8, Math.round(width * scale))
  const h = Math.max(8, Math.round(height * scale))
  const plane = w * h
  const image = new Uint8Array(3 * plane)
  const mask = new Uint8Array(plane)

  for (let ty = 0; ty < h; ty++) {
    const sy0 = Math.floor((ty * height) / h)
    const sy1 = Math.max(sy0 + 1, Math.floor(((ty + 1) * height) / h))
    for (let tx = 0; tx < w; tx++) {
      const sx0 = Math.floor((tx * width) / w)
      const sx1 = Math.max(sx0 + 1, Math.floor(((tx + 1) * width) / w))
      let r = 0
      let g = 0
      let b = 0
      let hole = 0
      let cnt = 0
      for (let sy = sy0; sy < sy1; sy++) {
        for (let sx = sx0; sx < sx1; sx++) {
          const i = sy * width + sx
          const o = i * 4
          r += rgba[o]!
          g += rgba[o + 1]!
          b += rgba[o + 2]!
          if (holeMask[i]) hole++
          cnt++
        }
      }
      const t = ty * w + tx
      image[t] = Math.round(r / cnt)
      image[plane + t] = Math.round(g / cnt)
      image[2 * plane + t] = Math.round(b / cnt)
      mask[t] = hole * 2 >= cnt ? 0 : 255
    }
  }
  return { image, mask, width: w, height: h }
}

/**
 * Bilinearly upsample the model's CHW uint8 output to Hero resolution and return interleaved
 * RGB for hole pixels only. Known pixels stay zero because the caller keeps Hero colours there.
 */
export function fillHoleColors(
  output: Uint8Array,
  outWidth: number,
  outHeight: number,
  width: number,
  height: number,
  holeMask: Uint8Array,
): Uint8Array {
  const result = new Uint8Array(width * height * 3)
  const plane = outWidth * outHeight
  const maxX = outWidth - 1
  const maxY = outHeight - 1

  for (let y = 0; y < height; y++) {
    const fy = Math.max(0, Math.min(maxY, ((y + 0.5) * outHeight) / height - 0.5))
    const y0 = Math.floor(fy)
    const y1 = Math.min(maxY, y0 + 1)
    const ty = fy - y0
    for (let x = 0; x < width; x++) {
      const i = y * width + x
      if (!holeMask[i]) continue
      const fx = Math.max(0, Math.min(maxX, ((x + 0.5) * outWidth) / width - 0.5))
      const x0 = Math.floor(fx)
      const x1 = Math.min(maxX, x0 + 1)
      const tx = fx - x0
      const i00 = y0 * outWidth + x0
      const i10 = y0 * outWidth + x1
      const i01 = y1 * outWidth + x0
      const i11 = y1 * outWidth + x1
      for (let c = 0; c < 3; c++) {
        const base = c * plane
        const v =
          (output[base + i00]! * (1 - tx) + output[base + i10]! * tx) * (1 - ty) +
          (output[base + i01]! * (1 - tx) + output[base + i11]! * tx) * ty
        result[i * 3 + c] = Math.round(v)
      }
    }
  }
  return result
}

export function countHoles(holeMask: Uint8Array): number {
  let n = 0
  for (let i = 0; i < holeMask.length; i++) if (holeMask[i]) n++
  return n
}
