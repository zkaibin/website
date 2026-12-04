import { hevcCodecStringFromHvcC, parseHeicAuxDepth } from '../lib/heicAux'

export interface HeroAuxDisparity {
  /** Disparity-like values (higher = closer), row-major at width × height */
  disparity: Float32Array
  width: number
  height: number
}

/**
 * Bilinearly resample a single-channel grid. Pure, so the resampling is testable in Node.
 */
export function resampleGridBilinear(
  src: Float32Array,
  srcWidth: number,
  srcHeight: number,
  dstWidth: number,
  dstHeight: number,
): Float32Array {
  const out = new Float32Array(dstWidth * dstHeight)
  const maxX = srcWidth - 1
  const maxY = srcHeight - 1
  for (let y = 0; y < dstHeight; y++) {
    const fy = Math.max(0, Math.min(maxY, ((y + 0.5) * srcHeight) / dstHeight - 0.5))
    const y0 = Math.floor(fy)
    const y1 = Math.min(maxY, y0 + 1)
    const ty = fy - y0
    for (let x = 0; x < dstWidth; x++) {
      const fx = Math.max(0, Math.min(maxX, ((x + 0.5) * srcWidth) / dstWidth - 0.5))
      const x0 = Math.floor(fx)
      const x1 = Math.min(maxX, x0 + 1)
      const tx = fx - x0
      out[y * dstWidth + x] =
        (src[y0 * srcWidth + x0]! * (1 - tx) + src[y0 * srcWidth + x1]! * tx) * (1 - ty) +
        (src[y1 * srcWidth + x0]! * (1 - tx) + src[y1 * srcWidth + x1]! * tx) * ty
    }
  }
  return out
}

export function heicDepthDecodeSupported(): boolean {
  return (
    typeof VideoDecoder !== 'undefined' &&
    typeof EncodedVideoChunk !== 'undefined' &&
    typeof VideoFrame !== 'undefined'
  )
}

/**
 * Decode the Apple auxiliary depth / disparity image from a HEIC still with WebCodecs
 * HEVC and resample it to the Hero depth grid. Best effort: returns null when the file has
 * no depth auxiliary, the browser cannot decode the HEVC stream, or anything fails, and the
 * caller falls back to DA2 monocular depth.
 *
 * The decoded luma is 8-bit, so disparity precision is limited to 256 levels. That is
 * sufficient for the affine inverse-depth alignment used downstream.
 */
export async function decodeHeroAuxDisparity(
  file: File,
  targetWidth: number,
  targetHeight: number,
): Promise<HeroAuxDisparity | null> {
  if (!heicDepthDecodeSupported()) return null

  let item: ReturnType<typeof parseHeicAuxDepth>
  try {
    item = parseHeicAuxDepth(new Uint8Array(await file.arrayBuffer()))
  } catch {
    return null
  }
  if (!item) return null

  const config: VideoDecoderConfig = {
    codec: hevcCodecStringFromHvcC(item.hvcC),
    description: item.hvcC,
    codedWidth: item.width,
    codedHeight: item.height,
  }
  let support: VideoDecoderSupport | null = null
  try {
    support = await VideoDecoder.isConfigSupported(config)
  } catch {
    return null
  }
  if (!support?.supported) return null

  let frame: VideoFrame | null = null
  let failed = false
  const decoder = new VideoDecoder({
    output: (f) => {
      if (frame) f.close()
      else frame = f
    },
    error: () => {
      failed = true
    },
  })
  try {
    decoder.configure(config)
    decoder.decode(new EncodedVideoChunk({ type: 'key', timestamp: 0, data: item.data }))
    await decoder.flush()
  } catch {
    failed = true
  } finally {
    try {
      decoder.close()
    } catch {
      /* already closed */
    }
  }
  const decoded = frame as VideoFrame | null
  if (failed || !decoded) return null

  try {
    const w = decoded.displayWidth || decoded.codedWidth
    const h = decoded.displayHeight || decoded.codedHeight
    if (w < 2 || h < 2) return null
    const canvas = document.createElement('canvas')
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) return null
    ctx.drawImage(decoded, 0, 0, w, h)
    const rgba = ctx.getImageData(0, 0, w, h).data
    const luma = new Float32Array(w * h)
    for (let i = 0; i < w * h; i++) luma[i] = rgba[i * 4]! / 255
    canvas.width = 0
    canvas.height = 0
    return {
      disparity: resampleGridBilinear(luma, w, h, targetWidth, targetHeight),
      width: targetWidth,
      height: targetHeight,
    }
  } finally {
    decoded.close()
  }
}
