import { releaseCanvas } from './memory'

export interface IngestedImage {
  bitmap: ImageBitmap
  width: number
  height: number
  /** Object URL for optional UI thumbnails; revoke when done */
  objectUrl: string
  fileName: string
}

const MAX_PIXELS = 16_000_000

function roundToMultiple(n: number, multiple: number): number {
  return Math.max(multiple, Math.round(n / multiple) * multiple)
}

/** Resize so longest edge ≤ maxEdge, optionally snap both sides to a multiple (ViT patch). */
export function computeFitSize(
  width: number,
  height: number,
  maxEdge: number,
  multipleOf = 1,
): { width: number; height: number } {
  const scale = Math.min(1, maxEdge / Math.max(width, height))
  let w = Math.round(width * scale)
  let h = Math.round(height * scale)
  if (multipleOf > 1) {
    w = roundToMultiple(w, multipleOf)
    h = roundToMultiple(h, multipleOf)
  }
  return { width: w, height: h }
}

async function decodeOrientedBitmap(file: File): Promise<ImageBitmap> {
  // createImageBitmap respects EXIF orientation in modern browsers
  return createImageBitmap(file, {
    imageOrientation: 'from-image',
  })
}

export async function ingestFile(
  file: File,
  maxTextureEdge: number,
): Promise<IngestedImage> {
  if (!file.type.startsWith('image/')) {
    throw new Error('Please choose a JPEG, PNG, or WebP image.')
  }

  const raw = await decodeOrientedBitmap(file)
  let { width, height } = raw

  // Cap megapixels for GPU memory
  const pixels = width * height
  let edgeCap = maxTextureEdge
  if (pixels > MAX_PIXELS) {
    const factor = Math.sqrt(MAX_PIXELS / pixels)
    edgeCap = Math.min(edgeCap, Math.floor(Math.max(width, height) * factor))
  }

  const fit = computeFitSize(width, height, edgeCap)
  let bitmap = raw
  if (fit.width !== width || fit.height !== height) {
    const canvas = document.createElement('canvas')
    canvas.width = fit.width
    canvas.height = fit.height
    try {
      const ctx = canvas.getContext('2d')
      if (!ctx) throw new Error('Could not allocate a canvas for image resize.')
      ctx.imageSmoothingEnabled = true
      ctx.imageSmoothingQuality = 'high'
      ctx.drawImage(raw, 0, 0, fit.width, fit.height)
      raw.close()
      bitmap = await createImageBitmap(canvas)
      width = fit.width
      height = fit.height
    } finally {
      releaseCanvas(canvas)
    }
  }

  const objectUrl = URL.createObjectURL(file)
  return {
    bitmap,
    width,
    height,
    objectUrl,
    fileName: file.name || 'photo.jpg',
  }
}

export function disposeIngested(image: IngestedImage | null): void {
  if (!image) return
  image.bitmap.close()
  URL.revokeObjectURL(image.objectUrl)
}

/** Draw ImageBitmap into a canvas (for texture upload / on-device 3D input). */
export function bitmapToCanvas(bitmap: ImageBitmap): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = bitmap.width
  canvas.height = bitmap.height
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('2D canvas unavailable.')
  ctx.drawImage(bitmap, 0, 0)
  return canvas
}
