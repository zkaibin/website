/**
 * Singapore ICA passport / IC (NRIC) photo geometry & export helpers.
 *
 * Specs (Passports Regulations Second Schedule / National Registration
 * (Photographs) Regulations; ICA e-Services photo guidelines):
 * - Print: 35 mm × 45 mm, no borders
 * - Face (chin → crown): 25–35 mm (≥ 70% of the photo)
 * - Digital upload: 400 × 514 px (JPG / JPEG / HEIC / HEIF / PNG, ≤ 8 MB)
 * - Plain white background (light grey if hair/hat is white)
 */

export const ICA_PRINT_WIDTH_MM = 35
export const ICA_PRINT_HEIGHT_MM = 45
/** Recommended ICA e-Services upload size */
export const ICA_DIGITAL_WIDTH_PX = 400
export const ICA_DIGITAL_HEIGHT_PX = 514
/** Face height target within the 45 mm frame (mid of 25–35 mm band) */
export const ICA_TARGET_FACE_MM = 32
/** Margin above crown so shoulders still fit below chin */
export const ICA_CROWN_MARGIN_MM = 5
export const ICA_ASPECT = ICA_PRINT_WIDTH_MM / ICA_PRINT_HEIGHT_MM
export const ICA_MAX_UPLOAD_BYTES = 8 * 1024 * 1024

export interface FaceBox {
  x1: number
  y1: number
  x2: number
  y2: number
  score: number
}

export interface IcCropRect {
  x: number
  y: number
  width: number
  height: number
}

export interface IcCropGuide {
  /** Estimated crown Y in source image coordinates */
  crownY: number
  /** Estimated chin Y in source image coordinates */
  chinY: number
  faceCenterX: number
}

/** Scale a detector face box into estimated chin / crown landmarks. */
export function estimateHeadGuide(face: FaceBox): IcCropGuide {
  const boxH = Math.max(1, face.y2 - face.y1)
  // UltraFace boxes sit roughly forehead→chin; extend upward ~22% for crown.
  const crownY = face.y1 - boxH * 0.22
  const chinY = face.y2
  return {
    crownY,
    chinY,
    faceCenterX: (face.x1 + face.x2) * 0.5,
  }
}

/**
 * Build a 35:45 crop that places chin→crown at {@link ICA_TARGET_FACE_MM}
 * with {@link ICA_CROWN_MARGIN_MM} above the crown. Clamped to the image.
 */
export function cropRectFromFaceGuide(
  imageWidth: number,
  imageHeight: number,
  guide: IcCropGuide,
): IcCropRect {
  const headH = Math.max(1, guide.chinY - guide.crownY)
  const faceFrac = ICA_TARGET_FACE_MM / ICA_PRINT_HEIGHT_MM
  let cropH = headH / faceFrac
  let cropW = cropH * ICA_ASPECT

  // If the crop is larger than the image, shrink to fit while keeping aspect.
  if (cropW > imageWidth || cropH > imageHeight) {
    const scale = Math.min(imageWidth / cropW, imageHeight / cropH)
    cropW *= scale
    cropH *= scale
  }

  const crownMargin = (ICA_CROWN_MARGIN_MM / ICA_PRINT_HEIGHT_MM) * cropH
  let x = guide.faceCenterX - cropW * 0.5
  let y = guide.crownY - crownMargin

  x = clamp(x, 0, Math.max(0, imageWidth - cropW))
  y = clamp(y, 0, Math.max(0, imageHeight - cropH))

  return { x, y, width: cropW, height: cropH }
}

/** Centered full-frame 35:45 crop when no face is detected. */
export function fallbackCenterCrop(
  imageWidth: number,
  imageHeight: number,
): IcCropRect {
  const imageAspect = imageWidth / Math.max(1, imageHeight)
  let width: number
  let height: number
  if (imageAspect > ICA_ASPECT) {
    height = imageHeight
    width = height * ICA_ASPECT
  } else {
    width = imageWidth
    height = width / ICA_ASPECT
  }
  return {
    x: (imageWidth - width) * 0.5,
    y: (imageHeight - height) * 0.5,
    width,
    height,
  }
}

/** Translate / scale a crop while keeping 35:45 and staying inside the image. */
export function adjustIcCrop(
  imageWidth: number,
  imageHeight: number,
  crop: IcCropRect,
  opts: { scale?: number; panX?: number; panY?: number },
): IcCropRect {
  const maxH = Math.min(imageHeight, imageWidth / ICA_ASPECT)
  const minH = Math.min(maxH, Math.max(48, maxH * 0.18))
  let height = clamp(crop.height * (opts.scale ?? 1), minH, maxH)
  let width = height * ICA_ASPECT
  if (width > imageWidth) {
    width = imageWidth
    height = width / ICA_ASPECT
  }
  let x = crop.x + (opts.panX ?? 0) + (crop.width - width) * 0.5
  let y = crop.y + (opts.panY ?? 0) + (crop.height - height) * 0.5
  x = clamp(x, 0, Math.max(0, imageWidth - width))
  y = clamp(y, 0, Math.max(0, imageHeight - height))
  return { x, y, width, height }
}

export function faceHeightMmInCrop(
  crop: IcCropRect,
  guide: IcCropGuide,
): number {
  const headPx = Math.max(0, guide.chinY - guide.crownY)
  return (headPx / Math.max(1, crop.height)) * ICA_PRINT_HEIGHT_MM
}

export function validateFaceHeightMm(faceMm: number): {
  ok: boolean
  label: string
} {
  if (faceMm < 25) {
    return {
      ok: false,
      label: `Face ~${faceMm.toFixed(0)} mm (need 25–35 mm) — zoom out or move closer framing`,
    }
  }
  if (faceMm > 35) {
    return {
      ok: false,
      label: `Face ~${faceMm.toFixed(0)} mm (need 25–35 mm) — zoom in / enlarge the crop`,
    }
  }
  return {
    ok: true,
    label: `Face ~${faceMm.toFixed(0)} mm (ICA 25–35 mm)`,
  }
}

/** Draw the cropped region into a new canvas at the given pixel size. */
export function renderIcPhoto(
  source: CanvasImageSource,
  crop: IcCropRect,
  outWidth: number,
  outHeight: number,
  options?: {
    /** Soft alpha 0..1 matching the crop (same dimensions as the crop sample). */
    alpha?: Float32Array
    alphaWidth?: number
    alphaHeight?: number
    background?: string
  },
): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = outWidth
  canvas.height = outHeight
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('2D canvas unavailable for IC photo export.')
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.fillStyle = options?.background ?? '#ffffff'
  ctx.fillRect(0, 0, outWidth, outHeight)

  if (options?.alpha && options.alphaWidth && options.alphaHeight) {
    const tmp = document.createElement('canvas')
    tmp.width = outWidth
    tmp.height = outHeight
    try {
      const tctx = tmp.getContext('2d', { willReadFrequently: true })
      if (!tctx) throw new Error('2D canvas unavailable for matte composite.')
      tctx.imageSmoothingEnabled = true
      tctx.imageSmoothingQuality = 'high'
      tctx.drawImage(
        source,
        crop.x,
        crop.y,
        crop.width,
        crop.height,
        0,
        0,
        outWidth,
        outHeight,
      )
      const img = tctx.getImageData(0, 0, outWidth, outHeight)
      const aw = options.alphaWidth
      const ah = options.alphaHeight
      for (let y = 0; y < outHeight; y++) {
        const sy = Math.min(ah - 1, Math.floor((y / outHeight) * ah))
        for (let x = 0; x < outWidth; x++) {
          const sx = Math.min(aw - 1, Math.floor((x / outWidth) * aw))
          const a = options.alpha[sy * aw + sx]!
          const i = (y * outWidth + x) * 4
          if (a >= 0.995) continue
          if (a <= 0.01) {
            img.data[i] = 255
            img.data[i + 1] = 255
            img.data[i + 2] = 255
            img.data[i + 3] = 255
            continue
          }
          img.data[i] = Math.round(img.data[i]! * a + 255 * (1 - a))
          img.data[i + 1] = Math.round(img.data[i + 1]! * a + 255 * (1 - a))
          img.data[i + 2] = Math.round(img.data[i + 2]! * a + 255 * (1 - a))
          img.data[i + 3] = 255
        }
      }
      tctx.putImageData(img, 0, 0)
      ctx.drawImage(tmp, 0, 0)
    } finally {
      tmp.width = 0
      tmp.height = 0
    }
  } else {
    ctx.drawImage(
      source,
      crop.x,
      crop.y,
      crop.width,
      crop.height,
      0,
      0,
      outWidth,
      outHeight,
    )
  }
  return canvas
}

/**
 * Encode a canvas as JPEG under {@link ICA_MAX_UPLOAD_BYTES}.
 * Starts at high quality and steps down if needed.
 */
export async function encodeIcJpeg(
  canvas: HTMLCanvasElement,
  maxBytes = ICA_MAX_UPLOAD_BYTES,
): Promise<Blob> {
  let quality = 0.92
  let blob: Blob | null = null
  for (let i = 0; i < 8; i++) {
    blob = await canvasToJpegBlob(canvas, quality)
    if (blob.size <= maxBytes) return blob
    quality = Math.max(0.45, quality - 0.08)
  }
  if (!blob) throw new Error('Could not encode ICA JPEG.')
  if (blob.size > maxBytes) {
    throw new Error(
      `JPEG is still ${(blob.size / (1024 * 1024)).toFixed(1)} MB after compression (ICA limit 8 MB).`,
    )
  }
  return blob
}

function canvasToJpegBlob(
  canvas: HTMLCanvasElement,
  quality: number,
): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (b) => {
        if (b) resolve(b)
        else reject(new Error('canvas.toBlob returned null for JPEG.'))
      },
      'image/jpeg',
      quality,
    )
  })
}

/**
 * Rough white-background check on border samples of a rendered IC photo.
 * Used for a soft checklist hint — not a certification.
 */
export function estimateBackgroundWhiteness(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): { score: number; likelyWhite: boolean } {
  const samples: number[] = []
  const push = (x: number, y: number) => {
    const i = (y * width + x) * 4
    const r = rgba[i]!
    const g = rgba[i + 1]!
    const b = rgba[i + 2]!
    const max = Math.max(r, g, b)
    const min = Math.min(r, g, b)
    const chroma = max - min
    // Bright + low chroma ≈ white/light grey.
    samples.push(max >= 220 && chroma <= 28 ? 1 : max >= 200 && chroma <= 40 ? 0.5 : 0)
  }
  const inset = Math.max(1, Math.floor(Math.min(width, height) * 0.02))
  for (let x = inset; x < width - inset; x += Math.max(1, Math.floor(width / 24))) {
    push(x, inset)
    push(x, height - 1 - inset)
  }
  for (let y = inset; y < height - inset; y += Math.max(1, Math.floor(height / 24))) {
    push(inset, y)
    push(width - 1 - inset, y)
  }
  const score =
    samples.length === 0
      ? 0
      : samples.reduce((a, b) => a + b, 0) / samples.length
  return { score, likelyWhite: score >= 0.72 }
}

function clamp(n: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, n))
}
