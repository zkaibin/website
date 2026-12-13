import { releaseCanvas } from '../lib/memory'
import { extractJpegsFromPdf } from './pdfExport'
import {
  cleanWorksheetRgba,
  detectBorderTrim,
  type CleanSettings,
  type CleanWorksheetResult,
} from './worksheetCleaner'

export interface DecodedPaperPage {
  id: string
  fileName: string
  /** Original orientation-corrected working bitmap canvas (kept at crisp print res) */
  rawCanvas: HTMLCanvasElement
  width: number
  height: number
}

export interface PreparedSourcePixels {
  rgba: Uint8ClampedArray
  width: number
  height: number
}

let pageIdCounter = 1
export function nextPageId(): string {
  return `page-${Date.now().toString(36)}-${pageIdCounter++}`
}

function fitEdge(
  w: number,
  h: number,
  maxEdge: number,
): { width: number; height: number } {
  const longest = Math.max(w, h)
  if (longest <= maxEdge) return { width: w, height: h }
  const s = maxEdge / longest
  return {
    width: Math.max(1, Math.round(w * s)),
    height: Math.max(1, Math.round(h * s)),
  }
}

function drawBitmap(
  bitmap: CanvasImageSource & { width: number; height: number },
  maxEdge: number,
): HTMLCanvasElement {
  const { width, height } = fitEdge(bitmap.width, bitmap.height, maxEdge)
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('2D canvas unavailable.')
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, width, height)
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(bitmap, 0, 0, width, height)
  return canvas
}

async function blobToCanvas(
  blob: Blob,
  maxEdge: number,
): Promise<HTMLCanvasElement> {
  // `from-image` applies EXIF orientation (iPhone camera roll). Older WebKit
  // builds can reject the options object, so fall back before giving up.
  try {
    const bitmap = await createImageBitmap(blob, {
      imageOrientation: 'from-image',
    })
    try {
      return drawBitmap(bitmap, maxEdge)
    } finally {
      bitmap.close()
    }
  } catch {
    try {
      const bitmap = await createImageBitmap(blob)
      try {
        return drawBitmap(bitmap, maxEdge)
      } finally {
        bitmap.close()
      }
    } catch {
      return drawImageElement(blob, maxEdge)
    }
  }
}

function drawImageElement(blob: Blob, maxEdge: number): Promise<HTMLCanvasElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob)
    const img = new Image()
    img.onload = () => {
      URL.revokeObjectURL(url)
      try {
        const { width, height } = fitEdge(
          img.naturalWidth,
          img.naturalHeight,
          maxEdge,
        )
        const canvas = document.createElement('canvas')
        canvas.width = width
        canvas.height = height
        const ctx = canvas.getContext('2d')
        if (!ctx) throw new Error('2D canvas unavailable.')
        ctx.fillStyle = '#ffffff'
        ctx.fillRect(0, 0, width, height)
        ctx.imageSmoothingEnabled = true
        ctx.imageSmoothingQuality = 'high'
        ctx.drawImage(img, 0, 0, width, height)
        resolve(canvas)
      } catch (err) {
        reject(err instanceof Error ? err : new Error('Could not decode image'))
      }
    }
    img.onerror = () => {
      URL.revokeObjectURL(url)
      reject(new Error('Could not decode image'))
    }
    img.src = url
  })
}

/**
 * Ingest a batch of uploaded student worksheet images (JPG/PNG/WebP/HEIC)
 * and/or scanned PDF files containing embedded JPEG pages.
 */
export async function ingestWorksheetFiles(
  files: File[],
  maxEdge: number,
  onProgress?: (done: number, total: number, label: string) => void,
): Promise<{ pages: DecodedPaperPage[]; warnings: string[] }> {
  const pages: DecodedPaperPage[] = []
  const warnings: string[] = []
  const total = files.length

  for (let i = 0; i < files.length; i++) {
    const file = files[i]!
    const lower = file.name.toLowerCase()
    onProgress?.(i, total, `Loading ${file.name}…`)

    if (file.type === 'application/pdf' || lower.endsWith('.pdf')) {
      try {
        const bytes = new Uint8Array(await file.arrayBuffer())
        const jpegs = extractJpegsFromPdf(bytes)
        if (jpegs.length === 0) {
          warnings.push(
            `${file.name}: no scanned JPEG pages found inside this PDF (vector PDFs should be exported as PNG/JPG first).`,
          )
          continue
        }
        const baseName = file.name.replace(/\.pdf$/i, '')
        for (let p = 0; p < jpegs.length; p++) {
          const jpegBlob = new Blob([jpegs[p]!.buffer as ArrayBuffer], {
            type: 'image/jpeg',
          })
          const canvas = await blobToCanvas(jpegBlob, maxEdge)
          pages.push({
            id: nextPageId(),
            fileName: `${baseName}-p${p + 1}.jpg`,
            rawCanvas: canvas,
            width: canvas.width,
            height: canvas.height,
          })
        }
      } catch (err) {
        warnings.push(
          `${file.name}: ${err instanceof Error ? err.message : 'could not read PDF'}`,
        )
      }
      continue
    }

    if (
      !file.type.startsWith('image/') &&
      !/\.(jpe?g|png|webp|bmp|gif|avif|heic|heif)$/i.test(lower)
    ) {
      warnings.push(`${file.name}: skipped unsupported file type.`)
      continue
    }

    try {
      const canvas = await blobToCanvas(file, maxEdge)
      pages.push({
        id: nextPageId(),
        fileName: file.name || `page-${pages.length + 1}.jpg`,
        rawCanvas: canvas,
        width: canvas.width,
        height: canvas.height,
      })
    } catch (err) {
      const heic =
        /heic|heif/i.test(file.type) || /\.(heic|heif)$/i.test(lower)
      warnings.push(
        heic
          ? `${file.name}: this browser cannot decode HEIC. On iPhone use Scan with camera, or export the photo as JPEG.`
          : `${file.name}: ${err instanceof Error ? err.message : 'could not decode image'}`,
      )
    }
  }

  onProgress?.(total, total, 'Done')
  return { pages, warnings }
}

/**
 * Render a raw page canvas with 90° rotation, fine deskew angle, and optional
 * automatic dark-desk border trimming into RGBA pixels ready for cleaning.
 */
export function preparePageSourcePixels(
  rawCanvas: HTMLCanvasElement,
  rotationDeg: 0 | 90 | 180 | 270,
  deskewDeg: number,
  autoTrimBorders: boolean,
): PreparedSourcePixels {
  const swap = rotationDeg === 90 || rotationDeg === 270
  const baseW = swap ? rawCanvas.height : rawCanvas.width
  const baseH = swap ? rawCanvas.width : rawCanvas.height

  const work = document.createElement('canvas')
  work.width = baseW
  work.height = baseH
  try {
    const ctx = work.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw new Error('2D canvas unavailable.')
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, baseW, baseH)

    ctx.save()
    ctx.translate(baseW * 0.5, baseH * 0.5)
    const totalRad = ((rotationDeg + deskewDeg) * Math.PI) / 180
    if (Math.abs(totalRad) > 1e-5) {
      ctx.rotate(totalRad)
    }
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(rawCanvas, -rawCanvas.width * 0.5, -rawCanvas.height * 0.5)
    ctx.restore()

    const fullData = ctx.getImageData(0, 0, baseW, baseH)
    if (!autoTrimBorders) {
      return {
        rgba: fullData.data,
        width: baseW,
        height: baseH,
      }
    }

    const trim = detectBorderTrim(fullData.data, baseW, baseH)
    if (
      trim.left === 0 &&
      trim.top === 0 &&
      trim.width === baseW &&
      trim.height === baseH
    ) {
      return {
        rgba: fullData.data,
        width: baseW,
        height: baseH,
      }
    }

    const cropped = ctx.getImageData(
      trim.left,
      trim.top,
      trim.width,
      trim.height,
    )
    return {
      rgba: cropped.data,
      width: trim.width,
      height: trim.height,
    }
  } finally {
    releaseCanvas(work)
  }
}

/** Draw an RGBA buffer into a newly allocated canvas. */
export function rgbaToCanvas(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('2D canvas unavailable.')
  const img = new ImageData(new Uint8ClampedArray(rgba), width, height)
  ctx.putImageData(img, 0, 0)
  return canvas
}

/** Generate a compact data-URL thumbnail for the batch queue rail. */
export function rgbaToThumbDataUrl(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  maxThumbEdge = 240,
): string {
  const src = rgbaToCanvas(rgba, width, height)
  const { width: tw, height: th } = fitEdge(width, height, maxThumbEdge)
  const thumb = document.createElement('canvas')
  thumb.width = tw
  thumb.height = th
  try {
    const ctx = thumb.getContext('2d')
    if (!ctx) return ''
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, tw, th)
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(src, 0, 0, tw, th)
    return thumb.toDataURL('image/jpeg', 0.8)
  } finally {
    releaseCanvas(src)
    releaseCanvas(thumb)
  }
}

/** Encode an RGBA buffer to raw JPEG bytes for embedding inside the exported PDF. */
export async function rgbaToJpegBytes(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  quality = 0.9,
): Promise<Uint8Array> {
  const canvas = rgbaToCanvas(rgba, width, height)
  try {
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), 'image/jpeg', quality),
    )
    if (!blob) throw new Error('Failed to encode worksheet page to JPEG.')
    return new Uint8Array(await blob.arrayBuffer())
  } finally {
    releaseCanvas(canvas)
  }
}

/** Run full source prep + worksheet cleaning in one call. */
export function processWorksheetPage(
  rawCanvas: HTMLCanvasElement,
  rotationDeg: 0 | 90 | 180 | 270,
  deskewDeg: number,
  settings: CleanSettings,
  manualEditMask?: Uint8Array | null,
): { source: PreparedSourcePixels; result: CleanWorksheetResult } {
  const source = preparePageSourcePixels(
    rawCanvas,
    rotationDeg,
    deskewDeg,
    settings.autoTrimBorders,
  )
  const validMask =
    manualEditMask && manualEditMask.length === source.width * source.height
      ? manualEditMask
      : null
  const result = cleanWorksheetRgba(
    source.rgba,
    source.width,
    source.height,
    settings,
    validMask,
  )
  return { source, result }
}
