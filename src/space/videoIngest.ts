import { releaseCanvas } from '../lib/memory'

export type SplatFormatKind =
  | 'ply'
  | 'spz'
  | 'sog'
  | 'splat'
  | 'ksplat'
  | 'rad'

export interface HeicInspection {
  isHeic: boolean
  brands: string[]
  hasDepthAux: boolean
  hasHdrGainMap: boolean
  hasContentIdentifier: boolean
}

export interface UploadedBatchSummary {
  kind: 'splat' | 'video' | 'live-photo' | 'photos' | 'unsupported'
  splatFile?: File
  splatFormat?: SplatFormatKind
  videoFile?: File
  heicFile?: File
  heicInfo?: HeicInspection
  photoFiles: File[]
  /** True when .heic and .mov share a basename or QuickTime content identifier */
  livePhotoPaired: boolean
  /** Helpful user-facing explanation (e.g. Live Photo still-only warning) */
  notice?: string
}

export interface ExtractedKeyframe {
  index: number
  timestampSec: number
  sharpness: number
  width: number
  height: number
  blob: Blob
  previewUrl: string
  fileName: string
}

export type IngestProgress = {
  stage: 'inspect' | 'extract' | 'done'
  progress: number
  label: string
}

const SPLAT_EXT_MAP: Record<string, SplatFormatKind> = {
  ply: 'ply',
  spz: 'spz',
  sog: 'sog',
  splat: 'splat',
  ksplat: 'ksplat',
  rad: 'rad',
}

const VIDEO_EXTS = new Set(['mp4', 'mov', 'webm', 'm4v', 'mkv', 'ogv'])
const HEIC_EXTS = new Set(['heic', 'heif'])
const IMAGE_EXTS = new Set([
  'jpg',
  'jpeg',
  'png',
  'webp',
  'avif',
  'heic',
  'heif',
])

export function getFileExtension(name: string): string {
  const clean = name.split('?')[0].split('#')[0]
  const dot = clean.lastIndexOf('.')
  if (dot < 0 || dot === clean.length - 1) return ''
  return clean.slice(dot + 1).toLowerCase()
}

export function stripExtension(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot > 0 ? name.slice(0, dot) : name
}

/**
 * Detect 3D Gaussian Splat format from leading magic bytes, falling back to
 * filename extension for headerless formats (.splat, .ksplat).
 */
export function detectSplatFileKind(
  bytes: Uint8Array,
  fileName: string,
): SplatFormatKind | null {
  if (bytes.length >= 4) {
    // ASCII "ply\n" or "ply\r"
    if (
      bytes[0] === 0x70 &&
      bytes[1] === 0x6c &&
      bytes[2] === 0x79 &&
      (bytes[3] === 0x0a || bytes[3] === 0x0d || bytes[3] === 0x20)
    ) {
      return 'ply'
    }
    // Gzip magic (Niantic .spz is gzip-compressed)
    if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
      const ext = getFileExtension(fileName)
      if (ext === 'spz' || ext === '') return 'spz'
    }
    // ZIP magic (PlayCanvas .sog / .zip bundle)
    if (
      bytes[0] === 0x50 &&
      bytes[1] === 0x4b &&
      (bytes[2] === 0x03 || bytes[2] === 0x05)
    ) {
      const ext = getFileExtension(fileName)
      if (ext === 'sog' || ext === 'zip') return 'sog'
    }
    // Spark RAD chunked format ("RAD\0" or "RADS")
    if (bytes[0] === 0x52 && bytes[1] === 0x41 && bytes[2] === 0x44) {
      return 'rad'
    }
  }

  const ext = getFileExtension(fileName)
  return SPLAT_EXT_MAP[ext] ?? null
}

function bytesContainAscii(haystack: Uint8Array, needle: string): boolean {
  if (needle.length === 0 || haystack.length < needle.length) return false
  const first = needle.charCodeAt(0)
  const limit = haystack.length - needle.length
  outer: for (let i = 0; i <= limit; i++) {
    if (haystack[i] !== first) continue
    for (let j = 1; j < needle.length; j++) {
      if (haystack[i + j] !== needle.charCodeAt(j)) continue outer
    }
    return true
  }
  return false
}

/**
 * Inspect ISO BMFF / HEIF container bytes to detect HEIC brands and Apple
 * auxiliary depth maps (`urn:mpeg:mpegB:cicp:systems:auxiliary:depth` / `auxl`),
 * HDR gain maps, and Live Photo ContentIdentifier hints.
 */
export function inspectHeicBytes(bytes: Uint8Array): HeicInspection {
  const brands: string[] = []
  let isHeic = false

  if (bytes.length >= 16) {
    // ISO BMFF starts with [size:4]["ftyp":4][major_brand:4][minor:4][compat...]
    const isFtyp =
      bytes[4] === 0x66 &&
      bytes[5] === 0x74 &&
      bytes[6] === 0x79 &&
      bytes[7] === 0x70
    if (isFtyp) {
      const boxSize = Math.min(
        bytes.length,
        ((bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3]) >>>
          0,
      )
      const readFourCC = (off: number) =>
        String.fromCharCode(
          bytes[off],
          bytes[off + 1],
          bytes[off + 2],
          bytes[off + 3],
        )
      if (boxSize >= 12) {
        brands.push(readFourCC(8))
      }
      for (let off = 16; off + 4 <= Math.min(boxSize, 128); off += 4) {
        brands.push(readFourCC(off))
      }
      isHeic = brands.some((b) =>
        ['heic', 'heix', 'hevc', 'hevx', 'mif1', 'msf1', 'heif'].includes(b),
      )
    }
  }

  // Scan the leading metadata region (first 512 KB covers iinf/iref/XMP on iPhone HEICs)
  const scanSlice =
    bytes.length > 524_288 ? bytes.subarray(0, 524_288) : bytes

  const hasDepthAux =
    bytesContainAscii(
      scanSlice,
      'urn:mpeg:mpegB:cicp:systems:auxiliary:depth',
    ) ||
    bytesContainAscii(scanSlice, 'urn:com:apple:photo:2017:aux:depth') ||
    bytesContainAscii(scanSlice, 'disparity')

  const hasHdrGainMap = bytesContainAscii(
    scanSlice,
    'urn:com:apple:photo:2020:aux:hdrgainmap',
  )

  const hasContentIdentifier =
    bytesContainAscii(scanSlice, 'Apple iOS') ||
    bytesContainAscii(scanSlice, 'ContentIdentifier')

  return {
    isHeic,
    brands,
    hasDepthAux,
    hasHdrGainMap,
    hasContentIdentifier,
  }
}

function isVideoFile(file: File): boolean {
  if (file.type.startsWith('video/')) return true
  return VIDEO_EXTS.has(getFileExtension(file.name))
}

function isHeicFile(file: File): boolean {
  const t = file.type.toLowerCase()
  if (t === 'image/heic' || t === 'image/heif') return true
  return HEIC_EXTS.has(getFileExtension(file.name))
}

function isImageFile(file: File): boolean {
  if (file.type.startsWith('image/')) return true
  return IMAGE_EXTS.has(getFileExtension(file.name))
}

async function readHeadBytes(file: File, maxBytes: number): Promise<Uint8Array> {
  const slice = file.slice(0, Math.min(file.size, maxBytes))
  const buf = await slice.arrayBuffer()
  return new Uint8Array(buf)
}

/**
 * Classify a user selection (single video, Apple Live Photo .heic+.mov pair,
 * multi-view photo burst, or existing 3DGS splat file).
 */
export async function classifyUploadBatch(
  files: File[],
): Promise<UploadedBatchSummary> {
  if (files.length === 0) {
    return { kind: 'unsupported', photoFiles: [], livePhotoPaired: false }
  }

  // 1. Check if the user dropped an existing 3D Gaussian Splat file.
  for (const file of files) {
    const head = await readHeadBytes(file, 32)
    const splatFormat = detectSplatFileKind(head, file.name)
    if (splatFormat) {
      return {
        kind: 'splat',
        splatFile: file,
        splatFormat,
        photoFiles: [],
        livePhotoPaired: false,
      }
    }
  }

  const videos: File[] = []
  const heics: File[] = []
  const photos: File[] = []

  for (const file of files) {
    if (isVideoFile(file)) {
      videos.push(file)
    } else if (isHeicFile(file)) {
      heics.push(file)
      photos.push(file)
    } else if (isImageFile(file)) {
      photos.push(file)
    }
  }

  let heicInfo: HeicInspection | undefined
  if (heics.length > 0) {
    const head = await readHeadBytes(heics[0], 524_288)
    heicInfo = inspectHeicBytes(head)
  }

  // 2. Apple Live Photo pair (.heic + .mov) or video + still
  if (videos.length > 0 && heics.length > 0) {
    const videoFile = videos[0]
    const heicFile = heics[0]
    const pairedByName =
      stripExtension(videoFile.name).toLowerCase() ===
      stripExtension(heicFile.name).toLowerCase()
    const depthLabel = heicInfo?.hasDepthAux
      ? ' Embedded Apple depth map detected in the HEIC.'
      : ''
    return {
      kind: 'live-photo',
      videoFile,
      heicFile,
      heicInfo,
      photoFiles: photos,
      livePhotoPaired: pairedByName,
      notice: `Apple Live Photo detected (${videoFile.name} + ${heicFile.name}).${depthLabel} Motion frames from the MOV will be used to build the 3D Gaussian Splat space.`,
    }
  }

  // 3. Standalone short video (including Live Photo exported via "Save as Video" or standalone .MOV)
  if (videos.length > 0) {
    return {
      kind: 'video',
      videoFile: videos[0],
      photoFiles: [],
      livePhotoPaired: false,
    }
  }

  // 4. Multi-view photos or single HEIC/JPEG still
  if (photos.length > 0) {
    let notice: string | undefined
    if (photos.length === 1 && heics.length === 1) {
      notice = heicInfo?.hasDepthAux
        ? 'Single HEIC with embedded Apple depth map detected (no paired .MOV clip). For a full navigable space, include the paired Live Photo .MOV or a short panning video — or continue with this view.'
        : 'Single HEIC still detected (iOS Photo Library often omits the paired Live Photo .MOV). Tip: in iPhone Photos tap ••• → Save as Video, or pick both .HEIC + .MOV from Files.'
    } else if (photos.length === 1) {
      notice =
        'Single image detected — Depth Anything 3 can still synthesize a front-facing 3DGS space, though a short 5–15 s panning video or 4+ multi-angle photos gives much wider room navigation.'
    }
    return {
      kind: 'photos',
      heicFile: heics[0],
      heicInfo,
      photoFiles: photos,
      livePhotoPaired: false,
      notice,
    }
  }

  return {
    kind: 'unsupported',
    photoFiles: [],
    livePhotoPaired: false,
    notice:
      'Unsupported file. Drop a short video (.mp4 / .mov / .webm), an Apple Live Photo pair (.heic + .mov), multiple photos, or a 3DGS file (.ply / .spz / .sog / .splat).',
  }
}

/**
 * Fast Laplacian-variance sharpness estimator on an RGBA image buffer.
 * Higher scores correspond to crisper edges and less motion blur.
 */
export function computeFrameSharpness(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): number {
  if (width < 4 || height < 4) return 0
  const stride = Math.max(1, Math.floor(Math.max(width, height) / 160))
  const w = Math.floor(width / stride)
  const h = Math.floor(height / stride)
  if (w < 3 || h < 3) return 0

  const luma = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    const sy = y * stride
    for (let x = 0; x < w; x++) {
      const idx = (sy * width + x * stride) * 4
      luma[y * w + x] =
        0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2]
    }
  }

  let sum = 0
  let sumSq = 0
  let count = 0
  for (let y = 1; y < h - 1; y++) {
    const row = y * w
    for (let x = 1; x < w - 1; x++) {
      const i = row + x
      const lap =
        luma[i - w] + luma[i + w] + luma[i - 1] + luma[i + 1] - 4 * luma[i]
      sum += lap
      sumSq += lap * lap
      count++
    }
  }

  if (count === 0) return 0
  const mean = sum / count
  return Math.max(0, sumSq / count - mean * mean)
}

/**
 * Given candidate frame sharpness scores across a timeline, divide the clip
 * into `targetCount` temporal bins and pick the sharpest frame in each bin.
 */
export function selectSharpestFrameIndices(
  sharpnessScores: readonly number[],
  targetCount: number,
): number[] {
  const n = sharpnessScores.length
  if (n === 0 || targetCount <= 0) return []
  const count = Math.min(n, Math.max(1, Math.floor(targetCount)))
  if (count === n) {
    return Array.from({ length: n }, (_, i) => i)
  }

  const chosen: number[] = []
  for (let b = 0; b < count; b++) {
    const start = Math.floor((b * n) / count)
    const end = Math.max(start + 1, Math.floor(((b + 1) * n) / count))
    let bestIdx = start
    let bestScore = -Infinity
    for (let i = start; i < end; i++) {
      const s = sharpnessScores[i] ?? 0
      if (s > bestScore) {
        bestScore = s
        bestIdx = i
      }
    }
    chosen.push(bestIdx)
  }
  return chosen
}

function fitEdge(
  srcW: number,
  srcH: number,
  maxEdge: number,
): { width: number; height: number } {
  const scale = Math.min(1, maxEdge / Math.max(srcW, srcH, 1))
  return {
    width: Math.max(2, Math.round((srcW * scale) / 2) * 2),
    height: Math.max(2, Math.round((srcH * scale) / 2) * 2),
  }
}

function canvasToJpeg(
  canvas: HTMLCanvasElement,
  quality = 0.88,
): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) reject(new Error('Failed to encode keyframe JPEG.'))
        else resolve(blob)
      },
      'image/jpeg',
      quality,
    )
  })
}

function waitForEvent(
  target: EventTarget,
  eventName: string,
  errorEventName: string,
  signal?: AbortSignal,
  timeoutMs = 15_000,
): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'))
      return
    }
    const timer = window.setTimeout(() => {
      cleanup()
      reject(new Error(`Timed out waiting for video ${eventName}.`))
    }, timeoutMs)

    const onOk = () => {
      cleanup()
      resolve()
    }
    const onErr = () => {
      cleanup()
      reject(new Error('Could not decode this video in the browser.'))
    }
    const onAbort = () => {
      cleanup()
      reject(new DOMException('Aborted', 'AbortError'))
    }
    const cleanup = () => {
      window.clearTimeout(timer)
      target.removeEventListener(eventName, onOk)
      target.removeEventListener(errorEventName, onErr)
      signal?.removeEventListener('abort', onAbort)
    }

    target.addEventListener(eventName, onOk, { once: true })
    target.addEventListener(errorEventName, onErr, { once: true })
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

/**
 * Extract sharp, temporally spaced JPEG keyframes from a browser-playable
 * video file (.mp4 / .mov / .webm) without needing SharedArrayBuffer or FFmpeg.
 */
export async function extractVideoKeyframes(
  file: File,
  options?: {
    targetFrames?: number
    maxEdge?: number
    jpegQuality?: number
    signal?: AbortSignal
    onProgress?: (p: IngestProgress) => void
  },
): Promise<{ keyframes: ExtractedKeyframe[]; durationSec: number }> {
  const targetFrames = Math.max(2, Math.min(32, options?.targetFrames ?? 14))
  const maxEdge = options?.maxEdge ?? 768
  const jpegQuality = options?.jpegQuality ?? 0.88
  const signal = options?.signal
  const onProgress = options?.onProgress

  onProgress?.({
    stage: 'inspect',
    progress: 3,
    label: `Opening ${file.name}…`,
  })

  const videoUrl = URL.createObjectURL(file)
  const video = document.createElement('video')
  video.muted = true
  video.playsInline = true
  video.preload = 'auto'
  video.crossOrigin = 'anonymous'
  video.src = videoUrl

  const workCanvas = document.createElement('canvas')
  const scoreCanvas = document.createElement('canvas')

  try {
    await waitForEvent(video, 'loadedmetadata', 'error', signal, 20_000)
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

    const duration =
      Number.isFinite(video.duration) && video.duration > 0
        ? video.duration
        : 3.0
    const rawW = video.videoWidth || 1280
    const rawH = video.videoHeight || 720
    const { width, height } = fitEdge(rawW, rawH, maxEdge)

    workCanvas.width = width
    workCanvas.height = height
    const workCtx = workCanvas.getContext('2d', { willReadFrequently: true })
    if (!workCtx) throw new Error('2D canvas unavailable for video frames.')

    const scoreSize = fitEdge(rawW, rawH, 160)
    scoreCanvas.width = scoreSize.width
    scoreCanvas.height = scoreSize.height
    const scoreCtx = scoreCanvas.getContext('2d', { willReadFrequently: true })
    if (!scoreCtx) throw new Error('2D canvas unavailable for blur scoring.')

    // Oversample 2× candidates so each temporal bin picks its sharpest frame.
    const candidateCount = Math.min(
      Math.max(targetFrames * 2, targetFrames),
      Math.max(targetFrames, Math.floor(duration * 12)),
      48,
    )
    const startPad = Math.min(0.08, duration * 0.03)
    const endPad = Math.min(0.08, duration * 0.03)
    const span = Math.max(0.05, duration - startPad - endPad)

    const timestamps: number[] = []
    for (let i = 0; i < candidateCount; i++) {
      const t =
        candidateCount === 1
          ? startPad
          : startPad + (span * i) / (candidateCount - 1)
      timestamps.push(Math.min(Math.max(0, t), Math.max(0, duration - 0.02)))
    }

    const scores: number[] = []
    for (let i = 0; i < timestamps.length; i++) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      const targetTime = timestamps[i]
      if (Math.abs(video.currentTime - targetTime) > 0.005 || i === 0) {
        const seekDone = waitForEvent(video, 'seeked', 'error', signal, 10_000)
        video.currentTime = targetTime
        await seekDone
      }
      scoreCtx.drawImage(video, 0, 0, scoreSize.width, scoreSize.height)
      const imgData = scoreCtx.getImageData(
        0,
        0,
        scoreSize.width,
        scoreSize.height,
      )
      scores.push(
        computeFrameSharpness(imgData.data, scoreSize.width, scoreSize.height),
      )
      const pct = 8 + Math.round(((i + 1) / timestamps.length) * 44)
      onProgress?.({
        stage: 'extract',
        progress: pct,
        label: `Scanning video sharpness (${i + 1}/${timestamps.length})…`,
      })
    }

    const selectedIndices = selectSharpestFrameIndices(scores, targetFrames)
    const keyframes: ExtractedKeyframe[] = []

    for (let k = 0; k < selectedIndices.length; k++) {
      if (signal?.aborted) {
        disposeKeyframes(keyframes)
        throw new DOMException('Aborted', 'AbortError')
      }
      const idx = selectedIndices[k]
      const ts = timestamps[idx]
      if (Math.abs(video.currentTime - ts) > 0.005) {
        const seekDone = waitForEvent(video, 'seeked', 'error', signal, 10_000)
        video.currentTime = ts
        await seekDone
      }
      workCtx.drawImage(video, 0, 0, width, height)
      const blob = await canvasToJpeg(workCanvas, jpegQuality)
      const previewUrl = URL.createObjectURL(blob)
      keyframes.push({
        index: k,
        timestampSec: ts,
        sharpness: scores[idx] ?? 0,
        width,
        height,
        blob,
        previewUrl,
        fileName: `frame_${String(k + 1).padStart(3, '0')}.jpg`,
      })
      const pct = 54 + Math.round(((k + 1) / selectedIndices.length) * 44)
      onProgress?.({
        stage: 'extract',
        progress: pct,
        label: `Encoding sharp keyframes (${k + 1}/${selectedIndices.length})…`,
      })
    }

    onProgress?.({
      stage: 'done',
      progress: 100,
      label: `Extracted ${keyframes.length} sharp keyframes from ${duration.toFixed(1)}s clip.`,
    })

    return { keyframes, durationSec: duration }
  } finally {
    video.pause()
    video.removeAttribute('src')
    video.load()
    URL.revokeObjectURL(videoUrl)
    releaseCanvas(workCanvas)
    releaseCanvas(scoreCanvas)
  }
}

/**
 * Normalize a user-uploaded set of photos (multi-view burst or single image)
 * into resized JPEG keyframes ready for 3DGS reconstruction.
 */
export async function extractImageKeyframes(
  files: File[],
  options?: {
    maxFrames?: number
    maxEdge?: number
    jpegQuality?: number
    signal?: AbortSignal
    onProgress?: (p: IngestProgress) => void
  },
): Promise<ExtractedKeyframe[]> {
  const maxFrames = Math.max(1, Math.min(32, options?.maxFrames ?? 24))
  const maxEdge = options?.maxEdge ?? 768
  const jpegQuality = options?.jpegQuality ?? 0.9
  const signal = options?.signal
  const onProgress = options?.onProgress

  const picked = files.slice(0, maxFrames)
  const keyframes: ExtractedKeyframe[] = []
  const workCanvas = document.createElement('canvas')

  try {
    for (let i = 0; i < picked.length; i++) {
      if (signal?.aborted) {
        disposeKeyframes(keyframes)
        throw new DOMException('Aborted', 'AbortError')
      }
      const file = picked[i]
      let bitmap: ImageBitmap
      try {
        bitmap = await createImageBitmap(file, {
          imageOrientation: 'from-image',
        })
      } catch {
        if (isHeicFile(file)) {
          throw new Error(
            `This browser cannot decode ${file.name} (HEIC decoding is Safari-only). On Chrome/Firefox, upload the paired .MOV video or convert to JPEG/MP4 first.`,
          )
        }
        throw new Error(`Could not decode image ${file.name}.`)
      }

      try {
        const { width, height } = fitEdge(bitmap.width, bitmap.height, maxEdge)
        workCanvas.width = width
        workCanvas.height = height
        const ctx = workCanvas.getContext('2d', { willReadFrequently: true })
        if (!ctx) throw new Error('2D canvas unavailable.')
        ctx.drawImage(bitmap, 0, 0, width, height)
        const imgData = ctx.getImageData(0, 0, width, height)
        const sharpness = computeFrameSharpness(imgData.data, width, height)
        const blob = await canvasToJpeg(workCanvas, jpegQuality)
        const previewUrl = URL.createObjectURL(blob)
        keyframes.push({
          index: i,
          timestampSec: i,
          sharpness,
          width,
          height,
          blob,
          previewUrl,
          fileName: `view_${String(i + 1).padStart(3, '0')}.jpg`,
        })
      } finally {
        bitmap.close()
      }

      onProgress?.({
        stage: 'extract',
        progress: Math.round(((i + 1) / picked.length) * 95),
        label: `Preparing views (${i + 1}/${picked.length})…`,
      })
    }

    onProgress?.({
      stage: 'done',
      progress: 100,
      label: `Prepared ${keyframes.length} view${keyframes.length === 1 ? '' : 's'}.`,
    })
    return keyframes
  } finally {
    releaseCanvas(workCanvas)
  }
}

export function disposeKeyframes(keyframes: readonly ExtractedKeyframe[]): void {
  for (const frame of keyframes) {
    URL.revokeObjectURL(frame.previewUrl)
  }
}
