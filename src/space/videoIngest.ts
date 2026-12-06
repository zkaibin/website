import { releaseCanvas } from '../lib/memory'
import { isGlbBytes, isGlbFileName } from '../lib/glbLoad'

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
  kind: 'splat' | 'glb' | 'video' | 'live-photo' | 'photos' | 'unsupported'
  splatFile?: File
  splatFormat?: SplatFormatKind
  glbFile?: File
  videoFile?: File
  heicFile?: File
  /** High-resolution still photo paired with a video (HEIC, JPEG, PNG, WebP) */
  stillFile?: File
  heicInfo?: HeicInspection
  photoFiles: File[]
  /** True when still and .mov share a basename or QuickTime content identifier */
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
  /** True when this keyframe is the lossless high-res Hero Still anchor (View 0) */
  isHero?: boolean
  /** Compact 24×18 grayscale signature for parallax-aware secondary frame selection */
  thumbLuma?: Uint8Array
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
  const lowerName = fileName.toLowerCase()
  const ext = getFileExtension(fileName)

  if (bytes.length >= 4) {
    // ASCII "ply\n", "ply\r", "ply ", or "ply\t"
    if (
      bytes[0] === 0x70 &&
      bytes[1] === 0x6c &&
      bytes[2] === 0x79 &&
      (bytes[3] === 0x0a ||
        bytes[3] === 0x0d ||
        bytes[3] === 0x20 ||
        bytes[3] === 0x09)
    ) {
      return 'ply'
    }
    // Gzip magic (Niantic .spz is gzip-compressed; Safari/iOS may append .gz/.bin/.dat)
    if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
      if (
        ext === 'spz' ||
        ext === '' ||
        /\.spz(\.(gz|bin|dat))?$/.test(lowerName) ||
        (ext === 'gz' && (lowerName.includes('spz') || lowerName.includes('3dgs')))
      ) {
        return 'spz'
      }
    }
    // ZIP magic (PlayCanvas .sog / .zip bundle)
    if (
      bytes[0] === 0x50 &&
      bytes[1] === 0x4b &&
      (bytes[2] === 0x03 || bytes[2] === 0x05)
    ) {
      if (ext === 'sog' || ext === 'zip' || /\.sog(\.zip)?$/.test(lowerName)) {
        return 'sog'
      }
    }
    // Spark RAD chunked format ("RAD\0" or "RADS")
    if (bytes[0] === 0x52 && bytes[1] === 0x41 && bytes[2] === 0x44) {
      return 'rad'
    }
  }

  // Handle browsers/OSes that append .bin/.dat/.txt when saving binary splat files
  const stripped = lowerName.replace(/\.(bin|dat|txt|gz)$/, '')
  const strippedExt = getFileExtension(stripped)
  return SPLAT_EXT_MAP[ext] ?? SPLAT_EXT_MAP[strippedExt] ?? null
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

  // 1. Check if the user dropped an existing 3D Gaussian Splat or .glb file.
  for (const file of files) {
    const head = await readHeadBytes(file, 32)
    if (isGlbBytes(head) || isGlbFileName(file.name)) {
      return {
        kind: 'glb',
        glbFile: file,
        photoFiles: [],
        livePhotoPaired: false,
      }
    }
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

  // 2. Live Photo pair (.heic/.jpg/.png/.webp + .mov/.mp4)
  if (videos.length > 0 && photos.length > 0) {
    const videoFile = videos[0]
    const stillFile = heics[0] ?? photos[0]
    const pairedByName =
      stripExtension(videoFile.name).toLowerCase() ===
      stripExtension(stillFile.name).toLowerCase()
    const depthLabel = heicInfo?.hasDepthAux
      ? ' Embedded Apple depth metadata detected in the HEIC.'
      : ''
    return {
      kind: 'live-photo',
      videoFile,
      heicFile: heics[0],
      stillFile,
      heicInfo,
      photoFiles: photos,
      livePhotoPaired: pairedByName,
      notice: `Live Photo pair detected (${stillFile.name} + ${videoFile.name}).${depthLabel} Full-res still anchors the primary view; motion frames add 3D parallax & behind-subject fill.`,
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
      'Unsupported file. Drop a short video (.mp4 / .mov / .webm), an Apple Live Photo pair (.heic + .mov), multiple photos, a 3DGS file (.ply / .spz / .sog / .splat), or a saved .glb model.',
  }
}

const THUMB_W = 24
const THUMB_H = 18

/**
 * Extract a compact 24×18 grayscale signature from an RGBA buffer so we can
 * score visual parallax / motion displacement between candidate keyframes
 * with ~432 bytes per frame.
 */
export function computeThumbLuma(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Uint8Array {
  const out = new Uint8Array(THUMB_W * THUMB_H)
  if (width <= 0 || height <= 0) return out
  for (let ty = 0; ty < THUMB_H; ty++) {
    const sy = Math.min(height - 1, Math.floor(((ty + 0.5) * height) / THUMB_H))
    const rowOff = sy * width
    for (let tx = 0; tx < THUMB_W; tx++) {
      const sx = Math.min(width - 1, Math.floor(((tx + 0.5) * width) / THUMB_W))
      const o = (rowOff + sx) * 4
      out[ty * THUMB_W + tx] = Math.round(
        0.299 * rgba[o]! + 0.587 * rgba[o + 1]! + 0.114 * rgba[o + 2]!,
      )
    }
  }
  return out
}

/** Normalized L1 visual difference in [0, 1] between two 24×18 luma thumbs. */
export function thumbLumaDistance(a?: Uint8Array, b?: Uint8Array): number {
  if (!a || !b || a.length === 0 || a.length !== b.length) return 0
  let sum = 0
  for (let i = 0; i < a.length; i++) {
    sum += Math.abs(a[i]! - b[i]!)
  }
  return sum / (a.length * 255)
}

/**
 * Pick the best Hero keyframe index:
 * 1. Explicit `isHero` still photo if present (e.g. Live Photo HEIC/JPEG).
 * 2. For video clips (incl. iOS "Save as Video" Live Photos), pick the sharpest
 *    frame inside the central 30%–70% temporal window where the shutter moment
 *    lives, avoiding shaky raise/lower motion at the clip boundaries.
 * 3. For photo bursts or short (<3) lists, pick the sharpest frame overall.
 */
export function selectHeroKeyframeIndex(
  keyframes: readonly Pick<ExtractedKeyframe, 'sharpness' | 'isHero' | 'timestampSec'>[],
  options?: { isVideoClip?: boolean },
): number {
  const n = keyframes.length
  if (n <= 1) return 0

  const explicitIdx = keyframes.findIndex((f) => f.isHero)
  if (explicitIdx >= 0) return explicitIdx

  const pickSharpestInRange = (start: number, end: number): number => {
    let best = start
    let bestScore = -Infinity
    for (let i = start; i <= end; i++) {
      const s = keyframes[i]?.sharpness ?? 0
      if (s > bestScore) {
        bestScore = s
        best = i
      }
    }
    return best
  }

  if (options?.isVideoClip && n >= 3) {
    const start = Math.floor(n * 0.3)
    const end = Math.max(start, Math.min(n - 1, Math.ceil(n * 0.7) - 1))
    const centralIdx = pickSharpestInRange(start, end)
    if ((keyframes[centralIdx]?.sharpness ?? 0) > 0) return centralIdx
  }

  return pickSharpestInRange(0, n - 1)
}

/**
 * Select up to `maxViews` indices with the Hero frame ALWAYS at position 0,
 * rejecting severely motion-blurred frames and greedily maximizing parallax
 * diversity + temporal spread + sharpness for secondary views.
 *
 * Photo bursts (`isVideoClip: false`) treat file order as arbitrary — selection
 * weights visual thumb diversity much higher than index distance so a
 * multi-angle playground / room set covers the full available orbit rather
 * than near-duplicate neighbouring files.
 */
export function selectViewsWithHeroAndParallax(
  keyframes: readonly Pick<
    ExtractedKeyframe,
    'sharpness' | 'isHero' | 'timestampSec' | 'thumbLuma'
  >[],
  maxViews: number,
  options?: { isVideoClip?: boolean },
): number[] {
  const n = keyframes.length
  const target = Math.max(1, Math.min(n, Math.floor(maxViews)))
  if (n === 0 || target <= 0) return []

  const heroIdx = selectHeroKeyframeIndex(keyframes, options)
  if (target === 1 || n === 1) return [heroIdx]

  if (n <= target) {
    const rest = Array.from({ length: n }, (_, i) => i).filter((i) => i !== heroIdx)
    return [heroIdx, ...rest]
  }

  const isPhotoBurst = !options?.isVideoClip

  // Compute median sharpness among non-hero frames to filter blurry outlier ends
  const nonHeroIndices = Array.from({ length: n }, (_, i) => i).filter(
    (i) => i !== heroIdx,
  )
  const sharpVals = nonHeroIndices
    .map((i) => keyframes[i]!.sharpness)
    .sort((a, b) => a - b)
  const medianSharp = sharpVals[Math.floor(sharpVals.length / 2)] ?? 0
  const maxSharp = Math.max(1e-3, sharpVals[sharpVals.length - 1] ?? 1)
  const blurFloor = medianSharp * (isPhotoBurst ? 0.35 : 0.45)

  const crispCandidates = nonHeroIndices.filter(
    (i) => keyframes[i]!.sharpness >= blurFloor,
  )
  const pool =
    crispCandidates.length >= target - 1 ? crispCandidates : nonHeroIndices

  const selected: number[] = [heroIdx]
  const chosenSet = new Set<number>([heroIdx])
  const hasThumbs = keyframes.every(
    (f) => f.thumbLuma && f.thumbLuma.length === THUMB_W * THUMB_H,
  )

  while (selected.length < target) {
    let bestIdx = -1
    let bestScore = -Infinity

    for (const cand of pool) {
      if (chosenSet.has(cand)) continue

      // Minimum temporal/index separation from all already-selected views
      let minIdxDist = Infinity
      let minVisualDist = Infinity
      for (const sIdx of selected) {
        minIdxDist = Math.min(minIdxDist, Math.abs(cand - sIdx) / Math.max(1, n - 1))
        if (hasThumbs) {
          minVisualDist = Math.min(
            minVisualDist,
            thumbLumaDistance(keyframes[cand]!.thumbLuma, keyframes[sIdx]!.thumbLuma),
          )
        }
      }

      const sharpNorm = Math.max(0, Math.min(1, keyframes[cand]!.sharpness / maxSharp))
      // Penalize near-identical static frames when visual thumbs exist
      const parallaxTerm = hasThumbs
        ? Math.min(1, minVisualDist / (isPhotoBurst ? 0.11 : 0.14))
        : minIdxDist
      // Photo bursts: maximize visual coverage; video clips: also honour timeline gaps
      const score = isPhotoBurst
        ? 0.72 * parallaxTerm + 0.1 * minIdxDist + 0.18 * sharpNorm
        : 0.48 * parallaxTerm + 0.34 * minIdxDist + 0.18 * sharpNorm

      if (score > bestScore) {
        bestScore = score
        bestIdx = cand
      }
    }

    if (bestIdx < 0) break
    selected.push(bestIdx)
    chosenSet.add(bestIdx)
  }

  // Keep Hero at slot 0; order secondary views chronologically for video
  // trajectories. Photo bursts keep greedy coverage order — DA3 pose yaw
  // reorders them later for a smooth walk-around fusion path.
  if (isPhotoBurst) {
    return selected
  }
  const secondary = selected.slice(1).sort((a, b) => a - b)
  return [heroIdx, ...secondary]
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

export interface SinglePassBinPlan {
  binIndex: number
  timestamps: number[]
}

/**
 * Plan strictly monotonic forward timestamps grouped into `targetFrames`
 * temporal bins, avoiding the very end of the file where iOS HEVC/MOV decoders
 * often stall on seek.
 */
export function planSinglePassBins(
  durationSec: number,
  targetFrames: number,
  candidatesPerBin = 2,
): SinglePassBinPlan[] {
  const duration = Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 3.0
  const bins = Math.max(1, Math.min(32, Math.floor(targetFrames)))
  const perBin = Math.max(1, Math.min(3, Math.floor(candidatesPerBin)))

  const startPad = Math.min(0.08, duration * 0.03)
  const endPad = Math.min(0.14, duration * 0.05)
  const maxUsable = Math.max(startPad, duration - endPad)
  const span = Math.max(0.04, maxUsable - startPad)

  // Avoid sub-frame seek deltas (< 35ms) that iOS Safari silently drops.
  const minStep = 0.035
  const effectivePerBin = span / (bins * perBin) < minStep ? 1 : perBin

  const plans: SinglePassBinPlan[] = []
  let prevTs = -1

  for (let b = 0; b < bins; b++) {
    const binStart = startPad + (span * b) / bins
    const binEnd = startPad + (span * (b + 1)) / bins
    const tsList: number[] = []
    for (let c = 0; c < effectivePerBin; c++) {
      const frac =
        effectivePerBin === 1 ? 0.5 : (c + 0.5) / effectivePerBin
      let t = binStart + (binEnd - binStart) * frac
      if (bins === 1 && effectivePerBin === 1) t = startPad + span * 0.25
      t = Math.min(maxUsable, Math.max(startPad, t))
      if (prevTs >= 0 && t - prevTs < minStep) {
        if (tsList.length > 0) continue
        t = Math.min(maxUsable, prevTs + minStep)
      }
      if (prevTs >= 0 && t <= prevTs + 0.005) continue
      tsList.push(Number(t.toFixed(4)))
      prevTs = t
    }
    if (tsList.length > 0) {
      plans.push({ binIndex: b, timestamps: tsList })
    }
  }

  return plans
}

class SeekTimeoutError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'SeekTimeoutError'
  }
}

type VideoWithFrameCallback = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: () => void) => number
  cancelVideoFrameCallback?: (id: number) => void
}

function waitForMetadata(
  video: HTMLVideoElement,
  signal?: AbortSignal,
  timeoutMs = 20_000,
): Promise<void> {
  if (video.readyState >= 1 && video.videoWidth > 0) {
    return Promise.resolve()
  }
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'))
      return
    }
    const timer = window.setTimeout(() => {
      cleanup()
      reject(new Error('Timed out reading video metadata.'))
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
      video.removeEventListener('loadedmetadata', onOk)
      video.removeEventListener('loadeddata', onOk)
      video.removeEventListener('error', onErr)
      signal?.removeEventListener('abort', onAbort)
    }

    video.addEventListener('loadedmetadata', onOk, { once: true })
    video.addEventListener('loadeddata', onOk, { once: true })
    video.addEventListener('error', onErr, { once: true })
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

/**
 * Wake AVFoundation on iOS Safari so `readyState` reaches `HAVE_CURRENT_DATA`
 * before any `currentTime` seek is issued (otherwise iOS WebKit silently drops
 * seeks made while paused at `HAVE_METADATA`).
 */
async function primeVideoDecoder(
  video: HTMLVideoElement,
  signal?: AbortSignal,
): Promise<void> {
  if (video.readyState >= 2) return

  let cleanupListeners = () => {}
  const readyPromise = new Promise<void>((resolve) => {
    let settled = false
    const done = () => {
      if (settled) return
      settled = true
      cleanupListeners()
      resolve()
    }
    const timer = window.setTimeout(done, 1_500)
    const onAbort = () => done()
    cleanupListeners = () => {
      window.clearTimeout(timer)
      video.removeEventListener('loadeddata', done)
      video.removeEventListener('canplay', done)
      video.removeEventListener('playing', done)
      signal?.removeEventListener('abort', onAbort)
    }
    video.addEventListener('loadeddata', done, { once: true })
    video.addEventListener('canplay', done, { once: true })
    video.addEventListener('playing', done, { once: true })
    signal?.addEventListener('abort', onAbort, { once: true })
  })

  try {
    await video.play()
  } catch {
    cleanupListeners()
    return
  }
  await readyPromise
  try {
    video.pause()
  } catch {
    /* ignore */
  }
}

/**
 * Wait until the browser has actually decoded & uploaded the seeked frame
 * pixels (on iOS Safari with blob: URLs, `seeked` can fire ~60-90ms before the
 * frame texture is available to `ctx.drawImage`).
 */
function waitForDecodedFrame(
  video: HTMLVideoElement,
  isIOS: boolean,
  signal?: AbortSignal,
): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve()
      return
    }
    let settled = false
    let rvfcId: number | null = null
    const v = video as VideoWithFrameCallback

    const done = () => {
      if (settled) return
      settled = true
      window.clearTimeout(timer)
      if (rvfcId !== null && typeof v.cancelVideoFrameCallback === 'function') {
        try {
          v.cancelVideoFrameCallback(rvfcId)
        } catch {
          /* ignore */
        }
      }
      resolve()
    }

    // Cap wait tightly because paused videos may not invoke rVFC on every browser.
    const delayMs = isIOS ? 95 : 40
    const timer = window.setTimeout(done, delayMs)

    if (typeof v.requestVideoFrameCallback === 'function') {
      try {
        rvfcId = v.requestVideoFrameCallback(() => {
          if (isIOS) {
            window.setTimeout(done, 16)
          } else {
            done()
          }
        })
      } catch {
        /* fallback to timer */
      }
    } else if (!isIOS) {
      requestAnimationFrame(() => done())
    }
  })
}

function seekVideoTo(
  video: HTMLVideoElement,
  targetTime: number,
  signal?: AbortSignal,
  timeoutMs = 5_000,
): Promise<void> {
  if (video.readyState >= 2 && Math.abs(video.currentTime - targetTime) < 0.02) {
    return Promise.resolve()
  }
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'))
      return
    }

    let settled = false
    const finishOk = () => {
      if (settled) return
      settled = true
      cleanup()
      resolve()
    }
    const finishErr = (err: Error) => {
      if (settled) return
      settled = true
      cleanup()
      reject(err)
    }

    const timer = window.setTimeout(() => {
      if (!video.seeking && video.readyState >= 2) {
        finishOk()
      } else {
        finishErr(new SeekTimeoutError('Timed out waiting for video seeked.'))
      }
    }, timeoutMs)

    const poll = window.setInterval(() => {
      if (
        !video.seeking &&
        video.readyState >= 2 &&
        Math.abs(video.currentTime - targetTime) < 0.08
      ) {
        finishOk()
      }
    }, 120)

    const onSeeked = () => finishOk()
    const onTimeUpdate = () => {
      if (
        !video.seeking &&
        video.readyState >= 2 &&
        Math.abs(video.currentTime - targetTime) < 0.06
      ) {
        finishOk()
      }
    }
    const onErr = () =>
      finishErr(new Error('Could not decode this video in the browser.'))
    const onAbort = () => finishErr(new DOMException('Aborted', 'AbortError'))

    const cleanup = () => {
      window.clearTimeout(timer)
      window.clearInterval(poll)
      video.removeEventListener('seeked', onSeeked)
      video.removeEventListener('timeupdate', onTimeUpdate)
      video.removeEventListener('error', onErr)
      signal?.removeEventListener('abort', onAbort)
    }

    video.addEventListener('seeked', onSeeked, { once: true })
    video.addEventListener('timeupdate', onTimeUpdate)
    video.addEventListener('error', onErr, { once: true })
    signal?.addEventListener('abort', onAbort, { once: true })

    try {
      video.currentTime = targetTime
    } catch (err) {
      finishErr(
        err instanceof Error ? err : new Error('Video seek failed.'),
      )
    }
  })
}

/**
 * Fallback for iOS Safari / VFR HEVC `.MOV` clips where `video.currentTime`
 * seeking stalls: plays the muted video inline at up to 2× speed and captures
 * frames as playback crosses each target timestamp.
 */
async function extractByMutedPlayback(
  video: HTMLVideoElement,
  targetTimestamps: number[],
  duration: number,
  workCanvas: HTMLCanvasElement,
  workCtx: CanvasRenderingContext2D,
  scoreCanvas: HTMLCanvasElement,
  scoreCtx: CanvasRenderingContext2D,
  jpegQuality: number,
  signal?: AbortSignal,
  onProgress?: (p: IngestProgress) => void,
): Promise<ExtractedKeyframe[]> {
  const keyframes: ExtractedKeyframe[] = []
  let nextIdx = 0
  let encoding = false

  video.pause()
  try {
    video.currentTime = 0
  } catch {
    /* ignore */
  }
  video.playbackRate = duration > 5 ? 2.0 : 1.25

  onProgress?.({
    stage: 'extract',
    progress: 14,
    label: 'Capturing frames via inline playback (iOS compatibility mode)…',
  })

  await video.play()

  return new Promise<ExtractedKeyframe[]>((resolve, reject) => {
    let settled = false
    let rafId = 0
    const maxWallMs = Math.max(15_000, Math.min(45_000, (duration / video.playbackRate) * 2500 + 8000))

    const done = (err?: Error) => {
      if (settled) return
      settled = true
      window.clearTimeout(wallTimer)
      cancelAnimationFrame(rafId)
      video.removeEventListener('ended', onEnded)
      video.removeEventListener('error', onErr)
      signal?.removeEventListener('abort', onAbort)
      try {
        video.pause()
      } catch {
        /* ignore */
      }
      if (err) {
        disposeKeyframes(keyframes)
        reject(err)
      } else {
        resolve(keyframes)
      }
    }

    const captureCurrentFrame = async (ts: number, frameIdx: number) => {
      encoding = true
      try {
        workCtx.drawImage(video, 0, 0, workCanvas.width, workCanvas.height)
        scoreCtx.drawImage(video, 0, 0, scoreCanvas.width, scoreCanvas.height)
        const imgData = scoreCtx.getImageData(
          0,
          0,
          scoreCanvas.width,
          scoreCanvas.height,
        )
        const sharpness = computeFrameSharpness(
          imgData.data,
          scoreCanvas.width,
          scoreCanvas.height,
        )
        const thumbLuma = computeThumbLuma(
          imgData.data,
          scoreCanvas.width,
          scoreCanvas.height,
        )
        const blob = await canvasToJpeg(workCanvas, jpegQuality)
        if (settled || signal?.aborted) return
        keyframes.push({
          index: frameIdx,
          timestampSec: ts,
          sharpness,
          width: workCanvas.width,
          height: workCanvas.height,
          blob,
          previewUrl: URL.createObjectURL(blob),
          fileName: `frame_${String(frameIdx + 1).padStart(3, '0')}.jpg`,
          thumbLuma,
        })
        const pct =
          16 + Math.round((keyframes.length / targetTimestamps.length) * 80)
        onProgress?.({
          stage: 'extract',
          progress: Math.min(96, pct),
          label: `Capturing keyframes (${keyframes.length}/${targetTimestamps.length})…`,
        })
      } finally {
        encoding = false
      }
    }

    const step = () => {
      if (settled) return
      if (signal?.aborted) {
        done(new DOMException('Aborted', 'AbortError'))
        return
      }
      if (nextIdx >= targetTimestamps.length) {
        if (!encoding) done()
        else rafId = requestAnimationFrame(step)
        return
      }
      if (
        !encoding &&
        video.readyState >= 2 &&
        video.currentTime >= targetTimestamps[nextIdx] - 0.04
      ) {
        const idx = nextIdx
        const ts = video.currentTime
        nextIdx++
        void captureCurrentFrame(ts, idx).then(() => {
          if (!settled && nextIdx >= targetTimestamps.length) done()
        })
      }
      rafId = requestAnimationFrame(step)
    }

    const onEnded = () => {
      if (!encoding && keyframes.length > 0) {
        done()
      } else {
        window.setTimeout(() => {
          if (keyframes.length > 0) done()
          else done(new Error('Could not capture frames during video playback.'))
        }, 300)
      }
    }
    const onErr = () => done(new Error('Video playback failed while capturing frames.'))
    const onAbort = () => done(new DOMException('Aborted', 'AbortError'))
    const wallTimer = window.setTimeout(() => {
      if (keyframes.length > 0) done()
      else done(new Error('Timed out capturing video frames.'))
    }, maxWallMs)

    video.addEventListener('ended', onEnded, { once: true })
    video.addEventListener('error', onErr, { once: true })
    signal?.addEventListener('abort', onAbort, { once: true })
    rafId = requestAnimationFrame(step)
  })
}

/**
 * Extract sharp, temporally spaced JPEG keyframes from a browser-playable
 * video file (.mp4 / .mov / .webm) in a single monotonic forward pass, with
 * iOS Safari blob-URL compatibility (`preload="metadata"`, DOM attachment,
 * AVFoundation decoder priming, and automatic muted-playback fallback).
 */
export async function extractVideoKeyframes(
  file: File,
  options?: {
    targetFrames?: number
    maxEdge?: number
    jpegQuality?: number
    isIOS?: boolean
    signal?: AbortSignal
    onProgress?: (p: IngestProgress) => void
  },
): Promise<{ keyframes: ExtractedKeyframe[]; durationSec: number }> {
  const targetFrames = Math.max(2, Math.min(32, options?.targetFrames ?? 14))
  const maxEdge = options?.maxEdge ?? 1280
  const jpegQuality = options?.jpegQuality ?? 0.92
  const isIOS =
    options?.isIOS ??
    (typeof navigator !== 'undefined' &&
      /iPhone|iPad|iPod/i.test(navigator.userAgent))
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
  video.defaultMuted = true
  video.playsInline = true
  // Critical for iOS Safari blob: URLs — preload="auto" prevents byte-range frame loading!
  // Also omit crossOrigin on blob: URLs to avoid WebKit AVFoundation seek stalls.
  video.preload = 'metadata'
  video.setAttribute('muted', '')
  video.setAttribute('playsinline', '')
  video.setAttribute('webkit-playsinline', '')
  video.style.position = 'fixed'
  video.style.left = '0'
  video.style.top = '0'
  video.style.width = '2px'
  video.style.height = '2px'
  video.style.opacity = '0.001'
  video.style.pointerEvents = 'none'
  video.style.zIndex = '-1'
  document.body.appendChild(video)
  video.src = videoUrl
  video.load()

  const workCanvas = document.createElement('canvas')
  const scoreCanvas = document.createElement('canvas')

  try {
    await waitForMetadata(video, signal, 20_000)
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

    onProgress?.({
      stage: 'inspect',
      progress: 7,
      label: 'Initializing video decoder…',
    })
    await primeVideoDecoder(video, signal)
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

    // Single monotonic forward pass: on iOS sample 1 candidate/bin for longer clips
    // (2 for short Live Photo clips) so AVFoundation never stalls on backward seeks.
    const candidatesPerBin = isIOS && duration > 6 ? 1 : 2
    const binPlans = planSinglePassBins(duration, targetFrames, candidatesPerBin)
    const totalCandidates = binPlans.reduce((n, b) => n + b.timestamps.length, 0)

    const keyframes: ExtractedKeyframe[] = []
    let processedCandidates = 0
    let fallbackToPlayback = false

    for (let bIdx = 0; bIdx < binPlans.length; bIdx++) {
      const bin = binPlans[bIdx]
      let bestFrame: {
        timestampSec: number
        sharpness: number
        blob: Blob
        thumbLuma: Uint8Array
      } | null = null

      for (let cIdx = 0; cIdx < bin.timestamps.length; cIdx++) {
        if (signal?.aborted) {
          disposeKeyframes(keyframes)
          throw new DOMException('Aborted', 'AbortError')
        }
        const ts = bin.timestamps[cIdx]
        try {
          const timeoutMs =
            bIdx === 0 && cIdx === 0 ? 4_000 : isIOS ? 6_000 : 8_000
          await seekVideoTo(video, ts, signal, timeoutMs)
        } catch (err) {
          if (err instanceof SeekTimeoutError) {
            if (keyframes.length === 0 && !bestFrame) {
              fallbackToPlayback = true
              break
            }
            // Skip a single stalled GOP timestamp and continue with remaining bins
            processedCandidates++
            continue
          }
          disposeKeyframes(keyframes)
          throw err
        }

        await waitForDecodedFrame(video, isIOS, signal)
        if (signal?.aborted) {
          disposeKeyframes(keyframes)
          throw new DOMException('Aborted', 'AbortError')
        }

        scoreCtx.drawImage(video, 0, 0, scoreSize.width, scoreSize.height)
        const imgData = scoreCtx.getImageData(
          0,
          0,
          scoreSize.width,
          scoreSize.height,
        )
        const sharpness = computeFrameSharpness(
          imgData.data,
          scoreSize.width,
          scoreSize.height,
        )

        if (!bestFrame || sharpness >= bestFrame.sharpness) {
          workCtx.drawImage(video, 0, 0, width, height)
          const blob = await canvasToJpeg(workCanvas, jpegQuality)
          const thumbLuma = computeThumbLuma(
            imgData.data,
            scoreSize.width,
            scoreSize.height,
          )
          bestFrame = { timestampSec: ts, sharpness, blob, thumbLuma }
        }

        processedCandidates++
        const pct =
          10 + Math.round((processedCandidates / Math.max(1, totalCandidates)) * 86)
        onProgress?.({
          stage: 'extract',
          progress: Math.min(96, pct),
          label: `Extracting sharp keyframes (${keyframes.length + 1}/${binPlans.length})…`,
        })
      }

      if (fallbackToPlayback) break

      if (bestFrame) {
        const frameNum = keyframes.length
        keyframes.push({
          index: frameNum,
          timestampSec: bestFrame.timestampSec,
          sharpness: bestFrame.sharpness,
          width,
          height,
          blob: bestFrame.blob,
          previewUrl: URL.createObjectURL(bestFrame.blob),
          fileName: `frame_${String(frameNum + 1).padStart(3, '0')}.jpg`,
          thumbLuma: bestFrame.thumbLuma,
        })
      }
    }

    if (fallbackToPlayback) {
      disposeKeyframes(keyframes)
      const playbackTargets = planSinglePassBins(duration, targetFrames, 1).map(
        (b) => b.timestamps[0],
      )
      const captured = await extractByMutedPlayback(
        video,
        playbackTargets,
        duration,
        workCanvas,
        workCtx,
        scoreCanvas,
        scoreCtx,
        jpegQuality,
        signal,
        onProgress,
      )
      if (captured.length === 0) {
        throw new Error(
          'Could not extract frames from this video on this device. Try trimming it or exporting as standard H.264 MP4.',
        )
      }
      onProgress?.({
        stage: 'done',
        progress: 100,
        label: `Extracted ${captured.length} keyframes from ${duration.toFixed(1)}s clip.`,
      })
      return { keyframes: captured, durationSec: duration }
    }

    if (keyframes.length === 0) {
      throw new Error(
        'Could not decode any keyframes from this video. Try a standard H.264/HEVC MP4 or MOV clip.',
      )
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
    video.remove()
    URL.revokeObjectURL(videoUrl)
    releaseCanvas(workCanvas)
    releaseCanvas(scoreCanvas)
  }
}

/**
 * Decode a Live Photo companion still (`.heic` / `.jpg` / `.png` / `.webp`) at
 * full display resolution without double-JPEG loss so it anchors View 0's
 * textured Hero Surface with original photo clarity. Returns `null` if the
 * browser cannot decode HEIC (non-Safari desktop) so the caller falls back
 * seamlessly to the sharpest central `.MOV` frame.
 */
export async function extractHeroStillKeyframe(
  file: File,
  options?: {
    maxEdge?: number
    signal?: AbortSignal
  },
): Promise<{
  keyframe: ExtractedKeyframe
  heroCanvas: HTMLCanvasElement
} | null> {
  const maxEdge = options?.maxEdge ?? 2048
  const signal = options?.signal
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  let bitmap: ImageBitmap
  try {
    bitmap = await createImageBitmap(file, {
      imageOrientation: 'from-image',
    })
  } catch {
    // Non-Safari browsers cannot decode HEIC directly; caller falls back to MOV.
    return null
  }

  const { width, height } = fitEdge(bitmap.width, bitmap.height, maxEdge)
  const heroCanvas = document.createElement('canvas')
  heroCanvas.width = width
  heroCanvas.height = height
  const scoreCanvas = document.createElement('canvas')

  try {
    const ctx = heroCanvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) {
      releaseCanvas(heroCanvas)
      throw new Error('2D canvas unavailable for Hero photo.')
    }
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(bitmap, 0, 0, width, height)

    const scoreSize = fitEdge(width, height, 160)
    scoreCanvas.width = scoreSize.width
    scoreCanvas.height = scoreSize.height
    const sCtx = scoreCanvas.getContext('2d', { willReadFrequently: true })
    let sharpness = 1
    let thumbLuma: Uint8Array | undefined
    if (sCtx) {
      sCtx.drawImage(heroCanvas, 0, 0, scoreSize.width, scoreSize.height)
      const sData = sCtx.getImageData(0, 0, scoreSize.width, scoreSize.height)
      sharpness = computeFrameSharpness(
        sData.data,
        scoreSize.width,
        scoreSize.height,
      )
      thumbLuma = computeThumbLuma(
        sData.data,
        scoreSize.width,
        scoreSize.height,
      )
    }

    // Create a crisp review thumbnail blob without re-encoding the lossless heroCanvas
    const thumbSize = fitEdge(width, height, 1024)
    const previewCanvas = document.createElement('canvas')
    previewCanvas.width = thumbSize.width
    previewCanvas.height = thumbSize.height
    let blob: Blob
    try {
      const pCtx = previewCanvas.getContext('2d')
      if (!pCtx) throw new Error('Preview canvas unavailable.')
      pCtx.imageSmoothingEnabled = true
      pCtx.imageSmoothingQuality = 'high'
      pCtx.drawImage(heroCanvas, 0, 0, thumbSize.width, thumbSize.height)
      blob = await canvasToJpeg(previewCanvas, 0.94)
    } finally {
      releaseCanvas(previewCanvas)
    }

    if (signal?.aborted) {
      releaseCanvas(heroCanvas)
      throw new DOMException('Aborted', 'AbortError')
    }

    const previewUrl = URL.createObjectURL(blob)
    const keyframe: ExtractedKeyframe = {
      index: 0,
      timestampSec: 0,
      sharpness,
      width,
      height,
      blob,
      previewUrl,
      fileName: `hero_${stripExtension(file.name) || 'still'}.jpg`,
      isHero: true,
      thumbLuma,
    }
    return { keyframe, heroCanvas }
  } catch (err) {
    releaseCanvas(heroCanvas)
    throw err
  } finally {
    bitmap.close()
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
  const maxEdge = options?.maxEdge ?? 1280
  const jpegQuality = options?.jpegQuality ?? 0.92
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
        ctx.imageSmoothingEnabled = true
        ctx.imageSmoothingQuality = 'high'
        ctx.drawImage(bitmap, 0, 0, width, height)
        const imgData = ctx.getImageData(0, 0, width, height)
        const sharpness = computeFrameSharpness(imgData.data, width, height)
        const thumbLuma = computeThumbLuma(imgData.data, width, height)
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
          thumbLuma,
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
