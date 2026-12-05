/**
 * Photo → 3D multi-view / video ingest.
 *
 * TripoSR geometry still comes from a single Hero frame. Extra photos or video
 * keyframes are kept as auxiliary views so meshPostProcess can project real
 * colours onto back / left / right charts instead of harmonic fill alone.
 */

import { releaseCanvas } from './memory'
import { isGlbFileName } from './glbLoad'
import {
  classifyUploadBatch,
  disposeKeyframes,
  extractImageKeyframes,
  extractVideoKeyframes,
  selectViewsWithHeroAndParallax,
  type ExtractedKeyframe,
  type IngestProgress,
} from '../space/videoIngest'

export type Photo3dUploadKind = 'glb' | 'video' | 'photos' | 'unsupported'

export interface Photo3dUploadSummary {
  kind: Photo3dUploadKind
  glbFile?: File
  videoFile?: File
  photoFiles: File[]
  notice?: string
}

export interface Photo3dViewSet {
  /** Hero still used for TripoSR geometry + front texture */
  heroCanvas: HTMLCanvasElement
  heroFileName: string
  /** Up to 3 auxiliary canvases (back / left / right candidates) */
  auxCanvases: HTMLCanvasElement[]
  viewCount: number
  sourceKind: 'video' | 'photos' | 'single'
  notice?: string
}

export type MultiViewProgress = {
  stage: 'inspect' | 'extract' | 'select' | 'done'
  progress: number
  label: string
}

const IMAGE_EXTS = new Set([
  'jpg',
  'jpeg',
  'png',
  'webp',
  'avif',
  'heic',
  'heif',
])
const VIDEO_EXTS = new Set(['mp4', 'mov', 'webm', 'm4v', 'mkv', 'ogv'])

function getExt(name: string): string {
  const clean = name.split('?')[0].split('#')[0]
  const dot = clean.lastIndexOf('.')
  if (dot < 0 || dot === clean.length - 1) return ''
  return clean.slice(dot + 1).toLowerCase()
}

/** Max auxiliary side views baked into the GLB (back / left / right). */
export const PHOTO3D_MAX_AUX_VIEWS = 3

/** Total keyframes to sample from a video before selecting Hero + aux. */
export const PHOTO3D_VIDEO_FRAME_BUDGET = 8

export async function classifyPhoto3dUpload(
  files: File[],
): Promise<Photo3dUploadSummary> {
  if (files.length === 0) {
    return { kind: 'unsupported', photoFiles: [] }
  }

  // Prefer the Space classifier so Live Photo pairs / GLB / HEIC behave the same.
  const batch = await classifyUploadBatch(files)
  if (batch.kind === 'glb' && batch.glbFile) {
    return { kind: 'glb', glbFile: batch.glbFile, photoFiles: [] }
  }
  if (batch.kind === 'splat') {
    return {
      kind: 'unsupported',
      photoFiles: [],
      notice:
        '3DGS splat files belong in the Video / Live Photo → 3D Space tab. For a solid .glb model, drop photos or a short orbit video here.',
    }
  }
  if (batch.kind === 'video' && batch.videoFile) {
    return {
      kind: 'video',
      videoFile: batch.videoFile,
      photoFiles: batch.photoFiles,
      notice: batch.notice,
    }
  }
  if (batch.kind === 'live-photo' && batch.videoFile) {
    return {
      kind: 'video',
      videoFile: batch.videoFile,
      photoFiles: batch.stillFile ? [batch.stillFile] : batch.photoFiles,
      notice:
        batch.notice ??
        'Live Photo detected — using the still as Hero and orbit frames for back/side colour.',
    }
  }
  if (
    (batch.kind === 'photos' || batch.kind === 'live-photo') &&
    batch.photoFiles.length > 0
  ) {
    return {
      kind: 'photos',
      photoFiles: batch.photoFiles,
      notice: batch.notice,
    }
  }

  // Fallback for plain image/video drops the Space classifier may miss.
  const photos: File[] = []
  let video: File | undefined
  let glb: File | undefined
  for (const file of files) {
    if (isGlbFileName(file.name) || file.type === 'model/gltf-binary') {
      glb = file
      break
    }
    const ext = getExt(file.name)
    if (file.type.startsWith('video/') || VIDEO_EXTS.has(ext)) {
      video = video ?? file
    } else if (file.type.startsWith('image/') || IMAGE_EXTS.has(ext)) {
      photos.push(file)
    }
  }
  if (glb) return { kind: 'glb', glbFile: glb, photoFiles: [] }
  if (video) return { kind: 'video', videoFile: video, photoFiles: photos }
  if (photos.length > 0) return { kind: 'photos', photoFiles: photos }
  return {
    kind: 'unsupported',
    photoFiles: [],
    notice: 'Please drop JPEG / PNG / WebP photos, a short orbit video, or a .glb.',
  }
}

async function keyframeToCanvas(frame: ExtractedKeyframe): Promise<HTMLCanvasElement> {
  const bitmap = await createImageBitmap(frame.blob)
  try {
    const canvas = document.createElement('canvas')
    canvas.width = bitmap.width
    canvas.height = bitmap.height
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('2D canvas unavailable for multi-view prep.')
    ctx.drawImage(bitmap, 0, 0)
    return canvas
  } finally {
    bitmap.close()
  }
}

function releaseViewCanvases(canvases: HTMLCanvasElement[]): void {
  for (const c of canvases) releaseCanvas(c)
}

/**
 * Build a Hero canvas (+ optional aux canvases) from a photo burst or orbit video.
 * Geometry uses Hero only; aux views improve back/side GLB texture quality.
 */
export async function ingestPhoto3dViews(
  files: File[],
  options?: {
    maxEdge?: number
    isIOS?: boolean
    signal?: AbortSignal
    onProgress?: (p: MultiViewProgress) => void
  },
): Promise<Photo3dViewSet> {
  const signal = options?.signal
  const maxEdge = options?.maxEdge ?? 1600
  const onProgress = options?.onProgress

  onProgress?.({
    stage: 'inspect',
    progress: 2,
    label: 'Inspecting upload…',
  })

  const summary = await classifyPhoto3dUpload(files)
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  if (summary.kind === 'glb') {
    throw new Error('GLB files should be opened via the saved .glb path.')
  }
  if (summary.kind === 'unsupported') {
    throw new Error(
      summary.notice ??
        'Unsupported upload. Drop photos, a short orbit video, or a .glb.',
    )
  }

  let keyframes: ExtractedKeyframe[] = []
  let isVideoClip = false
  let sourceKind: Photo3dViewSet['sourceKind'] = 'single'
  let notice = summary.notice

  try {
    if (summary.kind === 'video' && summary.videoFile) {
      isVideoClip = true
      sourceKind = 'video'
      onProgress?.({
        stage: 'extract',
        progress: 8,
        label: 'Sampling sharp frames from video…',
      })
      const extracted = await extractVideoKeyframes(summary.videoFile, {
        targetFrames: PHOTO3D_VIDEO_FRAME_BUDGET,
        maxEdge,
        isIOS: options?.isIOS,
        signal,
        onProgress: (p: IngestProgress) => {
          onProgress?.({
            stage: p.stage === 'done' ? 'extract' : p.stage,
            progress: Math.min(70, 8 + Math.round(p.progress * 0.6)),
            label: p.label,
          })
        },
      })
      keyframes = extracted.keyframes

      // Prefer a high-res still as Hero when the user also dropped a Live Photo still.
      if (summary.photoFiles.length > 0) {
        const stills = await extractImageKeyframes(summary.photoFiles.slice(0, 1), {
          maxFrames: 1,
          maxEdge,
          signal,
        })
        if (stills[0]) {
          keyframes = [{ ...stills[0], isHero: true, index: 0 }, ...keyframes]
        }
      }
    } else {
      sourceKind = summary.photoFiles.length > 1 ? 'photos' : 'single'
      onProgress?.({
        stage: 'extract',
        progress: 10,
        label:
          summary.photoFiles.length > 1
            ? `Preparing ${summary.photoFiles.length} photos…`
            : 'Reading photo…',
      })
      keyframes = await extractImageKeyframes(summary.photoFiles, {
        maxFrames: PHOTO3D_VIDEO_FRAME_BUDGET,
        maxEdge,
        signal,
        onProgress: (p: IngestProgress) => {
          onProgress?.({
            stage: p.stage === 'done' ? 'extract' : p.stage,
            progress: Math.min(70, 10 + Math.round(p.progress * 0.55)),
            label: p.label,
          })
        },
      })
    }

    if (keyframes.length === 0) {
      throw new Error('No usable frames found in this upload.')
    }

    onProgress?.({
      stage: 'select',
      progress: 78,
      label: 'Picking Hero + side views…',
    })

    const maxViews = 1 + PHOTO3D_MAX_AUX_VIEWS
    const selectedIdx = selectViewsWithHeroAndParallax(keyframes, maxViews, {
      isVideoClip,
    })
    const selected = selectedIdx
      .map((i) => keyframes[i])
      .filter((f): f is ExtractedKeyframe => Boolean(f))

    if (selected.length === 0) {
      throw new Error('Could not select a Hero frame from this upload.')
    }

    const canvases: HTMLCanvasElement[] = []
    try {
      for (const frame of selected) {
        if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
        canvases.push(await keyframeToCanvas(frame))
      }
    } catch (err) {
      releaseViewCanvases(canvases)
      throw err
    }

    const heroCanvas = canvases[0]!
    const auxCanvases = canvases.slice(1)
    const heroFileName =
      selected[0]!.fileName ||
      summary.videoFile?.name ||
      summary.photoFiles[0]?.name ||
      'photo.jpg'

    if (auxCanvases.length > 0) {
      notice =
        notice ??
        `Using ${1 + auxCanvases.length} views — Hero for shape, extras for back/side colour.`
    }

    onProgress?.({
      stage: 'done',
      progress: 100,
      label:
        auxCanvases.length > 0
          ? `Ready · ${1 + auxCanvases.length} views`
          : 'Ready · single view',
    })

    // Keep only selected keyframe blobs alive via canvases; dispose the rest.
    disposeKeyframes(keyframes)

    return {
      heroCanvas,
      heroFileName,
      auxCanvases,
      viewCount: 1 + auxCanvases.length,
      sourceKind,
      notice,
    }
  } catch (err) {
    disposeKeyframes(keyframes)
    throw err
  }
}

export function disposePhoto3dViewSet(views: Photo3dViewSet | null | undefined): void {
  if (!views) return
  releaseCanvas(views.heroCanvas)
  releaseViewCanvases(views.auxCanvases)
}
