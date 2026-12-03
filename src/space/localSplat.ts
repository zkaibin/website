/**
 * On-device in-browser Video / Live Photo → 3D Gaussian Splat (.ply) pipeline.
 *
 * Uses `onnx-community/depth-anything-v3-small` (~100 MB, Apache-2.0) inside an
 * ephemeral isolated Web Worker (freed immediately on completion so WebKit /
 * iPhone Safari reclaims 100% of WASM heap before Spark allocates WebGL2) to
 * predict multi-view poses, intrinsics, depth, and confidence, then synthesizes
 * surface-aligned anisotropic 3D Gaussian Splats in pure TypeScript.
 *
 * 100% private — nothing leaves the browser, and no Hugging Face IP quota limits.
 */

import { summarizeDeviceProfile, type DeviceProfile } from '../lib/device'
import { releaseCanvas, settleMemory } from '../lib/memory'
import { runIsolatedWorker } from '../lib/workerRunner'
import { snapToPatchMultiple } from '../lib/depthTiling'
import {
  beginRunBreadcrumb,
  finishRunBreadcrumb,
  updateStageBreadcrumb,
} from '../lib/diagnostics'
import type { ExtractedKeyframe } from './videoIngest'
import { depthViewsToGaussianPly } from './depthViewsToGaussianPly'
import type {
  Da3SpaceProgress,
  Da3SpaceWorkerRequest,
  Da3SpaceWorkerResult,
} from '../workers/da3Space.worker'

export type LocalSplatProgress = Da3SpaceProgress

export interface LocalSplatResult {
  fileBytes: Uint8Array
  blob: Blob
  fileName: string
  byteLength: number
  splatCount: number
  providerId: string
  providerLabel: string
  device: string
  frameCount: number
  inferenceWidth: number
  inferenceHeight: number
  durationSec: number
  cameraTrajectory: Array<[number, number, number]>
  isOpenCvCoords: boolean
}

export interface LocalSplatBudget {
  maxViews: number
  width: number
  height: number
  maxSplats: number
}

const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const
const IMAGENET_STD = [0.229, 0.224, 0.225] as const

/**
 * Pick safe multi-view inference dimensions (multiples of 14 for ViT patch
 * size) and view count so cross-frame ViT attention fits comfortably within
 * iPhone Safari (~1 GB cap) as well as desktop WebGPU/WASM.
 */
export function planLocalSplatBudget(params: {
  availableViews: number
  aspectRatio: number
  isIOS: boolean
  isMobile: boolean
  preferFallback: boolean
  highDetail: boolean
}): LocalSplatBudget {
  const aspect =
    Number.isFinite(params.aspectRatio) && params.aspectRatio > 0.2
      ? Math.max(0.45, Math.min(2.2, params.aspectRatio))
      : 4 / 3

  let maxViews: number
  let maxLongEdge: number
  let maxTokens: number
  let maxSplats: number

  if (params.isIOS) {
    maxViews = params.highDetail ? 7 : 6
    maxLongEdge = params.highDetail ? 238 : 224
    maxTokens = params.highDetail ? 1_650 : 1_350
    maxSplats = 140_000
  } else if (params.isMobile || params.preferFallback) {
    maxViews = params.highDetail ? 8 : 6
    maxLongEdge = params.highDetail ? 252 : 224
    maxTokens = params.highDetail ? 2_200 : 1_600
    maxSplats = 175_000
  } else {
    maxViews = params.highDetail ? 10 : 8
    maxLongEdge = params.highDetail ? 294 : 252
    maxTokens = params.highDetail ? 3_800 : 2_600
    maxSplats = params.highDetail ? 280_000 : 220_000
  }

  const views = Math.max(1, Math.min(params.availableViews, maxViews))

  // Start from maxLongEdge and shrink uniformly if total tokens exceed budget.
  let longEdge = maxLongEdge
  let width = 224
  let height = 168

  for (let attempt = 0; attempt < 12; attempt++) {
    if (aspect >= 1) {
      width = snapToPatchMultiple(longEdge, 14)
      height = snapToPatchMultiple(longEdge / aspect, 14)
    } else {
      height = snapToPatchMultiple(longEdge, 14)
      width = snapToPatchMultiple(longEdge * aspect, 14)
    }
    width = Math.max(112, width)
    height = Math.max(112, height)
    const tokens = views * (width / 14) * (height / 14)
    if (tokens <= maxTokens || longEdge <= 140) break
    longEdge = Math.max(140, longEdge - 14)
  }

  return { maxViews: views, width, height, maxSplats }
}

/**
 * Evenly pick `count` indices spanning `[0, total - 1]` (always including
 * first and last views when `count >= 2` to preserve full camera baseline).
 */
export function selectUniformIndices(total: number, count: number): number[] {
  if (total <= 0 || count <= 0) return []
  const n = Math.min(total, Math.floor(count))
  if (n === total) return Array.from({ length: total }, (_, i) => i)
  if (n === 1) return [Math.floor(total / 2)]

  const out: number[] = []
  for (let i = 0; i < n; i++) {
    out.push(Math.round((i * (total - 1)) / (n - 1)))
  }
  return out
}

async function prepareMultiViewTensors(
  keyframes: readonly ExtractedKeyframe[],
  width: number,
  height: number,
  signal?: AbortSignal,
): Promise<{ pixelValues: Float32Array; rgbFrames: Uint8Array }> {
  const numViews = keyframes.length
  const hw = width * height
  const pixelValues = new Float32Array(numViews * 3 * hw)
  const rgbFrames = new Uint8Array(numViews * hw * 3)

  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) {
    releaseCanvas(canvas)
    throw new Error('2D canvas unavailable for on-device 3DGS preprocessing.')
  }

  try {
    for (let v = 0; v < numViews; v++) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      const bitmap = await createImageBitmap(keyframes[v]!.blob)
      try {
        ctx.imageSmoothingEnabled = true
        ctx.imageSmoothingQuality = 'high'
        ctx.drawImage(bitmap, 0, 0, width, height)
      } finally {
        bitmap.close()
      }
      const rgba = ctx.getImageData(0, 0, width, height).data
      const tensorViewOff = v * 3 * hw
      const rgbViewOff = v * hw * 3

      for (let i = 0; i < hw; i++) {
        const rU8 = rgba[i * 4]
        const gU8 = rgba[i * 4 + 1]
        const bU8 = rgba[i * 4 + 2]

        rgbFrames[rgbViewOff + i * 3] = rU8
        rgbFrames[rgbViewOff + i * 3 + 1] = gU8
        rgbFrames[rgbViewOff + i * 3 + 2] = bU8

        pixelValues[tensorViewOff + i] =
          (rU8 / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
        pixelValues[tensorViewOff + hw + i] =
          (gU8 / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1]
        pixelValues[tensorViewOff + 2 * hw + i] =
          (bU8 / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2]
      }
    }
  } finally {
    releaseCanvas(canvas)
  }

  return { pixelValues, rgbFrames }
}

export function localSpaceModelApproxMb(): number {
  return 100
}

/**
 * Build a navigable 3D Gaussian Splat virtual space 100% locally in the browser
 * from extracted video / Live Photo / photo-burst keyframes.
 */
export async function generateLocalSplat(
  keyframes: readonly ExtractedKeyframe[],
  profile: DeviceProfile,
  options?: {
    highDetail?: boolean
    baseName?: string
    signal?: AbortSignal
    onProgress?: (p: LocalSplatProgress) => void
  },
): Promise<LocalSplatResult> {
  if (keyframes.length === 0) {
    throw new Error('No keyframes available to reconstruct.')
  }

  const t0 = performance.now()
  const signal = options?.signal
  const onProgress = options?.onProgress
  const first = keyframes[0]!
  const aspectRatio =
    first.width > 0 && first.height > 0 ? first.width / first.height : 4 / 3

  const budget = planLocalSplatBudget({
    availableViews: keyframes.length,
    aspectRatio,
    isIOS: profile.isIOS,
    isMobile: profile.isMobile,
    preferFallback: profile.preferFallback,
    highDetail: Boolean(options?.highDetail),
  })

  const chosenIndices = selectUniformIndices(keyframes.length, budget.maxViews)
  const selectedFrames = chosenIndices.map((idx) => keyframes[idx]!)

  beginRunBreadcrumb({
    kind: 'space',
    stage: 'da3-space:preprocess',
    detail: `${selectedFrames.length} views @ ${budget.width}×${budget.height}`,
    deviceSummary: summarizeDeviceProfile(profile),
    ep: profile.forceWasmML ? 'wasm' : 'webgpu|wasm',
  })

  try {
    onProgress?.({
      stage: 'download',
      progress: 2,
      label: `Preparing ${selectedFrames.length} views (${budget.width}×${budget.height}) for on-device 3DGS…`,
    })

    const { pixelValues, rgbFrames } = await prepareMultiViewTensors(
      selectedFrames,
      budget.width,
      budget.height,
      signal,
    )
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

    const workerReq: Da3SpaceWorkerRequest = {
      pixelValues,
      numViews: selectedFrames.length,
      height: budget.height,
      width: budget.width,
      profile,
    }

    const inference = await runIsolatedWorker<
      Da3SpaceWorkerRequest,
      Da3SpaceProgress,
      Da3SpaceWorkerResult
    >({
      workerKind: 'da3-space',
      createWorker: () =>
        new Worker(new URL('../workers/da3Space.worker.ts', import.meta.url), {
          type: 'module',
        }),
      request: workerReq,
      transfer: [pixelValues.buffer],
      signal,
      onProgress,
    })

    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

    // Let WebKit finish unmapping the terminated worker's WASM heap before PLY allocation.
    await settleMemory(profile.isIOS || profile.isMobile, profile.isIOS ? 120 : 16)

    updateStageBreadcrumb(
      'da3-space:synthesize',
      `Fusing ${selectedFrames.length} views into anisotropic 3D Gaussians`,
      { ep: inference.device },
    )
    onProgress?.({
      stage: 'synthesize',
      progress: 86,
      label: 'Synthesizing surface-aligned 3D Gaussian Splats…',
    })

    const synthesized = depthViewsToGaussianPly({
      numViews: selectedFrames.length,
      width: budget.width,
      height: budget.height,
      depths: inference.depths,
      confidences: inference.confidences,
      extrinsics: inference.extrinsics,
      intrinsics: inference.intrinsics,
      rgbFrames,
      confDropPercentile: 0.12,
      maxSplats: budget.maxSplats,
    })

    const safeBase =
      (options?.baseName || 'space')
        .replace(/[^a-zA-Z0-9_-]+/g, '-')
        .slice(0, 48) || 'space'
    const fileName = `${safeBase}-local-3dgs.ply`
    const blob = new Blob([synthesized.plyBytes.buffer as ArrayBuffer], {
      type: 'application/octet-stream',
    })
    const durationSec = (performance.now() - t0) / 1000

    finishRunBreadcrumb(
      'completed',
      `${synthesized.splatCount.toLocaleString()} splats (${durationSec.toFixed(1)}s, ${inference.device})`,
    )
    onProgress?.({
      stage: 'done',
      progress: 100,
      label: `On-device 3DGS space ready (${synthesized.splatCount.toLocaleString()} splats in ${durationSec.toFixed(1)}s).`,
    })

    return {
      fileBytes: synthesized.plyBytes,
      blob,
      fileName,
      byteLength: synthesized.plyBytes.byteLength,
      splatCount: synthesized.splatCount,
      providerId: inference.modelId,
      providerLabel: `On-device Depth Anything 3 Small (${inference.device})`,
      device: inference.device,
      frameCount: selectedFrames.length,
      inferenceWidth: budget.width,
      inferenceHeight: budget.height,
      durationSec,
      cameraTrajectory: synthesized.cameraTrajectory,
      isOpenCvCoords: false,
    }
  } catch (err) {
    if (
      signal?.aborted ||
      (err instanceof DOMException && err.name === 'AbortError')
    ) {
      finishRunBreadcrumb('cancelled', 'On-device 3DGS cancelled')
      throw err
    }
    finishRunBreadcrumb(
      'error',
      err instanceof Error ? err.message : 'On-device 3DGS failed',
    )
    throw err
  }
}
