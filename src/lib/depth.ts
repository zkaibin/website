import type { DeviceProfile, QualityTier } from './device'
import { bitmapToCanvas } from './ingest'
import {
  blendAlignedTileIntoBuffer,
  finalizeTiledDepth,
  fitAffineScaleShift,
  planDepthTiles,
  snapToPatchMultiple,
} from './depthTiling'
import { releaseCanvas, settleMemory, yieldToBrowser } from './memory'
import { updateStageBreadcrumb } from './diagnostics'
import { runIsolatedWorker } from './workerRunner'
import type { DepthWorkerRequest, DepthWorkerResult } from '../workers/depth.worker'

export interface DepthResult {
  /** Relative depth, higher ≈ closer (disparity-like). Normalized 0..1 */
  depth: Float32Array
  width: number
  height: number
  modelId: string
  tier: QualityTier
  device: string
  dtype: string
  /** True when serialized coarse + overlapping fine tiles were used */
  tiled: boolean
  /** Number of sequential inference passes executed */
  chunkCount: number
}

export interface DepthProgress {
  stage: 'download' | 'load' | 'infer' | 'done'
  progress: number
  label: string
}

const MODELS: Record<
  QualityTier,
  { id: string; dtype: 'fp16' | 'q8' | 'q4'; label: string; approxMb: number }
> = {
  quality: {
    id: 'onnx-community/depth-anything-v2-base-ONNX',
    dtype: 'q8',
    label: 'Depth Anything V2 Base (q8)',
    approxMb: 140,
  },
  fallback: {
    id: 'onnx-community/depth-anything-v2-small-ONNX',
    dtype: 'fp16',
    label: 'Depth Anything V2 Small (fp16)',
    approxMb: 48,
  },
}

type DepthPipeline = import('@huggingface/transformers').DepthEstimationPipeline

let cached:
  | {
      key: string
      pipe: DepthPipeline
      modelId: string
      tier: QualityTier
      device: string
      dtype: string
    }
  | null = null

export function modelLabel(tier: QualityTier): string {
  return MODELS[tier].label
}

export function modelApproxMb(tier: QualityTier): number {
  return MODELS[tier].approxMb
}

function extractTargetRgba(
  source: ImageBitmap | HTMLCanvasElement,
  maxLongEdge: number,
): { rgba: Uint8ClampedArray; width: number; height: number } {
  const targetLong = Math.min(
    maxLongEdge,
    Math.max(source.width, source.height),
  )
  const scale = targetLong / Math.max(source.width, source.height)
  const width = snapToPatchMultiple(source.width * scale, 14)
  const height = snapToPatchMultiple(source.height * scale, 14)

  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  try {
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw new Error('2D canvas unavailable for depth input.')
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(source, 0, 0, width, height)
    const img = ctx.getImageData(0, 0, width, height)
    return { rgba: img.data, width, height }
  } finally {
    releaseCanvas(canvas)
  }
}

/**
 * Run monocular depth estimation.
 * Uses an ephemeral isolated Web Worker when available so WebKit unmaps 100%
 * of Transformers.js WASM linear memory as soon as depth finishes.
 */
export async function estimateDepth(
  source: ImageBitmap | HTMLCanvasElement,
  profile: DeviceProfile,
  preferredTier: QualityTier,
  onProgress?: (p: DepthProgress) => void,
  signal?: AbortSignal,
): Promise<DepthResult> {
  if (profile.useIsolatedWorkers && typeof Worker !== 'undefined') {
    updateStageBreadcrumb('depth:prepare-input', 'Resizing RGBA input for depth worker')
    const { rgba, width, height } = extractTargetRgba(
      source,
      profile.inferenceLongEdge,
    )
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

    const req: DepthWorkerRequest = {
      rgba,
      width,
      height,
      profile,
      preferredTier,
    }
    const res = await runIsolatedWorker<
      DepthWorkerRequest,
      DepthProgress,
      DepthWorkerResult
    >({
      workerKind: 'depth',
      createWorker: () =>
        new Worker(new URL('../workers/depth.worker.ts', import.meta.url), {
          type: 'module',
        }),
      request: req,
      transfer: [rgba.buffer],
      signal,
      onProgress,
    })

    await settleMemory(profile.isIOS || profile.isMobile, profile.isIOS ? 96 : 16)
    return res
  }

  return estimateDepthMainThread(source, profile, preferredTier, onProgress)
}

async function estimateDepthMainThread(
  source: ImageBitmap | HTMLCanvasElement,
  profile: DeviceProfile,
  preferredTier: QualityTier,
  onProgress?: (p: DepthProgress) => void,
): Promise<DepthResult> {
  const { env, pipeline, RawImage } = await import('@huggingface/transformers')
  env.allowLocalModels = false
  env.useBrowserCache = true

  const pickDevice = (): 'webgpu' | 'wasm' =>
    profile.forceWasmML || !profile.hasWebGPU || profile.webgpuSoftware
      ? 'wasm'
      : 'webgpu'

  const normalizeDepth = (
    data: Float32Array | Float64Array | Int32Array | Uint8Array | number[],
    size: number,
  ): Float32Array => {
    const out = new Float32Array(size)
    let min = Infinity
    let max = -Infinity
    for (let i = 0; i < size; i++) {
      const v = Number(data[i])
      if (v < min) min = v
      if (v > max) max = v
    }
    const range = Math.max(1e-6, max - min)
    for (let i = 0; i < size; i++) {
      out[i] = (Number(data[i]) - min) / range
    }
    return out
  }

  const tiers: QualityTier[] =
    preferredTier === 'quality' ? ['quality', 'fallback'] : ['fallback']

  let lastError: unknown
  for (const tier of tiers) {
    try {
      const cfg = MODELS[tier]
      const device = pickDevice()
      const key = `${cfg.id}:${cfg.dtype}:${device}`
      let pipe: DepthPipeline
      if (cached?.key === key) {
        pipe = cached.pipe
      } else {
        await disposeDepth()
        updateStageBreadcrumb('depth:load', `${cfg.label} (main thread)`, { ep: device })
        onProgress?.({
          stage: 'download',
          progress: 2,
          label: `Fetching ${cfg.label} (~${cfg.approxMb} MB, first visit)…`,
        })
        pipe = await pipeline('depth-estimation', cfg.id, {
          dtype: cfg.dtype,
          device,
          progress_callback: (data) => {
            if (
              (data.status === 'progress' || data.status === 'progress_total') &&
              typeof data.progress === 'number'
            ) {
              onProgress?.({
                stage: 'download',
                progress: Math.min(42, Math.max(4, Math.round(data.progress * 0.42))),
                label: `Downloading model… ${Math.round(data.progress)}%`,
              })
            }
          },
        })
        cached = { key, pipe, modelId: cfg.id, tier, device, dtype: cfg.dtype }
      }

      const { rgba, width, height } = extractTargetRgba(
        source,
        profile.inferenceLongEdge,
      )

      let depth: Float32Array
      let outW = width
      let outH = height
      let tiled = false
      let chunkCount = 1

      if (profile.useTiledDepth) {
        const tiles = planDepthTiles(width, height, profile.depthTileEdge, 0.25)
        if (tiles.length > 1) {
          tiled = true
          chunkCount = tiles.length + 1
          const coarseScale = Math.min(
            1,
            profile.depthTileEdge / Math.max(width, height),
          )
          const cw = snapToPatchMultiple(width * coarseScale, 14)
          const ch = snapToPatchMultiple(height * coarseScale, 14)
          const coarseC = document.createElement('canvas')
          coarseC.width = cw
          coarseC.height = ch
          let coarseDepth: Float32Array
          let coarseW = cw
          let coarseH = ch
          try {
            const cctx = coarseC.getContext('2d')!
            cctx.drawImage(source, 0, 0, cw, ch)
            const out = await pipe(coarseC)
            const single = Array.isArray(out) ? out[0] : out
            const pred = single.predicted_depth
            const [h, w] =
              pred.dims.length === 2 ? pred.dims : pred.dims.slice(-2)
            coarseDepth = normalizeDepth(pred.data as Float32Array, pred.size)
            coarseW = w
            coarseH = h
          } finally {
            releaseCanvas(coarseC)
          }

          const accumSum = new Float32Array(width * height)
          const accumWeight = new Float32Array(width * height)
          for (let i = 0; i < tiles.length; i++) {
            const tile = tiles[i]!
            const sx = (tile.x / width) * source.width
            const sy = (tile.y / height) * source.height
            const sw = (tile.width / width) * source.width
            const sh = (tile.height / height) * source.height
            const tScale = Math.min(
              1,
              profile.depthTileEdge / Math.max(tile.width, tile.height),
            )
            const tw = snapToPatchMultiple(tile.width * tScale, 14)
            const th = snapToPatchMultiple(tile.height * tScale, 14)
            const tc = document.createElement('canvas')
            tc.width = tw
            tc.height = th
            let tDepth: Float32Array
            let tW = tw
            let tH = th
            try {
              const tctx = tc.getContext('2d')!
              tctx.drawImage(source, sx, sy, sw, sh, 0, 0, tw, th)
              await yieldToBrowser(16)
              const out = await pipe(tc)
              const single = Array.isArray(out) ? out[0] : out
              const pred = single.predicted_depth
              const [h, w] =
                pred.dims.length === 2 ? pred.dims : pred.dims.slice(-2)
              tDepth = normalizeDepth(pred.data as Float32Array, pred.size)
              tW = w
              tH = h
            } finally {
              releaseCanvas(tc)
            }
            const fit = fitAffineScaleShift(
              tDepth,
              tW,
              tH,
              coarseDepth,
              coarseW,
              coarseH,
              tile,
              width,
              height,
            )
            blendAlignedTileIntoBuffer(
              accumSum,
              accumWeight,
              width,
              height,
              tDepth,
              tW,
              tH,
              tile,
              fit,
              0.25,
            )
          }
          depth = finalizeTiledDepth(accumSum, accumWeight)
        } else {
          const out = await pipe(new RawImage(rgba, width, height, 4))
          const single = Array.isArray(out) ? out[0] : out
          const pred = single.predicted_depth
          const [h, w] =
            pred.dims.length === 2 ? pred.dims : pred.dims.slice(-2)
          depth = normalizeDepth(pred.data as Float32Array, pred.size)
          outW = w
          outH = h
        }
      } else {
        const out = await pipe(new RawImage(rgba, width, height, 4))
        const single = Array.isArray(out) ? out[0] : out
        const pred = single.predicted_depth
        const [h, w] = pred.dims.length === 2 ? pred.dims : pred.dims.slice(-2)
        depth = normalizeDepth(pred.data as Float32Array, pred.size)
        outW = w
        outH = h
      }

      if (profile.disposeModelsAfterUse) {
        await disposeDepth()
        await settleMemory(true, 96)
      }

      onProgress?.({ stage: 'done', progress: 100, label: 'Depth ready' })
      return {
        depth,
        width: outW,
        height: outH,
        modelId: cfg.id,
        tier,
        device,
        dtype: cfg.dtype,
        tiled,
        chunkCount,
      }
    } catch (err) {
      lastError = err
      await disposeDepth()
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error('Depth estimation failed on this device.')
}

export function canvasFromBitmap(bitmap: ImageBitmap): HTMLCanvasElement {
  return bitmapToCanvas(bitmap)
}

/** Release any main-thread cached depth pipeline (no-op when isolated worker ran). */
export async function disposeDepth(): Promise<void> {
  if (!cached) return
  try {
    await cached.pipe.dispose?.()
  } catch {
    /* ignore */
  }
  cached = null
}
