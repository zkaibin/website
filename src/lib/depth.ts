import {
  env,
  pipeline,
  type DepthEstimationPipeline,
  type ProgressCallback,
} from '@huggingface/transformers'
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

env.allowLocalModels = false
env.useBrowserCache = true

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
    approxMb: 103,
  },
  fallback: {
    id: 'onnx-community/depth-anything-v2-small-ONNX',
    dtype: 'fp16',
    label: 'Depth Anything V2 Small (fp16)',
    approxMb: 50,
  },
}

let cached:
  | {
      key: string
      pipe: DepthEstimationPipeline
      modelId: string
      tier: QualityTier
      device: string
      dtype: string
    }
  | null = null

function pickDevice(profile: DeviceProfile): 'webgpu' | 'wasm' {
  // Software WebGPU (SwiftShader) lacks shader-f16; Safari/iOS WebGPU ORT spikes RAM.
  if (profile.forceWasmML || !profile.hasWebGPU || profile.webgpuSoftware) {
    return 'wasm'
  }
  return 'webgpu'
}

function normalizeDepth(
  data: Float32Array | Float64Array | Int32Array | Uint8Array | number[],
  size: number,
): Float32Array {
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

function makeProgressBridge(
  onProgress?: (p: DepthProgress) => void,
): ProgressCallback {
  return (data) => {
    if (!onProgress) return
    if (
      (data.status === 'progress' || data.status === 'progress_total') &&
      typeof data.progress === 'number'
    ) {
      onProgress({
        stage: 'download',
        progress: Math.min(42, Math.max(4, Math.round(data.progress * 0.42))),
        label: `Downloading model… ${Math.round(data.progress)}%`,
      })
    } else if (data.status === 'done') {
      onProgress({
        stage: 'load',
        progress: 45,
        label: 'Loading depth model into memory…',
      })
    } else if (data.status === 'ready') {
      onProgress({
        stage: 'load',
        progress: 48,
        label: 'Depth model ready',
      })
    }
  }
}

async function loadPipeline(
  tier: QualityTier,
  profile: DeviceProfile,
  onProgress?: (p: DepthProgress) => void,
): Promise<{
  pipe: DepthEstimationPipeline
  modelId: string
  device: string
  dtype: string
}> {
  const cfg = MODELS[tier]
  const device = pickDevice(profile)
  const key = `${cfg.id}:${cfg.dtype}:${device}`

  if (cached?.key === key) {
    return {
      pipe: cached.pipe,
      modelId: cached.modelId,
      device: cached.device,
      dtype: cached.dtype,
    }
  }

  if (cached) {
    try {
      await cached.pipe.dispose?.()
    } catch {
      /* ignore */
    }
    cached = null
  }

  onProgress?.({
    stage: 'download',
    progress: 2,
    label: `Fetching ${cfg.label} (~${cfg.approxMb} MB, first visit)…`,
  })

  const pipe = await pipeline('depth-estimation', cfg.id, {
    dtype: cfg.dtype,
    device,
    progress_callback: makeProgressBridge(onProgress),
  })

  cached = {
    key,
    pipe,
    modelId: cfg.id,
    tier,
    device,
    dtype: cfg.dtype,
  }

  return {
    pipe,
    modelId: cfg.id,
    device,
    dtype: cfg.dtype,
  }
}

async function inferDepthOnCanvas(
  pipe: DepthEstimationPipeline,
  canvas: HTMLCanvasElement,
): Promise<{ depth: Float32Array; width: number; height: number }> {
  const output = await pipe(canvas)
  const single = Array.isArray(output) ? output[0] : output
  const predicted = single.predicted_depth
  const [h, w] =
    predicted.dims.length === 2 ? predicted.dims : predicted.dims.slice(-2)
  const depth = normalizeDepth(predicted.data as Float32Array, predicted.size)
  return { depth, width: w, height: h }
}

function drawResizedCanvas(
  bitmap: ImageBitmap,
  dstW: number,
  dstH: number,
  sx = 0,
  sy = 0,
  sw = bitmap.width,
  sh = bitmap.height,
): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = dstW
  canvas.height = dstH
  const ctx = canvas.getContext('2d')
  if (!ctx) {
    releaseCanvas(canvas)
    throw new Error('2D canvas unavailable for depth inference.')
  }
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, dstW, dstH)
  return canvas
}

async function runSinglePassDepth(
  pipe: DepthEstimationPipeline,
  bitmap: ImageBitmap,
  longEdgeCap: number,
  label: string,
  onProgress?: (p: DepthProgress) => void,
): Promise<{ depth: Float32Array; width: number; height: number }> {
  onProgress?.({
    stage: 'infer',
    progress: 55,
    label: `Estimating depth (${label})…`,
  })

  const longEdge = Math.min(longEdgeCap, Math.max(bitmap.width, bitmap.height))
  const scale = longEdge / Math.max(bitmap.width, bitmap.height)
  const iw = snapToPatchMultiple(bitmap.width * scale, 14)
  const ih = snapToPatchMultiple(bitmap.height * scale, 14)

  const canvas = drawResizedCanvas(bitmap, iw, ih)
  try {
    await yieldToBrowser(16)
    return await inferDepthOnCanvas(pipe, canvas)
  } finally {
    releaseCanvas(canvas)
  }
}

async function runTiledDepth(
  pipe: DepthEstimationPipeline,
  bitmap: ImageBitmap,
  profile: DeviceProfile,
  onProgress?: (p: DepthProgress) => void,
): Promise<{ depth: Float32Array; width: number; height: number; chunkCount: number }> {
  const targetLong = Math.min(
    profile.inferenceLongEdge,
    Math.max(bitmap.width, bitmap.height),
  )
  const targetScale = targetLong / Math.max(bitmap.width, bitmap.height)
  const targetW = snapToPatchMultiple(bitmap.width * targetScale, 14)
  const targetH = snapToPatchMultiple(bitmap.height * targetScale, 14)

  const tiles = planDepthTiles(targetW, targetH, profile.depthTileEdge, 0.25)
  if (tiles.length <= 1) {
    const single = await runSinglePassDepth(
      pipe,
      bitmap,
      profile.depthTileEdge,
      'single chunk',
      onProgress,
    )
    return { ...single, chunkCount: 1 }
  }

  const totalChunks = tiles.length + 1

  // Chunk 1: global coarse pass locks scene-wide relative depth scale.
  onProgress?.({
    stage: 'infer',
    progress: 50,
    label: `Estimating depth — chunk 1/${totalChunks} (global scene pass)…`,
  })
  const coarseLong = Math.min(
    profile.depthTileEdge,
    Math.max(bitmap.width, bitmap.height),
  )
  const coarseScale = coarseLong / Math.max(bitmap.width, bitmap.height)
  const coarseCanvasW = snapToPatchMultiple(bitmap.width * coarseScale, 14)
  const coarseCanvasH = snapToPatchMultiple(bitmap.height * coarseScale, 14)

  let coarseResult: { depth: Float32Array; width: number; height: number }
  const coarseCanvas = drawResizedCanvas(bitmap, coarseCanvasW, coarseCanvasH)
  try {
    await yieldToBrowser(16)
    coarseResult = await inferDepthOnCanvas(pipe, coarseCanvas)
  } finally {
    releaseCanvas(coarseCanvas)
  }
  await settleMemory(profile.isIOS || profile.isMobile, profile.isIOS ? 64 : 16)

  const accumSum = new Float32Array(targetW * targetH)
  const accumWeight = new Float32Array(targetW * targetH)

  // Chunks 2..N+1: sequential overlapping fine tiles aligned to coarse pass.
  for (let i = 0; i < tiles.length; i++) {
    const tile = tiles[i]!
    const chunkNum = i + 2
    const pct = 50 + Math.round(((i + 1) / totalChunks) * 40)
    onProgress?.({
      stage: 'infer',
      progress: Math.min(90, pct),
      label: `Estimating depth — chunk ${chunkNum}/${totalChunks} (detail tile ${i + 1}/${tiles.length})…`,
    })

    const sx = (tile.x / targetW) * bitmap.width
    const sy = (tile.y / targetH) * bitmap.height
    const sw = (tile.width / targetW) * bitmap.width
    const sh = (tile.height / targetH) * bitmap.height

    const tileScale = Math.min(
      1,
      profile.depthTileEdge / Math.max(tile.width, tile.height),
    )
    const tileInW = snapToPatchMultiple(tile.width * tileScale, 14)
    const tileInH = snapToPatchMultiple(tile.height * tileScale, 14)

    let tileResult: { depth: Float32Array; width: number; height: number }
    const tileCanvas = drawResizedCanvas(bitmap, tileInW, tileInH, sx, sy, sw, sh)
    try {
      await yieldToBrowser(profile.isIOS ? 20 : 8)
      tileResult = await inferDepthOnCanvas(pipe, tileCanvas)
    } finally {
      releaseCanvas(tileCanvas)
    }

    const fit = fitAffineScaleShift(
      tileResult.depth,
      tileResult.width,
      tileResult.height,
      coarseResult.depth,
      coarseResult.width,
      coarseResult.height,
      tile,
      targetW,
      targetH,
    )
    blendAlignedTileIntoBuffer(
      accumSum,
      accumWeight,
      targetW,
      targetH,
      tileResult.depth,
      tileResult.width,
      tileResult.height,
      tile,
      fit,
      0.25,
    )

    // Release tile array reference and let Safari reclaim WASM temporaries.
    tileResult = { depth: new Float32Array(0), width: 0, height: 0 }
    await settleMemory(profile.isIOS || profile.isMobile, profile.isIOS ? 64 : 16)
  }

  coarseResult = { depth: new Float32Array(0), width: 0, height: 0 }
  const depth = finalizeTiledDepth(accumSum, accumWeight)
  return { depth, width: targetW, height: targetH, chunkCount: totalChunks }
}

export function modelLabel(tier: QualityTier): string {
  return MODELS[tier].label
}

export function modelApproxMb(tier: QualityTier): number {
  return MODELS[tier].approxMb
}

/**
 * Run monocular depth. Tries quality tier first when requested; on failure
 * (OOM / unsupported ops) automatically retries fallback.
 * On iPhone/iOS, runs serialized coarse + overlapping fine tiles to preserve
 * desktop detail while keeping ViT peak memory small, then disposes the model
 * session before Three.js/WebGL allocates buffers.
 */
export async function estimateDepth(
  bitmap: ImageBitmap,
  profile: DeviceProfile,
  preferredTier: QualityTier,
  onProgress?: (p: DepthProgress) => void,
): Promise<DepthResult> {
  const tiers: QualityTier[] =
    preferredTier === 'quality' ? ['quality', 'fallback'] : ['fallback']

  let lastError: unknown
  for (const tier of tiers) {
    try {
      const { pipe, modelId, device, dtype } = await loadPipeline(
        tier,
        profile,
        onProgress,
      )

      let depth: Float32Array
      let width: number
      let height: number
      let tiled = false
      let chunkCount = 1

      if (profile.useTiledDepth) {
        const res = await runTiledDepth(pipe, bitmap, profile, onProgress)
        depth = res.depth
        width = res.width
        height = res.height
        tiled = res.chunkCount > 1
        chunkCount = res.chunkCount
      } else {
        const res = await runSinglePassDepth(
          pipe,
          bitmap,
          profile.inferenceLongEdge,
          MODELS[tier].label,
          onProgress,
        )
        depth = res.depth
        width = res.width
        height = res.height
      }

      if (profile.disposeModelsAfterUse) {
        onProgress?.({
          stage: 'infer',
          progress: 94,
          label: 'Releasing depth model memory…',
        })
        await disposeDepth()
        await settleMemory(true, profile.isIOS ? 96 : 24)
      }

      onProgress?.({
        stage: 'done',
        progress: 100,
        label: 'Depth ready',
      })

      return {
        depth,
        width,
        height,
        modelId,
        tier,
        device,
        dtype,
        tiled,
        chunkCount,
      }
    } catch (err) {
      lastError = err
      console.warn(`Depth tier "${tier}" failed, trying next…`, err)
      await disposeDepth()
      await settleMemory(profile.isIOS || profile.isMobile, profile.isIOS ? 120 : 24)
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error('Depth estimation failed on this device.')
}

/** Synthetic depth for offline demos when ML is skipped. */
export function fakeDepth(
  width: number,
  height: number,
): { depth: Float32Array; width: number; height: number } {
  const depth = new Float32Array(width * height)
  const cx = width / 2
  const cy = height / 2
  const maxR = Math.hypot(cx, cy)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const dx = (x - cx) / maxR
      const dy = (y - cy) / maxR
      const radial = 1 - Math.min(1, Math.hypot(dx, dy))
      const wave =
        0.15 * Math.sin(x * 0.04) * Math.cos(y * 0.035) +
        0.08 * Math.sin((x + y) * 0.02)
      depth[y * width + x] = Math.min(1, Math.max(0, 0.35 + 0.5 * radial + wave))
    }
  }
  return { depth, width, height }
}

export function canvasFromBitmap(bitmap: ImageBitmap): HTMLCanvasElement {
  return bitmapToCanvas(bitmap)
}

/** Release cached depth pipeline weights before WebGL or TripoSR allocation. */
export async function disposeDepth(): Promise<void> {
  if (!cached) return
  try {
    await cached.pipe.dispose?.()
  } catch {
    /* ignore */
  }
  cached = null
}
