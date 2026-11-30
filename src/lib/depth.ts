import {
  env,
  pipeline,
  type DepthEstimationPipeline,
  type ProgressCallback,
} from '@huggingface/transformers'
import type { DeviceProfile, QualityTier } from './device'
import { bitmapToCanvas } from './ingest'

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
  // Software WebGPU (SwiftShader) often lacks shader-f16 — force WASM there.
  if (!profile.hasWebGPU || profile.webgpuSoftware) return 'wasm'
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
        progress: Math.min(95, Math.max(5, data.progress)),
        label: `Downloading model… ${Math.round(data.progress)}%`,
      })
    } else if (data.status === 'done') {
      onProgress({
        stage: 'load',
        progress: 96,
        label: 'Loading model into memory…',
      })
    } else if (data.status === 'ready') {
      onProgress({
        stage: 'load',
        progress: 98,
        label: 'Model ready',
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

export function modelLabel(tier: QualityTier): string {
  return MODELS[tier].label
}

export function modelApproxMb(tier: QualityTier): number {
  return MODELS[tier].approxMb
}

/**
 * Run monocular depth. Tries quality tier first when requested; on failure
 * (OOM / unsupported ops) automatically retries fallback.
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

      onProgress?.({
        stage: 'infer',
        progress: 50,
        label: `Estimating depth (${MODELS[tier].label})…`,
      })

      // Downscale for inference while keeping full-res texture elsewhere
      const longEdge = Math.min(
        profile.inferenceLongEdge,
        Math.max(bitmap.width, bitmap.height),
      )
      const scale = longEdge / Math.max(bitmap.width, bitmap.height)
      const iw = Math.max(14, Math.round((bitmap.width * scale) / 14) * 14)
      const ih = Math.max(14, Math.round((bitmap.height * scale) / 14) * 14)

      const canvas = document.createElement('canvas')
      canvas.width = iw
      canvas.height = ih
      const ctx = canvas.getContext('2d')
      if (!ctx) throw new Error('2D canvas unavailable for inference.')
      ctx.drawImage(bitmap, 0, 0, iw, ih)

      // Yield so the progress UI can paint
      await new Promise((r) => setTimeout(r, 16))

      const output = await pipe(canvas)
      const single = Array.isArray(output) ? output[0] : output
      const predicted = single.predicted_depth
      const [h, w] = predicted.dims.length === 2
        ? predicted.dims
        : predicted.dims.slice(-2)
      const depth = normalizeDepth(
        predicted.data as Float32Array,
        predicted.size,
      )

      onProgress?.({
        stage: 'done',
        progress: 100,
        label: 'Depth ready',
      })

      return {
        depth,
        width: w,
        height: h,
        modelId,
        tier,
        device,
        dtype,
      }
    } catch (err) {
      lastError = err
      console.warn(`Depth tier "${tier}" failed, trying next…`, err)
      if (cached) {
        try {
          await cached.pipe.dispose?.()
        } catch {
          /* ignore */
        }
        cached = null
      }
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error('Depth estimation failed on this device.')
}

/** Synthetic depth for Milestone A / offline demos when ML is skipped. */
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

/** Release cached depth pipeline weights (call before LaMa on memory-tight devices). */
export async function disposeDepth(): Promise<void> {
  if (!cached) return
  try {
    await cached.pipe.dispose?.()
  } catch {
    /* ignore */
  }
  cached = null
}
