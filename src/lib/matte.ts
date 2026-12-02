/**
 * Foreground subject cutout via onnxruntime-web for TripoSR on-device 3D.
 * Primary: BiRefNet Lite 512 fp16 (~94 MB) for clean hair/detail silhouettes.
 * Fallback: U²-Net-p (~4.4 MB) if BiRefNet fails on low-memory devices.
 * Always disposed immediately before TripoSR encoder loads.
 */

import type { DeviceProfile } from './device'
import {
  fetchBinarySingleBuffer,
  releaseCanvas,
  settleMemory,
  yieldToBrowser,
} from './memory'

export type MatteKind = 'u2netp' | 'birefnet-lite'

export interface MatteProgress {
  stage: 'download' | 'load' | 'infer' | 'done'
  progress: number
  label: string
}

export interface MatteResult {
  /** Soft alpha 0..1 at request resolution */
  alpha: Float32Array
  width: number
  height: number
  modelId: string
  label: string
  approxMb: number
  device: string
  kind: MatteKind
}

const HF = 'https://huggingface.co'

const MODELS: Record<
  MatteKind,
  {
    id: string
    file: string
    label: string
    approxMb: number
    size: number
    /** logits need sigmoid; U²-Net uses min-max */
    logits: boolean
  }
> = {
  u2netp: {
    id: 'edgetools/u2netp',
    file: 'u2netp.onnx',
    label: 'U²-Net-p',
    approxMb: 4.4,
    size: 320,
    logits: false,
  },
  'birefnet-lite': {
    id: 'studioludens/birefnet-lite-512',
    file: 'onnx/model_fp16.onnx',
    label: 'BiRefNet Lite',
    approxMb: 94,
    size: 512,
    logits: true,
  },
}

const MEAN = [0.485, 0.456, 0.406]
const STD = [0.229, 0.224, 0.225]

type OrtModule = typeof import('onnxruntime-web/webgpu')
type InferenceSession = import('onnxruntime-web').InferenceSession
type OrtTensor = import('onnxruntime-web').Tensor

let ortPromise: Promise<OrtModule> | null = null
let cached:
  | {
      key: string
      kind: MatteKind
      session: InferenceSession
      device: string
    }
  | null = null

async function getOrt(): Promise<OrtModule> {
  if (!ortPromise) {
    ortPromise = (async () => {
      const ort = await import('onnxruntime-web/webgpu')
      try {
        ort.env.wasm.numThreads = 1
        ort.env.wasm.proxy = false
      } catch {
        /* ignore */
      }
      return ort
    })()
  }
  return ortPromise
}

function modelUrl(kind: MatteKind): string {
  const m = MODELS[kind]
  return `${HF}/${m.id}/resolve/main/${m.file}`
}

function disposeTensor(t: OrtTensor | null | undefined): void {
  if (!t) return
  try {
    const d = t as OrtTensor & { dispose?: () => void }
    d.dispose?.()
  } catch {
    /* ignore */
  }
}

async function fetchModelBytes(
  kind: MatteKind,
  signal: AbortSignal | undefined,
  onProgress?: (p: MatteProgress) => void,
): Promise<Uint8Array> {
  const m = MODELS[kind]
  onProgress?.({
    stage: 'download',
    progress: 2,
    label: `Downloading ${m.label} (~${m.approxMb} MB, first visit)…`,
  })

  return fetchBinarySingleBuffer(modelUrl(kind), signal, (received, total) => {
    const frac = total > 0 ? received / total : 0
    const pct = Math.min(88, Math.round(frac * 88))
    onProgress?.({
      stage: 'download',
      progress: Math.max(3, pct),
      label: `Downloading ${m.label}… ${Math.round(frac * 100)}%`,
    })
  })
}

/**
 * BiRefNet Lite (~94 MB) runs in isolation after WebGL + depth are released
 * and is disposed immediately before TripoSR loads, so both desktop and iOS
 * can attempt it first (with automatic fallback to U²-Net-p on failure).
 */
export function canUseBiRefNet(_profile: DeviceProfile): boolean {
  const nav =
    typeof navigator !== 'undefined'
      ? (navigator as Navigator & { deviceMemory?: number })
      : null
  if (
    nav &&
    typeof nav.deviceMemory === 'number' &&
    nav.deviceMemory > 0 &&
    nav.deviceMemory < 2
  ) {
    return false
  }
  return true
}

async function loadSession(
  kind: MatteKind,
  profile: DeviceProfile,
  signal: AbortSignal | undefined,
  onProgress?: (p: MatteProgress) => void,
): Promise<{ session: InferenceSession; device: string }> {
  const m = MODELS[kind]
  const key = `${m.id}/${m.file}`
  if (cached?.key === key) {
    return { session: cached.session, device: cached.device }
  }

  await disposeMatte()

  let bytes: Uint8Array | null = await fetchModelBytes(kind, signal, onProgress)
  if (signal?.aborted) {
    bytes = null
    throw new DOMException('Aborted', 'AbortError')
  }

  onProgress?.({
    stage: 'load',
    progress: 92,
    label: `Loading ${m.label} into memory…`,
  })
  await yieldToBrowser(profile.isIOS ? 32 : 0)

  const ort = await getOrt()
  const preferWebGpu =
    !profile.isIOS &&
    !profile.forceWasmML &&
    profile.hasWebGPU &&
    !profile.webgpuSoftware

  const providers = preferWebGpu ? ['webgpu', 'wasm'] : ['wasm']
  const lowPeak = profile.isIOS || profile.forceWasmML || profile.isMobile
  const baseOpts: Record<string, unknown> = {
    executionProviders: providers,
  }
  if (lowPeak) {
    baseOpts.enableCpuMemArena = false
    baseOpts.enableMemPattern = false
  }

  let session: InferenceSession
  let device: string
  try {
    session = await ort.InferenceSession.create(bytes, baseOpts)
    device = preferWebGpu ? 'webgpu|wasm' : 'wasm'
  } catch (err) {
    if (preferWebGpu) {
      console.warn('WebGPU matte session failed, retrying WASM…', err)
      const wasmOpts: Record<string, unknown> = {
        executionProviders: ['wasm'],
      }
      if (lowPeak) {
        wasmOpts.enableCpuMemArena = false
        wasmOpts.enableMemPattern = false
      }
      session = await ort.InferenceSession.create(bytes, wasmOpts)
      device = 'wasm'
    } else {
      throw err
    }
  } finally {
    bytes = null
  }

  cached = { key, kind, session, device }
  await settleMemory(profile.isIOS || profile.isMobile, profile.isIOS ? 48 : 0)
  return { session, device }
}

/** Squash to model size, ImageNet-normalize into NCHW. */
function canvasToMatteInput(
  source: HTMLCanvasElement,
  size: number,
  out?: Float32Array,
): Float32Array {
  const scratch = document.createElement('canvas')
  scratch.width = size
  scratch.height = size
  try {
    const ctx = scratch.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw new Error('2D canvas unavailable for matte.')
    // Contract: squash without preserving aspect (matches rembg / BiRefNet ports).
    ctx.drawImage(source, 0, 0, size, size)
    const img = ctx.getImageData(0, 0, size, size)
    const data = img.data
    const tensor =
      out && out.length >= 3 * size * size
        ? out
        : new Float32Array(3 * size * size)
    const plane = size * size
    for (let i = 0; i < plane; i++) {
      const p = i * 4
      const r = data[p]! / 255
      const g = data[p + 1]! / 255
      const b = data[p + 2]! / 255
      tensor[i] = (r - MEAN[0]!) / STD[0]!
      tensor[plane + i] = (g - MEAN[1]!) / STD[1]!
      tensor[plane * 2 + i] = (b - MEAN[2]!) / STD[2]!
    }
    return tensor
  } finally {
    releaseCanvas(scratch)
  }
}

function minMaxNormalize(src: Float32Array): Float32Array {
  let min = Infinity
  let max = -Infinity
  for (let i = 0; i < src.length; i++) {
    const v = src[i]!
    if (v < min) min = v
    if (v > max) max = v
  }
  const range = Math.max(1e-6, max - min)
  const out = new Float32Array(src.length)
  for (let i = 0; i < src.length; i++) {
    out[i] = (src[i]! - min) / range
  }
  return out
}

function sigmoidNormalize(src: Float32Array): Float32Array {
  const out = new Float32Array(src.length)
  for (let i = 0; i < src.length; i++) {
    const v = src[i]!
    if (v >= 0) {
      const z = Math.exp(-v)
      out[i] = 1 / (1 + z)
    } else {
      const z = Math.exp(v)
      out[i] = z / (1 + z)
    }
  }
  return out
}

/** Bilinear upsample model saliency → target W×H. */
function upsampleAlpha(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
): Float32Array {
  const out = new Float32Array(dstW * dstH)
  for (let y = 0; y < dstH; y++) {
    const v = dstH <= 1 ? 0 : y / (dstH - 1)
    const sy = v * (srcH - 1)
    const y0 = Math.floor(sy)
    const y1 = Math.min(srcH - 1, y0 + 1)
    const ty = sy - y0
    for (let x = 0; x < dstW; x++) {
      const u = dstW <= 1 ? 0 : x / (dstW - 1)
      const sx = u * (srcW - 1)
      const x0 = Math.floor(sx)
      const x1 = Math.min(srcW - 1, x0 + 1)
      const tx = sx - x0
      const a =
        src[y0 * srcW + x0]! * (1 - tx) * (1 - ty) +
        src[y0 * srcW + x1]! * tx * (1 - ty) +
        src[y1 * srcW + x0]! * (1 - tx) * ty +
        src[y1 * srcW + x1]! * tx * ty
      out[y * dstW + x] = a
    }
  }
  return out
}

/**
 * Estimate a clean subject alpha matte at `outWidth`×`outHeight` for TripoSR framing.
 */
export async function estimateSubjectMatte(
  source: HTMLCanvasElement,
  outWidth: number,
  outHeight: number,
  profile: DeviceProfile,
  options?: {
    signal?: AbortSignal
    onProgress?: (p: MatteProgress) => void
    kind?: MatteKind
  },
): Promise<MatteResult> {
  const kind = options?.kind ?? 'u2netp'
  const m = MODELS[kind]
  const { session, device } = await loadSession(
    kind,
    profile,
    options?.signal,
    options?.onProgress,
  )
  if (options?.signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError')
  }

  options?.onProgress?.({
    stage: 'infer',
    progress: 94,
    label:
      kind === 'birefnet-lite'
        ? 'Cutting out subject (BiRefNet Lite)…'
        : 'Cutting out subject (U²-Net-p)…',
  })
  await yieldToBrowser(profile.isIOS ? 24 : 0)

  const ort = await getOrt()
  const size = m.size
  const inputData = canvasToMatteInput(source, size)
  const inputName = session.inputNames[0] ?? 'input'
  const inputFeed = new ort.Tensor('float32', inputData, [1, 3, size, size])

  let result: Awaited<ReturnType<InferenceSession['run']>>
  try {
    result = await session.run({ [inputName]: inputFeed })
  } finally {
    disposeTensor(inputFeed)
  }

  const outName = session.outputNames[0]!
  const tensor = result[outName]
  if (!tensor) throw new Error('Matte model returned no output.')
  const dims = (tensor as OrtTensor & { dims?: number[] }).dims
  const raw = Float32Array.from(tensor.data as Float32Array)
  disposeTensor(tensor)

  let srcW = size
  let srcH = size
  if (dims && dims.length >= 2) {
    srcH = dims[dims.length - 2] ?? size
    srcW = dims[dims.length - 1] ?? size
  } else if (raw.length !== size * size) {
    const side = Math.round(Math.sqrt(raw.length))
    if (side * side === raw.length) {
      srcW = side
      srcH = side
    }
  }

  const normalized = m.logits ? sigmoidNormalize(raw) : minMaxNormalize(raw)
  const alpha = upsampleAlpha(normalized, srcW, srcH, outWidth, outHeight)

  options?.onProgress?.({
    stage: 'done',
    progress: 100,
    label: 'Matte ready',
  })

  return {
    alpha,
    width: outWidth,
    height: outHeight,
    modelId: `${m.id}/${m.file}`,
    label: m.label,
    approxMb: m.approxMb,
    device,
    kind,
  }
}

export function matteModelLabel(kind: MatteKind = 'u2netp'): string {
  return MODELS[kind].label
}

export function matteModelApproxMb(kind: MatteKind = 'u2netp'): number {
  return MODELS[kind].approxMb
}

/** Release cached matte session before loading the TripoSR encoder. */
export async function disposeMatte(): Promise<void> {
  if (!cached) return
  try {
    await cached.session.release()
  } catch {
    /* ignore */
  }
  cached = null
}
