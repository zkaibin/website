/**
 * G0 soft subject matte — U²-Net-p (~4.4 MB) via onnxruntime-web.
 * Always-on; dispose session before LaMa to keep iPhone peak RAM capped.
 */

import type { DeviceProfile } from './device'

function yieldToBrowser(ms = 0): Promise<void> {
  return new Promise((resolve) => {
    if (ms > 0) {
      window.setTimeout(resolve, ms)
      return
    }
    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => resolve())
    } else {
      window.setTimeout(resolve, 0)
    }
  })
}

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
}

const HF = 'https://huggingface.co'
const MODEL = {
  id: 'edgetools/u2netp',
  file: 'u2netp.onnx',
  label: 'U²-Net-p',
  approxMb: 4.4,
}
const SIZE = 320
const MEAN = [0.485, 0.456, 0.406]
const STD = [0.229, 0.224, 0.225]

type OrtModule = typeof import('onnxruntime-web/webgpu')
type InferenceSession = import('onnxruntime-web').InferenceSession
type OrtTensor = import('onnxruntime-web').Tensor

let ortPromise: Promise<OrtModule> | null = null
let cached:
  | {
      key: string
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
      } catch {
        /* ignore */
      }
      return ort
    })()
  }
  return ortPromise
}

function modelUrl(): string {
  return `${HF}/${MODEL.id}/resolve/main/${MODEL.file}`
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
  signal: AbortSignal | undefined,
  onProgress?: (p: MatteProgress) => void,
): Promise<ArrayBuffer> {
  onProgress?.({
    stage: 'download',
    progress: 2,
    label: `Downloading ${MODEL.label} (~${MODEL.approxMb} MB, first visit)…`,
  })

  const res = await fetch(modelUrl(), { signal })
  if (!res.ok) {
    throw new Error(`Failed to download matte model (${res.status}).`)
  }

  const total = Number(res.headers.get('content-length') || 0)
  if (!res.body || !total) {
    const buf = await res.arrayBuffer()
    onProgress?.({
      stage: 'download',
      progress: 90,
      label: `Downloaded ${MODEL.label}`,
    })
    return buf
  }

  const reader = res.body.getReader()
  const chunks: Uint8Array[] = []
  let received = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (value) {
      chunks.push(value)
      received += value.length
      const pct = Math.min(88, Math.round((received / total) * 88))
      onProgress?.({
        stage: 'download',
        progress: Math.max(3, pct),
        label: `Downloading ${MODEL.label}… ${Math.round((received / total) * 100)}%`,
      })
    }
  }

  const out = new Uint8Array(received)
  let offset = 0
  for (const c of chunks) {
    out.set(c, offset)
    offset += c.length
  }
  chunks.length = 0
  return out.buffer
}

async function loadSession(
  profile: DeviceProfile,
  signal: AbortSignal | undefined,
  onProgress?: (p: MatteProgress) => void,
): Promise<{ session: InferenceSession; device: string }> {
  const key = `${MODEL.id}/${MODEL.file}`
  if (cached?.key === key) {
    return { session: cached.session, device: cached.device }
  }

  if (cached) {
    try {
      await cached.session.release()
    } catch {
      /* ignore */
    }
    cached = null
  }

  let bytes: ArrayBuffer | null = await fetchModelBytes(signal, onProgress)
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  onProgress?.({
    stage: 'load',
    progress: 92,
    label: 'Loading matte model into memory…',
  })
  await yieldToBrowser(profile.isIOS ? 32 : 0)

  const ort = await getOrt()
  // Matte is tiny — prefer WASM on iOS/Safari for steadier RAM; WebGPU elsewhere.
  const preferWebGpu =
    !profile.isIOS &&
    !profile.forceWasmInpaint &&
    profile.hasWebGPU &&
    !profile.webgpuSoftware
  const providers = preferWebGpu ? ['webgpu', 'wasm'] : ['wasm']

  let session: InferenceSession
  let device: string
  try {
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: providers,
    })
    device = preferWebGpu ? 'webgpu|wasm' : 'wasm'
  } catch (err) {
    if (preferWebGpu) {
      console.warn('WebGPU matte session failed, retrying WASM…', err)
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
      })
      device = 'wasm'
    } else {
      throw err
    }
  }
  bytes = null

  cached = { key, session, device }
  await yieldToBrowser(profile.isIOS ? 48 : 0)
  return { session, device }
}

/** Squash to 320², ImageNet-normalize into reusable NCHW buffer. */
function canvasToU2NetInput(
  source: HTMLCanvasElement,
  out?: Float32Array,
): Float32Array {
  const scratch = document.createElement('canvas')
  scratch.width = SIZE
  scratch.height = SIZE
  const ctx = scratch.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('2D canvas unavailable for matte.')
  // rembg / edgetools contract: squash without preserving aspect.
  ctx.drawImage(source, 0, 0, SIZE, SIZE)
  const img = ctx.getImageData(0, 0, SIZE, SIZE)
  const data = img.data
  const tensor =
    out && out.length >= 3 * SIZE * SIZE
      ? out
      : new Float32Array(3 * SIZE * SIZE)
  const plane = SIZE * SIZE
  for (let i = 0; i < plane; i++) {
    const p = i * 4
    const r = data[p] / 255
    const g = data[p + 1] / 255
    const b = data[p + 2] / 255
    tensor[i] = (r - MEAN[0]) / STD[0]
    tensor[plane + i] = (g - MEAN[1]) / STD[1]
    tensor[plane * 2 + i] = (b - MEAN[2]) / STD[2]
  }
  scratch.width = 0
  scratch.height = 0
  return tensor
}

function minMaxNormalize(src: Float32Array): Float32Array {
  let min = Infinity
  let max = -Infinity
  for (let i = 0; i < src.length; i++) {
    const v = src[i]
    if (v < min) min = v
    if (v > max) max = v
  }
  const range = Math.max(1e-6, max - min)
  const out = new Float32Array(src.length)
  for (let i = 0; i < src.length; i++) {
    out[i] = (src[i] - min) / range
  }
  return out
}

/** Bilinear upsample 320² saliency → target W×H. */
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
        src[y0 * srcW + x0] * (1 - tx) * (1 - ty) +
        src[y0 * srcW + x1] * tx * (1 - ty) +
        src[y1 * srcW + x0] * (1 - tx) * ty +
        src[y1 * srcW + x1] * tx * ty
      out[y * dstW + x] = a
    }
  }
  return out
}

/**
 * Estimate a soft subject alpha matte at `outWidth`×`outHeight`
 * (typically depth-map resolution).
 */
export async function estimateSubjectMatte(
  source: HTMLCanvasElement,
  outWidth: number,
  outHeight: number,
  profile: DeviceProfile,
  options?: {
    signal?: AbortSignal
    onProgress?: (p: MatteProgress) => void
  },
): Promise<MatteResult> {
  const { session, device } = await loadSession(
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
    label: 'Estimating soft subject matte…',
  })
  await yieldToBrowser(profile.isIOS ? 24 : 0)

  const ort = await getOrt()
  const inputData = canvasToU2NetInput(source)
  const inputName = session.inputNames[0] ?? 'input.1'
  const inputFeed = new ort.Tensor('float32', inputData, [1, 3, SIZE, SIZE])

  let result: Awaited<ReturnType<InferenceSession['run']>>
  try {
    result = await session.run({ [inputName]: inputFeed })
  } finally {
    disposeTensor(inputFeed)
  }

  const outName = session.outputNames[0]
  const tensor = result[outName]
  if (!tensor) throw new Error('Matte model returned no output.')
  const raw = Float32Array.from(tensor.data as Float32Array)
  disposeTensor(tensor)

  const normalized = minMaxNormalize(raw)
  const alpha = upsampleAlpha(normalized, SIZE, SIZE, outWidth, outHeight)

  options?.onProgress?.({
    stage: 'done',
    progress: 100,
    label: 'Matte ready',
  })

  return {
    alpha,
    width: outWidth,
    height: outHeight,
    modelId: `${MODEL.id}/${MODEL.file}`,
    label: MODEL.label,
    approxMb: MODEL.approxMb,
    device,
  }
}

export function matteModelLabel(): string {
  return MODEL.label
}

export function matteModelApproxMb(): number {
  return MODEL.approxMb
}

/** Release cached matte session (call before loading LaMa). */
export async function disposeMatte(): Promise<void> {
  if (!cached) return
  try {
    await cached.session.release()
  } catch {
    /* ignore */
  }
  cached = null
}
