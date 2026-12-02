/**
 * Foreground subject cutout via onnxruntime-web for TripoSR on-device 3D.
 * Primary: BiRefNet Lite 512 fp16 (~94 MB) for clean hair/detail silhouettes.
 * Fallback: U²-Net-p (~4.4 MB) if BiRefNet fails on low-memory devices.
 *
 * Runs inside an ephemeral Web Worker when supported and terminates immediately
 * afterward so WebKit unmaps 100% of its ~300–400 MB WASM heap before TripoSR loads.
 */

import type { DeviceProfile } from './device'
import {
  fetchBinarySingleBuffer,
  releaseCanvas,
  settleMemory,
  yieldToBrowser,
} from './memory'
import { updateStageBreadcrumb } from './diagnostics'
import { runIsolatedWorker } from './workerRunner'
import type { MatteWorkerRequest, MatteWorkerResult } from '../workers/matte.worker'

export type MatteKind = 'u2netp' | 'rmbg-1.4' | 'birefnet-lite'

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
    logits: boolean
    mean: [number, number, number]
    std: [number, number, number]
    preferWasm?: boolean
  }
> = {
  u2netp: {
    id: 'edgetools/u2netp',
    file: 'u2netp.onnx',
    label: 'U²-Net-p',
    approxMb: 4.4,
    size: 320,
    logits: false,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
  },
  'rmbg-1.4': {
    id: 'briaai/RMBG-1.4',
    file: 'onnx/model_quantized.onnx',
    label: 'RMBG-1.4',
    approxMb: 42.3,
    size: 1024,
    logits: false,
    mean: [0.5, 0.5, 0.5],
    std: [1, 1, 1],
    preferWasm: true,
  },
  'birefnet-lite': {
    id: 'studioludens/birefnet-lite-512',
    file: 'onnx/model_fp16.onnx',
    label: 'BiRefNet Lite',
    approxMb: 94,
    size: 512,
    logits: true,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
  },
}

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
    ;(t as OrtTensor & { dispose?: () => void }).dispose?.()
  } catch {
    /* ignore */
  }
}

/**
 * BiRefNet Lite 512 fp16 peaks at ~2,138 MB of WebAssembly.Memory during CPU/WASM
 * inference (unavoidable jetsam at `matte:infer` on iPhone Safari/WebKit).
 * Desktop/WebGPU can run BiRefNet Lite; iOS/WASM-forced paths avoid it.
 */
export function canUseBiRefNet(profile: DeviceProfile): boolean {
  if (profile.isIOS || profile.forceWasmML) {
    return false
  }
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

/**
 * RMBG-1.4 int8 (42.3 MB, 1024²) is a pure CNN IS-Net with ~547 MB WASM peak
 * (415 MB lower than the Q-chunked TripoSR encoder), giving razor-sharp hair,
 * hand, and thin-object cutouts on both Desktop and iPhone Safari.
 */
export function canUseRmbg14(_profile: DeviceProfile): boolean {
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

export function preferredMatteKind(profile: DeviceProfile): MatteKind {
  return canUseRmbg14(profile) ? 'rmbg-1.4' : 'u2netp'
}

/** Squash to model size, normalize into NCHW. */
function canvasToMatteInput(
  source: HTMLCanvasElement,
  size: number,
  mean: [number, number, number],
  std: [number, number, number],
): Float32Array {
  const scratch = document.createElement('canvas')
  scratch.width = size
  scratch.height = size
  try {
    const ctx = scratch.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw new Error('2D canvas unavailable for matte.')
    ctx.drawImage(source, 0, 0, size, size)
    const img = ctx.getImageData(0, 0, size, size)
    const data = img.data
    const tensor = new Float32Array(3 * size * size)
    const plane = size * size
    const m0 = mean[0]
    const m1 = mean[1]
    const m2 = mean[2]
    const s0 = std[0]
    const s1 = std[1]
    const s2 = std[2]
    for (let i = 0; i < plane; i++) {
      const p = i * 4
      const r = data[p]! / 255
      const g = data[p + 1]! / 255
      const b = data[p + 2]! / 255
      tensor[i] = (r - m0) / s0
      tensor[plane + i] = (g - m1) / s1
      tensor[plane * 2 + i] = (b - m2) / s2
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
  const inputNchw = canvasToMatteInput(source, m.size, m.mean, m.std)

  if (profile.useIsolatedWorkers && typeof Worker !== 'undefined') {
    const req: MatteWorkerRequest = {
      inputNchw,
      size: m.size,
      kind,
      profile,
    }
    const res = await runIsolatedWorker<
      MatteWorkerRequest,
      MatteProgress,
      MatteWorkerResult
    >({
      workerKind: 'matte',
      createWorker: () =>
        new Worker(new URL('../workers/matte.worker.ts', import.meta.url), {
          type: 'module',
        }),
      request: req,
      transfer: [inputNchw.buffer],
      signal: options?.signal,
      onProgress: options?.onProgress,
    })

    const alpha =
      res.width === outWidth && res.height === outHeight
        ? res.alpha
        : upsampleAlpha(res.alpha, res.width, res.height, outWidth, outHeight)

    return {
      alpha,
      width: outWidth,
      height: outHeight,
      modelId: res.modelId,
      label: res.label,
      approxMb: res.approxMb,
      device: res.device,
      kind: res.kind,
    }
  }

  return estimateSubjectMatteMainThread(
    inputNchw,
    outWidth,
    outHeight,
    profile,
    kind,
    options,
  )
}

async function estimateSubjectMatteMainThread(
  inputData: Float32Array,
  outWidth: number,
  outHeight: number,
  profile: DeviceProfile,
  kind: MatteKind,
  options?: {
    signal?: AbortSignal
    onProgress?: (p: MatteProgress) => void
  },
): Promise<MatteResult> {
  const m = MODELS[kind]
  const key = `${m.id}/${m.file}`

  let session: InferenceSession
  let device: string
  if (cached?.key === key) {
    session = cached.session
    device = cached.device
  } else {
    await disposeMatte()
    updateStageBreadcrumb('matte:download', `${m.label} (~${m.approxMb} MB)`)
    let bytes: Uint8Array | null = await fetchBinarySingleBuffer(
      modelUrl(kind),
      options?.signal,
      (received, total) => {
        const frac = total > 0 ? received / total : 0
        options?.onProgress?.({
          stage: 'download',
          progress: Math.max(3, Math.min(88, Math.round(frac * 88))),
          label: `Downloading ${m.label}… ${Math.round(frac * 100)}%`,
        })
      },
    )
    if (options?.signal?.aborted) {
      bytes = null
      throw new DOMException('Aborted', 'AbortError')
    }

    updateStageBreadcrumb('matte:create-session', `Main-thread session (${m.label})`)
    await yieldToBrowser(profile.isIOS ? 32 : 0)

    const ort = await getOrt()
    const preferWebGpu =
      !m.preferWasm &&
      !profile.forceWasmML &&
      profile.hasWebGPU &&
      !profile.webgpuSoftware
    const lowPeak = profile.isIOS || profile.forceWasmML || profile.isMobile
    const makeOpts = (providers: string[]): Record<string, unknown> => {
      const opts: Record<string, unknown> = {
        executionProviders: providers,
        // Keep enableMemPattern=true so ORT reuses activation buffers across layers.
        enableMemPattern: true,
      }
      if (lowPeak) {
        opts.enableCpuMemArena = false
      }
      return opts
    }

    try {
      try {
        session = await ort.InferenceSession.create(
          bytes,
          makeOpts(preferWebGpu ? ['webgpu', 'wasm'] : ['wasm']),
        )
        device = preferWebGpu ? 'webgpu|wasm' : 'wasm'
      } catch (err) {
        if (preferWebGpu) {
          session = await ort.InferenceSession.create(bytes, makeOpts(['wasm']))
          device = 'wasm'
        } else {
          throw err
        }
      }
    } finally {
      bytes = null
    }
    cached = { key, kind, session, device }
    await settleMemory(lowPeak, profile.isIOS ? 48 : 0)
  }

  updateStageBreadcrumb('matte:infer', `Running ${m.label}`, { ep: device })
  const ort = await getOrt()
  const size = m.size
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

  options?.onProgress?.({ stage: 'done', progress: 100, label: 'Matte ready' })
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

/** Release any main-thread cached matte session (no-op when isolated worker ran). */
export async function disposeMatte(): Promise<void> {
  if (!cached) return
  try {
    await cached.session.release()
  } catch {
    /* ignore */
  }
  cached = null
}
