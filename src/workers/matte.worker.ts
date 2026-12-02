/// <reference lib="webworker" />
/**
 * Ephemeral isolated Web Worker for subject cutout (BiRefNet Lite / U²-Net-p).
 * Receives pre-normalized NCHW float32 input so zero DOM/canvas APIs are needed.
 * Caller calls worker.terminate() immediately after receiving the alpha mask so
 * WebKit unmaps 100% of the matte WASM heap (~300–400 MB) before TripoSR loads.
 */

import type { DeviceProfile } from '../lib/device'
import type { MatteKind, MatteProgress } from '../lib/matte'
import { fetchBinarySingleBuffer, settleMemory, yieldToBrowser } from '../lib/memory'

export interface MatteWorkerRequest {
  inputNchw: Float32Array
  size: number
  kind: MatteKind
  profile: DeviceProfile
}

export interface MatteWorkerResult {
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
  },
  'rmbg-1.4': {
    id: 'briaai/RMBG-1.4',
    file: 'onnx/model_quantized.onnx',
    label: 'RMBG-1.4',
    approxMb: 42.3,
    size: 1024,
    logits: false,
    preferWasm: true,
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

const ctx = self as unknown as DedicatedWorkerGlobalScope

function postStage(stage: string, detail = '', ep?: string): void {
  ctx.postMessage({ type: 'stage', stage, detail, ep })
}

function postProgress(progress: MatteProgress): void {
  ctx.postMessage({ type: 'progress', progress })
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

ctx.onmessage = async (ev: MessageEvent<MatteWorkerRequest>) => {
  const { inputNchw, size, kind, profile } = ev.data
  const m = MODELS[kind]
  const url = `${HF}/${m.id}/resolve/main/${m.file}`

  try {
    postStage('matte:download', `${m.label} (~${m.approxMb} MB)`)
    postProgress({
      stage: 'download',
      progress: 2,
      label: `Downloading ${m.label} (~${m.approxMb} MB, first visit)…`,
    })

    let bytes: Uint8Array | null = await fetchBinarySingleBuffer(
      url,
      undefined,
      (received, total) => {
        const frac = total > 0 ? received / total : 0
        postProgress({
          stage: 'download',
          progress: Math.max(3, Math.min(88, Math.round(frac * 88))),
          label: `Downloading ${m.label}… ${Math.round(frac * 100)}%`,
        })
      },
    )

    postStage('matte:create-session', `Creating ORT session (${m.label})`)
    postProgress({
      stage: 'load',
      progress: 92,
      label: `Loading ${m.label} into memory…`,
    })
    await yieldToBrowser(profile.isIOS ? 24 : 0)

    const ort = await import('onnxruntime-web/webgpu')
    try {
      ort.env.wasm.numThreads = 1
      ort.env.wasm.proxy = false
    } catch {
      /* ignore */
    }

    const preferWebGpu =
      !m.preferWasm &&
      !profile.forceWasmML &&
      profile.hasWebGPU &&
      !profile.webgpuSoftware
    const lowPeak = profile.isIOS || profile.forceWasmML || profile.isMobile

    const makeOpts = (providers: string[]): Record<string, unknown> => {
      const opts: Record<string, unknown> = {
        executionProviders: providers,
        enableMemPattern: true,
      }
      if (lowPeak) {
        opts.enableCpuMemArena = false
      }
      return opts
    }

    let session: import('onnxruntime-web').InferenceSession
    let device: string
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

    postStage('matte:infer', `Running ${m.label} (${size}²)`, device)
    postProgress({
      stage: 'infer',
      progress: 95,
      label: `Cutting out subject (${m.label})…`,
    })
    await settleMemory(lowPeak, profile.isIOS ? 32 : 0)

    const inputName = session.inputNames[0] ?? 'input'
    const inputFeed = new ort.Tensor('float32', inputNchw, [1, 3, size, size])
    let result: Awaited<ReturnType<typeof session.run>>
    try {
      result = await session.run({ [inputName]: inputFeed })
    } finally {
      ;(inputFeed as unknown as { dispose?: () => void }).dispose?.()
    }

    const outName = session.outputNames[0]!
    const tensor = result[outName]
    if (!tensor) throw new Error('Matte model returned no output.')
    const dims = (tensor as unknown as { dims?: number[] }).dims
    const raw = Float32Array.from(tensor.data as Float32Array)
    ;(tensor as unknown as { dispose?: () => void }).dispose?.()

    try {
      await session.release()
    } catch {
      /* ignore */
    }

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

    const alpha = m.logits ? sigmoidNormalize(raw) : minMaxNormalize(raw)

    postProgress({
      stage: 'done',
      progress: 100,
      label: 'Matte ready',
    })

    const out: MatteWorkerResult = {
      alpha,
      width: srcW,
      height: srcH,
      modelId: `${m.id}/${m.file}`,
      label: m.label,
      approxMb: m.approxMb,
      device,
      kind,
    }
    ctx.postMessage({ type: 'result', result: out }, [alpha.buffer])
  } catch (err) {
    ctx.postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : 'Subject cutout failed.',
    })
  }
}
