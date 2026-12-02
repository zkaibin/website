/// <reference lib="webworker" />
/**
 * Ephemeral isolated Web Worker for the TripoSR triplane encoder (~461 MB int8).
 * Runs in a fresh WASM heap (0 MB carried over from depth or matte), drops the
 * external data buffer as soon as InferenceSession.create() finishes, transfers
 * only the 1.97 MB triplane Float32Array back, and is immediately terminated so
 * WebKit unmaps 100% of the ~600+ MB encoder WASM heap before decoding/WebGL.
 */

import type { DeviceProfile } from '../lib/device'
import type { TripoProgress } from '../lib/tripoSR'
import { fetchBinarySingleBuffer, settleMemory } from '../lib/memory'
import { rewriteAttentionQChunks } from '../lib/onnxAttentionChunker'

export interface TripoEncoderRequest {
  imageTensor: Float32Array
  width: number
  height: number
  profile: DeviceProfile
}

export interface TripoEncoderResult {
  triplaneData: Float32Array
  device: string
}

const HF = 'https://huggingface.co'
const MODEL_ID = 'cgb/triposr-onnx-webgpu'
const TRIPLANE_FILE = 'triplane_q8.onnx'
const TRIPLANE_DATA = 'triplane_q8.onnx.data'
const APPROX_MB = 462

const ctx = self as unknown as DedicatedWorkerGlobalScope

function modelUrl(file: string): string {
  return `${HF}/${MODEL_ID}/resolve/main/${file}`
}

function postStage(stage: string, detail = '', ep?: string): void {
  ctx.postMessage({ type: 'stage', stage, detail, ep })
}

function postProgress(progress: TripoProgress): void {
  ctx.postMessage({ type: 'progress', progress })
}

ctx.onmessage = async (ev: MessageEvent<TripoEncoderRequest>) => {
  const { imageTensor, width, height, profile } = ev.data
  const constrained = profile.isIOS || profile.isMobile || profile.preferFallback
  const useGpu =
    !profile.forceWasmML && profile.hasWebGPU && !profile.webgpuSoftware

  let session: import('onnxruntime-web').InferenceSession | null = null

  try {
    postStage('tripo:encoder:download-graph', `Downloading ${TRIPLANE_FILE} (~0.8 MB)`)
    postProgress({
      stage: 'download',
      progress: 14,
      label: `Stage 2/5: Downloading TripoSR encoder (~${APPROX_MB} MB, first visit)…`,
    })

    let onnxBytes: Uint8Array | null = await fetchBinarySingleBuffer(
      modelUrl(TRIPLANE_FILE),
      undefined,
      (r, t) => {
        const pct = 14 + Math.round((r / Math.max(1, t)) * 3)
        postProgress({
          stage: 'download',
          progress: Math.min(17, pct),
          label: 'Stage 2/5: Downloading TripoSR graph…',
        })
      },
    )

    postStage(
      'tripo:encoder:download-weights',
      `Streaming ${TRIPLANE_DATA} (461 MB single buffer)`,
    )
    let dataBytes: Uint8Array | null = await fetchBinarySingleBuffer(
      modelUrl(TRIPLANE_DATA),
      undefined,
      (r, t) => {
        const frac = r / Math.max(1, t)
        const pct = 17 + Math.round(frac * 23)
        postProgress({
          stage: 'download',
          progress: Math.min(40, pct),
          label: `Stage 2/5: Downloading TripoSR weights… ${Math.round(frac * 100)}%`,
        })
      },
    )

    // On WASM / constrained devices, rewrite unfused 16×3072×3072 fp32 attention
    // blocks into 32 Q-chunks (3072 / 32 = 96 queries/chunk), dropping encoder WASM
    // inference peak from ~1,757 MB down to ~962 MB with ~5e-7 numerical parity.
    if (!useGpu || constrained) {
      postStage(
        'tripo:encoder:patch-attention',
        'Rewriting attention into 32 Q-chunks for low WASM peak',
      )
      const patched = rewriteAttentionQChunks(onnxBytes, 32)
      onnxBytes = patched.bytes
      postStage(
        'tripo:encoder:patch-attention',
        `Q-chunked ${patched.rewrittenBlocks} attention blocks (×${patched.numChunks})`,
      )
    }

    postStage(
      'tripo:encoder:create-session',
      `Creating ORT session (${useGpu ? 'webgpu|wasm' : 'wasm'})`,
      useGpu ? 'webgpu|wasm' : 'wasm',
    )
    postProgress({
      stage: 'load',
      progress: 41,
      label: 'Stage 2/5: Loading TripoSR encoder into memory…',
    })
    await settleMemory(constrained, constrained ? 120 : 8)

    const ort = await import('onnxruntime-web/webgpu')
    try {
      ort.env.wasm.numThreads = 1
      ort.env.wasm.proxy = false
    } catch {
      /* ignore */
    }

    const externalDataEntries: Array<{ path: string; data: Uint8Array }> = [
      { path: TRIPLANE_DATA, data: dataBytes },
    ]
    // Drop outer reference immediately so only externalDataEntries holds it during create().
    dataBytes = null

    const makeOptions = (providers: string[]): Record<string, unknown> => {
      const opts: Record<string, unknown> = {
        executionProviders: providers,
        executionMode: 'sequential',
        extra: { session: { disable_quant_qdq: '1' } },
        externalData: externalDataEntries,
        // Keep enableMemPattern=true and graphOptimizationLevel='all' so ORT reuses
        // activation buffers across layers & Q-chunks.
        enableMemPattern: true,
        graphOptimizationLevel: 'all',
      }
      if (constrained) {
        opts.enableCpuMemArena = false
      }
      return opts
    }

    let device: string
    try {
      try {
        session = await ort.InferenceSession.create(
          onnxBytes,
          makeOptions(useGpu ? ['webgpu', 'wasm'] : ['wasm']),
        )
        device = useGpu ? 'webgpu|wasm' : 'wasm'
      } catch (err) {
        if (useGpu) {
          session = await ort.InferenceSession.create(
            onnxBytes,
            makeOptions(['wasm']),
          )
          device = 'wasm'
        } else {
          throw err
        }
      }
    } finally {
      onnxBytes = null
      externalDataEntries.length = 0
    }

    // Settle so GC can reclaim the 461 MB JS externalData buffer BEFORE activations allocate.
    await settleMemory(constrained, profile.isIOS ? 180 : constrained ? 100 : 8)

    postStage('tripo:encoder:infer', 'Running triplane_q8 forward pass', device)
    postProgress({
      stage: 'encode',
      progress: 43,
      label: 'Stage 2/5: Encoding 3D triplane features…',
    })

    const inputName = session.inputNames[0] ?? 'image'
    const feed = new ort.Tensor('float32', imageTensor, [1, 3, width, height])
    let triplaneData: Float32Array
    try {
      const result = await session.run({ [inputName]: feed })
      const outName = session.outputNames[0]!
      const out = result[outName]!
      triplaneData = Float32Array.from(out.data as Float32Array)
      ;(out as unknown as { dispose?: () => void }).dispose?.()
    } finally {
      ;(feed as unknown as { dispose?: () => void }).dispose?.()
      try {
        await session.release()
      } catch {
        /* ignore */
      }
      session = null
    }

    const out: TripoEncoderResult = { triplaneData, device }
    ctx.postMessage({ type: 'result', result: out }, [triplaneData.buffer])
  } catch (err) {
    try {
      await session?.release()
    } catch {
      /* ignore */
    }
    ctx.postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : 'TripoSR encoder failed.',
    })
  }
}
