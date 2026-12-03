/// <reference lib="webworker" />
/**
 * Ephemeral isolated Web Worker for on-device multi-view 3D Space reconstruction
 * using `onnx-community/depth-anything-v3-small` (~100 MB ONNX, Apache-2.0).
 *
 * Predicts pose-consistent multi-view depth, geometric confidence, camera
 * extrinsics (w2c), and camera intrinsics (K) in a single forward pass with
 * zero uploads and zero cloud quota limits. Terminated immediately afterward
 * by `runIsolatedWorker` so iOS Safari / WebKit reclaims 100% of WASM memory
 * before Spark initializes WebGL2.
 */

import type { DeviceProfile } from '../lib/device'
import { fetchBinarySingleBuffer, settleMemory } from '../lib/memory'
import {
  computeSafeAttentionChunks,
  rewriteAttentionQChunks,
} from '../lib/onnxAttentionChunker'

export interface Da3SpaceProgress {
  stage: 'download' | 'load' | 'infer' | 'hero-depth' | 'synthesize' | 'done'
  progress: number
  label: string
}

export interface Da3SpaceWorkerRequest {
  /** ImageNet-normalized [1, numViews, 3, height, width] float32 tensor */
  pixelValues: Float32Array
  numViews: number
  height: number
  width: number
  /** Optional override for Q-chunked attention count (auto-computed if omitted) */
  attentionChunks?: number
  profile: DeviceProfile
}

export interface Da3SpaceWorkerResult {
  depths: Float32Array
  confidences: Float32Array
  extrinsics: Float32Array
  intrinsics: Float32Array
  device: string
  modelId: string
  attentionChunks: number
  rewrittenBlocks: number
}

const MODEL_ID = 'onnx-community/depth-anything-v3-small'
const CACHE_NAME = 'photo3d-da3-space-v1'
const ONNX_FILE = 'onnx/model.onnx'
const DATA_FILE = 'onnx/model.onnx_data'
const DATA_EXT_PATH = 'model.onnx_data'
const APPROX_MB = 100

const ctx = self as unknown as DedicatedWorkerGlobalScope

function hfUrl(file: string): string {
  return `https://huggingface.co/${MODEL_ID}/resolve/main/${file}`
}

function postStage(stage: string, detail = '', ep?: string): void {
  ctx.postMessage({ type: 'stage', stage, detail, ep })
}

function postProgress(progress: Da3SpaceProgress): void {
  ctx.postMessage({ type: 'progress', progress })
}

async function fetchCachedBinary(
  url: string,
  onProgress: (received: number, total: number) => void,
): Promise<Uint8Array> {
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME)
      const hit = await cache.match(url)
      if (hit && hit.ok) {
        const ab = await hit.arrayBuffer()
        onProgress(ab.byteLength, ab.byteLength)
        return new Uint8Array(ab)
      }
    } catch {
      /* Cache API unavailable (e.g. private browsing) */
    }
  }

  const bytes = await fetchBinarySingleBuffer(url, undefined, onProgress)

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME)
      const copy = new Uint8Array(bytes.byteLength)
      copy.set(bytes)
      await cache.put(
        url,
        new Response(copy.buffer, {
          status: 200,
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(copy.byteLength),
          },
        }),
      )
    } catch {
      /* quota exceeded or opaque storage — continue without caching */
    }
  }

  return bytes
}

ctx.onmessage = async (ev: MessageEvent<Da3SpaceWorkerRequest>) => {
  const { pixelValues, numViews, height, width, profile } = ev.data
  const constrained =
    profile.isIOS || profile.isMobile || profile.preferFallback
  const useGpu =
    !profile.forceWasmML && profile.hasWebGPU && !profile.webgpuSoftware
  const targetChunks =
    ev.data.attentionChunks ?? computeSafeAttentionChunks(width, height)

  let session: import('onnxruntime-web').InferenceSession | null = null

  try {
    postStage('da3-space:download-graph', `Loading ${ONNX_FILE}`)
    postProgress({
      stage: 'download',
      progress: 6,
      label: `Loading on-device Depth Anything 3 Small (~${APPROX_MB} MB, cached locally)…`,
    })

    let rawOnnxBytes: Uint8Array | null = await fetchCachedBinary(
      hfUrl(ONNX_FILE),
      (r, t) => {
        const pct = 6 + Math.round((r / Math.max(1, t)) * 4)
        postProgress({
          stage: 'download',
          progress: Math.min(10, pct),
          label: 'Loading on-device 3DGS graph…',
        })
      },
    )

    // Rewrite unfused ViT MatMul->Softmax->MatMul attention blocks into Q-chunks
    // so higher-resolution multi-view inference fits safely inside iPhone Safari RAM.
    let onnxBytes: Uint8Array | null = rawOnnxBytes
    let rewrittenBlocks = 0
    let activeChunks = 1
    try {
      const rewritten = rewriteAttentionQChunks(rawOnnxBytes, targetChunks)
      if (rewritten.rewrittenBlocks > 0) {
        onnxBytes = rewritten.bytes
        rewrittenBlocks = rewritten.rewrittenBlocks
        activeChunks = rewritten.numChunks
      }
    } catch {
      onnxBytes = rawOnnxBytes
      rewrittenBlocks = 0
      activeChunks = 1
    }

    postStage(
      'da3-space:download-weights',
      `Loading ${DATA_FILE} (~${APPROX_MB} MB${rewrittenBlocks > 0 ? `, Q-chunked ${rewrittenBlocks}×${activeChunks}` : ''})`,
    )
    let dataBytes: Uint8Array | null = await fetchCachedBinary(
      hfUrl(DATA_FILE),
      (r, t) => {
        const frac = r / Math.max(1, t)
        const pct = 10 + Math.round(frac * 32)
        postProgress({
          stage: 'download',
          progress: Math.min(42, pct),
          label:
            frac >= 0.99
              ? 'Model weights cached — initializing runtime…'
              : `Downloading on-device model… ${Math.round(frac * 100)}% (~${APPROX_MB} MB first run)`,
        })
      },
    )

    postStage(
      'da3-space:create-session',
      `Creating ORT session (${useGpu ? 'webgpu|wasm' : 'wasm'}, Q-chunks=${activeChunks})`,
      useGpu ? 'webgpu|wasm' : 'wasm',
    )
    postProgress({
      stage: 'load',
      progress: 44,
      label: `Preparing ${useGpu ? 'WebGPU' : 'WASM'} multi-view 3D session…`,
    })
    await settleMemory(constrained, constrained ? 90 : 8)

    const ort = await import('onnxruntime-web/webgpu')
    try {
      ort.env.wasm.numThreads = 1
      ort.env.wasm.proxy = false
    } catch {
      /* ignore */
    }

    const externalDataEntries: Array<{ path: string; data: Uint8Array }> = [
      { path: DATA_EXT_PATH, data: dataBytes },
    ]
    dataBytes = null

    const makeOptions = (providers: string[]): Record<string, unknown> => {
      const opts: Record<string, unknown> = {
        executionProviders: providers,
        executionMode: 'sequential',
        externalData: externalDataEntries,
        enableMemPattern: true,
        graphOptimizationLevel: 'all',
      }
      if (constrained) {
        opts.enableCpuMemArena = false
      }
      return opts
    }

    const createWithFallback = async (graphBytes: Uint8Array) => {
      try {
        const s = await ort.InferenceSession.create(
          graphBytes,
          makeOptions(useGpu ? ['webgpu', 'wasm'] : ['wasm']),
        )
        return { session: s, device: useGpu ? 'webgpu' : 'wasm' }
      } catch (err) {
        if (useGpu) {
          const s = await ort.InferenceSession.create(
            graphBytes,
            makeOptions(['wasm']),
          )
          return { session: s, device: 'wasm' }
        }
        throw err
      }
    }

    let device: string
    try {
      try {
        const created = await createWithFallback(onnxBytes)
        session = created.session
        device = created.device
      } catch (err) {
        // Defensive fallback to unrewritten graph if ORT rejects rewritten Split
        if (rewrittenBlocks > 0 && rawOnnxBytes) {
          rewrittenBlocks = 0
          activeChunks = 1
          const created = await createWithFallback(rawOnnxBytes)
          session = created.session
          device = created.device
        } else {
          throw err
        }
      }
    } finally {
      onnxBytes = null
      rawOnnxBytes = null
      externalDataEntries.length = 0
    }

    await settleMemory(constrained, profile.isIOS ? 140 : constrained ? 80 : 8)

    postStage(
      'da3-space:infer',
      `Running ${numViews}-view depth + pose inference (${width}×${height}, Q-chunks=${activeChunks})`,
      device,
    )
    postProgress({
      stage: 'infer',
      progress: 50,
      label: `Estimating ${numViews}-view camera poses & depth (${width}×${height}, ${device})…`,
    })

    const inputName = session.inputNames[0] ?? 'pixel_values'
    const feed = new ort.Tensor('float32', pixelValues, [
      1,
      numViews,
      3,
      height,
      width,
    ])

    let depths: Float32Array
    let confidences: Float32Array
    let extrinsics: Float32Array
    let intrinsics: Float32Array

    try {
      const outputs = await session.run({ [inputName]: feed })
      const depthTensor = outputs['predicted_depth'] ?? outputs[session.outputNames[0]!]
      const confTensor = outputs['confidence'] ?? outputs[session.outputNames[1]!]
      const extTensor = outputs['extrinsics'] ?? outputs[session.outputNames[2]!]
      const intTensor = outputs['intrinsics'] ?? outputs[session.outputNames[3]!]

      if (!depthTensor || !confTensor || !extTensor || !intTensor) {
        throw new Error('On-device DA3 model returned incomplete outputs.')
      }

      depths = Float32Array.from(depthTensor.data as Float32Array)
      confidences = Float32Array.from(confTensor.data as Float32Array)
      extrinsics = Float32Array.from(extTensor.data as Float32Array)
      intrinsics = Float32Array.from(intTensor.data as Float32Array)

      for (const t of Object.values(outputs)) {
        ;(t as unknown as { dispose?: () => void }).dispose?.()
      }
    } finally {
      ;(feed as unknown as { dispose?: () => void }).dispose?.()
      try {
        await session.release()
      } catch {
        /* ignore */
      }
      session = null
    }

    const result: Da3SpaceWorkerResult = {
      depths,
      confidences,
      extrinsics,
      intrinsics,
      device,
      modelId: MODEL_ID,
      attentionChunks: activeChunks,
      rewrittenBlocks,
    }
    ctx.postMessage({ type: 'result', result }, [
      depths.buffer,
      confidences.buffer,
      extrinsics.buffer,
      intrinsics.buffer,
    ])
  } catch (err) {
    try {
      await session?.release()
    } catch {
      /* ignore */
    }
    ctx.postMessage({
      type: 'error',
      message:
        err instanceof Error
          ? err.message
          : 'On-device 3DGS model inference failed.',
    })
  }
}
