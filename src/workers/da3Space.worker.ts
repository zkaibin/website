/// <reference lib="webworker" />
/**
 * Ephemeral isolated Web Worker for on-device multi-view 3D Space reconstruction
 * using `onnx-community/depth-anything-v3-small` (~100 MB ONNX, Apache-2.0).
 *
 * Predicts pose-consistent multi-view depth, geometric confidence, camera
 * extrinsics (w2c), and camera intrinsics (K) in a single forward pass with
 * zero uploads and zero cloud quota limits.
 *
 * Runs full end-to-end (create + run + GPU readback + output validation)
 * fallback from WebGPU to WASM so desktop browsers whose WebGPU driver rejects
 * DA3's Resize/Einsum/ScatterND shaders or buffer sizes automatically recover
 * on local WASM without failing. Terminated immediately afterward by
 * `runIsolatedWorker` so iOS Safari / WebKit reclaims 100% of WASM memory
 * before Spark initializes WebGL2.
 */

import type { DeviceProfile } from '../lib/device'
import { fetchBinarySingleBuffer, settleMemory } from '../lib/memory'
import {
  computeSafeAttentionChunks,
  rewriteAttentionQChunks,
} from '../lib/onnxAttentionChunker'
import {
  buildDa3ExecutionAttempts,
  readOrtFloat32Tensor,
  validateDa3Outputs,
  type Da3RawOutputs,
  type OrtTensorLike,
} from '../space/da3Execution'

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
    // so multi-view attention fits inside both iPhone Safari RAM and WebGPU buffer caps.
    let chunkedOnnxBytes: Uint8Array | null = null
    let rewrittenBlocks = 0
    let activeChunks = 1
    try {
      const rewritten = rewriteAttentionQChunks(rawOnnxBytes, targetChunks)
      if (rewritten.rewrittenBlocks > 0) {
        chunkedOnnxBytes = rewritten.bytes
        rewrittenBlocks = rewritten.rewrittenBlocks
        activeChunks = rewritten.numChunks
      }
    } catch {
      chunkedOnnxBytes = null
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

    const ort = await import('onnxruntime-web/webgpu')
    try {
      ort.env.wasm.numThreads = 1
      ort.env.wasm.proxy = false
    } catch {
      /* ignore */
    }

    const attempts = buildDa3ExecutionAttempts({
      useGpu,
      hasChunkedGraph: Boolean(chunkedOnnxBytes && rewrittenBlocks > 0),
    })

    let finalOutputs: Da3RawOutputs | null = null
    let finalDevice = 'wasm'
    let finalChunks = 1
    let finalRewrittenBlocks = 0
    let lastError: unknown = null

    for (let aIdx = 0; aIdx < attempts.length; aIdx++) {
      const attempt = attempts[aIdx]!
      const isLastAttempt = aIdx === attempts.length - 1
      const graphBytes = attempt.useChunkedGraph
        ? (chunkedOnnxBytes ?? rawOnnxBytes)
        : rawOnnxBytes
      if (!graphBytes) continue

      // On constrained devices (iOS/mobile, where useGpu is false), release outer
      // weight references before session.run() to minimize peak RAM. On desktop,
      // keep bytes resident across WebGPU -> WASM fallback; reload from Cache API
      // if previously released or detached by a failed provider.
      if (!dataBytes || dataBytes.byteLength === 0) {
        dataBytes = await fetchCachedBinary(hfUrl(DATA_FILE), () => {})
      }
      if (graphBytes.byteLength === 0) {
        rawOnnxBytes = await fetchCachedBinary(hfUrl(ONNX_FILE), () => {})
      }
      const activeGraphBytes = attempt.useChunkedGraph
        ? (chunkedOnnxBytes && chunkedOnnxBytes.byteLength > 0
            ? chunkedOnnxBytes
            : rawOnnxBytes)
        : rawOnnxBytes
      if (!activeGraphBytes || activeGraphBytes.byteLength === 0) continue

      const externalDataEntries: Array<{ path: string; data: Uint8Array }> = [
        { path: DATA_EXT_PATH, data: dataBytes },
      ]
      if (constrained && isLastAttempt) {
        dataBytes = null
      }

      const attemptChunks = attempt.useChunkedGraph ? activeChunks : 1
      const attemptRewritten = attempt.useChunkedGraph ? rewrittenBlocks : 0

      postStage(
        'da3-space:create-session',
        `Creating ORT session (${attempt.label}, Q-chunks=${attemptChunks})`,
        attempt.ep,
      )
      postProgress({
        stage: 'load',
        progress: aIdx === 0 ? 44 : 47,
        label:
          aIdx === 0
            ? `Preparing ${attempt.ep === 'webgpu' ? 'WebGPU' : 'WASM'} multi-view 3D session…`
            : `WebGPU unavailable for this model — retrying on local WASM…`,
      })
      await settleMemory(constrained, constrained ? 90 : 8)

      const opts: Record<string, unknown> = {
        executionProviders: attempt.providers,
        executionMode: 'sequential',
        externalData: externalDataEntries,
        enableMemPattern: true,
        graphOptimizationLevel: 'all',
        preferredOutputLocation: 'cpu',
      }
      if (constrained) {
        opts.enableCpuMemArena = false
      }

      let feed: import('onnxruntime-web').Tensor | null = null
      try {
        session = await ort.InferenceSession.create(activeGraphBytes, opts)
        externalDataEntries.length = 0

        if (constrained) {
          // Drop JS copies of weights before WASM activations allocate on iPhone Safari.
          dataBytes = null
          if (isLastAttempt) {
            chunkedOnnxBytes = null
            rawOnnxBytes = null
          }
          await settleMemory(true, profile.isIOS ? 140 : 80)
        }

        postStage(
          'da3-space:infer',
          `Running ${numViews}-view depth + pose inference (${width}×${height}, ${attempt.label})`,
          attempt.ep,
        )
        postProgress({
          stage: 'infer',
          progress: 50,
          label: `Estimating ${numViews}-view camera poses & depth (${width}×${height}, ${attempt.ep})…`,
        })

        const inputName = session.inputNames[0] ?? 'pixel_values'
        feed = new ort.Tensor('float32', pixelValues, [
          1,
          numViews,
          3,
          height,
          width,
        ])

        const outputs = await session.run({ [inputName]: feed })
        const depthTensor =
          outputs['predicted_depth'] ?? outputs[session.outputNames[0]!]
        const confTensor =
          outputs['confidence'] ?? outputs[session.outputNames[1]!]
        const extTensor =
          outputs['extrinsics'] ?? outputs[session.outputNames[2]!]
        const intTensor =
          outputs['intrinsics'] ?? outputs[session.outputNames[3]!]

        if (!depthTensor || !confTensor || !extTensor || !intTensor) {
          for (const t of Object.values(outputs)) {
            ;(t as unknown as { dispose?: () => void }).dispose?.()
          }
          throw new Error('On-device DA3 model returned incomplete outputs.')
        }

        const depths = await readOrtFloat32Tensor(
          depthTensor as unknown as OrtTensorLike,
        )
        const confidences = await readOrtFloat32Tensor(
          confTensor as unknown as OrtTensorLike,
        )
        const extrinsics = await readOrtFloat32Tensor(
          extTensor as unknown as OrtTensorLike,
        )
        const intrinsics = await readOrtFloat32Tensor(
          intTensor as unknown as OrtTensorLike,
        )

        for (const t of Object.values(outputs)) {
          ;(t as unknown as { dispose?: () => void }).dispose?.()
        }

        const candidate: Da3RawOutputs = {
          depths,
          confidences,
          extrinsics,
          intrinsics,
        }
        validateDa3Outputs(candidate, numViews, width, height)

        finalOutputs = candidate
        finalDevice = attempt.ep
        finalChunks = attemptChunks
        finalRewrittenBlocks = attemptRewritten
        break
      } catch (err) {
        lastError = err
        externalDataEntries.length = 0
        console.warn(`[da3Space] Attempt ${attempt.label} failed:`, err)
      } finally {
        ;(feed as unknown as { dispose?: () => void } | null)?.dispose?.()
        feed = null
        if (session) {
          try {
            await session.release()
          } catch {
            /* ignore */
          }
          session = null
        }
      }
    }

    chunkedOnnxBytes = null
    rawOnnxBytes = null
    dataBytes = null

    if (!finalOutputs) {
      throw lastError instanceof Error
        ? lastError
        : new Error('On-device 3DGS model inference failed.')
    }

    const result: Da3SpaceWorkerResult = {
      depths: finalOutputs.depths,
      confidences: finalOutputs.confidences,
      extrinsics: finalOutputs.extrinsics,
      intrinsics: finalOutputs.intrinsics,
      device: finalDevice,
      modelId: MODEL_ID,
      attentionChunks: finalChunks,
      rewrittenBlocks: finalRewrittenBlocks,
    }
    ctx.postMessage({ type: 'result', result }, [
      finalOutputs.depths.buffer,
      finalOutputs.confidences.buffer,
      finalOutputs.extrinsics.buffer,
      finalOutputs.intrinsics.buffer,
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
