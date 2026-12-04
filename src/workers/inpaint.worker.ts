/// <reference lib="webworker" />
/**
 * Ephemeral isolated worker for on-device MI-GAN inpainting of occluded Hero background.
 * Runs after the DA3 / DA2 workers have terminated and is itself terminated as soon as
 * the result is posted, so its WASM heap is released before the next stage.
 */

import { fetchBinarySingleBuffer } from '../lib/memory'
import {
  MIGAN_MODEL_URL,
  type InpaintModelInput,
} from '../lib/inpaintPrep'

export interface InpaintProgress {
  stage: 'download' | 'infer'
  progress: number
  label: string
}

export interface InpaintWorkerRequest {
  input: InpaintModelInput
}

export interface InpaintWorkerResult {
  output: Uint8Array
  width: number
  height: number
}

const CACHE_NAME = 'photo3d-migan-v1'
const ctx = self as unknown as DedicatedWorkerGlobalScope

async function fetchCachedModel(
  onProgress: (received: number, total: number) => void,
): Promise<Uint8Array> {
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME)
      const hit = await cache.match(MIGAN_MODEL_URL)
      if (hit && hit.ok) {
        const ab = await hit.arrayBuffer()
        onProgress(ab.byteLength, ab.byteLength)
        return new Uint8Array(ab)
      }
    } catch {
      /* Cache API unavailable */
    }
  }

  const bytes = await fetchBinarySingleBuffer(MIGAN_MODEL_URL, undefined, onProgress)

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME)
      const copy = new Uint8Array(bytes.byteLength)
      copy.set(bytes)
      await cache.put(
        MIGAN_MODEL_URL,
        new Response(copy.buffer, {
          status: 200,
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      )
    } catch {
      /* quota exceeded — continue without caching */
    }
  }
  return bytes
}

ctx.onmessage = async (ev: MessageEvent<InpaintWorkerRequest>) => {
  const { image, mask, width, height } = ev.data.input
  let session: import('onnxruntime-web').InferenceSession | null = null
  try {
    ctx.postMessage({
      type: 'progress',
      progress: { stage: 'download', progress: 0, label: 'Loading MI-GAN inpainting (~28 MB, cached)…' },
    })
    const modelBytes = await fetchCachedModel((r, t) => {
      ctx.postMessage({
        type: 'progress',
        progress: {
          stage: 'download',
          progress: Math.round((r / Math.max(1, t)) * 100),
          label: 'Loading MI-GAN inpainting…',
        },
      })
    })

    const ort = await import('onnxruntime-web/webgpu')
    try {
      ort.env.wasm.numThreads = 1
      ort.env.wasm.proxy = false
    } catch {
      /* ignore */
    }

    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
    })

    ctx.postMessage({
      type: 'progress',
      progress: { stage: 'infer', progress: 50, label: 'Synthesizing occluded background…' },
    })
    const outputs = await session.run({
      image: new ort.Tensor('uint8', image, [1, 3, height, width]),
      mask: new ort.Tensor('uint8', mask, [1, 1, height, width]),
    })
    const raw = outputs[session.outputNames[0]!]!.data as Uint8Array
    const output = new Uint8Array(raw)
    ctx.postMessage({ type: 'result', result: { output, width, height } }, [output.buffer])
  } catch (err) {
    ctx.postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : 'MI-GAN inpainting failed.',
    })
  } finally {
    try {
      await session?.release()
    } catch {
      /* ignore */
    }
  }
}
