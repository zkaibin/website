import { countHoles, fillHoleColors, prepareInpaintInput } from '../lib/inpaintPrep'
import { runIsolatedWorker } from '../lib/workerRunner'
import type {
  InpaintProgress,
  InpaintWorkerRequest,
  InpaintWorkerResult,
} from '../workers/inpaint.worker'

/**
 * Fill the occluded Hero background colours with MI-GAN. Returns interleaved RGB for hole
 * pixels at Hero resolution, or null when there is nothing to fill.
 */
export async function inpaintHeroHoles(params: {
  rgba: Uint8ClampedArray
  width: number
  height: number
  holeMask: Uint8Array
  signal?: AbortSignal
  onProgress?: (p: InpaintProgress) => void
}): Promise<Uint8Array | null> {
  if (countHoles(params.holeMask) === 0) return null

  const input = prepareInpaintInput(params.rgba, params.width, params.height, params.holeMask)
  const result = await runIsolatedWorker<
    InpaintWorkerRequest,
    InpaintProgress,
    InpaintWorkerResult
  >({
    workerKind: 'inpaint',
    createWorker: () =>
      new Worker(new URL('../workers/inpaint.worker.ts', import.meta.url), {
        type: 'module',
      }),
    request: { input },
    transfer: [input.image.buffer as ArrayBuffer, input.mask.buffer as ArrayBuffer],
    signal: params.signal,
    onProgress: params.onProgress,
  })

  return fillHoleColors(
    result.output,
    result.width,
    result.height,
    params.width,
    params.height,
    params.holeMask,
  )
}
