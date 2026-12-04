/// <reference lib="webworker" />
/**
 * Ephemeral isolated Web Worker for Depth Anything V2 (Transformers.js).
 * Runs single-pass (desktop) or serialized coarse + overlapping fine tiles (iOS)
 * using RawImage (no DOM / OffscreenCanvas required). Caller calls worker.terminate()
 * immediately on completion so WebKit unmaps 100% of Transformers.js WASM heap.
 */

import {
  env,
  pipeline,
  RawImage,
  type DepthEstimationPipeline,
  type ProgressCallback,
} from '@huggingface/transformers'
import type { DeviceProfile, QualityTier } from '../lib/device'
import {
  blendAlignedTileIntoBuffer,
  finalizeTiledDepth,
  fitAffineScaleShift,
  planDepthTiles,
  snapToPatchMultiple,
} from '../lib/depthTiling'
import { settleMemory, yieldToBrowser } from '../lib/memory'
import type { DepthProgress } from '../lib/depth'

env.allowLocalModels = false
env.useBrowserCache = true

export interface DepthWorkerRequest {
  rgba: Uint8ClampedArray
  width: number
  height: number
  profile: DeviceProfile
  preferredTier: QualityTier
}

export interface DepthWorkerResult {
  depth: Float32Array
  width: number
  height: number
  modelId: string
  tier: QualityTier
  device: string
  dtype: string
  tiled: boolean
  chunkCount: number
}

const MODELS: Record<
  QualityTier,
  { id: string; dtype: 'fp16' | 'q8' | 'q4'; label: string; approxMb: number }
> = {
  quality: {
    id: 'onnx-community/depth-anything-v2-base-ONNX',
    dtype: 'q8',
    label: 'Depth Anything V2 Base (q8)',
    approxMb: 140,
  },
  fallback: {
    id: 'onnx-community/depth-anything-v2-small-ONNX',
    dtype: 'fp16',
    label: 'Depth Anything V2 Small (fp16)',
    approxMb: 48,
  },
}

const ctx = self as unknown as DedicatedWorkerGlobalScope

function postStage(stage: string, detail = '', ep?: string): void {
  ctx.postMessage({ type: 'stage', stage, detail, ep })
}

function postProgress(progress: DepthProgress): void {
  ctx.postMessage({ type: 'progress', progress })
}

function pickDevice(profile: DeviceProfile): 'webgpu' | 'wasm' {
  if (profile.forceWasmML || !profile.hasWebGPU || profile.webgpuSoftware) {
    return 'wasm'
  }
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

/** Bilinear crop + resize of RGBA buffer into a new Uint8ClampedArray. */
function cropAndResizeRgba(
  src: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  sx: number,
  sy: number,
  sw: number,
  sh: number,
  dstW: number,
  dstH: number,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(dstW * dstH * 4)
  for (let y = 0; y < dstH; y++) {
    const fy = sy + ((y + 0.5) * sh) / dstH - 0.5
    const y0 = Math.max(0, Math.min(srcH - 1, Math.floor(fy)))
    const y1 = Math.min(srcH - 1, y0 + 1)
    const ty = Math.max(0, Math.min(1, fy - y0))
    for (let x = 0; x < dstW; x++) {
      const fx = sx + ((x + 0.5) * sw) / dstW - 0.5
      const x0 = Math.max(0, Math.min(srcW - 1, Math.floor(fx)))
      const x1 = Math.min(srcW - 1, x0 + 1)
      const tx = Math.max(0, Math.min(1, fx - x0))

      const w00 = (1 - tx) * (1 - ty)
      const w10 = tx * (1 - ty)
      const w01 = (1 - tx) * ty
      const w11 = tx * ty

      const i00 = (y0 * srcW + x0) * 4
      const i10 = (y0 * srcW + x1) * 4
      const i01 = (y1 * srcW + x0) * 4
      const i11 = (y1 * srcW + x1) * 4
      const o = (y * dstW + x) * 4

      out[o] = Math.round(
        src[i00]! * w00 + src[i10]! * w10 + src[i01]! * w01 + src[i11]! * w11,
      )
      out[o + 1] = Math.round(
        src[i00 + 1]! * w00 +
          src[i10 + 1]! * w10 +
          src[i01 + 1]! * w01 +
          src[i11 + 1]! * w11,
      )
      out[o + 2] = Math.round(
        src[i00 + 2]! * w00 +
          src[i10 + 2]! * w10 +
          src[i01 + 2]! * w01 +
          src[i11 + 2]! * w11,
      )
      out[o + 3] = 255
    }
  }
  return out
}

async function inferRaw(
  pipe: DepthEstimationPipeline,
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Promise<{ depth: Float32Array; width: number; height: number }> {
  const img = new RawImage(rgba, width, height, 4)
  const output = await pipe(img)
  const single = Array.isArray(output) ? output[0] : output
  const predicted = single.predicted_depth
  const [h, w] =
    predicted.dims.length === 2 ? predicted.dims : predicted.dims.slice(-2)
  const depth = normalizeDepth(predicted.data as Float32Array, predicted.size)
  return { depth, width: w, height: h }
}

ctx.onmessage = async (ev: MessageEvent<DepthWorkerRequest>) => {
  const { rgba, width, height, profile, preferredTier } = ev.data
  const tiers: QualityTier[] =
    preferredTier === 'quality' ? ['quality', 'fallback'] : ['fallback']
  const preferredDevice = pickDevice(profile)
  const devicesToTry: Array<'webgpu' | 'wasm'> =
    preferredDevice === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm']

  let lastError: unknown
  for (const tier of tiers) {
    const cfg = MODELS[tier]
    for (const device of devicesToTry) {
      let pipe: DepthEstimationPipeline | null = null

      try {
        postStage('depth:load', `${cfg.label} (~${cfg.approxMb} MB)`, device)
      postProgress({
        stage: 'download',
        progress: 2,
        label: `Fetching ${cfg.label} (~${cfg.approxMb} MB, first visit)…`,
      })

      const progressBridge: ProgressCallback = (data) => {
        if (
          (data.status === 'progress' || data.status === 'progress_total') &&
          typeof data.progress === 'number'
        ) {
          postProgress({
            stage: 'download',
            progress: Math.min(42, Math.max(4, Math.round(data.progress * 0.42))),
            label: `Downloading model… ${Math.round(data.progress)}%`,
          })
        } else if (data.status === 'done') {
          postStage('depth:create-session', `Creating session (${cfg.label})`, device)
          postProgress({
            stage: 'load',
            progress: 45,
            label: 'Loading depth model into memory…',
          })
        } else if (data.status === 'ready') {
          postProgress({
            stage: 'load',
            progress: 48,
            label: 'Depth model ready',
          })
        }
      }

      pipe = await pipeline('depth-estimation', cfg.id, {
        dtype: cfg.dtype,
        device,
        progress_callback: progressBridge,
      })

      let outDepth: Float32Array
      let outW: number
      let outH: number
      let tiled = false
      let chunkCount = 1

      if (profile.useTiledDepth) {
        const tiles = planDepthTiles(width, height, profile.depthTileEdge, 0.25)
        if (tiles.length <= 1) {
          postStage('depth:infer-single', `${width}×${height}`, device)
          postProgress({
            stage: 'infer',
            progress: 55,
            label: `Estimating depth (${cfg.label})…`,
          })
          const res = await inferRaw(pipe, rgba, width, height)
          outDepth = res.depth
          outW = res.width
          outH = res.height
        } else {
          const totalChunks = tiles.length + 1
          tiled = true
          chunkCount = totalChunks

          postStage(
            'depth:chunk-1',
            `Global coarse pass 1/${totalChunks} (<=${profile.depthTileEdge}px)`,
            device,
          )
          postProgress({
            stage: 'infer',
            progress: 50,
            label: `Estimating depth — chunk 1/${totalChunks} (global scene pass)…`,
          })

          const coarseScale = Math.min(
            1,
            profile.depthTileEdge / Math.max(width, height),
          )
          const cw = snapToPatchMultiple(width * coarseScale, 14)
          const ch = snapToPatchMultiple(height * coarseScale, 14)
          let coarseRgba: Uint8ClampedArray | null = cropAndResizeRgba(
            rgba,
            width,
            height,
            0,
            0,
            width,
            height,
            cw,
            ch,
          )
          const coarseRes = await inferRaw(pipe, coarseRgba, cw, ch)
          coarseRgba = null
          await settleMemory(profile.isIOS || profile.isMobile, profile.isIOS ? 48 : 8)

          const accumSum = new Float32Array(width * height)
          const accumWeight = new Float32Array(width * height)

          for (let i = 0; i < tiles.length; i++) {
            const tile = tiles[i]!
            const chunkNum = i + 2
            const pct = 50 + Math.round(((i + 1) / totalChunks) * 40)
            postStage(
              `depth:chunk-${chunkNum}`,
              `Tile ${i + 1}/${tiles.length} (${tile.width}×${tile.height})`,
              device,
            )
            postProgress({
              stage: 'infer',
              progress: Math.min(90, pct),
              label: `Estimating depth — chunk ${chunkNum}/${totalChunks} (detail tile ${i + 1}/${tiles.length})…`,
            })

            const tScale = Math.min(
              1,
              profile.depthTileEdge / Math.max(tile.width, tile.height),
            )
            const tw = snapToPatchMultiple(tile.width * tScale, 14)
            const th = snapToPatchMultiple(tile.height * tScale, 14)
            let tileRgba: Uint8ClampedArray | null = cropAndResizeRgba(
              rgba,
              width,
              height,
              tile.x,
              tile.y,
              tile.width,
              tile.height,
              tw,
              th,
            )
            await yieldToBrowser(profile.isIOS ? 16 : 0)
            const tileRes = await inferRaw(pipe, tileRgba, tw, th)
            tileRgba = null

            const fit = fitAffineScaleShift(
              tileRes.depth,
              tileRes.width,
              tileRes.height,
              coarseRes.depth,
              coarseRes.width,
              coarseRes.height,
              tile,
              width,
              height,
            )
            blendAlignedTileIntoBuffer(
              accumSum,
              accumWeight,
              width,
              height,
              tileRes.depth,
              tileRes.width,
              tileRes.height,
              tile,
              fit,
              0.25,
            )
            await settleMemory(profile.isIOS || profile.isMobile, profile.isIOS ? 48 : 8)
          }

          outDepth = finalizeTiledDepth(accumSum, accumWeight)
          outW = width
          outH = height
        }
      } else {
        postStage('depth:infer-single', `${width}×${height}`, device)
        postProgress({
          stage: 'infer',
          progress: 55,
          label: `Estimating depth (${cfg.label})…`,
        })
        const res = await inferRaw(pipe, rgba, width, height)
        outDepth = res.depth
        outW = res.width
        outH = res.height
      }

      try {
        await pipe.dispose?.()
      } catch {
        /* ignore */
      }
      pipe = null

      postProgress({
        stage: 'done',
        progress: 100,
        label: 'Depth ready',
      })

      const result: DepthWorkerResult = {
        depth: outDepth,
        width: outW,
        height: outH,
        modelId: cfg.id,
        tier,
        device,
        dtype: cfg.dtype,
        tiled,
        chunkCount,
      }
      ctx.postMessage({ type: 'result', result }, [outDepth.buffer])
      return
      } catch (err) {
        lastError = err
        try {
          await pipe?.dispose?.()
        } catch {
          /* ignore */
        }
        pipe = null
        await settleMemory(profile.isIOS || profile.isMobile, profile.isIOS ? 80 : 16)
      }
    }
  }

  ctx.postMessage({
    type: 'error',
    message:
      lastError instanceof Error
        ? lastError.message
        : 'Depth estimation failed on this device.',
  })
}
