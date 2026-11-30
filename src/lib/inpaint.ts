/**
 * On-device LaMa inpainting via onnxruntime-web (WebGPU → WASM).
 * Quality-first: prefer WebGPU-ready fp32 (~209 MB); fall back to int4/int8 (~37 MB).
 */

import type { DeviceProfile } from './device'

export type InpaintTier = 'quality' | 'fallback'

export interface InpaintProgress {
  stage: 'download' | 'load' | 'infer' | 'done'
  progress: number
  label: string
}

export interface InpaintModelInfo {
  id: string
  file: string
  label: string
  approxMb: number
  tier: InpaintTier
  /** int4/int8 graph needs disable_quant_qdq */
  quantized: boolean
}

const HF = 'https://huggingface.co'

const MODELS: Record<InpaintTier, InpaintModelInfo> = {
  quality: {
    id: 'toolsmonk/lama-webgpu',
    file: 'lama_webgpu.onnx',
    label: 'LaMa big-lama WebGPU (fp32)',
    approxMb: 209,
    tier: 'quality',
    quantized: false,
  },
  fallback: {
    id: 'othytenk/lama-int4-int8',
    file: 'lama_int4_int8_r4.onnx',
    label: 'LaMa big-lama (int4/int8)',
    approxMb: 37,
    tier: 'fallback',
    quantized: true,
  },
}

const TILE = 512

type OrtModule = typeof import('onnxruntime-web/webgpu')
type InferenceSession = import('onnxruntime-web').InferenceSession

let ortPromise: Promise<OrtModule> | null = null
let cached:
  | {
      key: string
      session: InferenceSession
      info: InpaintModelInfo
      device: string
    }
  | null = null

async function getOrt(): Promise<OrtModule> {
  if (!ortPromise) {
    ortPromise = (async () => {
      const ort = await import('onnxruntime-web/webgpu')
      try {
        // Multi-threaded ORT workers can throw `document is not defined` under
        // partial COOP/COEP; single-thread is reliable across Chrome/Edge/Firefox.
        ort.env.wasm.numThreads = 1
      } catch {
        /* ignore */
      }
      return ort
    })()
  }
  return ortPromise
}

function modelUrl(info: InpaintModelInfo): string {
  return `${HF}/${info.id}/resolve/main/${info.file}`
}

export function inpaintModelLabel(tier: InpaintTier): string {
  return MODELS[tier].label
}

export function inpaintModelApproxMb(tier: InpaintTier): number {
  return MODELS[tier].approxMb
}

export function pickInpaintTier(profile: DeviceProfile): InpaintTier {
  // Heaviest practical: fp32 WebGPU graph on real GPU + desktop memory.
  // int4/int8 (~37 MB) for mobile, low RAM, WASM-only, or software WebGPU
  // (SwiftShader etc. — fp32 tiles can take many minutes there).
  if (
    profile.preferFallback ||
    !profile.hasWebGPU ||
    profile.webgpuSoftware
  ) {
    return 'fallback'
  }
  return 'quality'
}

async function fetchModelBytes(
  info: InpaintModelInfo,
  signal: AbortSignal | undefined,
  onProgress?: (p: InpaintProgress) => void,
): Promise<ArrayBuffer> {
  onProgress?.({
    stage: 'download',
    progress: 2,
    label: `Downloading ${info.label} (~${info.approxMb} MB, first visit)…`,
  })

  const res = await fetch(modelUrl(info), { signal })
  if (!res.ok) {
    throw new Error(`Failed to download inpaint model (${res.status}).`)
  }

  const total = Number(res.headers.get('content-length') || 0)
  if (!res.body || !total) {
    const buf = await res.arrayBuffer()
    onProgress?.({
      stage: 'download',
      progress: 90,
      label: `Downloaded ${info.label}`,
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
        label: `Downloading ${info.label}… ${Math.round((received / total) * 100)}%`,
      })
    }
  }

  const out = new Uint8Array(received)
  let offset = 0
  for (const c of chunks) {
    out.set(c, offset)
    offset += c.length
  }
  return out.buffer
}

async function createSession(
  bytes: ArrayBuffer,
  info: InpaintModelInfo,
  preferWebGpu: boolean,
): Promise<{ session: InferenceSession; device: string }> {
  const ort = await getOrt()
  const providers: string[] = preferWebGpu
    ? ['webgpu', 'wasm']
    : ['wasm']

  const options: Record<string, unknown> = {
    executionProviders: providers,
  }
  if (info.quantized) {
    options.extra = { session: { disable_quant_qdq: '1' } }
  }

  try {
    const session = await ort.InferenceSession.create(bytes, options)
    return {
      session,
      device: preferWebGpu ? 'webgpu|wasm' : 'wasm',
    }
  } catch (err) {
    if (preferWebGpu) {
      console.warn('WebGPU inpaint session failed, retrying WASM…', err)
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        ...(info.quantized
          ? { extra: { session: { disable_quant_qdq: '1' } } }
          : {}),
      })
      return { session, device: 'wasm' }
    }
    throw err
  }
}

async function loadSession(
  tier: InpaintTier,
  profile: DeviceProfile,
  signal: AbortSignal | undefined,
  onProgress?: (p: InpaintProgress) => void,
): Promise<{ session: InferenceSession; info: InpaintModelInfo; device: string }> {
  const info = MODELS[tier]
  const key = `${info.id}/${info.file}`
  if (cached?.key === key) {
    return { session: cached.session, info: cached.info, device: cached.device }
  }

  if (cached) {
    try {
      await cached.session.release()
    } catch {
      /* ignore */
    }
    cached = null
  }

  const bytes = await fetchModelBytes(info, signal, onProgress)
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  onProgress?.({
    stage: 'load',
    progress: 92,
    label: 'Loading inpaint model into memory…',
  })

  const { session, device } = await createSession(
    bytes,
    info,
    profile.hasWebGPU && !profile.webgpuSoftware,
  )

  cached = { key, session, info, device }
  return { session, info, device }
}

function canvasToNCHW(
  canvas: HTMLCanvasElement,
  size = TILE,
): { image: Float32Array; maskScratch: ImageData } {
  const c = document.createElement('canvas')
  c.width = size
  c.height = size
  const ctx = c.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('2D canvas unavailable for inpaint tile.')
  ctx.drawImage(canvas, 0, 0, size, size)
  const img = ctx.getImageData(0, 0, size, size)
  const image = new Float32Array(1 * 3 * size * size)
  const plane = size * size
  for (let i = 0; i < plane; i++) {
    const p = i * 4
    image[i] = img.data[p] / 255
    image[plane + i] = img.data[p + 1] / 255
    image[plane * 2 + i] = img.data[p + 2] / 255
  }
  return { image, maskScratch: img }
}

function maskToNCHW(
  mask: Float32Array,
  srcW: number,
  srcH: number,
  size = TILE,
): Float32Array {
  const out = new Float32Array(1 * 1 * size * size)
  for (let y = 0; y < size; y++) {
    const sy = Math.min(srcH - 1, Math.floor((y / size) * srcH))
    for (let x = 0; x < size; x++) {
      const sx = Math.min(srcW - 1, Math.floor((x / size) * srcW))
      // Any nonzero → fill (LaMa requirement for soft edges)
      out[y * size + x] = mask[sy * srcW + sx] > 0.01 ? 1 : 0
    }
  }
  return out
}

function outputToImageData(
  output: Float32Array,
  size = TILE,
): ImageData {
  const data = new Uint8ClampedArray(size * size * 4)
  const plane = size * size
  // LaMa outputs 0..255
  const scale = output[0] > 1.5 || output[plane] > 1.5 ? 1 : 255
  for (let i = 0; i < plane; i++) {
    const p = i * 4
    data[p] = Math.max(0, Math.min(255, Math.round(output[i] * (scale === 1 ? 1 : scale))))
    data[p + 1] = Math.max(
      0,
      Math.min(255, Math.round(output[plane + i] * (scale === 1 ? 1 : scale))),
    )
    data[p + 2] = Math.max(
      0,
      Math.min(255, Math.round(output[plane * 2 + i] * (scale === 1 ? 1 : scale))),
    )
    data[p + 3] = 255
  }
  return new ImageData(data, size, size)
}

async function runTile(
  session: InferenceSession,
  imageTile: HTMLCanvasElement,
  mask: Float32Array,
  maskW: number,
  maskH: number,
  timeoutMs = 90_000,
): Promise<ImageData> {
  const ort = await getOrt()
  const { image } = canvasToNCHW(imageTile, TILE)
  const maskTensor = maskToNCHW(mask, maskW, maskH, TILE)

  const feeds: Record<string, import('onnxruntime-web').Tensor> = {
    image: new ort.Tensor('float32', image, [1, 3, TILE, TILE]),
    mask: new ort.Tensor('float32', maskTensor, [1, 1, TILE, TILE]),
  }

  const result = await Promise.race([
    session.run(feeds),
    new Promise<never>((_, reject) => {
      window.setTimeout(
        () =>
          reject(
            new Error(
              `Inpaint tile timed out after ${Math.round(timeoutMs / 1000)}s`,
            ),
          ),
        timeoutMs,
      )
    }),
  ])
  const outName = session.outputNames[0] ?? 'output'
  const tensor = result[outName]
  if (!tensor) throw new Error('Inpaint model returned no output.')
  return outputToImageData(tensor.data as Float32Array, TILE)
}

/**
 * Inpaint an (optionally large) canvas using overlapping 512² tiles.
 * Only masked pixels are composited back.
 */
export async function inpaintCanvas(
  source: HTMLCanvasElement,
  mask: Float32Array,
  profile: DeviceProfile,
  preferred: InpaintTier,
  options?: {
    signal?: AbortSignal
    onProgress?: (p: InpaintProgress) => void
  },
): Promise<{
  canvas: HTMLCanvasElement
  modelId: string
  label: string
  approxMb: number
  device: string
  tier: InpaintTier
}> {
  const tiers: InpaintTier[] =
    preferred === 'quality' ? ['quality', 'fallback'] : ['fallback']

  let lastError: unknown
  for (const tier of tiers) {
    try {
      const { session, info, device } = await loadSession(
        tier,
        profile,
        options?.signal,
        options?.onProgress,
      )
      if (options?.signal?.aborted) {
        throw new DOMException('Aborted', 'AbortError')
      }

      const w = source.width
      const h = source.height
      const out = document.createElement('canvas')
      out.width = w
      out.height = h
      const octx = out.getContext('2d')
      if (!octx) throw new Error('2D canvas unavailable.')
      octx.drawImage(source, 0, 0)

      // Tile with overlap when larger than 512
      const stride = 384
      const tilesX = Math.max(1, Math.ceil((w - TILE) / stride) + 1)
      const tilesY = Math.max(1, Math.ceil((h - TILE) / stride) + 1)
      const totalTiles = tilesX * tilesY
      let done = 0

      const tileCanvas = document.createElement('canvas')
      tileCanvas.width = TILE
      tileCanvas.height = TILE
      const tctx = tileCanvas.getContext('2d')
      if (!tctx) throw new Error('2D canvas unavailable for tiles.')

      for (let ty = 0; ty < tilesY; ty++) {
        for (let tx = 0; tx < tilesX; tx++) {
          if (options?.signal?.aborted) {
            throw new DOMException('Aborted', 'AbortError')
          }
          const x0 = Math.min(Math.max(0, tx * stride), Math.max(0, w - TILE))
          const y0 = Math.min(Math.max(0, ty * stride), Math.max(0, h - TILE))
          const tw = Math.min(TILE, w - x0)
          const th = Math.min(TILE, h - y0)

          // Skip tiles with no mask
          let hasMask = false
          const tileMask = new Float32Array(tw * th)
          for (let y = 0; y < th; y++) {
            for (let x = 0; x < tw; x++) {
              const v = mask[(y0 + y) * w + (x0 + x)]
              tileMask[y * tw + x] = v
              if (v > 0.01) hasMask = true
            }
          }
          done++
          const pct = 92 + Math.round((done / totalTiles) * 7)
          options?.onProgress?.({
            stage: 'infer',
            progress: Math.min(99, pct),
            label: `Imagining hidden areas… tile ${done}/${totalTiles}`,
          })

          if (!hasMask) continue

          tctx.clearRect(0, 0, TILE, TILE)
          // Pad tile to 512 if at edge
          tctx.drawImage(source, x0, y0, tw, th, 0, 0, tw, th)
          if (tw < TILE || th < TILE) {
            // Extend edge pixels into unused region
            if (tw < TILE) {
              tctx.drawImage(tileCanvas, tw - 1, 0, 1, th, tw, 0, TILE - tw, th)
            }
            if (th < TILE) {
              tctx.drawImage(tileCanvas, 0, th - 1, TILE, 1, 0, th, TILE, TILE - th)
            }
          }

          const paddedMask = new Float32Array(TILE * TILE)
          for (let y = 0; y < th; y++) {
            for (let x = 0; x < tw; x++) {
              paddedMask[y * TILE + x] = tileMask[y * tw + x]
            }
          }
          // Mark padded border as fill so model doesn't invent seams oddly —
          // actually keep as keep (0) outside real content

          const filled = await runTile(
            session,
            tileCanvas,
            paddedMask,
            TILE,
            TILE,
          )

          // Composite only masked pixels back at full res (scale tile → tw×th)
          const comp = document.createElement('canvas')
          comp.width = tw
          comp.height = th
          const cctx = comp.getContext('2d')
          if (!cctx) continue
          const fullTile = document.createElement('canvas')
          fullTile.width = TILE
          fullTile.height = TILE
          fullTile.getContext('2d')!.putImageData(filled, 0, 0)
          cctx.drawImage(fullTile, 0, 0, tw, th, 0, 0, tw, th)
          const compData = cctx.getImageData(0, 0, tw, th)
          const dest = octx.getImageData(x0, y0, tw, th)
          for (let i = 0; i < tw * th; i++) {
            if (tileMask[i] > 0.01) {
              const p = i * 4
              dest.data[p] = compData.data[p]
              dest.data[p + 1] = compData.data[p + 1]
              dest.data[p + 2] = compData.data[p + 2]
            }
          }
          octx.putImageData(dest, x0, y0)

          await new Promise((r) => setTimeout(r, 0))
        }
      }

      options?.onProgress?.({
        stage: 'done',
        progress: 100,
        label: 'Inpaint complete',
      })

      return {
        canvas: out,
        modelId: `${info.id}/${info.file}`,
        label: info.label,
        approxMb: info.approxMb,
        device,
        tier,
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') throw err
      lastError = err
      console.warn(`Inpaint tier "${tier}" failed, trying next…`, err)
      if (cached) {
        try {
          await cached.session.release()
        } catch {
          /* ignore */
        }
        cached = null
      }
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error('Inpainting failed on this device.')
}

export async function disposeInpaint(): Promise<void> {
  if (cached) {
    try {
      await cached.session.release()
    } catch {
      /* ignore */
    }
    cached = null
  }
}
