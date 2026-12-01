/**
 * On-device LaMa inpainting via onnxruntime-web (WebGPU → WASM).
 * Quality-first: prefer WebGPU-ready fp32 (~209 MB); fall back to int4/int8 (~37 MB).
 * iOS/Safari: force int4 + WASM, reuse buffers, yield between tiles, dispose tensors.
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
type OrtTensor = import('onnxruntime-web').Tensor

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
  // int4/int8 (~37 MB) for mobile, iOS/Safari, low RAM, WASM-only, or software WebGPU.
  if (
    profile.preferFallback ||
    profile.isIOS ||
    profile.forceWasmInpaint ||
    !profile.hasWebGPU ||
    profile.webgpuSoftware
  ) {
    return 'fallback'
  }
  return 'quality'
}

/**
 * H1: after dispose + forced one-tile, try the strongest fill that fits.
 * iPhone stays int4 (209 MB fp32 + WASM activations break ~1.1 GB).
 * Desktop / high-RAM: prefer fp32; inpaintCanvas already falls back.
 */
export function pickStrongestInpaintTier(
  profile: DeviceProfile,
  options?: { forceOneTile?: boolean; personPath?: boolean },
): InpaintTier {
  const forceOneTile = Boolean(options?.forceOneTile)
  if (profile.isIOS) {
    return 'fallback'
  }
  // One-tile + person path on non-iOS: try fp32 when WebGPU is real.
  if (
    forceOneTile &&
    options?.personPath &&
    profile.hasWebGPU &&
    !profile.webgpuSoftware &&
    !profile.forceWasmInpaint
  ) {
    const nav = navigator as Navigator & { deviceMemory?: number }
    if (typeof nav.deviceMemory === 'number' && nav.deviceMemory > 0 && nav.deviceMemory < 4) {
      return 'fallback'
    }
    return 'quality'
  }
  return pickInpaintTier(profile)
}

/** Yield so Safari can reclaim GC / paint progress (~90% OOM window). */
export function yieldToBrowser(ms = 0): Promise<void> {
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
  // Drop chunk refs before returning so peak isn't 2× model size.
  chunks.length = 0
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

  let bytes: ArrayBuffer | null = await fetchModelBytes(info, signal, onProgress)
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  onProgress?.({
    stage: 'load',
    progress: 92,
    label: 'Loading inpaint model into memory…',
  })
  await yieldToBrowser(profile.isIOS ? 32 : 0)

  const preferWebGpu =
    !profile.forceWasmInpaint &&
    profile.hasWebGPU &&
    !profile.webgpuSoftware

  const { session, device } = await createSession(
    bytes,
    info,
    preferWebGpu,
  )
  // Drop model bytes ASAP — session owns its copy.
  bytes = null

  cached = { key, session, info, device }
  await yieldToBrowser(profile.isIOS ? 48 : 0)
  return { session, info, device }
}

/** Pack RGBA ImageData → NCHW float32 in [0,1] into a reusable buffer. */
function imageDataToNCHW(
  img: ImageData,
  size: number,
  out?: Float32Array,
): Float32Array {
  const image = out && out.length >= 3 * size * size
    ? out
    : new Float32Array(1 * 3 * size * size)
  const plane = size * size
  const data = img.data
  for (let i = 0; i < plane; i++) {
    const p = i * 4
    image[i] = data[p] / 255
    image[plane + i] = data[p + 1] / 255
    image[plane * 2 + i] = data[p + 2] / 255
  }
  return image
}

function maskToNCHW(
  mask: Float32Array,
  srcW: number,
  srcH: number,
  size = TILE,
  out?: Float32Array,
): Float32Array {
  const dest = out && out.length >= size * size
    ? out
    : new Float32Array(1 * 1 * size * size)
  for (let y = 0; y < size; y++) {
    const sy = Math.min(srcH - 1, Math.floor((y / size) * srcH))
    for (let x = 0; x < size; x++) {
      const sx = Math.min(srcW - 1, Math.floor((x / size) * srcW))
      dest[y * size + x] = mask[sy * srcW + sx] > 0.01 ? 1 : 0
    }
  }
  return dest
}

function outputToImageData(
  output: Float32Array,
  size = TILE,
  dest?: ImageData,
): ImageData {
  const data =
    dest && dest.width === size && dest.height === size
      ? dest.data
      : new Uint8ClampedArray(size * size * 4)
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
  return dest && dest.width === size && dest.height === size
    ? dest
    : new ImageData(data, size, size)
}

async function runTile(
  session: InferenceSession,
  tileImageData: ImageData,
  mask: Float32Array,
  maskW: number,
  maskH: number,
  buffers: {
    imageNchw: Float32Array
    maskNchw: Float32Array
    outImage: ImageData
  },
  timeoutMs = 90_000,
): Promise<ImageData> {
  const ort = await getOrt()
  const image = imageDataToNCHW(tileImageData, TILE, buffers.imageNchw)
  const maskTensor = maskToNCHW(mask, maskW, maskH, TILE, buffers.maskNchw)

  const imageFeed = new ort.Tensor('float32', image, [1, 3, TILE, TILE])
  const maskFeed = new ort.Tensor('float32', maskTensor, [1, 1, TILE, TILE])
  const feeds: Record<string, OrtTensor> = {
    image: imageFeed,
    mask: maskFeed,
  }

  let result: Awaited<ReturnType<InferenceSession['run']>>
  try {
    result = await Promise.race([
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
  } finally {
    disposeTensor(imageFeed)
    disposeTensor(maskFeed)
  }

  const outName = session.outputNames[0] ?? 'output'
  const tensor = result[outName]
  if (!tensor) throw new Error('Inpaint model returned no output.')
  const filled = outputToImageData(
    tensor.data as Float32Array,
    TILE,
    buffers.outImage,
  )
  disposeTensor(tensor)
  return filled
}

/**
 * Composite 512² model output into dest only where tileMask > 0.
 * Mutates the region ImageData in place — no helper canvases.
 */
function compositeMaskedTile(
  destCtx: CanvasRenderingContext2D,
  x0: number,
  y0: number,
  tw: number,
  th: number,
  filled: ImageData,
  tileMask: Float32Array,
): void {
  const dest = destCtx.getImageData(x0, y0, tw, th)
  const scaleX = TILE / tw
  const scaleY = TILE / th
  for (let y = 0; y < th; y++) {
    const sy = Math.min(TILE - 1, Math.floor(y * scaleY))
    for (let x = 0; x < tw; x++) {
      const i = y * tw + x
      if (tileMask[i] <= 0.01) continue
      const p = i * 4
      const sx = Math.min(TILE - 1, Math.floor(x * scaleX))
      const sp = (sy * TILE + sx) * 4
      dest.data[p] = filled.data[sp]
      dest.data[p + 1] = filled.data[sp + 1]
      dest.data[p + 2] = filled.data[sp + 2]
      dest.data[p + 3] = 255
    }
  }
  destCtx.putImageData(dest, x0, y0)
}

/**
 * Inpaint an (optionally large) canvas using overlapping 512² tiles.
 * Only masked pixels are composited back. Mutates `source` in place on success
 * (returns the same canvas) to avoid a second full-res buffer.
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
      // Work in place on `source` — caller already owns a dedicated work canvas.
      const octx = source.getContext('2d', { willReadFrequently: true })
      if (!octx) throw new Error('2D canvas unavailable.')

      // On iOS prefer no-overlap stride so fewer tiles; desktop keeps blend overlap.
      const stride = profile.isIOS ? TILE : profile.isMobile ? 448 : 384
      const tilesX =
        w <= TILE ? 1 : Math.max(1, Math.ceil((w - TILE) / stride) + 1)
      const tilesY =
        h <= TILE ? 1 : Math.max(1, Math.ceil((h - TILE) / stride) + 1)
      const totalTiles = tilesX * tilesY
      let done = 0

      const tileCanvas = document.createElement('canvas')
      tileCanvas.width = TILE
      tileCanvas.height = TILE
      const tctx = tileCanvas.getContext('2d', { willReadFrequently: true })
      if (!tctx) throw new Error('2D canvas unavailable for tiles.')

      // Reused across tiles to keep peak RAM flat.
      const buffers = {
        imageNchw: new Float32Array(3 * TILE * TILE),
        maskNchw: new Float32Array(TILE * TILE),
        outImage: new ImageData(TILE, TILE),
      }
      let tileMask = new Float32Array(TILE * TILE)
      const paddedMask = new Float32Array(TILE * TILE)

      const tileTimeout = profile.isIOS ? 120_000 : 90_000
      const yieldMs = profile.isIOS ? 48 : profile.isMobile ? 16 : 0

      for (let ty = 0; ty < tilesY; ty++) {
        for (let tx = 0; tx < tilesX; tx++) {
          if (options?.signal?.aborted) {
            throw new DOMException('Aborted', 'AbortError')
          }
          const x0 = Math.min(Math.max(0, tx * stride), Math.max(0, w - TILE))
          const y0 = Math.min(Math.max(0, ty * stride), Math.max(0, h - TILE))
          const tw = Math.min(TILE, w - x0)
          const th = Math.min(TILE, h - y0)

          if (tileMask.length < tw * th) {
            tileMask = new Float32Array(tw * th)
          }

          // Skip tiles with no mask
          let hasMask = false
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

          if (!hasMask) {
            await yieldToBrowser(0)
            continue
          }

          tctx.clearRect(0, 0, TILE, TILE)
          tctx.drawImage(source, x0, y0, tw, th, 0, 0, tw, th)
          if (tw < TILE || th < TILE) {
            if (tw < TILE) {
              tctx.drawImage(tileCanvas, tw - 1, 0, 1, th, tw, 0, TILE - tw, th)
            }
            if (th < TILE) {
              tctx.drawImage(
                tileCanvas,
                0,
                th - 1,
                TILE,
                1,
                0,
                th,
                TILE,
                TILE - th,
              )
            }
          }

          paddedMask.fill(0)
          for (let y = 0; y < th; y++) {
            for (let x = 0; x < tw; x++) {
              paddedMask[y * TILE + x] = tileMask[y * tw + x]
            }
          }

          const tileImageData = tctx.getImageData(0, 0, TILE, TILE)
          const filled = await runTile(
            session,
            tileImageData,
            paddedMask,
            TILE,
            TILE,
            buffers,
            tileTimeout,
          )

          compositeMaskedTile(octx, x0, y0, tw, th, filled, tileMask)

          // Give Safari a chance to reclaim tile intermediates before next run.
          await yieldToBrowser(yieldMs)
        }
      }

      // Drop scratch refs (session stays cached for reuse).
      tileCanvas.width = 0
      tileCanvas.height = 0

      options?.onProgress?.({
        stage: 'done',
        progress: 100,
        label: 'Inpaint complete',
      })

      return {
        canvas: source,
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
      await yieldToBrowser(profile.isIOS ? 64 : 16)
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
