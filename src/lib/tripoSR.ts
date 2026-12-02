/**
 * Client-only TripoSR image → textured 360° mesh (ONNX WebGPU / WASM).
 *
 * Isolated per-stage ephemeral Web Worker architecture (full 256³ desktop quality):
 *   1) Matte Worker (BiRefNet Lite ~94 MB, fallback U²-Net-p ~4.4 MB) → terminate() → 0 MB WASM
 *   2) Main-thread framing (512² mid-grey tensor + front projection buffer) → release canvases
 *   3) Encoder Worker (triplane_q8 ~462 MB, fresh WASM heap) → transfer 1.97 MB triplanes → terminate() → 0 MB WASM
 *   4) Decoder Worker (decoder.onnx 0.17 MB + coarse 32³ + mid 96³ + Z-slab 256³ MC + smooth + color) → terminate() → 0 MB WASM
 *   5) Main-thread depth-gated front-view color projection → settle → WebGL mount
 *
 * Model: cgb/triposr-onnx-webgpu (MIT; upstream TripoSR Apache-2.0 / Stability).
 */

import type { DeviceProfile } from './device'
import {
  canUseBiRefNet,
  disposeMatte,
  estimateSubjectMatte,
  type MatteKind,
  type MatteResult,
} from './matte'
import { MarchingCubesStream, taubinSmoothAsync } from './marchingCubes'
import { prepareTripoInput } from './tripoPreprocess'
import {
  fetchBinarySingleBuffer,
  settleMemory,
  yieldToBrowser,
} from './memory'
import { rewriteAttentionQChunks } from './onnxAttentionChunker'
import { updateStageBreadcrumb } from './diagnostics'
import { runIsolatedWorker } from './workerRunner'
import type {
  TripoEncoderRequest,
  TripoEncoderResult,
} from '../workers/tripoEncoder.worker'
import type {
  TripoDecoderRequest,
  TripoDecoderResult,
} from '../workers/tripoDecoder.worker'

const HF = 'https://huggingface.co'
const MODEL_ID = 'cgb/triposr-onnx-webgpu'
const TRIPLANE_FILE = 'triplane_q8.onnx'
const TRIPLANE_DATA = 'triplane_q8.onnx.data'
const DECODER_FILE = 'decoder.onnx'
const APPROX_MB = 462
const RADIUS = 0.87
const ISO = 15
const CHANNELS = 40
const PLANE_SIZE = 64
const TARGET_RESOLUTION = 256

export type TripoProgress = {
  stage: 'download' | 'load' | 'matte' | 'encode' | 'densify' | 'mesh' | 'color' | 'done'
  progress: number
  label: string
}

export interface SolidMeshData {
  positions: Float32Array
  colors: Float32Array
  indices: Uint32Array
  resolution: number
  threshold: number
  modelId: string
  label: string
  approxMb: number
  device: string
  matteLabel: string
  matteId: string
  vertexCount: number
  triangleCount: number
  chunkCount: number
}

type OrtModule = typeof import('onnxruntime-web/webgpu')
type InferenceSession = import('onnxruntime-web').InferenceSession
type OrtTensor = import('onnxruntime-web').Tensor

let ortPromise: Promise<OrtModule> | null = null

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

function mapOrtError(err: unknown): Error {
  const raw = err instanceof Error ? err.message : String(err)
  if (/worker not ready/i.test(raw)) {
    return new Error(
      'ONNX Runtime was already started without a proxy worker. Refresh the page and try On-device 3D again — or use Cloud GLB.',
    )
  }
  if (err instanceof Error) return err
  return new Error(raw || 'TripoSR failed.')
}

function disposeTensor(t: OrtTensor | null | undefined): void {
  if (!t) return
  try {
    ;(t as OrtTensor & { dispose?: () => void }).dispose?.()
  } catch {
    /* ignore */
  }
}

async function releaseSession(session: InferenceSession | null): Promise<void> {
  if (!session) return
  try {
    await session.release()
  } catch {
    /* ignore */
  }
}

function modelUrl(file: string): string {
  return `${HF}/${MODEL_ID}/resolve/main/${file}`
}

function preferWebGpu(profile: DeviceProfile): boolean {
  return !profile.forceWasmML && profile.hasWebGPU && !profile.webgpuSoftware
}

/**
 * On-device TripoSR is enabled on desktop, Android, and iPhone Safari via
 * ephemeral per-stage Web Workers + serialized Z-slab chunked 256³ execution.
 */
export function canRunTripoSR(_profile: DeviceProfile): boolean {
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

/** True when we use tighter chunk/batch sizing and explicit settle pauses. */
export function tripoConstrainedPath(profile: DeviceProfile): boolean {
  return profile.isIOS || profile.isMobile || profile.preferFallback
}

/** Target grid resolution: 256³ everywhere via Z-slab chunked streaming. */
export function tripoResolutionFor(_profile: DeviceProfile): number {
  return TARGET_RESOLUTION
}

export function tripoBatchSizeFor(profile: DeviceProfile): number {
  return (
    profile.tripoBatchSize ||
    (profile.isIOS ? 512 : profile.isMobile ? 2048 : 8192)
  )
}

export function tripoSlabCellsFor(profile: DeviceProfile): number {
  return (
    profile.tripoSlabCells || (profile.isIOS ? 16 : profile.isMobile ? 24 : 32)
  )
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / Math.max(1e-6, e1 - e0)))
  return t * t * (3 - 2 * t)
}

/**
 * Project front reference photo colors onto camera-facing, front-visible vertices
 * in TripoSR native coordinates (+X front, +Y right, +Z up), smoothly blending
 * into TripoSR's inferred colors on the sides and back.
 */
function projectFrontViewColors(
  positions: Float32Array,
  indices: Uint32Array,
  inferredColors: Float32Array,
  projRgb: Float32Array,
  projAlpha: Float32Array,
  imgSize: number,
  camDist = 1.9,
): void {
  const vertCount = positions.length / 3
  if (vertCount < 3 || indices.length < 3) return

  const normals = new Float32Array(positions.length)
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i]! * 3
    const b = indices[i + 1]! * 3
    const c = indices[i + 2]! * 3
    const abx = positions[b]! - positions[a]!
    const aby = positions[b + 1]! - positions[a + 1]!
    const abz = positions[b + 2]! - positions[a + 2]!
    const acx = positions[c]! - positions[a]!
    const acy = positions[c + 1]! - positions[a + 1]!
    const acz = positions[c + 2]! - positions[a + 2]!
    const nx = aby * acz - abz * acy
    const ny = abz * acx - abx * acz
    const nz = abx * acy - aby * acx
    normals[a]! += nx
    normals[a + 1]! += ny
    normals[a + 2]! += nz
    normals[b]! += nx
    normals[b + 1]! += ny
    normals[b + 2]! += nz
    normals[c]! += nx
    normals[c + 1]! += ny
    normals[c + 2]! += nz
  }
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    const len = Math.hypot(normals[o]!, normals[o + 1]!, normals[o + 2]!)
    if (len > 1e-8) {
      normals[o] = normals[o]! / len
      normals[o + 1] = normals[o + 1]! / len
      normals[o + 2] = normals[o + 2]! / len
    }
  }

  const uRaw = new Float32Array(vertCount)
  const vRaw = new Float32Array(vertCount)
  let mU0 = Infinity
  let mU1 = -Infinity
  let mV0 = Infinity
  let mV1 = -Infinity
  for (let i = 0; i < vertCount; i++) {
    const x = positions[i * 3]!
    const y = positions[i * 3 + 1]!
    const z = positions[i * 3 + 2]!
    const denom = Math.max(0.25, camDist - x)
    const ur = y / denom
    const vr = -z / denom
    uRaw[i] = ur
    vRaw[i] = vr
    if (ur < mU0) mU0 = ur
    if (ur > mU1) mU1 = ur
    if (vr < mV0) mV0 = vr
    if (vr > mV1) mV1 = vr
  }

  let ax0 = imgSize
  let ay0 = imgSize
  let ax1 = -1
  let ay1 = -1
  for (let y = 0; y < imgSize; y++) {
    const row = y * imgSize
    for (let x = 0; x < imgSize; x++) {
      if (projAlpha[row + x]! >= 0.35) {
        if (x < ax0) ax0 = x
        if (x > ax1) ax1 = x
        if (y < ay0) ay0 = y
        if (y > ay1) ay1 = y
      }
    }
  }

  const uArr = new Float32Array(vertCount)
  const vArr = new Float32Array(vertCount)
  const invSize = 1 / Math.max(1, imgSize - 1)
  if (ax1 > ax0 && ay1 > ay0 && mU1 > mU0 + 1e-6 && mV1 > mV0 + 1e-6) {
    const aU0 = ax0 * invSize
    const aU1 = ax1 * invSize
    const aV0 = ay0 * invSize
    const aV1 = ay1 * invSize
    const sU = (aU1 - aU0) / (mU1 - mU0)
    const sV = (aV1 - aV0) / (mV1 - mV0)
    for (let i = 0; i < vertCount; i++) {
      uArr[i] = aU0 + (uRaw[i]! - mU0) * sU
      vArr[i] = aV0 + (vRaw[i]! - mV0) * sV
    }
  } else {
    const focal = 0.5 / Math.tan((40 * Math.PI) / 360)
    for (let i = 0; i < vertCount; i++) {
      uArr[i] = 0.5 + uRaw[i]! * focal
      vArr[i] = 0.5 + vRaw[i]! * focal
    }
  }

  const zRes = 256
  const zBuf = new Float32Array(zRes * zRes)
  zBuf.fill(-1e9)
  const splat = (u: number, v: number, xVal: number) => {
    const ix = Math.max(0, Math.min(zRes - 1, Math.round(u * (zRes - 1))))
    const iy = Math.max(0, Math.min(zRes - 1, Math.round(v * (zRes - 1))))
    const idx = iy * zRes + ix
    if (xVal > zBuf[idx]!) zBuf[idx] = xVal
  }
  for (let i = 0; i < vertCount; i++) {
    splat(uArr[i]!, vArr[i]!, positions[i * 3]!)
  }
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i]!
    const b = indices[i + 1]!
    const c = indices[i + 2]!
    const ua = uArr[a]!
    const va = vArr[a]!
    const xa = positions[a * 3]!
    const ub = uArr[b]!
    const vb = vArr[b]!
    const xb = positions[b * 3]!
    const uc = uArr[c]!
    const vc = vArr[c]!
    const xc = positions[c * 3]!
    splat((ua + ub + uc) / 3, (va + vb + vc) / 3, (xa + xb + xc) / 3)
    splat((ua + ub) * 0.5, (va + vb) * 0.5, (xa + xb) * 0.5)
    splat((ub + uc) * 0.5, (vb + vc) * 0.5, (xb + xc) * 0.5)
    splat((ua + uc) * 0.5, (va + vc) * 0.5, (xa + xc) * 0.5)
  }

  const eps = 0.045
  for (let i = 0; i < vertCount; i++) {
    const nx = normals[i * 3]!
    if (nx <= 0.1) continue
    const u = uArr[i]!
    const v = vArr[i]!
    const ix = Math.max(0, Math.min(zRes - 1, Math.round(u * (zRes - 1))))
    const iy = Math.max(0, Math.min(zRes - 1, Math.round(v * (zRes - 1))))
    const frontX = zBuf[iy * zRes + ix]!
    const depthDiff = frontX - positions[i * 3]!
    const vis = Math.max(
      0,
      Math.min(1, 1 - Math.max(0, depthDiff - eps * 0.5) / (eps * 1.5)),
    )
    if (vis <= 0.001) continue

    const fx = Math.max(0, Math.min(imgSize - 1, u * (imgSize - 1)))
    const fy = Math.max(0, Math.min(imgSize - 1, v * (imgSize - 1)))
    const x0 = Math.floor(fx)
    const y0 = Math.floor(fy)
    const x1 = Math.min(imgSize - 1, x0 + 1)
    const y1 = Math.min(imgSize - 1, y0 + 1)
    const tx = fx - x0
    const ty = fy - y0
    const w00 = (1 - tx) * (1 - ty)
    const w10 = tx * (1 - ty)
    const w01 = (1 - tx) * ty
    const w11 = tx * ty

    const i00 = y0 * imgSize + x0
    const i10 = y0 * imgSize + x1
    const i01 = y1 * imgSize + x0
    const i11 = y1 * imgSize + x1
    const aSample =
      projAlpha[i00]! * w00 +
      projAlpha[i10]! * w10 +
      projAlpha[i01]! * w01 +
      projAlpha[i11]! * w11
    const aWeight = smoothstep(0.45, 0.85, aSample)
    if (aWeight <= 0.001) continue

    const nWeight = smoothstep(0.1, 0.45, nx)
    const blend = nWeight * vis * aWeight
    const rSample =
      projRgb[i00 * 3]! * w00 +
      projRgb[i10 * 3]! * w10 +
      projRgb[i01 * 3]! * w01 +
      projRgb[i11 * 3]! * w11
    const gSample =
      projRgb[i00 * 3 + 1]! * w00 +
      projRgb[i10 * 3 + 1]! * w10 +
      projRgb[i01 * 3 + 1]! * w01 +
      projRgb[i11 * 3 + 1]! * w11
    const bSample =
      projRgb[i00 * 3 + 2]! * w00 +
      projRgb[i10 * 3 + 2]! * w10 +
      projRgb[i01 * 3 + 2]! * w01 +
      projRgb[i11 * 3 + 2]! * w11

    const o = i * 3
    inferredColors[o] = inferredColors[o]! * (1 - blend) + rSample * blend
    inferredColors[o + 1] =
      inferredColors[o + 1]! * (1 - blend) + gSample * blend
    inferredColors[o + 2] =
      inferredColors[o + 2]! * (1 - blend) + bSample * blend
  }
}

async function runSubjectMatte(
  source: HTMLCanvasElement,
  profile: DeviceProfile,
  preferredKind: MatteKind,
  signal: AbortSignal | undefined,
  onProgress?: (p: TripoProgress) => void,
): Promise<MatteResult> {
  const constrained = tripoConstrainedPath(profile)
  const matteLongCap = constrained ? 512 : 640
  const mScale = Math.min(
    1,
    matteLongCap / Math.max(source.width, source.height),
  )
  const matteW = Math.max(32, Math.round(source.width * mScale))
  const matteH = Math.max(32, Math.round(source.height * mScale))

  const kinds: MatteKind[] =
    preferredKind === 'birefnet-lite' ? ['birefnet-lite', 'u2netp'] : ['u2netp']

  let lastErr: unknown
  for (const kind of kinds) {
    try {
      onProgress?.({
        stage: 'matte',
        progress: 3,
        label:
          kind === 'birefnet-lite'
            ? 'Stage 1/5: Cutting out subject (BiRefNet Lite)…'
            : 'Stage 1/5: Cutting out subject (U²-Net-p)…',
      })
      const res = await estimateSubjectMatte(source, matteW, matteH, profile, {
        signal,
        kind,
        onProgress: (p) => {
          onProgress?.({
            stage: 'matte',
            progress: 3 + Math.round(p.progress * 0.08),
            label: `Stage 1/5: ${p.label}`,
          })
        },
      })
      return res
    } catch (err) {
      if (
        signal?.aborted ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        throw err
      }
      lastErr = err
      console.warn(`Matte "${kind}" failed, falling back…`, err)
      await disposeMatte()
      await settleMemory(constrained, constrained ? 120 : 16)
    }
  }
  throw lastErr instanceof Error
    ? lastErr
    : new Error('Subject cutout failed on this device.')
}

/**
 * Build a textured 360° solid mesh from a photo canvas (client-only).
 * Runs each heavy ML stage inside an isolated ephemeral Web Worker (terminated
 * immediately after returning) so WASM linear memory never accumulates across models.
 */
export async function generateTripoMesh(
  source: HTMLCanvasElement,
  profile: DeviceProfile,
  options?: {
    signal?: AbortSignal
    onProgress?: (p: TripoProgress) => void
    matteKind?: MatteKind
    /** Optional hook to dispose any cached non-worker models before starting */
    onBeforeStart?: () => Promise<void>
  },
): Promise<SolidMeshData> {
  const signal = options?.signal
  const onProgress = options?.onProgress
  const resolution = tripoResolutionFor(profile)
  const batchSize = tripoBatchSizeFor(profile)
  const slabCells = tripoSlabCellsFor(profile)
  const constrained = tripoConstrainedPath(profile)
  const useWorkers = profile.useIsolatedWorkers && typeof Worker !== 'undefined'

  if (!canRunTripoSR(profile)) {
    throw new Error(
      'Full 3D mesh needs more memory on this device. Try Cloud GLB or Local server 3D.',
    )
  }

  updateStageBreadcrumb('tripo:cleanup', 'Disposing prior sessions & settling memory')
  onProgress?.({
    stage: 'matte',
    progress: 1,
    label: 'Stage 1/5: Freeing prior models…',
  })
  if (options?.onBeforeStart) await options.onBeforeStart()
  await disposeMatte()
  await settleMemory(constrained, constrained ? 140 : 16)
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  // Stage 1: Subject Matte (in isolated Matte Worker → terminated immediately!)
  const preferredMatte =
    options?.matteKind ?? (canUseBiRefNet(profile) ? 'birefnet-lite' : 'u2netp')

  let matte: MatteResult | null = await runSubjectMatte(
    source,
    profile,
    preferredMatte,
    signal,
    onProgress,
  )
  if (signal?.aborted) {
    await disposeMatte()
    throw new DOMException('Aborted', 'AbortError')
  }
  const matteLabel = matte.label
  const matteId = matte.modelId

  await disposeMatte()
  await settleMemory(constrained, profile.isIOS ? 180 : constrained ? 100 : 16)

  // Stage 1b: Preprocess on main thread (512² tensor + front-projection RGB/alpha)
  updateStageBreadcrumb('tripo:preprocess', 'Framing subject on 512² mid-grey canvas')
  onProgress?.({
    stage: 'matte',
    progress: 12,
    label: 'Stage 1/5: Framing subject on mid-grey…',
  })
  let prepared: ReturnType<typeof prepareTripoInput> | null = prepareTripoInput(
    source,
    matte.alpha,
    matte.width,
    matte.height,
  )
  matte = null
  const projRgb = prepared.projRgb
  const projAlpha = prepared.projAlpha
  const imgSize = prepared.width
  const encoderTensor = prepared.tensor
  prepared = null

  // Stage 2: TripoSR Encoder (in fresh isolated Encoder Worker → terminated immediately!)
  let triplaneData: Float32Array
  let device: string

  if (useWorkers) {
    const encReq: TripoEncoderRequest = {
      imageTensor: encoderTensor,
      width: imgSize,
      height: imgSize,
      profile,
    }
    const encRes = await runIsolatedWorker<
      TripoEncoderRequest,
      TripoProgress,
      TripoEncoderResult
    >({
      workerKind: 'tripo-encoder',
      createWorker: () =>
        new Worker(
          new URL('../workers/tripoEncoder.worker.ts', import.meta.url),
          { type: 'module' },
        ),
      request: encReq,
      transfer: [encoderTensor.buffer],
      signal,
      onProgress,
    })
    triplaneData = encRes.triplaneData
    device = encRes.device
    // Give WebKit time to unmap the terminated ~600+ MB encoder worker heap.
    await settleMemory(constrained, profile.isIOS ? 240 : constrained ? 120 : 24)
  } else {
    const encRes = await runEncoderMainThread(
      encoderTensor,
      imgSize,
      imgSize,
      profile,
      signal,
      onProgress,
    )
    triplaneData = encRes.triplaneData
    device = encRes.device
  }

  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  // Stage 3–5a: Decoder + Coarse/Mid/Z-Slab 256³ MC + Smooth + Vertex Color
  // (in fresh isolated Decoder Worker → terminated immediately!)
  let positions: Float32Array
  let colors: Float32Array
  let indices: Uint32Array
  let chunkCount: number

  if (useWorkers) {
    const decReq: TripoDecoderRequest = {
      triplaneData,
      resolution,
      batchSize,
      slabCells,
      profile,
    }
    const decRes = await runIsolatedWorker<
      TripoDecoderRequest,
      TripoProgress,
      TripoDecoderResult
    >({
      workerKind: 'tripo-decoder',
      createWorker: () =>
        new Worker(
          new URL('../workers/tripoDecoder.worker.ts', import.meta.url),
          { type: 'module' },
        ),
      request: decReq,
      transfer: [triplaneData.buffer],
      signal,
      onProgress,
    })
    positions = decRes.positions
    colors = decRes.colors
    indices = decRes.indices
    chunkCount = decRes.chunkCount
    triplaneData = new Float32Array(0)
    await settleMemory(constrained, profile.isIOS ? 120 : 16)
  } else {
    const decRes = await runDecoderMainThread(
      triplaneData,
      resolution,
      batchSize,
      slabCells,
      profile,
      signal,
      onProgress,
    )
    positions = decRes.positions
    colors = decRes.colors
    indices = decRes.indices
    chunkCount = decRes.chunkCount
    triplaneData = new Float32Array(0)
  }

  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  // Stage 5b: Depth-gated front-view color projection (0 MB WASM resident!)
  updateStageBreadcrumb(
    'tripo:front-project',
    `Projecting front photo onto ${(positions.length / 3).toLocaleString()} verts`,
  )
  onProgress?.({
    stage: 'color',
    progress: 97,
    label: 'Stage 5/5: Projecting crisp front photo colours…',
  })
  await yieldToBrowser(8)

  projectFrontViewColors(
    positions,
    indices,
    colors,
    projRgb,
    projAlpha,
    imgSize,
  )

  await settleMemory(constrained, profile.isIOS ? 96 : 8)

  onProgress?.({
    stage: 'done',
    progress: 100,
    label: '3D model ready — drag for full 360°',
  })

  const vertCount = positions.length / 3
  return {
    positions,
    colors,
    indices,
    resolution,
    threshold: ISO,
    modelId: `${MODEL_ID}/${TRIPLANE_FILE}`,
    label: 'TripoSR (int8 ONNX)',
    approxMb: APPROX_MB,
    device,
    matteLabel,
    matteId,
    vertexCount: vertCount,
    triangleCount: indices.length / 3,
    chunkCount,
  }
}

// ——— Non-worker fallback helpers (used only if Worker is unavailable) ———

function samplePlane(
  plane: Float32Array,
  channels: number,
  size: number,
  u: number,
  v: number,
  out: Float32Array,
  outOffset: number,
): void {
  const ix = ((u + 1) * size) / 2 - 0.5
  const iy = ((v + 1) * size) / 2 - 0.5
  const x0 = Math.floor(ix)
  const y0 = Math.floor(iy)
  const x1 = x0 + 1
  const y1 = y0 + 1
  const fx = ix - x0
  const fy = iy - y0

  const clamp = (p: number) => Math.max(0, Math.min(size - 1, p))
  const X0 = clamp(x0)
  const X1 = clamp(x1)
  const Y0 = clamp(y0)
  const Y1 = clamp(y1)
  const planeStride = size * size

  for (let c = 0; c < channels; c++) {
    const base = c * planeStride
    const v00 = plane[base + Y0 * size + X0]!
    const v10 = plane[base + Y0 * size + X1]!
    const v01 = plane[base + Y1 * size + X0]!
    const v11 = plane[base + Y1 * size + X1]!
    out[outOffset + c] =
      v00 * (1 - fx) * (1 - fy) +
      v10 * fx * (1 - fy) +
      v01 * (1 - fx) * fy +
      v11 * fx * fy
  }
}

function sampleTriplaneFeatures(
  planes: Float32Array[],
  points: Float32Array,
  count: number,
  out: Float32Array,
): void {
  for (let i = 0; i < count; i++) {
    const x = points[i * 3]! / RADIUS
    const y = points[i * 3 + 1]! / RADIUS
    const z = points[i * 3 + 2]! / RADIUS
    const nx = Math.max(-1.05, Math.min(1.05, x))
    const ny = Math.max(-1.05, Math.min(1.05, y))
    const nz = Math.max(-1.05, Math.min(1.05, z))
    const base = i * 120
    samplePlane(planes[0]!, CHANNELS, PLANE_SIZE, nx, ny, out, base)
    samplePlane(planes[1]!, CHANNELS, PLANE_SIZE, nx, nz, out, base + 40)
    samplePlane(planes[2]!, CHANNELS, PLANE_SIZE, ny, nz, out, base + 80)
  }
}

function splitTriplane(data: Float32Array): Float32Array[] {
  const planeElems = CHANNELS * PLANE_SIZE * PLANE_SIZE
  if (data.length < 3 * planeElems) {
    throw new Error(`Unexpected triplane size: ${data.length}`)
  }
  return [
    data.subarray(0, planeElems),
    data.subarray(planeElems, planeElems * 2),
    data.subarray(planeElems * 2, planeElems * 3),
  ]
}

function dilateMask3D(
  src: Uint8Array,
  res: number,
  radius: number,
): Uint8Array {
  let cur = src
  const res2 = res * res
  for (let step = 0; step < radius; step++) {
    const next = new Uint8Array(cur.length)
    for (let z = 0; z < res; z++) {
      const z0 = Math.max(0, z - 1)
      const z1 = Math.min(res - 1, z + 1)
      for (let y = 0; y < res; y++) {
        const y0 = Math.max(0, y - 1)
        const y1 = Math.min(res - 1, y + 1)
        for (let x = 0; x < res; x++) {
          if (!cur[z * res2 + y * res + x]) continue
          const x0 = Math.max(0, x - 1)
          const x1 = Math.min(res - 1, x + 1)
          for (let zz = z0; zz <= z1; zz++) {
            const zBase = zz * res2
            for (let yy = y0; yy <= y1; yy++) {
              const row = zBase + yy * res
              for (let xx = x0; xx <= x1; xx++) {
                next[row + xx] = 1
              }
            }
          }
        }
      }
    }
    cur = next
  }
  return cur
}

async function runEncoderMainThread(
  imageTensor: Float32Array,
  width: number,
  height: number,
  profile: DeviceProfile,
  signal: AbortSignal | undefined,
  onProgress?: (p: TripoProgress) => void,
): Promise<TripoEncoderResult> {
  const constrained = tripoConstrainedPath(profile)
  const useGpu = preferWebGpu(profile)

  updateStageBreadcrumb('tripo:encoder:download-graph', 'Downloading triplane_q8.onnx')
  let onnxBytes: Uint8Array | null = await fetchBinarySingleBuffer(
    modelUrl(TRIPLANE_FILE),
    signal,
    (r, t) => {
      onProgress?.({
        stage: 'download',
        progress: Math.min(17, 14 + Math.round((r / Math.max(1, t)) * 3)),
        label: 'Stage 2/5: Downloading TripoSR graph…',
      })
    },
  )
  updateStageBreadcrumb('tripo:encoder:download-weights', 'Downloading triplane_q8.onnx.data')
  let dataBytes: Uint8Array | null = await fetchBinarySingleBuffer(
    modelUrl(TRIPLANE_DATA),
    signal,
    (r, t) => {
      const frac = r / Math.max(1, t)
      onProgress?.({
        stage: 'download',
        progress: Math.min(40, 17 + Math.round(frac * 23)),
        label: `Stage 2/5: Downloading TripoSR weights… ${Math.round(frac * 100)}%`,
      })
    },
  )

  if (!useGpu || constrained) {
    updateStageBreadcrumb(
      'tripo:encoder:patch-attention',
      'Rewriting attention into 32 Q-chunks',
    )
    const patched = rewriteAttentionQChunks(onnxBytes, 32)
    onnxBytes = patched.bytes
  }

  updateStageBreadcrumb('tripo:encoder:create-session', 'Creating main-thread encoder session')
  const ort = await getOrt()
  const extData = [{ path: TRIPLANE_DATA, data: dataBytes }]
  dataBytes = null

  const makeOpts = (providers: string[]): Record<string, unknown> => {
    const opts: Record<string, unknown> = {
      executionProviders: providers,
      executionMode: 'sequential',
      extra: { session: { disable_quant_qdq: '1' } },
      externalData: extData,
      enableMemPattern: true,
      graphOptimizationLevel: 'all',
    }
    if (constrained) {
      opts.enableCpuMemArena = false
    }
    return opts
  }

  let session: InferenceSession
  let device: string
  try {
    try {
      session = await ort.InferenceSession.create(
        onnxBytes,
        makeOpts(useGpu ? ['webgpu', 'wasm'] : ['wasm']),
      )
      device = useGpu ? 'webgpu|wasm' : 'wasm'
    } catch (err) {
      if (useGpu) {
        session = await ort.InferenceSession.create(onnxBytes, makeOpts(['wasm']))
        device = 'wasm'
      } else {
        throw mapOrtError(err)
      }
    }
  } finally {
    onnxBytes = null
    extData.length = 0
  }

  updateStageBreadcrumb('tripo:encoder:infer', 'Running encoder forward pass', { ep: device })
  const inputName = session.inputNames[0] ?? 'image'
  const feed = new ort.Tensor('float32', imageTensor, [1, 3, width, height])
  try {
    const result = await session.run({ [inputName]: feed })
    const out = result[session.outputNames[0]!]!
    const triplaneData = Float32Array.from(out.data as Float32Array)
    disposeTensor(out)
    return { triplaneData, device }
  } catch (err) {
    throw mapOrtError(err)
  } finally {
    disposeTensor(feed)
    await releaseSession(session)
    await settleMemory(constrained, profile.isIOS ? 200 : 64)
  }
}

async function runDecoderMainThread(
  triplaneData: Float32Array,
  resolution: number,
  batchSize: number,
  slabCells: number,
  profile: DeviceProfile,
  signal: AbortSignal | undefined,
  onProgress?: (p: TripoProgress) => void,
): Promise<TripoDecoderResult> {
  const constrained = tripoConstrainedPath(profile)
  const useGpu = preferWebGpu(profile)
  const ort = await getOrt()
  let bytes: Uint8Array | null = await fetchBinarySingleBuffer(
    modelUrl(DECODER_FILE),
    signal,
  )
  let decoder: InferenceSession
  try {
    decoder = await ort.InferenceSession.create(bytes, {
      executionProviders: useGpu ? ['webgpu', 'wasm'] : ['wasm'],
    })
  } catch {
    decoder = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
    })
  } finally {
    bytes = null
  }

  const decodeBatchLocal = async (
    features: Float32Array,
    count: number,
    needColor: boolean,
  ) => {
    const inputName = decoder.inputNames[0] ?? 'features'
    const feed = new ort.Tensor('float32', features.subarray(0, count * 120), [
      count,
      120,
    ])
    let result: Awaited<ReturnType<InferenceSession['run']>>
    try {
      result = await decoder.run({ [inputName]: feed })
    } finally {
      disposeTensor(feed)
    }
    const densName =
      decoder.outputNames.find((n) => /dens/i.test(n)) ?? decoder.outputNames[0]!
    const colorName =
      decoder.outputNames.find(
        (n) => /colou?r|rgb|feat/i.test(n) && n !== densName,
      ) ??
      decoder.outputNames[1] ??
      decoder.outputNames[0]!
    const densT = result[densName]!
    const colorT = result[colorName]!
    const density = Float32Array.from(densT.data as Float32Array)
    const color = needColor
      ? Float32Array.from(colorT.data as Float32Array)
      : new Float32Array(0)
    disposeTensor(densT)
    if (colorT !== densT) disposeTensor(colorT)
    return { density, color }
  }

  try {
    const planes = splitTriplane(triplaneData)
    const features = new Float32Array(batchSize * 120)
    const points = new Float32Array(batchSize * 3)

    const r1 = 32
    const r1_2 = r1 * r1
    const r1Total = r1 * r1_2
    const v1 = new Float32Array(r1Total)
    const step1 = (2 * RADIUS) / (r1 - 1)
    for (let start = 0; start < r1Total; start += batchSize) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      const n = Math.min(batchSize, r1Total - start)
      for (let i = 0; i < n; i++) {
        const idx = start + i
        const zi = Math.floor(idx / r1_2)
        const rem = idx - zi * r1_2
        const yi = Math.floor(rem / r1)
        const xi = rem - yi * r1
        points[i * 3] = -RADIUS + xi * step1
        points[i * 3 + 1] = -RADIUS + yi * step1
        points[i * 3 + 2] = -RADIUS + zi * step1
      }
      sampleTriplaneFeatures(planes, points, n, features)
      const { density } = await decodeBatchLocal(features, n, false)
      v1.set(density, start)
      await yieldToBrowser(0)
    }

    const seed1 = new Uint8Array(r1Total)
    let anySeed1 = false
    for (let i = 0; i < r1Total; i++) {
      if (v1[i]! > 0.2) {
        seed1[i] = 1
        anySeed1 = true
      }
    }
    if (!anySeed1) {
      throw new Error(
        'Could not extract a surface — try a clearer subject photo with a simple background.',
      )
    }
    const act1 = dilateMask3D(seed1, r1, 1)

    const r2 = Math.min(96, resolution)
    const r2_2 = r2 * r2
    const r2Total = r2 * r2_2
    const v2 = new Float32Array(r2Total)
    const step2 = (2 * RADIUS) / Math.max(1, r2 - 1)
    const map12 = new Int32Array(r2)
    for (let i = 0; i < r2; i++) {
      map12[i] = Math.round((i * (r1 - 1)) / Math.max(1, r2 - 1))
    }

    const s2List: number[] = []
    for (let z = 0; z < r2; z++) {
      const cz = map12[z]! * r1_2
      for (let y = 0; y < r2; y++) {
        const cy = cz + map12[y]! * r1
        for (let x = 0; x < r2; x++) {
          if (act1[cy + map12[x]!]) s2List.push(z * r2_2 + y * r2 + x)
        }
      }
    }
    for (let start = 0; start < s2List.length; start += batchSize) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      const n = Math.min(batchSize, s2List.length - start)
      for (let i = 0; i < n; i++) {
        const idx = s2List[start + i]!
        const zi = Math.floor(idx / r2_2)
        const rem = idx - zi * r2_2
        const yi = Math.floor(rem / r2)
        const xi = rem - yi * r2
        points[i * 3] = -RADIUS + xi * step2
        points[i * 3 + 1] = -RADIUS + yi * step2
        points[i * 3 + 2] = -RADIUS + zi * step2
      }
      sampleTriplaneFeatures(planes, points, n, features)
      const { density } = await decodeBatchLocal(features, n, false)
      for (let i = 0; i < n; i++) v2[s2List[start + i]!] = density[i]!
      await yieldToBrowser(0)
    }

    const inside2 = new Uint8Array(r2Total)
    const outside2 = new Uint8Array(r2Total)
    for (let i = 0; i < r2Total; i++) {
      if (v2[i]! > ISO) inside2[i] = 1
      else outside2[i] = 1
    }
    const nearInside = dilateMask3D(inside2, r2, 2)
    const nearOutside = dilateMask3D(outside2, r2, 2)
    const shellSeed = new Uint8Array(r2Total)
    for (let i = 0; i < r2Total; i++) {
      const d = v2[i]!
      if ((nearInside[i] && nearOutside[i]) || (d > 0.5 && d < 80)) {
        shellSeed[i] = 1
      }
    }
    const shell2 = dilateMask3D(shellSeed, r2, 1)
    const deepInside2 = new Uint8Array(r2Total)
    for (let i = 0; i < r2Total; i++) {
      if (inside2[i] && !shell2[i]) deepInside2[i] = 1
    }

    const map23 = new Int32Array(resolution)
    for (let i = 0; i < resolution; i++) {
      map23[i] = Math.round((i * (r2 - 1)) / Math.max(1, resolution - 1))
    }

    let minGx = resolution
    let minGy = resolution
    let minGz = resolution
    let maxGx = -1
    let maxGy = -1
    let maxGz = -1
    for (let z = 0; z < resolution; z++) {
      const mz = map23[z]! * r2_2
      for (let y = 0; y < resolution; y++) {
        const my = mz + map23[y]! * r2
        for (let x = 0; x < resolution; x++) {
          const ci = my + map23[x]!
          if (shell2[ci] || deepInside2[ci]) {
            if (x < minGx) minGx = x
            if (x > maxGx) maxGx = x
            if (y < minGy) minGy = y
            if (y > maxGy) maxGy = y
            if (z < minGz) minGz = z
            if (z > maxGz) maxGz = z
          }
        }
      }
    }
    if (maxGx < minGx || maxGy < minGy || maxGz < minGz) {
      throw new Error(
        'Could not extract a surface — try a clearer subject photo with a simple background.',
      )
    }

    minGx = Math.max(0, minGx - 1)
    minGy = Math.max(0, minGy - 1)
    minGz = Math.max(0, minGz - 1)
    maxGx = Math.min(resolution - 1, maxGx + 1)
    maxGy = Math.min(resolution - 1, maxGy + 1)
    maxGz = Math.min(resolution - 1, maxGz + 1)

    const bnx = maxGx - minGx + 1
    const bny = maxGy - minGy + 1
    const bnz = maxGz - minGz + 1
    const stepFine = (2 * RADIUS) / Math.max(1, resolution - 1)
    const minX = -RADIUS + minGx * stepFine
    const minY = -RADIUS + minGy * stepFine
    const minZ = -RADIUS + minGz * stepFine

    const bSlice = bnx * bny
    const totalCellLayers = Math.max(1, bnz - 1)
    const effectiveSlabCells = Math.max(2, Math.min(slabCells, totalCellLayers))
    const totalSlabs = Math.ceil(totalCellLayers / effectiveSlabCells)
    const slabVol = new Float32Array(bSlice * (effectiveSlabCells + 1))
    const mcStream = new MarchingCubesStream(
      bnx,
      bny,
      ISO,
      minX,
      minY,
      minZ,
      stepFine,
    )

    let prevOff = -1
    for (let slabIdx = 0; slabIdx < totalSlabs; slabIdx++) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      const zCellStart = slabIdx * effectiveSlabCells
      const cellsThisSlab = Math.min(
        effectiveSlabCells,
        totalCellLayers - zCellStart,
      )
      const slabSliceCount = cellsThisSlab + 1
      if (slabIdx > 0 && prevOff >= 0) {
        slabVol.copyWithin(0, prevOff, prevOff + bSlice)
      }
      const firstNewZ = slabIdx === 0 ? 0 : 1
      slabVol.fill(0, firstNewZ * bSlice, slabSliceCount * bSlice)

      const slabWork: number[] = []
      for (let zl = firstNewZ; zl < slabSliceCount; zl++) {
        const mz = map23[minGz + zCellStart + zl]! * r2_2
        const zOff = zl * bSlice
        for (let y = 0; y < bny; y++) {
          const my = mz + map23[minGy + y]! * r2
          const yOff = zOff + y * bnx
          for (let x = 0; x < bnx; x++) {
            const ci = my + map23[minGx + x]!
            if (shell2[ci]) slabWork.push(yOff + x)
            else if (deepInside2[ci]) slabVol[yOff + x] = ISO + 100
          }
        }
      }

      for (let start = 0; start < slabWork.length; start += batchSize) {
        const n = Math.min(batchSize, slabWork.length - start)
        for (let i = 0; i < n; i++) {
          const idx = slabWork[start + i]!
          const zl = Math.floor(idx / bSlice)
          const rem = idx - zl * bSlice
          const yi = Math.floor(rem / bnx)
          const xi = rem - yi * bnx
          points[i * 3] = minX + xi * stepFine
          points[i * 3 + 1] = minY + yi * stepFine
          points[i * 3 + 2] = minZ + (zCellStart + zl) * stepFine
        }
        sampleTriplaneFeatures(planes, points, n, features)
        const { density } = await decodeBatchLocal(features, n, false)
        for (let i = 0; i < n; i++) slabVol[slabWork[start + i]!] = density[i]!
        await yieldToBrowser(0)
      }

      mcStream.appendSlab(slabVol, slabSliceCount, zCellStart)
      prevOff = (slabSliceCount - 1) * bSlice
      onProgress?.({
        stage: 'densify',
        progress: Math.min(84, 62 + Math.round(((slabIdx + 1) / totalSlabs) * 22)),
        label: `Stage 4/5: Refining & meshing chunk ${slabIdx + 1}/${totalSlabs} (${resolution}³)…`,
      })
    }

    const mesh = mcStream.finish()
    await taubinSmoothAsync(
      mesh.positions,
      mesh.indices,
      2,
      constrained ? () => yieldToBrowser(16) : undefined,
    )

    const vertCount = mesh.positions.length / 3
    const colors = new Float32Array(vertCount * 3)
    for (let start = 0; start < vertCount; start += batchSize) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      const n = Math.min(batchSize, vertCount - start)
      for (let i = 0; i < n; i++) {
        const vi = start + i
        points[i * 3] = mesh.positions[vi * 3]!
        points[i * 3 + 1] = mesh.positions[vi * 3 + 1]!
        points[i * 3 + 2] = mesh.positions[vi * 3 + 2]!
      }
      sampleTriplaneFeatures(planes, points, n, features)
      const { color } = await decodeBatchLocal(features, n, true)
      for (let i = 0; i < n; i++) {
        colors[(start + i) * 3] = color[i * 3]!
        colors[(start + i) * 3 + 1] = color[i * 3 + 1]!
        colors[(start + i) * 3 + 2] = color[i * 3 + 2]!
      }
      await yieldToBrowser(0)
    }

    return {
      positions: mesh.positions,
      colors,
      indices: mesh.indices,
      chunkCount: totalSlabs,
    }
  } finally {
    await releaseSession(decoder)
  }
}

export function tripoModelApproxMb(): number {
  return APPROX_MB
}
