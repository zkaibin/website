/**
 * Client-only TripoSR image → textured 360° mesh (ONNX WebGPU / WASM).
 *
 * Serialized chunked pipeline (identical 256³ desktop quality on iPhone Safari):
 *   1) Dispose prior depth / matte models & settle memory
 *   2) Clean subject matte (BiRefNet Lite with U²-Net-p fallback) → immediately dispose matte
 *   3) Mid-grey 0.85 framing → 512² tensor + front-projection buffer → release scratch canvases
 *   4) Single-buffer download & run triplane_q8 (~485 MB) → release encoder & settle
 *   5) Adaptive 3-stage density decode:
 *        - Coarse 32³ probe → mid 96³ surface shell → drop coarse/mid grids
 *        - Fine 256³ refinement streamed in watertight Z-slab chunks (16 slices on iOS,
 *          ~4.4 MB slab vs ~67 MB full volume + <100 KB sliding vertex cache vs ~150 MB Map)
 *   6) Taubin smooth → chunked vertex color decode → release decoder & triplanes
 *   7) Depth-gated front-view photo color projection → release intermediates & settle
 *
 * Model: cgb/triposr-onnx-webgpu (MIT; upstream TripoSR Apache-2.0 / Stability).
 */

import type { DeviceProfile } from './device'
import { disposeDepth } from './depth'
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

const HF = 'https://huggingface.co'
const MODEL_ID = 'cgb/triposr-onnx-webgpu'
const TRIPLANE_FILE = 'triplane_q8.onnx'
const TRIPLANE_DATA = 'triplane_q8.onnx.data'
const DECODER_FILE = 'decoder.onnx'
const APPROX_MB = 485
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
        // Single-thread WASM without proxy worker avoids cross-module ORT init conflicts.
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
    const d = t as OrtTensor & { dispose?: () => void }
    d.dispose?.()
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

/** Prefer WebGPU on desktop; WASM on iOS/Safari (memory / EP stability). */
function preferWebGpu(profile: DeviceProfile): boolean {
  return (
    !profile.isIOS &&
    !profile.forceWasmML &&
    profile.hasWebGPU &&
    !profile.webgpuSoftware
  )
}

/**
 * On-device TripoSR is enabled on desktop, Android, and iPhone Safari via
 * serialized Z-slab chunked execution (matching desktop 256³ quality).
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
  return profile.tripoBatchSize || (profile.isIOS ? 512 : profile.isMobile ? 2048 : 8192)
}

export function tripoSlabCellsFor(profile: DeviceProfile): number {
  return profile.tripoSlabCells || (profile.isIOS ? 16 : profile.isMobile ? 24 : 32)
}

/**
 * Bilinear sample one plane (C×H×W) at normalized coords in [-1,1],
 * align_corners=false. Writes C features starting at `outOffset`.
 */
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

/** Sample concatenated triplane features [N,120] for points in world (-R..R). */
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
  // Expected [1,3,40,64,64] → three [40,64,64] views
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

async function createTriplaneSession(
  profile: DeviceProfile,
  signal: AbortSignal | undefined,
  onProgress?: (p: TripoProgress) => void,
): Promise<{ session: InferenceSession; device: string }> {
  const constrained = tripoConstrainedPath(profile)
  onProgress?.({
    stage: 'download',
    progress: 14,
    label: `Stage 2/5: Downloading TripoSR encoder (~${APPROX_MB} MB, first visit)…`,
  })

  // Sequential single-buffer downloads avoid 2× chunk-concatenation RAM spikes (~485 MB saved).
  let onnxBytes: Uint8Array | null = await fetchBinarySingleBuffer(
    modelUrl(TRIPLANE_FILE),
    signal,
    (r, t) => {
      const pct = 14 + Math.round((r / Math.max(1, t)) * 3)
      onProgress?.({
        stage: 'download',
        progress: Math.min(17, pct),
        label: 'Stage 2/5: Downloading TripoSR graph…',
      })
    },
  )
  if (signal?.aborted) {
    onnxBytes = null
    throw new DOMException('Aborted', 'AbortError')
  }

  let dataBytes: Uint8Array | null = await fetchBinarySingleBuffer(
    modelUrl(TRIPLANE_DATA),
    signal,
    (r, t) => {
      const frac = r / Math.max(1, t)
      const pct = 17 + Math.round(frac * 23)
      onProgress?.({
        stage: 'download',
        progress: Math.min(40, pct),
        label: `Stage 2/5: Downloading TripoSR weights… ${Math.round(frac * 100)}%`,
      })
    },
  )
  if (signal?.aborted) {
    onnxBytes = null
    dataBytes = null
    throw new DOMException('Aborted', 'AbortError')
  }

  onProgress?.({
    stage: 'load',
    progress: 41,
    label: 'Stage 2/5: Loading TripoSR encoder into memory…',
  })
  await settleMemory(constrained, constrained ? 120 : 8)

  const ort = await getOrt()
  const useGpu = preferWebGpu(profile)
  try {
    ort.env.wasm.numThreads = 1
    ort.env.wasm.proxy = false
  } catch {
    /* ignore */
  }

  const makeOptions = (providers: string[]): Record<string, unknown> => {
    const opts: Record<string, unknown> = {
      executionProviders: providers,
      // int8 weight-only MatMulNBits graph
      extra: { session: { disable_quant_qdq: '1' } },
      externalData: [
        {
          path: TRIPLANE_DATA,
          data: dataBytes!,
        },
      ],
    }
    if (constrained) {
      // Minimize peak WASM heap on iPhone/mobile by disabling pre-allocated CPU arenas.
      opts.enableCpuMemArena = false
      opts.enableMemPattern = false
      opts.graphOptimizationLevel = 'basic'
    }
    return opts
  }

  let session: InferenceSession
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
        console.warn('WebGPU TripoSR failed, retrying WASM…', err)
        try {
          session = await ort.InferenceSession.create(
            onnxBytes,
            makeOptions(['wasm']),
          )
          device = 'wasm'
        } catch (err2) {
          throw mapOrtError(err2)
        }
      } else {
        throw mapOrtError(err)
      }
    }
  } finally {
    // Release JS-side ~485 MB external weight reference immediately after session creation.
    onnxBytes = null
    dataBytes = null
  }

  await settleMemory(constrained, constrained ? 160 : 8)
  return { session, device }
}

async function createDecoderSession(
  profile: DeviceProfile,
  signal: AbortSignal | undefined,
  onProgress?: (p: TripoProgress) => void,
): Promise<InferenceSession> {
  const constrained = tripoConstrainedPath(profile)
  onProgress?.({
    stage: 'load',
    progress: 48,
    label: 'Stage 3/5: Loading TripoSR decoder…',
  })
  let bytes: Uint8Array | null = await fetchBinarySingleBuffer(
    modelUrl(DECODER_FILE),
    signal,
    (r, t) => {
      const pct = 48 + Math.round((r / Math.max(1, t)) * 3)
      onProgress?.({
        stage: 'download',
        progress: pct,
        label: 'Stage 3/5: Downloading TripoSR decoder…',
      })
    },
  )
  if (signal?.aborted) {
    bytes = null
    throw new DOMException('Aborted', 'AbortError')
  }

  const ort = await getOrt()
  const useGpu = preferWebGpu(profile)
  const makeOpts = (providers: string[]): Record<string, unknown> => {
    const opts: Record<string, unknown> = { executionProviders: providers }
    if (constrained) {
      opts.enableCpuMemArena = false
      opts.enableMemPattern = false
    }
    return opts
  }

  try {
    try {
      return await ort.InferenceSession.create(
        bytes,
        makeOpts(useGpu ? ['webgpu', 'wasm'] : ['wasm']),
      )
    } catch (err) {
      if (useGpu) {
        console.warn('WebGPU decoder failed, retrying WASM…', err)
        return await ort.InferenceSession.create(bytes, makeOpts(['wasm']))
      }
      throw err
    }
  } finally {
    bytes = null
  }
}

async function decodeBatch(
  ort: OrtModule,
  session: InferenceSession,
  features: Float32Array,
  count: number,
  needColor = true,
): Promise<{ density: Float32Array; color: Float32Array }> {
  const inputName = session.inputNames[0] ?? 'features'
  const feed = new ort.Tensor('float32', features.subarray(0, count * 120), [
    count,
    120,
  ])
  let result: Awaited<ReturnType<InferenceSession['run']>>
  try {
    result = await session.run({ [inputName]: feed })
  } finally {
    disposeTensor(feed)
  }

  const densName =
    session.outputNames.find((n) => /dens/i.test(n)) ?? session.outputNames[0]!
  const colorName =
    session.outputNames.find(
      (n) => /colou?r|rgb|feat/i.test(n) && n !== densName,
    ) ??
    session.outputNames[1] ??
    session.outputNames[0]!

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

  // 256×256 front depth buffer (max +X) prevents projecting onto occluded back surfaces.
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

async function runSubjectMatte(
  source: HTMLCanvasElement,
  profile: DeviceProfile,
  preferredKind: MatteKind,
  signal: AbortSignal | undefined,
  onProgress?: (p: TripoProgress) => void,
): Promise<MatteResult> {
  const constrained = tripoConstrainedPath(profile)
  // TripoSR consumes 512² input; capping matte output to <=640px saves up to 35 MB on large photos.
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
      const res = await estimateSubjectMatte(
        source,
        matteW,
        matteH,
        profile,
        {
          signal,
          kind,
          onProgress: (p) => {
            onProgress?.({
              stage: 'matte',
              progress: 3 + Math.round(p.progress * 0.08),
              label: `Stage 1/5: ${p.label}`,
            })
          },
        },
      )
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
 * Runs serialized Z-slab chunks at full 256³ resolution on both desktop and iPhone.
 */
export async function generateTripoMesh(
  source: HTMLCanvasElement,
  profile: DeviceProfile,
  options?: {
    signal?: AbortSignal
    onProgress?: (p: TripoProgress) => void
    matteKind?: MatteKind
  },
): Promise<SolidMeshData> {
  const signal = options?.signal
  const onProgress = options?.onProgress
  const resolution = tripoResolutionFor(profile)
  const batchSize = tripoBatchSizeFor(profile)
  const slabCells = tripoSlabCellsFor(profile)
  const constrained = tripoConstrainedPath(profile)

  if (!canRunTripoSR(profile)) {
    throw new Error(
      'Full 3D mesh needs more memory on this device. Try Cloud GLB or Local server 3D.',
    )
  }

  onProgress?.({
    stage: 'matte',
    progress: 1,
    label: 'Stage 1/5: Freeing prior models…',
  })
  await getOrt()
  await disposeDepth()
  await disposeMatte()
  await settleMemory(constrained, constrained ? 140 : 16)
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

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

  // Dispose matte session immediately before preprocessing & encoder allocation.
  await disposeMatte()
  await settleMemory(constrained, constrained ? 140 : 16)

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
  // Drop matte alpha buffer ASAP.
  matte = null
  const projRgb = prepared.projRgb
  const projAlpha = prepared.projAlpha
  const imgSize = prepared.width

  const { session: triplaneSession, device } = await createTriplaneSession(
    profile,
    signal,
    onProgress,
  )
  if (signal?.aborted) {
    await releaseSession(triplaneSession)
    throw new DOMException('Aborted', 'AbortError')
  }

  onProgress?.({
    stage: 'encode',
    progress: 43,
    label: 'Stage 2/5: Encoding 3D triplane features…',
  })
  await yieldToBrowser(48)
  await yieldToBrowser(48)

  const ort = await getOrt()
  const inputName = triplaneSession.inputNames[0] ?? 'image'
  const imageTensor = new ort.Tensor('float32', prepared.tensor, [
    1,
    3,
    prepared.width,
    prepared.height,
  ])
  // Tensor owns view; drop prepared wrapper ref so encoder tensor frees in finally.
  prepared = null

  let triplaneData: Float32Array
  try {
    const result = await triplaneSession.run({ [inputName]: imageTensor })
    const outName = triplaneSession.outputNames[0]!
    const out = result[outName]!
    triplaneData = Float32Array.from(out.data as Float32Array)
    disposeTensor(out)
  } catch (err) {
    throw mapOrtError(err)
  } finally {
    disposeTensor(imageTensor)
    await releaseSession(triplaneSession)
    await settleMemory(constrained, profile.isIOS ? 220 : constrained ? 160 : 64)
  }

  let planes: Float32Array[] | null = splitTriplane(triplaneData)

  const decoder = await createDecoderSession(profile, signal, onProgress)
  if (signal?.aborted) {
    await releaseSession(decoder)
    throw new DOMException('Aborted', 'AbortError')
  }

  let features: Float32Array | null = new Float32Array(batchSize * 120)
  let points: Float32Array | null = new Float32Array(batchSize * 3)
  let lastYield = performance.now()
  const maybeYield = async (force = false) => {
    if (constrained) {
      await settleMemory(true, profile.isIOS ? 24 : 8)
      lastYield = performance.now()
      return
    }
    if (force || performance.now() - lastYield >= 40) {
      await yieldToBrowser(0)
      lastYield = performance.now()
    }
  }

  // Stage 3/5: Adaptive coarse 32³ probe → mid 96³ surface shell localization
  onProgress?.({
    stage: 'densify',
    progress: 52,
    label: 'Stage 3/5: Coarse volume probe (32³)…',
  })

  const r1 = 32
  const r1_2 = r1 * r1
  const r1Total = r1 * r1_2
  let v1: Float32Array | null = new Float32Array(r1Total)
  const step1 = (2 * RADIUS) / (r1 - 1)
  for (let start = 0; start < r1Total; start += batchSize) {
    if (signal?.aborted) {
      await releaseSession(decoder)
      throw new DOMException('Aborted', 'AbortError')
    }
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
    const { density } = await decodeBatch(ort, decoder, features, n, false)
    v1.set(density, start)
    await maybeYield()
  }

  let seed1: Uint8Array | null = new Uint8Array(r1Total)
  let anySeed1 = false
  for (let i = 0; i < r1Total; i++) {
    if (v1[i]! > 0.2) {
      seed1[i] = 1
      anySeed1 = true
    }
  }
  v1 = null
  if (!anySeed1) {
    await releaseSession(decoder)
    throw new Error(
      'Could not extract a surface — try a clearer subject photo with a simple background.',
    )
  }
  let act1: Uint8Array | null = dilateMask3D(seed1, r1, 1)
  seed1 = null

  const r2 = Math.min(96, resolution)
  const r2_2 = r2 * r2
  const r2Total = r2 * r2_2
  let v2: Float32Array | null = new Float32Array(r2Total)
  const step2 = (2 * RADIUS) / Math.max(1, r2 - 1)
  const map12 = new Int32Array(r2)
  for (let i = 0; i < r2; i++) {
    map12[i] = Math.round((i * (r1 - 1)) / Math.max(1, r2 - 1))
  }

  const s2Count = (() => {
    let c = 0
    for (let z = 0; z < r2; z++) {
      const cz = map12[z]! * r1_2
      for (let y = 0; y < r2; y++) {
        const cy = cz + map12[y]! * r1
        for (let x = 0; x < r2; x++) {
          if (act1![cy + map12[x]!]) c++
        }
      }
    }
    return c
  })()
  let s2Indices: Int32Array | null = new Int32Array(s2Count)
  let s2Write = 0
  for (let z = 0; z < r2; z++) {
    const cz = map12[z]! * r1_2
    for (let y = 0; y < r2; y++) {
      const cy = cz + map12[y]! * r1
      for (let x = 0; x < r2; x++) {
        if (act1[cy + map12[x]!]) {
          s2Indices[s2Write++] = z * r2_2 + y * r2 + x
        }
      }
    }
  }
  act1 = null

  for (let start = 0; start < s2Indices.length; start += batchSize) {
    if (signal?.aborted) {
      await releaseSession(decoder)
      throw new DOMException('Aborted', 'AbortError')
    }
    const n = Math.min(batchSize, s2Indices.length - start)
    for (let i = 0; i < n; i++) {
      const idx = s2Indices[start + i]!
      const zi = Math.floor(idx / r2_2)
      const rem = idx - zi * r2_2
      const yi = Math.floor(rem / r2)
      const xi = rem - yi * r2
      points[i * 3] = -RADIUS + xi * step2
      points[i * 3 + 1] = -RADIUS + yi * step2
      points[i * 3 + 2] = -RADIUS + zi * step2
    }
    sampleTriplaneFeatures(planes, points, n, features)
    const { density } = await decodeBatch(ort, decoder, features, n, false)
    for (let i = 0; i < n; i++) {
      v2[s2Indices[start + i]!] = density[i]!
    }
    onProgress?.({
      stage: 'densify',
      progress:
        55 + Math.round(((start + n) / Math.max(1, s2Indices.length)) * 7),
      label: `Stage 3/5: Locating surface shell (${r2}³)… ${Math.round(((start + n) / Math.max(1, s2Indices.length)) * 100)}%`,
    })
    await maybeYield()
  }
  s2Indices = null

  // Identify fine surface shell and deep interior at r2, then release v2.
  let inside2: Uint8Array | null = new Uint8Array(r2Total)
  let outside2: Uint8Array | null = new Uint8Array(r2Total)
  for (let i = 0; i < r2Total; i++) {
    if (v2[i]! > ISO) inside2[i] = 1
    else outside2[i] = 1
  }
  const nearInside = dilateMask3D(inside2, r2, 2)
  const nearOutside = dilateMask3D(outside2, r2, 2)
  outside2 = null
  let shellSeed: Uint8Array | null = new Uint8Array(r2Total)
  for (let i = 0; i < r2Total; i++) {
    const d = v2[i]!
    if ((nearInside[i] && nearOutside[i]) || (d > 0.5 && d < 80)) {
      shellSeed[i] = 1
    }
  }
  v2 = null
  let shell2: Uint8Array | null = dilateMask3D(shellSeed, r2, 1)
  shellSeed = null
  let deepInside2: Uint8Array | null = new Uint8Array(r2Total)
  for (let i = 0; i < r2Total; i++) {
    if (inside2[i] && !shell2[i]) deepInside2[i] = 1
  }
  inside2 = null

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
    await releaseSession(decoder)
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

  // Stage 4/5: Serialized Z-slab fine 256³ refinement + watertight streaming marching cubes.
  // Keeps only (slabCells + 1) slices in RAM (~4.4 MB on iOS) instead of full 256³ (~67 MB).
  const bSlice = bnx * bny
  const totalCellLayers = Math.max(1, bnz - 1)
  const effectiveSlabCells = Math.max(2, Math.min(slabCells, totalCellLayers))
  const totalSlabs = Math.ceil(totalCellLayers / effectiveSlabCells)
  let slabVol: Float32Array | null = new Float32Array(
    bSlice * (effectiveSlabCells + 1),
  )

  const mcStream = new MarchingCubesStream(
    bnx,
    bny,
    ISO,
    minX,
    minY,
    minZ,
    stepFine,
  )

  let prevSlabLastSliceOffset = -1

  for (let slabIdx = 0; slabIdx < totalSlabs; slabIdx++) {
    if (signal?.aborted) {
      await releaseSession(decoder)
      throw new DOMException('Aborted', 'AbortError')
    }
    const zCellStart = slabIdx * effectiveSlabCells
    const cellsThisSlab = Math.min(
      effectiveSlabCells,
      totalCellLayers - zCellStart,
    )
    const slabSliceCount = cellsThisSlab + 1

    // Carry forward shared boundary slice from previous slab (zero duplicate decoding).
    if (slabIdx > 0 && prevSlabLastSliceOffset >= 0) {
      slabVol.copyWithin(
        0,
        prevSlabLastSliceOffset,
        prevSlabLastSliceOffset + bSlice,
      )
    }

    const firstNewLocalZ = slabIdx === 0 ? 0 : 1
    // Zero only the newly evaluated slices in this slab.
    slabVol.fill(0, firstNewLocalZ * bSlice, slabSliceCount * bSlice)

    // First pass: count shell voxels in new slices + mark deep interior.
    let workCount = 0
    for (let zl = firstNewLocalZ; zl < slabSliceCount; zl++) {
      const zGlobal = zCellStart + zl
      const mz = map23[minGz + zGlobal]! * r2_2
      const zOff = zl * bSlice
      for (let y = 0; y < bny; y++) {
        const my = mz + map23[minGy + y]! * r2
        const yOff = zOff + y * bnx
        for (let x = 0; x < bnx; x++) {
          const ci = my + map23[minGx + x]!
          if (shell2[ci]) {
            workCount++
          } else if (deepInside2[ci]) {
            slabVol[yOff + x] = ISO + 100
          }
        }
      }
    }

    if (workCount > 0) {
      const slabWork = new Int32Array(workCount)
      let wi = 0
      for (let zl = firstNewLocalZ; zl < slabSliceCount; zl++) {
        const zGlobal = zCellStart + zl
        const mz = map23[minGz + zGlobal]! * r2_2
        const zOff = zl * bSlice
        for (let y = 0; y < bny; y++) {
          const my = mz + map23[minGy + y]! * r2
          const yOff = zOff + y * bnx
          for (let x = 0; x < bnx; x++) {
            const ci = my + map23[minGx + x]!
            if (shell2[ci]) {
              slabWork[wi++] = yOff + x
            }
          }
        }
      }

      for (let start = 0; start < workCount; start += batchSize) {
        if (signal?.aborted) {
          await releaseSession(decoder)
          throw new DOMException('Aborted', 'AbortError')
        }
        const n = Math.min(batchSize, workCount - start)
        for (let i = 0; i < n; i++) {
          const idx = slabWork[start + i]!
          const zl = Math.floor(idx / bSlice)
          const rem = idx - zl * bSlice
          const yi = Math.floor(rem / bnx)
          const xi = rem - yi * bnx
          const zGlobal = zCellStart + zl
          points[i * 3] = minX + xi * stepFine
          points[i * 3 + 1] = minY + yi * stepFine
          points[i * 3 + 2] = minZ + zGlobal * stepFine
        }
        sampleTriplaneFeatures(planes, points, n, features)
        const { density } = await decodeBatch(ort, decoder, features, n, false)
        for (let i = 0; i < n; i++) {
          slabVol[slabWork[start + i]!] = density[i]!
        }

        const slabFrac = (slabIdx + (start + n) / workCount) / totalSlabs
        onProgress?.({
          stage: 'densify',
          progress: Math.min(84, 62 + Math.round(slabFrac * 22)),
          label: `Stage 4/5: Refining & meshing chunk ${slabIdx + 1}/${totalSlabs} (${resolution}³)… ${Math.round(slabFrac * 100)}%`,
        })
        await maybeYield()
      }
    } else {
      const slabFrac = (slabIdx + 1) / totalSlabs
      onProgress?.({
        stage: 'densify',
        progress: Math.min(84, 62 + Math.round(slabFrac * 22)),
        label: `Stage 4/5: Refining & meshing chunk ${slabIdx + 1}/${totalSlabs} (${resolution}³)… ${Math.round(slabFrac * 100)}%`,
      })
    }

    mcStream.appendSlab(slabVol, slabSliceCount, zCellStart)
    prevSlabLastSliceOffset = (slabSliceCount - 1) * bSlice
    await maybeYield(true)
  }

  // Release volume + shell masks immediately before smoothing & vertex coloring.
  slabVol = null
  shell2 = null
  deepInside2 = null

  const mesh = mcStream.finish()
  if (mesh.positions.length < 9 || mesh.indices.length < 3) {
    await releaseSession(decoder)
    throw new Error(
      'Could not extract a surface — try a clearer subject photo with a simple background.',
    )
  }

  onProgress?.({
    stage: 'mesh',
    progress: 86,
    label: 'Stage 5/5: Smoothing surface mesh…',
  })
  await taubinSmoothAsync(
    mesh.positions,
    mesh.indices,
    2,
    constrained ? () => yieldToBrowser(16) : undefined,
  )

  onProgress?.({
    stage: 'color',
    progress: 88,
    label: 'Stage 5/5: Colouring mesh vertices…',
  })
  const vertCount = mesh.positions.length / 3
  const colors = new Float32Array(vertCount * 3)
  const totalColorChunks = Math.max(1, Math.ceil(vertCount / batchSize))
  let colorChunk = 0

  for (let start = 0; start < vertCount; start += batchSize) {
    if (signal?.aborted) {
      await releaseSession(decoder)
      throw new DOMException('Aborted', 'AbortError')
    }
    colorChunk++
    const n = Math.min(batchSize, vertCount - start)
    for (let i = 0; i < n; i++) {
      const vi = start + i
      points[i * 3] = mesh.positions[vi * 3]!
      points[i * 3 + 1] = mesh.positions[vi * 3 + 1]!
      points[i * 3 + 2] = mesh.positions[vi * 3 + 2]!
    }
    sampleTriplaneFeatures(planes, points, n, features)
    const { color } = await decodeBatch(ort, decoder, features, n, true)
    for (let i = 0; i < n; i++) {
      colors[(start + i) * 3] = color[i * 3]!
      colors[(start + i) * 3 + 1] = color[i * 3 + 1]!
      colors[(start + i) * 3 + 2] = color[i * 3 + 2]!
    }
    onProgress?.({
      stage: 'color',
      progress: 88 + Math.round(((start + n) / vertCount) * 8),
      label: `Stage 5/5: Colouring chunk ${colorChunk}/${totalColorChunks}… ${Math.round(((start + n) / vertCount) * 100)}%`,
    })
    await maybeYield()
  }

  // Release decoder session + triplane buffers BEFORE front-view projection & WebGL upload.
  await releaseSession(decoder)
  planes = null
  features = null
  points = null
  triplaneData = new Float32Array(0)
  await settleMemory(constrained, profile.isIOS ? 120 : 16)

  onProgress?.({
    stage: 'color',
    progress: 97,
    label: 'Stage 5/5: Projecting crisp front photo colours…',
  })
  await yieldToBrowser(8)

  projectFrontViewColors(
    mesh.positions,
    mesh.indices,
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

  return {
    positions: mesh.positions,
    colors,
    indices: mesh.indices,
    resolution,
    threshold: ISO,
    modelId: `${MODEL_ID}/${TRIPLANE_FILE}`,
    label: 'TripoSR (int8 ONNX)',
    approxMb: APPROX_MB,
    device,
    matteLabel,
    matteId,
    vertexCount: vertCount,
    triangleCount: mesh.indices.length / 3,
    chunkCount: totalSlabs,
  }
}

export function tripoModelApproxMb(): number {
  return APPROX_MB
}
