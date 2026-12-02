/**
 * Client-only TripoSR image → textured mesh (ONNX WebGPU / WASM).
 *
 * Phases (sequential, unload between heavy stages):
 *   1) dispose depth / matte leftovers
 *   2) subject matte
 *   3) mid-grey 0.85 framing → 512²
 *   4) triplane_q8 (~485 MB) → release
 *   5) decoder batches over a density grid (slow, tiled)
 *   6) marching cubes → vertex colour pass → release decoder
 *
 * Model: cgb/triposr-onnx-webgpu (MIT; upstream TripoSR Apache-2.0 / Stability).
 */

import type { DeviceProfile } from './device'
import { disposeDepth } from './depth'
import {
  disposeMatte,
  estimateSubjectMatte,
  type MatteKind,
} from './matte'
import { marchingCubesBox, taubinSmooth } from './marchingCubes'
import { prepareTripoInput } from './tripoPreprocess'
import { settleMemory, yieldToBrowser } from './inpaint'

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
        // Single-thread WASM. Do NOT enable wasm.proxy here: matte/inpaint may
        // already have initialized ORT without a proxy worker. Flipping
        // proxy=true afterward throws "worker not ready" and On-device 3D
        // silently falls back to the same parallax view as Fill.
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
      'ONNX Runtime was already started without a proxy worker (matte/depth). Refresh the page and try On-device 3D again — or use Local server 3D / Cloud GLB for a full 360° mesh.',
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

async function fetchWithProgress(
  url: string,
  signal: AbortSignal | undefined,
  onProgress: (received: number, total: number) => void,
): Promise<ArrayBuffer> {
  const res = await fetch(url, { signal })
  if (!res.ok) throw new Error(`Failed to download ${url} (${res.status}).`)
  const total = Number(res.headers.get('content-length') || 0)
  if (!res.body || !total) {
    const buf = await res.arrayBuffer()
    onProgress(buf.byteLength, buf.byteLength)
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
      onProgress(received, total)
    }
  }
  const out = new Uint8Array(received)
  let offset = 0
  for (const c of chunks) {
    out.set(c, offset)
    offset += c.length
  }
  chunks.length = 0
  return out.buffer
}

/** Prefer WebGPU on desktop; WASM on iOS/Safari (memory / EP quirks). */
function preferWebGpu(profile: DeviceProfile): boolean {
  return (
    !profile.isIOS &&
    !profile.forceWasmInpaint &&
    profile.hasWebGPU &&
    !profile.webgpuSoftware
  )
}

/**
 * Same TripoSR ONNX as desktop (~485 MB encoder). Peak RAM is dominated by
 * loading the encoder — slowing densify does not shrink that peak.
 *
 * - Desktop / Android: allowed (mobile uses a constrained slow path).
 * - iPhone Safari: blocked by default (tab jetsam ~1–1.5 GB). Prefer the
 *   Mac Mini local API (`localGlb.ts`) for the same model. Experimental
 *   in-tab attempts are opt-in via `allowIosExperimental`.
 */
export function canRunTripoSR(
  profile: DeviceProfile,
  options?: { allowIosExperimental?: boolean },
): boolean {
  if (profile.isIOS) return Boolean(options?.allowIosExperimental)
  const nav = navigator as Navigator & { deviceMemory?: number }
  // Android Chrome sometimes reports 2; still allow constrained path.
  if (
    typeof nav.deviceMemory === 'number' &&
    nav.deviceMemory > 0 &&
    nav.deviceMemory < 2
  ) {
    return false
  }
  return true
}

/** True when we use the memory-tight / slower densify path. */
export function tripoConstrainedPath(profile: DeviceProfile): boolean {
  return profile.isIOS || profile.isMobile || profile.preferFallback
}

export function tripoResolutionFor(profile: DeviceProfile, higherQuality: boolean): number {
  // Adaptive 3-stage surface-shell evaluation skips ~95% empty air, so 256³ on
  // desktop evaluates fewer points than brute-force 96³ while preserving fine details.
  if (profile.isIOS) return higherQuality ? 112 : 96
  if (profile.isMobile || profile.preferFallback) {
    return higherQuality ? 192 : 128
  }
  return 256
}

export function tripoBatchSizeFor(profile: DeviceProfile): number {
  if (profile.isIOS) return 512
  if (profile.preferFallback || profile.isMobile) return 2048
  return 8192
}

export function tripoIosExperimentalHint(): string {
  return (
    'iPhone Safari often kills the tab while loading the ~485 MB TripoSR encoder ' +
    '(not because densify is slow). Prefer Local server 3D on a Mac Mini for the same model.'
  )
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
  // PyTorch grid_sample align_corners=False:
  //   ix = ((x + 1) * size) / 2 - 0.5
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
    // Clamp lightly so out-of-radius queries don't explode.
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
  onProgress?.({
    stage: 'download',
    progress: 2,
    label: `Downloading TripoSR (~${APPROX_MB} MB, first visit)…`,
  })

  let onnxReceived = 0
  let dataReceived = 0
  let onnxTotal = 1
  let dataTotal = 1
  const report = () => {
    const total = onnxTotal + dataTotal
    const got = onnxReceived + dataReceived
    const pct = Math.min(78, Math.round((got / Math.max(1, total)) * 78))
    onProgress?.({
      stage: 'download',
      progress: Math.max(2, pct),
      label: `Downloading TripoSR… ${Math.round((got / Math.max(1, total)) * 100)}%`,
    })
  }

  const [onnxBuf, dataBuf] = await Promise.all([
    fetchWithProgress(modelUrl(TRIPLANE_FILE), signal, (r, t) => {
      onnxReceived = r
      onnxTotal = t
      report()
    }),
    fetchWithProgress(modelUrl(TRIPLANE_DATA), signal, (r, t) => {
      dataReceived = r
      dataTotal = t
      report()
    }),
  ])
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  onProgress?.({
    stage: 'load',
    progress: 82,
    label: 'Loading TripoSR encoder into memory…',
  })
  await yieldToBrowser(profile.isMobile ? 40 : 8)

  const ort = await getOrt()
  const useGpu = preferWebGpu(profile)
  const constrained = tripoConstrainedPath(profile)
  try {
    ort.env.wasm.numThreads = 1
    // Keep proxy off — see getOrt() comment (matte may have inited first).
    ort.env.wasm.proxy = false
  } catch {
    /* ignore */
  }

  await settleMemory(profile, constrained ? 120 : 0)

  const options: Record<string, unknown> = {
    executionProviders: useGpu ? ['webgpu', 'wasm'] : ['wasm'],
    // int8 weight-only MatMulNBits graph
    extra: { session: { disable_quant_qdq: '1' } },
    externalData: [
      {
        path: TRIPLANE_DATA,
        data: dataBuf,
      },
    ],
  }

  let session: InferenceSession
  let device: string
  try {
    session = await ort.InferenceSession.create(onnxBuf, options)
    device = useGpu ? 'webgpu|wasm' : 'wasm'
  } catch (err) {
    if (useGpu) {
      console.warn('WebGPU TripoSR failed, retrying WASM…', err)
      try {
        session = await ort.InferenceSession.create(onnxBuf, {
          executionProviders: ['wasm'],
          extra: { session: { disable_quant_qdq: '1' } },
          externalData: [{ path: TRIPLANE_DATA, data: dataBuf }],
        })
        device = 'wasm'
      } catch (err2) {
        throw mapOrtError(err2)
      }
    } else {
      throw mapOrtError(err)
    }
  }
  await settleMemory(profile, constrained ? 160 : 8)
  return { session, device }
}

async function createDecoderSession(
  profile: DeviceProfile,
  signal: AbortSignal | undefined,
  onProgress?: (p: TripoProgress) => void,
): Promise<InferenceSession> {
  onProgress?.({
    stage: 'load',
    progress: 48,
    label: 'Loading TripoSR decoder…',
  })
  const bytes = await fetchWithProgress(
    modelUrl(DECODER_FILE),
    signal,
    (r, t) => {
      const pct = 48 + Math.round((r / Math.max(1, t)) * 4)
      onProgress?.({
        stage: 'download',
        progress: pct,
        label: 'Downloading TripoSR decoder…',
      })
    },
  )
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
  const ort = await getOrt()
  const useGpu = preferWebGpu(profile)
  try {
    return await ort.InferenceSession.create(bytes, {
      executionProviders: useGpu ? ['webgpu', 'wasm'] : ['wasm'],
    })
  } catch (err) {
    if (useGpu) {
      console.warn('WebGPU decoder failed, retrying WASM…', err)
      return await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
      })
    }
    throw err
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
    session.outputNames.find((n) => /colou?r|rgb|feat/i.test(n) && n !== densName) ??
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

  // Compute outward vertex normals in native TripoSR coordinates (+X is front).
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
    normals[a]! += nx; normals[a + 1]! += ny; normals[a + 2]! += nz
    normals[b]! += nx; normals[b + 1]! += ny; normals[b + 2]! += nz
    normals[c]! += nx; normals[c + 1]! += ny; normals[c + 2]! += nz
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

  // Perspective projection rays from (+camDist, 0, 0) looking at origin.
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

  // Fit projected UV bbox to foreground matte bbox for pixel-accurate alignment.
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

  // 256×256 front depth buffer (max +X) to prevent projecting onto occluded back surfaces.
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
    const ua = uArr[a]!; const va = vArr[a]!; const xa = positions[a * 3]!
    const ub = uArr[b]!; const vb = vArr[b]!; const xb = positions[b * 3]!
    const uc = uArr[c]!; const vc = vArr[c]!; const xc = positions[c * 3]!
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
    const vis = Math.max(0, Math.min(1, 1 - Math.max(0, depthDiff - eps * 0.5) / (eps * 1.5)))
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
    inferredColors[o + 1] = inferredColors[o + 1]! * (1 - blend) + gSample * blend
    inferredColors[o + 2] = inferredColors[o + 2]! * (1 - blend) + bSample * blend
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

/**
 * Build a textured solid mesh from a photo canvas (client-only).
 */
export async function generateTripoMesh(
  source: HTMLCanvasElement,
  profile: DeviceProfile,
  options?: {
    signal?: AbortSignal
    onProgress?: (p: TripoProgress) => void
    /** Prefer BiRefNet for people when available */
    matteKind?: MatteKind
    higherQuality?: boolean
    /**
     * Opt-in iPhone Safari attempt. Same ONNX weights; often jetsams while
     * loading the encoder. Prefer local Mac Mini API instead.
     */
    allowIosExperimental?: boolean
  },
): Promise<SolidMeshData> {
  const signal = options?.signal
  const onProgress = options?.onProgress
  const resolution = tripoResolutionFor(profile, Boolean(options?.higherQuality))
  const batchSize = tripoBatchSizeFor(profile)
  const constrained = tripoConstrainedPath(profile)
  const allowIos = Boolean(options?.allowIosExperimental)

  if (!canRunTripoSR(profile, { allowIosExperimental: allowIos })) {
    throw new Error(
      profile.isIOS
        ? tripoIosExperimentalHint()
        : 'Full 3D mesh needs more memory on this device. Try the local Mac Mini API.',
    )
  }

  onProgress?.({
    stage: 'matte',
    progress: 1,
    label: constrained
      ? 'Freeing memory for TripoSR (slow path)…'
      : 'Freeing prior models…',
  })
  // Pin wasm.proxy=false before matte touches ORT (shared env singleton).
  await getOrt()
  await disposeDepth()
  await disposeMatte()
  await settleMemory(profile, constrained ? 140 : 16)

  const matteKind = options?.matteKind ?? 'u2netp'
  onProgress?.({
    stage: 'matte',
    progress: 4,
    label:
      matteKind === 'birefnet-lite'
        ? 'Cutting out subject (BiRefNet)…'
        : 'Cutting out subject…',
  })

  const matte = await estimateSubjectMatte(
    source,
    source.width,
    source.height,
    profile,
    {
      signal,
      kind: matteKind,
      onProgress: (p) => {
        onProgress?.({
          stage: 'matte',
          progress: 4 + Math.round(p.progress * 0.12),
          label: p.label,
        })
      },
    },
  )
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
  await disposeMatte()
  await yieldToBrowser(24)

  onProgress?.({
    stage: 'matte',
    progress: 18,
    label: 'Framing subject on mid-grey…',
  })
  const prepared = prepareTripoInput(
    source,
    matte.alpha,
    matte.width,
    matte.height,
  )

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
    progress: 86,
    label: 'Encoding triplane features (may take a few minutes)…',
  })
  // Paint the overlay before the long encode (main-thread WASM may hitch).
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
    await settleMemory(profile, constrained ? 180 : 64)
  }

  const planes = splitTriplane(triplaneData)

  const decoder = await createDecoderSession(profile, signal, onProgress)
  if (signal?.aborted) {
    await releaseSession(decoder)
    throw new DOMException('Aborted', 'AbortError')
  }

  const features = new Float32Array(batchSize * 120)
  const points = new Float32Array(batchSize * 3)
  let lastYield = performance.now()
  const maybeYield = async (force = false) => {
    if (constrained) {
      await settleMemory(profile, profile.isIOS ? 32 : 8)
      lastYield = performance.now()
      return
    }
    if (force || performance.now() - lastYield >= 40) {
      await yieldToBrowser(0)
      lastYield = performance.now()
    }
  }

  // Adaptive 3-stage surface-shell densification:
  //   Stage 1: coarse 32³ probe across [-R, R]³
  //   Stage 2: mid 96³ inside active coarse cells -> find surface shell + tight bbox
  //   Stage 3: fine `resolution`³ evaluated only on the surface shell inside tight bbox
  onProgress?.({
    stage: 'densify',
    progress: 52,
    label: `Probing volume (${resolution}³ adaptive)…`,
  })

  const r1 = 32
  const r1_2 = r1 * r1
  const r1Total = r1 * r1_2
  const v1 = new Float32Array(r1Total)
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

  const seed1 = new Uint8Array(r1Total)
  let anySeed1 = false
  for (let i = 0; i < r1Total; i++) {
    if (v1[i]! > 0.2) {
      seed1[i] = 1
      anySeed1 = true
    }
  }
  if (!anySeed1) {
    await releaseSession(decoder)
    throw new Error(
      'Could not extract a surface — try a clearer subject photo with a simple background.',
    )
  }
  const act1 = dilateMask3D(seed1, r1, 1)

  // Stage 2: mid grid (96³) inside active coarse region
  const r2 = Math.min(96, resolution)
  const r2_2 = r2 * r2
  const r2Total = r2 * r2_2
  const v2 = new Float32Array(r2Total)
  const step2 = (2 * RADIUS) / Math.max(1, r2 - 1)
  const map12 = new Int32Array(r2)
  for (let i = 0; i < r2; i++) {
    map12[i] = Math.round((i * (r1 - 1)) / Math.max(1, r2 - 1))
  }

  const s2Indices: number[] = []
  for (let z = 0; z < r2; z++) {
    const cz = map12[z]! * r1_2
    for (let y = 0; y < r2; y++) {
      const cy = cz + map12[y]! * r1
      for (let x = 0; x < r2; x++) {
        if (act1[cy + map12[x]!]) {
          s2Indices.push(z * r2_2 + y * r2 + x)
        }
      }
    }
  }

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
      progress: 56 + Math.round(((start + n) / Math.max(1, s2Indices.length)) * 6),
      label: `Locating surface (${r2}³)…`,
    })
    await maybeYield()
  }

  let subVol: Float32Array
  let bnx: number
  let bny: number
  let bnz: number
  let minX: number
  let minY: number
  let minZ: number
  let stepFine: number

  if (resolution <= r2) {
    subVol = v2
    bnx = r2
    bny = r2
    bnz = r2
    minX = -RADIUS
    minY = -RADIUS
    minZ = -RADIUS
    stepFine = step2
  } else {
    // Identify surface shell at r2 and deep interior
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
    let minGx = resolution
    let minGy = resolution
    let minGz = resolution
    let maxGx = -1
    let maxGy = -1
    let maxGz = -1

    const map23 = new Int32Array(resolution)
    for (let i = 0; i < resolution; i++) {
      map23[i] = Math.round((i * (r2 - 1)) / Math.max(1, resolution - 1))
    }

    for (let i = 0; i < r2Total; i++) {
      if (inside2[i] && !shell2[i]) deepInside2[i] = 1
    }

    // Tight occupied bounding box at fine resolution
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

    bnx = maxGx - minGx + 1
    bny = maxGy - minGy + 1
    bnz = maxGz - minGz + 1
    stepFine = (2 * RADIUS) / Math.max(1, resolution - 1)
    minX = -RADIUS + minGx * stepFine
    minY = -RADIUS + minGy * stepFine
    minZ = -RADIUS + minGz * stepFine

    const bSlice = bnx * bny
    subVol = new Float32Array(bSlice * bnz)
    const fineWork: number[] = []

    for (let z = 0; z < bnz; z++) {
      const mz = map23[minGz + z]! * r2_2
      const zOff = z * bSlice
      for (let y = 0; y < bny; y++) {
        const my = mz + map23[minGy + y]! * r2
        const yOff = zOff + y * bnx
        for (let x = 0; x < bnx; x++) {
          const ci = my + map23[minGx + x]!
          if (shell2[ci]) {
            fineWork.push(yOff + x)
          } else if (deepInside2[ci]) {
            subVol[yOff + x] = ISO + 100
          }
        }
      }
    }

    for (let start = 0; start < fineWork.length; start += batchSize) {
      if (signal?.aborted) {
        await releaseSession(decoder)
        throw new DOMException('Aborted', 'AbortError')
      }
      const n = Math.min(batchSize, fineWork.length - start)
      for (let i = 0; i < n; i++) {
        const idx = fineWork[start + i]!
        const zi = Math.floor(idx / bSlice)
        const rem = idx - zi * bSlice
        const yi = Math.floor(rem / bnx)
        const xi = rem - yi * bnx
        points[i * 3] = minX + xi * stepFine
        points[i * 3 + 1] = minY + yi * stepFine
        points[i * 3 + 2] = minZ + zi * stepFine
      }
      sampleTriplaneFeatures(planes, points, n, features)
      const { density } = await decodeBatch(ort, decoder, features, n, false)
      for (let i = 0; i < n; i++) {
        subVol[fineWork[start + i]!] = density[i]!
      }
      const pctDone = (start + n) / Math.max(1, fineWork.length)
      onProgress?.({
        stage: 'densify',
        progress: Math.min(82, 62 + Math.round(pctDone * 20)),
        label: constrained
          ? `Refining surface (${resolution}³, slow)… ${Math.round(pctDone * 100)}%`
          : `Refining surface (${resolution}³)… ${Math.round(pctDone * 100)}%`,
      })
      await maybeYield()
    }
  }

  onProgress?.({
    stage: 'mesh',
    progress: 84,
    label: 'Extracting & smoothing mesh…',
  })
  await yieldToBrowser(8)
  const mesh = marchingCubesBox(
    subVol,
    bnx,
    bny,
    bnz,
    ISO,
    minX,
    minY,
    minZ,
    stepFine,
  )
  if (mesh.positions.length < 9 || mesh.indices.length < 3) {
    await releaseSession(decoder)
    throw new Error(
      'Could not extract a surface — try a clearer subject photo with a simple background.',
    )
  }

  // Light non-shrinking Taubin smooth suppresses stair-stepping while keeping sharp spikes/tails.
  taubinSmooth(mesh.positions, mesh.indices, 2)

  onProgress?.({
    stage: 'color',
    progress: 90,
    label: 'Colouring mesh vertices…',
  })
  const vertCount = mesh.positions.length / 3
  const colors = new Float32Array(vertCount * 3)
  for (let start = 0; start < vertCount; start += batchSize) {
    if (signal?.aborted) {
      await releaseSession(decoder)
      throw new DOMException('Aborted', 'AbortError')
    }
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
      progress: 90 + Math.round(((start + n) / vertCount) * 8),
      label: `Colouring vertices… ${Math.round(((start + n) / vertCount) * 100)}%`,
    })
    await maybeYield()
  }

  // Blend reference photo colors onto front-facing visible vertices for faithful
  // front-view appearance, smoothly transitioning to inferred colors on sides/back.
  projectFrontViewColors(
    mesh.positions,
    mesh.indices,
    colors,
    prepared.projRgb,
    prepared.projAlpha,
    prepared.width,
  )

  await releaseSession(decoder)
  // Drop large intermediates
  triplaneData = new Float32Array(0)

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
    matteLabel: matte.label,
    matteId: matte.modelId,
    vertexCount: vertCount,
    triangleCount: mesh.indices.length / 3,
  }
}

export function tripoModelApproxMb(): number {
  return APPROX_MB
}
