/// <reference lib="webworker" />
/**
 * Ephemeral isolated Web Worker for TripoSR decoding + Z-slab 256³ marching cubes
 * + Taubin smoothing + chunked vertex coloring.
 *
 * Loads only tiny decoder.onnx (0.17 MB) on a fresh worker heap (~60–90 MB peak)
 * after the ~600+ MB encoder worker has already been terminated.
 */

import type { DeviceProfile } from '../lib/device'
import type { TripoProgress } from '../lib/tripoSR'
import {
  MarchingCubesStream,
  StreamingVolumeSmoother,
  bilateralNormalSmoothAsync,
  keepMainComponents,
  taubinSmoothAsync,
} from '../lib/marchingCubes'
import { fetchBinarySingleBuffer, settleMemory, yieldToBrowser } from '../lib/memory'
import { smoothHeadDeform, type HeadDeformInput } from '../lib/headDeform'

export interface TripoDecoderRequest {
  triplaneData: Float32Array
  resolution: number
  batchSize: number
  slabCells: number
  profile: DeviceProfile
  headDeform?: HeadDeformInput
}

export interface TripoDecoderResult {
  positions: Float32Array
  colors: Float32Array
  indices: Uint32Array
  chunkCount: number
}

const HF = 'https://huggingface.co'
const MODEL_ID = 'cgb/triposr-onnx-webgpu'
const DECODER_FILE = 'decoder.onnx'
const RADIUS = 0.87
const ISO = 20
const CHANNELS = 40
const PLANE_SIZE = 64

type OrtModule = typeof import('onnxruntime-web/webgpu')
type InferenceSession = import('onnxruntime-web').InferenceSession
type OrtTensor = import('onnxruntime-web').Tensor

const ctx = self as unknown as DedicatedWorkerGlobalScope

function postStage(stage: string, detail = '', ep?: string): void {
  ctx.postMessage({ type: 'stage', stage, detail, ep })
}

function postProgress(progress: TripoProgress): void {
  ctx.postMessage({ type: 'progress', progress })
}

function disposeTensor(t: OrtTensor | null | undefined): void {
  if (!t) return
  try {
    ;(t as OrtTensor & { dispose?: () => void }).dispose?.()
  } catch {
    /* ignore */
  }
}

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

async function decodeBatch(
  ort: OrtModule,
  session: InferenceSession,
  features: Float32Array,
  count: number,
  needColor: boolean,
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

ctx.onmessage = async (ev: MessageEvent<TripoDecoderRequest>) => {
  const { triplaneData, resolution, batchSize, slabCells, profile, headDeform } = ev.data
  const constrained = profile.isIOS || profile.isMobile || profile.preferFallback
  const useGpu =
    !profile.forceWasmML && profile.hasWebGPU && !profile.webgpuSoftware

  let decoder: InferenceSession | null = null

  try {
    postStage('tripo:decoder:load', 'Downloading decoder.onnx (0.17 MB)')
    postProgress({
      stage: 'load',
      progress: 48,
      label: 'Stage 3/5: Loading TripoSR decoder…',
    })

    let bytes: Uint8Array | null = await fetchBinarySingleBuffer(
      `${HF}/${MODEL_ID}/resolve/main/${DECODER_FILE}`,
      undefined,
      (r, t) => {
        postProgress({
          stage: 'download',
          progress: 48 + Math.round((r / Math.max(1, t)) * 3),
          label: 'Stage 3/5: Downloading TripoSR decoder…',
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

    const makeOpts = (providers: string[]): Record<string, unknown> => {
      const opts: Record<string, unknown> = {
        executionProviders: providers,
        enableMemPattern: true,
      }
      if (constrained) {
        opts.enableCpuMemArena = false
      }
      return opts
    }

    let ep = 'wasm'
    try {
      try {
        decoder = await ort.InferenceSession.create(
          bytes,
          makeOpts(useGpu ? ['webgpu', 'wasm'] : ['wasm']),
        )
        ep = useGpu ? 'webgpu|wasm' : 'wasm'
      } catch {
        decoder = await ort.InferenceSession.create(bytes, makeOpts(['wasm']))
        ep = 'wasm'
      }
    } finally {
      bytes = null
    }

    const planes = splitTriplane(triplaneData)
    const features = new Float32Array(batchSize * 120)
    const points = new Float32Array(batchSize * 3)

    let lastYield = performance.now()
    const maybeYield = async (force = false) => {
      if (constrained) {
        await yieldToBrowser(profile.isIOS ? 8 : 0)
        lastYield = performance.now()
        return
      }
      if (force || performance.now() - lastYield >= 40) {
        await yieldToBrowser(0)
        lastYield = performance.now()
      }
    }

    // Stage 3: Coarse 32³ probe
    postStage('tripo:decoder:coarse-32', 'Coarse volume probe (32³)', ep)
    postProgress({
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
      throw new Error(
        'Could not extract a surface — try a clearer subject photo with a simple background.',
      )
    }
    let act1: Uint8Array | null = dilateMask3D(seed1, r1, 1)
    seed1 = null

    // Mid 96³ surface shell localization
    const r2 = Math.min(96, resolution)
    const r2_2 = r2 * r2
    const r2Total = r2 * r2_2
    postStage('tripo:decoder:mid-96', `Locating surface shell (${r2}³)`, ep)
    let v2: Float32Array | null = new Float32Array(r2Total)
    const step2 = (2 * RADIUS) / Math.max(1, r2 - 1)
    const map12 = new Int32Array(r2)
    for (let i = 0; i < r2; i++) {
      map12[i] = Math.round((i * (r1 - 1)) / Math.max(1, r2 - 1))
    }

    let s2Count = 0
    for (let z = 0; z < r2; z++) {
      const cz = map12[z]! * r1_2
      for (let y = 0; y < r2; y++) {
        const cy = cz + map12[y]! * r1
        for (let x = 0; x < r2; x++) {
          if (act1[cy + map12[x]!]) s2Count++
        }
      }
    }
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
      postProgress({
        stage: 'densify',
        progress:
          55 + Math.round(((start + n) / Math.max(1, s2Indices.length)) * 7),
        label: `Stage 3/5: Locating surface shell (${r2}³)… ${Math.round(((start + n) / Math.max(1, s2Indices.length)) * 100)}%`,
      })
      await maybeYield()
    }
    s2Indices = null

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
      throw new Error(
        'Could not extract a surface — try a clearer subject photo with a simple background.',
      )
    }

    minGx = Math.max(0, minGx - 2)
    minGy = Math.max(0, minGy - 2)
    minGz = Math.max(0, minGz - 2)
    maxGx = Math.min(resolution - 1, maxGx + 2)
    maxGy = Math.min(resolution - 1, maxGy + 2)
    maxGz = Math.min(resolution - 1, maxGz + 2)

    const bnx = maxGx - minGx + 1
    const bny = maxGy - minGy + 1
    const bnz = maxGz - minGz + 1
    const stepFine = (2 * RADIUS) / Math.max(1, resolution - 1)
    const minX = -RADIUS + minGx * stepFine
    const minY = -RADIUS + minGy * stepFine
    const minZ = -RADIUS + minGz * stepFine

    // Stage 4: Serialized Z-slab 256³ refinement + streaming 3D binomial density
    // smoothing + watertight marching cubes (constant low slab RAM).
    const bSlice = bnx * bny
    const effectiveSlabSlices = Math.max(2, Math.min(slabCells, bnz))
    const totalSlabs = Math.ceil(bnz / effectiveSlabSlices)
    let slabVol: Float32Array | null = new Float32Array(
      bSlice * effectiveSlabSlices,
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
    const volSmoother = new StreamingVolumeSmoother(bnx, bny, mcStream)

    for (let slabIdx = 0; slabIdx < totalSlabs; slabIdx++) {
      postStage(
        `tripo:decoder:slab-${slabIdx + 1}/${totalSlabs}`,
        `Z-slab ${slabIdx + 1}/${totalSlabs} (${bnx}×${bny}×${effectiveSlabSlices})`,
        ep,
      )
      const zSliceStart = slabIdx * effectiveSlabSlices
      const slabSliceCount = Math.min(effectiveSlabSlices, bnz - zSliceStart)

      slabVol.fill(0, 0, slabSliceCount * bSlice)

      let workCount = 0
      for (let zl = 0; zl < slabSliceCount; zl++) {
        const zGlobal = zSliceStart + zl
        const mz = map23[minGz + zGlobal]! * r2_2
        const zOff = zl * bSlice
        for (let y = 0; y < bny; y++) {
          const my = mz + map23[minGy + y]! * r2
          const yOff = zOff + y * bnx
          for (let x = 0; x < bnx; x++) {
            const ci = my + map23[minGx + x]!
            if (shell2[ci]) workCount++
            else if (deepInside2[ci]) slabVol[yOff + x] = ISO + 100
          }
        }
      }

      if (workCount > 0) {
        const slabWork = new Int32Array(workCount)
        let wi = 0
        for (let zl = 0; zl < slabSliceCount; zl++) {
          const zGlobal = zSliceStart + zl
          const mz = map23[minGz + zGlobal]! * r2_2
          const zOff = zl * bSlice
          for (let y = 0; y < bny; y++) {
            const my = mz + map23[minGy + y]! * r2
            const yOff = zOff + y * bnx
            for (let x = 0; x < bnx; x++) {
              const ci = my + map23[minGx + x]!
              if (shell2[ci]) slabWork[wi++] = yOff + x
            }
          }
        }

        for (let start = 0; start < workCount; start += batchSize) {
          const n = Math.min(batchSize, workCount - start)
          for (let i = 0; i < n; i++) {
            const idx = slabWork[start + i]!
            const zl = Math.floor(idx / bSlice)
            const rem = idx - zl * bSlice
            const yi = Math.floor(rem / bnx)
            const xi = rem - yi * bnx
            const zGlobal = zSliceStart + zl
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
          postProgress({
            stage: 'densify',
            progress: Math.min(84, 62 + Math.round(slabFrac * 22)),
            label: `Stage 4/5: Refining & meshing chunk ${slabIdx + 1}/${totalSlabs} (${resolution}³)… ${Math.round(slabFrac * 100)}%`,
          })
          await maybeYield()
        }
      } else {
        const slabFrac = (slabIdx + 1) / totalSlabs
        postProgress({
          stage: 'densify',
          progress: Math.min(84, 62 + Math.round(slabFrac * 22)),
          label: `Stage 4/5: Refining & meshing chunk ${slabIdx + 1}/${totalSlabs} (${resolution}³)… ${Math.round(slabFrac * 100)}%`,
        })
      }

      for (let zl = 0; zl < slabSliceCount; zl++) {
        volSmoother.pushSlice(slabVol.subarray(zl * bSlice, (zl + 1) * bSlice))
      }
      await settleMemory(constrained, profile.isIOS ? 16 : 0)
    }

    volSmoother.flush()
    slabVol = null
    shell2 = null
    deepInside2 = null

    let mesh = mcStream.finish()
    if (mesh.positions.length < 9 || mesh.indices.length < 3) {
      throw new Error(
        'Could not extract a surface — try a clearer subject photo with a simple background.',
      )
    }

    mesh = keepMainComponents(mesh.positions, mesh.indices, 0.01)

    postStage(
      'tripo:decoder:smooth',
      `Taubin + bilateral smooth (${(mesh.positions.length / 3).toLocaleString()} verts)`,
      ep,
    )
    postProgress({
      stage: 'mesh',
      progress: 85,
      label: 'Stage 5/5: Smoothing surface mesh…',
    })
    await taubinSmoothAsync(
      mesh.positions,
      mesh.indices,
      6,
      constrained ? () => yieldToBrowser(8) : undefined,
    )
    await bilateralNormalSmoothAsync(
      mesh.positions,
      mesh.indices,
      4,
      4,
      0.35,
      constrained ? () => yieldToBrowser(8) : undefined,
    )
    if (headDeform) {
      smoothHeadDeform(
        mesh.positions,
        mesh.indices,
        headDeform.projAlpha,
        headDeform.projSize,
        headDeform.contourUv,
      )
    }

    const vertCount = mesh.positions.length / 3
    postStage('tripo:decoder:color', `Colouring ${vertCount.toLocaleString()} vertices`, ep)
    const colors = new Float32Array(vertCount * 3)
    const totalColorChunks = Math.max(1, Math.ceil(vertCount / batchSize))
    let colorChunk = 0

    for (let start = 0; start < vertCount; start += batchSize) {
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
      postProgress({
        stage: 'color',
        progress: 88 + Math.round(((start + n) / vertCount) * 8),
        label: `Stage 5/5: Colouring chunk ${colorChunk}/${totalColorChunks}… ${Math.round(((start + n) / vertCount) * 100)}%`,
      })
      await maybeYield()
    }

    try {
      await decoder.release()
    } catch {
      /* ignore */
    }
    decoder = null

    const out: TripoDecoderResult = {
      positions: mesh.positions,
      colors,
      indices: mesh.indices,
      chunkCount: totalSlabs,
    }
    ctx.postMessage({ type: 'result', result: out }, [
      mesh.positions.buffer,
      colors.buffer,
      mesh.indices.buffer,
    ])
  } catch (err) {
    try {
      await decoder?.release()
    } catch {
      /* ignore */
    }
    ctx.postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : 'TripoSR decoder failed.',
    })
  }
}
