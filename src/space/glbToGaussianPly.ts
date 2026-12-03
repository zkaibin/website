/**
 * Convert a multi-view reconstructed GLB point cloud (such as Depth Anything 3's
 * `scene.glb` containing `POINTS` geometry and optional `LINES` camera frustums)
 * into a standard INRIA binary little-endian 3D Gaussian Splat `.ply` buffer.
 */

const SH_C0 = 0.28209479177387814
const GLB_MAGIC = 0x46546c67 // "glTF"
const CHUNK_JSON = 0x4e4f534a // "JSON"
const CHUNK_BIN = 0x004e4942 // "BIN\0"

const COMP_UNSIGNED_BYTE = 5121
const COMP_UNSIGNED_SHORT = 5123
const COMP_FLOAT = 5126

const TYPE_COMPONENTS: Record<string, number> = {
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
}

export interface GlbPointCloudResult {
  positions: Float32Array
  /** Normalized linear RGB [0..1], length = pointCount * 3 */
  colors: Float32Array
  pointCount: number
  /** Reconstructed camera positions extracted from frustum LINE meshes */
  cameraPositions: Array<[number, number, number]>
}

export interface ConvertedGaussianPly {
  plyBytes: Uint8Array
  splatCount: number
  cameraPositions: Array<[number, number, number]>
  sceneRadius: number
}

interface GltfAccessor {
  bufferView?: number
  byteOffset?: number
  componentType: number
  count: number
  type: string
  normalized?: boolean
}

interface GltfBufferView {
  buffer: number
  byteOffset?: number
  byteLength: number
  byteStride?: number
}

interface GltfPrimitive {
  mode?: number
  attributes?: Record<string, number>
}

interface GltfMesh {
  primitives?: GltfPrimitive[]
}

interface GltfRoot {
  accessors?: GltfAccessor[]
  bufferViews?: GltfBufferView[]
  meshes?: GltfMesh[]
}

function componentByteSize(componentType: number): number {
  switch (componentType) {
    case COMP_UNSIGNED_BYTE:
      return 1
    case COMP_UNSIGNED_SHORT:
      return 2
    case COMP_FLOAT:
      return 4
    default:
      return 4
  }
}

function readAccessorFloats(
  gltf: GltfRoot,
  bin: DataView,
  accessorIndex: number,
  normalizeColors: boolean,
): Float32Array {
  const acc = gltf.accessors?.[accessorIndex]
  if (!acc || acc.bufferView === undefined) {
    throw new Error(`GLB accessor ${accessorIndex} missing bufferView.`)
  }
  const bv = gltf.bufferViews?.[acc.bufferView]
  if (!bv) {
    throw new Error(`GLB bufferView ${acc.bufferView} not found.`)
  }

  const numComp = TYPE_COMPONENTS[acc.type] ?? 3
  const elemBytes = componentByteSize(acc.componentType)
  const stride = bv.byteStride || numComp * elemBytes
  const baseOffset = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0)
  const out = new Float32Array(acc.count * numComp)

  for (let i = 0; i < acc.count; i++) {
    const rowOff = baseOffset + i * stride
    for (let c = 0; c < numComp; c++) {
      const off = rowOff + c * elemBytes
      let v = 0
      if (acc.componentType === COMP_FLOAT) {
        v = bin.getFloat32(off, true)
      } else if (acc.componentType === COMP_UNSIGNED_BYTE) {
        v = bin.getUint8(off)
        if (normalizeColors || acc.normalized) v /= 255
      } else if (acc.componentType === COMP_UNSIGNED_SHORT) {
        v = bin.getUint16(off, true)
        if (normalizeColors || acc.normalized) v /= 65535
      }
      out[i * numComp + c] = v
    }
  }
  return out
}

/**
 * Parse a GLB binary containing point clouds (`mode === 0`) and optional
 * camera frustum line meshes (`mode === 1`).
 */
export function parseGlbPointCloud(glbBytes: Uint8Array): GlbPointCloudResult {
  if (glbBytes.byteLength < 20) {
    throw new Error('GLB payload too small.')
  }
  const view = new DataView(
    glbBytes.buffer,
    glbBytes.byteOffset,
    glbBytes.byteLength,
  )
  const magic = view.getUint32(0, true)
  if (magic !== GLB_MAGIC) {
    throw new Error('Invalid GLB header.')
  }

  let offset = 12
  let gltf: GltfRoot | null = null
  let binSlice: Uint8Array | null = null

  while (offset + 8 <= glbBytes.byteLength) {
    const chunkLen = view.getUint32(offset, true)
    const chunkType = view.getUint32(offset + 4, true)
    const start = offset + 8
    const end = Math.min(glbBytes.byteLength, start + chunkLen)
    if (chunkType === CHUNK_JSON) {
      const jsonStr = new TextDecoder('utf-8').decode(
        glbBytes.subarray(start, end),
      )
      gltf = JSON.parse(jsonStr) as GltfRoot
    } else if (chunkType === CHUNK_BIN) {
      binSlice = glbBytes.subarray(start, end)
    }
    offset = start + chunkLen
  }

  if (!gltf || !binSlice) {
    throw new Error('GLB missing JSON or BIN chunk.')
  }

  const binView = new DataView(
    binSlice.buffer,
    binSlice.byteOffset,
    binSlice.byteLength,
  )

  const posChunks: Float32Array[] = []
  const colChunks: Float32Array[] = []
  const cameraPositions: Array<[number, number, number]> = []
  let totalPoints = 0

  for (const mesh of gltf.meshes ?? []) {
    for (const prim of mesh.primitives ?? []) {
      const mode = prim.mode ?? 4 // default TRIANGLES
      const posIdx = prim.attributes?.POSITION
      if (posIdx === undefined) continue

      if (mode === 0) {
        const pos = readAccessorFloats(gltf, binView, posIdx, false)
        const count = Math.floor(pos.length / 3)
        if (count === 0) continue

        const colIdx = prim.attributes?.COLOR_0
        const rgb = new Float32Array(count * 3)
        if (colIdx !== undefined) {
          const rawCol = readAccessorFloats(gltf, binView, colIdx, true)
          const colAcc = gltf.accessors?.[colIdx]
          const comps = TYPE_COMPONENTS[colAcc?.type ?? 'VEC4'] ?? 4
          for (let i = 0; i < count; i++) {
            rgb[i * 3] = Math.max(0, Math.min(1, rawCol[i * comps]))
            rgb[i * 3 + 1] = Math.max(0, Math.min(1, rawCol[i * comps + 1]))
            rgb[i * 3 + 2] = Math.max(0, Math.min(1, rawCol[i * comps + 2]))
          }
        } else {
          rgb.fill(0.8)
        }
        posChunks.push(pos)
        colChunks.push(rgb)
        totalPoints += count
      } else if (mode === 1) {
        // Camera frustum wireframe (LINES): record centroid as camera vantage.
        const pos = readAccessorFloats(gltf, binView, posIdx, false)
        const count = Math.floor(pos.length / 3)
        if (count > 0 && count <= 64) {
          let sx = 0
          let sy = 0
          let sz = 0
          for (let i = 0; i < count; i++) {
            sx += pos[i * 3]
            sy += pos[i * 3 + 1]
            sz += pos[i * 3 + 2]
          }
          cameraPositions.push([sx / count, sy / count, sz / count])
        }
      }
    }
  }

  if (totalPoints === 0) {
    throw new Error('No 3D point cloud data found inside reconstructed GLB.')
  }

  const positions = new Float32Array(totalPoints * 3)
  const colors = new Float32Array(totalPoints * 3)
  let writeOff = 0
  for (let c = 0; c < posChunks.length; c++) {
    positions.set(posChunks[c], writeOff)
    colors.set(colChunks[c], writeOff)
    writeOff += posChunks[c].length
  }

  return {
    positions,
    colors,
    pointCount: totalPoints,
    cameraPositions,
  }
}

function percentile(sorted: Float32Array, p: number): number {
  if (sorted.length === 0) return 0
  const idx = Math.min(
    sorted.length - 1,
    Math.max(0, Math.floor(p * (sorted.length - 1))),
  )
  return sorted[idx]
}

/**
 * Convert a parsed GLB point cloud into a standard INRIA 3D Gaussian Splat
 * binary `.ply` with distance-adaptive Gaussian scales so foreground surfaces
 * stay sharp while distant regions blend smoothly without gaps.
 */
export function glbPointCloudToGaussianPly(
  glbBytes: Uint8Array,
  options?: {
    maxSplats?: number
    viewCount?: number
  },
): ConvertedGaussianPly {
  const parsed = parseGlbPointCloud(glbBytes)
  const maxSplats = Math.max(1000, options?.maxSplats ?? 320_000)
  const viewCount = Math.max(1, options?.viewCount ?? Math.max(1, parsed.cameraPositions.length))

  const srcCount = parsed.pointCount
  const stride = srcCount > maxSplats ? srcCount / maxSplats : 1
  const outCount = stride > 1 ? maxSplats : srcCount

  // Sample up to 4096 points to robustly estimate scene extent & median camera distance.
  const sampleCount = Math.min(outCount, 4096)
  const xs = new Float32Array(sampleCount)
  const ys = new Float32Array(sampleCount)
  const zs = new Float32Array(sampleCount)
  const dists = new Float32Array(sampleCount)

  const refCam = parsed.cameraPositions[0] ?? [0, 0, 1.5]
  for (let s = 0; s < sampleCount; s++) {
    const srcIdx = Math.min(
      srcCount - 1,
      Math.floor((s / sampleCount) * srcCount),
    )
    const x = parsed.positions[srcIdx * 3]
    const y = parsed.positions[srcIdx * 3 + 1]
    const z = parsed.positions[srcIdx * 3 + 2]
    xs[s] = x
    ys[s] = y
    zs[s] = z
    dists[s] = Math.hypot(x - refCam[0], y - refCam[1], z - refCam[2])
  }
  xs.sort()
  ys.sort()
  zs.sort()
  dists.sort()

  const dx = Math.max(1e-3, percentile(xs, 0.95) - percentile(xs, 0.05))
  const dy = Math.max(1e-3, percentile(ys, 0.95) - percentile(ys, 0.05))
  const dz = Math.max(1e-3, percentile(zs, 0.95) - percentile(zs, 0.05))
  const sceneRadius = Math.max(0.25, Math.hypot(dx, dy, dz) * 0.5)
  const medianDist = Math.max(0.15, percentile(dists, 0.5))

  // Estimate Gaussian radius from point density per view so splats overlap cleanly.
  const ptsPerView = Math.max(4000, outCount / Math.min(viewCount, 8))
  const baseRadius = Math.max(
    0.0018,
    Math.min(sceneRadius * 0.035, (sceneRadius * 1.45) / Math.sqrt(ptsPerView)),
  )

  // Standard INRIA 3DGS PLY header (14 float32 properties = 56 bytes/splat)
  const headerText = [
    'ply',
    'format binary_little_endian 1.0',
    'comment coordinate_system opengl_y_up',
    `element vertex ${outCount}`,
    'property float x',
    'property float y',
    'property float z',
    'property float f_dc_0',
    'property float f_dc_1',
    'property float f_dc_2',
    'property float opacity',
    'property float scale_0',
    'property float scale_1',
    'property float scale_2',
    'property float rot_0',
    'property float rot_1',
    'property float rot_2',
    'property float rot_3',
    'end_header',
    '',
  ].join('\n')

  const headerBytes = new TextEncoder().encode(headerText)
  const bytesPerSplat = 14 * 4
  const plyBytes = new Uint8Array(
    headerBytes.byteLength + outCount * bytesPerSplat,
  )
  plyBytes.set(headerBytes, 0)

  const outView = new DataView(
    plyBytes.buffer,
    plyBytes.byteOffset + headerBytes.byteLength,
    outCount * bytesPerSplat,
  )

  const logitOpacity = Math.log(0.92 / (1 - 0.92)) // ~2.4423 -> sigmoid = 0.92

  for (let i = 0; i < outCount; i++) {
    const srcIdx =
      stride > 1 ? Math.min(srcCount - 1, Math.floor(i * stride)) : i
    const x = parsed.positions[srcIdx * 3]
    const y = parsed.positions[srcIdx * 3 + 1]
    const z = parsed.positions[srcIdx * 3 + 2]

    const r = parsed.colors[srcIdx * 3]
    const g = parsed.colors[srcIdx * 3 + 1]
    const b = parsed.colors[srcIdx * 3 + 2]

    const dist = Math.hypot(x - refCam[0], y - refCam[1], z - refCam[2])
    const distFactor = Math.max(0.55, Math.min(2.3, dist / medianDist))
    const logScale = Math.log(baseRadius * distFactor)

    const off = i * bytesPerSplat
    outView.setFloat32(off + 0, x, true)
    outView.setFloat32(off + 4, y, true)
    outView.setFloat32(off + 8, z, true)
    outView.setFloat32(off + 12, (r - 0.5) / SH_C0, true)
    outView.setFloat32(off + 16, (g - 0.5) / SH_C0, true)
    outView.setFloat32(off + 20, (b - 0.5) / SH_C0, true)
    outView.setFloat32(off + 24, logitOpacity, true)
    outView.setFloat32(off + 28, logScale, true)
    outView.setFloat32(off + 32, logScale, true)
    outView.setFloat32(off + 36, logScale, true)
    outView.setFloat32(off + 40, 1, true) // rot_0 (w)
    outView.setFloat32(off + 44, 0, true) // rot_1 (x)
    outView.setFloat32(off + 48, 0, true) // rot_2 (y)
    outView.setFloat32(off + 52, 0, true) // rot_3 (z)
  }

  return {
    plyBytes,
    splatCount: outCount,
    cameraPositions: parsed.cameraPositions,
    sceneRadius,
  }
}
