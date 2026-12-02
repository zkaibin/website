/**
 * Minimal glTF 2.0 binary (GLB) encoder for a single triangle mesh
 * with float POSITION + COLOR_0 and uint32 indices.
 */

export interface GlbMeshBuffers {
  positions: Float32Array
  colors: Float32Array
  indices: Uint32Array
}

export interface GlbTexturedMeshBuffers {
  /** Y-up vertex positions [vertCount * 3] */
  positions: Float32Array
  /** Smooth Y-up vertex normals [vertCount * 3] */
  normals: Float32Array
  /** UV texture coordinates [vertCount * 2] in 0..1 */
  uvs: Float32Array
  /** Triangle indices [triCount * 3] */
  indices: Uint32Array
  /** Encoded image bytes (image/jpeg or image/png) */
  textureBytes: Uint8Array
  /** MIME type of textureBytes (default 'image/jpeg') */
  mimeType?: 'image/jpeg' | 'image/png'
  /** PBR roughness factor (default 0.58 — smooth satin figurine sheen) */
  roughnessFactor?: number
}

function align4(n: number): number {
  return (n + 3) & ~3
}

function encodeJson(obj: unknown): Uint8Array {
  return new TextEncoder().encode(JSON.stringify(obj))
}

/**
 * Convert TripoSR native coordinates (+X front, +Y right, +Z up) to glTF / Three.js
 * Y-up (+X right, +Y up, +Z front) via cyclic proper rotation (x, y, z) -> (y, z, x),
 * and convert sRGB vertex colors to linear RGB as required by glTF 2.0 COLOR_0.
 */
export function srgbToLinear(c: number): number {
  const v = Math.max(0, Math.min(1, c))
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4)
}

export function tripoToYUp(solid: GlbMeshBuffers): GlbMeshBuffers {
  const vertCount = solid.positions.length / 3
  const positions = new Float32Array(solid.positions.length)
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    positions[o] = solid.positions[o + 1]!
    positions[o + 1] = solid.positions[o + 2]!
    positions[o + 2] = solid.positions[o]!
  }
  const colors = new Float32Array(solid.colors.length)
  for (let i = 0; i < solid.colors.length; i++) {
    colors[i] = srgbToLinear(solid.colors[i]!)
  }
  return {
    positions,
    colors,
    indices: solid.indices,
  }
}

/** @deprecated Kept for backwards compatibility; use tripoToYUp for TripoSR meshes. */
export function flipMeshX180(solid: GlbMeshBuffers): GlbMeshBuffers {
  return tripoToYUp(solid)
}

function computeVertexNormals(
  positions: Float32Array,
  indices: Uint32Array,
): Float32Array {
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
  for (let i = 0; i < normals.length; i += 3) {
    const x = normals[i]!
    const y = normals[i + 1]!
    const z = normals[i + 2]!
    const len = Math.hypot(x, y, z)
    if (len > 1e-8) {
      normals[i] = x / len
      normals[i + 1] = y / len
      normals[i + 2] = z / len
    } else {
      normals[i + 1] = 1
    }
  }
  return normals
}

export function encodeGlb(solid: GlbMeshBuffers): ArrayBuffer {
  const vertCount = solid.positions.length / 3
  const indexCount = solid.indices.length
  if (vertCount < 3 || indexCount < 3) {
    throw new Error('Solid mesh is empty — nothing to export.')
  }
  if (solid.colors.length < vertCount * 3) {
    throw new Error('Vertex colours are shorter than positions.')
  }

  const normals = computeVertexNormals(solid.positions, solid.indices)

  const posBytes = solid.positions.byteLength
  const normBytes = normals.byteLength
  const colBytes = solid.colors.byteLength
  const idxBytes = solid.indices.byteLength

  const posOffset = 0
  const normOffset = align4(posOffset + posBytes)
  const colOffset = align4(normOffset + normBytes)
  const idxOffset = align4(colOffset + colBytes)
  const binLength = align4(idxOffset + idxBytes)

  const bin = new ArrayBuffer(binLength)
  const binU8 = new Uint8Array(bin)
  binU8.set(new Uint8Array(solid.positions.buffer, solid.positions.byteOffset, posBytes), posOffset)
  binU8.set(new Uint8Array(normals.buffer, normals.byteOffset, normBytes), normOffset)
  binU8.set(new Uint8Array(solid.colors.buffer, solid.colors.byteOffset, colBytes), colOffset)
  binU8.set(new Uint8Array(solid.indices.buffer, solid.indices.byteOffset, idxBytes), idxOffset)

  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  for (let i = 0; i < vertCount; i++) {
    const x = solid.positions[i * 3]!
    const y = solid.positions[i * 3 + 1]!
    const z = solid.positions[i * 3 + 2]!
    if (x < minX) minX = x
    if (y < minY) minY = y
    if (z < minZ) minZ = z
    if (x > maxX) maxX = x
    if (y > maxY) maxY = y
    if (z > maxZ) maxZ = z
  }

  const json = {
    asset: { version: '2.0', generator: 'Photo3D' },
    scenes: [{ nodes: [0] }],
    scene: 0,
    nodes: [{ mesh: 0 }],
    materials: [
      {
        name: 'TripoSRVertexColor',
        pbrMetallicRoughness: {
          baseColorFactor: [1, 1, 1, 1],
          metallicFactor: 0,
          roughnessFactor: 0.58,
        },
      },
    ],
    meshes: [
      {
        primitives: [
          {
            attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 },
            indices: 3,
            material: 0,
            mode: 4,
          },
        ],
      },
    ],
    accessors: [
      {
        bufferView: 0,
        componentType: 5126,
        count: vertCount,
        type: 'VEC3',
        max: [maxX, maxY, maxZ],
        min: [minX, minY, minZ],
      },
      {
        bufferView: 1,
        componentType: 5126,
        count: vertCount,
        type: 'VEC3',
      },
      {
        bufferView: 2,
        componentType: 5126,
        count: vertCount,
        type: 'VEC3',
      },
      {
        bufferView: 3,
        componentType: 5125,
        count: indexCount,
        type: 'SCALAR',
      },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: posOffset, byteLength: posBytes, target: 34962 },
      { buffer: 0, byteOffset: normOffset, byteLength: normBytes, target: 34962 },
      { buffer: 0, byteOffset: colOffset, byteLength: colBytes, target: 34962 },
      { buffer: 0, byteOffset: idxOffset, byteLength: idxBytes, target: 34963 },
    ],
    buffers: [{ byteLength: binLength }],
  }

  let jsonBytes = encodeJson(json)
  const jsonPadding = align4(jsonBytes.length) - jsonBytes.length
  if (jsonPadding) {
    const padded = new Uint8Array(jsonBytes.length + jsonPadding)
    padded.set(jsonBytes)
    padded.fill(0x20, jsonBytes.length) // spaces
    jsonBytes = padded
  }

  const totalLength = 12 + 8 + jsonBytes.length + 8 + binLength
  const out = new ArrayBuffer(totalLength)
  const view = new DataView(out)
  const u8 = new Uint8Array(out)

  // Header
  view.setUint32(0, 0x46546c67, true) // glTF
  view.setUint32(4, 2, true)
  view.setUint32(8, totalLength, true)

  // JSON chunk
  let o = 12
  view.setUint32(o, jsonBytes.length, true)
  view.setUint32(o + 4, 0x4e4f534a, true) // JSON
  u8.set(jsonBytes, o + 8)
  o += 8 + jsonBytes.length

  // BIN chunk
  view.setUint32(o, binLength, true)
  view.setUint32(o + 4, 0x004e4942, true) // BIN\0
  u8.set(binU8, o + 8)

  return out
}

/**
 * Encode a glTF 2.0 binary (GLB) with smooth NORMALs, TEXCOORD_0 UVs, an embedded
 * baseColorTexture image (JPEG/PNG), and satin PBR material parameters.
 */
export function encodeTexturedGlb(mesh: GlbTexturedMeshBuffers): ArrayBuffer {
  const vertCount = mesh.positions.length / 3
  const indexCount = mesh.indices.length
  if (vertCount < 3 || indexCount < 3) {
    throw new Error('Solid mesh is empty — nothing to export.')
  }
  if (mesh.uvs.length < vertCount * 2) {
    throw new Error('UV coordinates are shorter than positions.')
  }
  if (mesh.textureBytes.byteLength === 0) {
    throw new Error('Texture image buffer is empty.')
  }

  const normals =
    mesh.normals.length >= vertCount * 3
      ? mesh.normals
      : computeVertexNormals(mesh.positions, mesh.indices)

  const posBytes = mesh.positions.byteLength
  const normBytes = normals.byteLength
  const uvBytes = mesh.uvs.byteLength
  const idxBytes = mesh.indices.byteLength
  const imgBytes = mesh.textureBytes.byteLength

  const posOffset = 0
  const normOffset = align4(posOffset + posBytes)
  const uvOffset = align4(normOffset + normBytes)
  const idxOffset = align4(uvOffset + uvBytes)
  const imgOffset = align4(idxOffset + idxBytes)
  const binLength = align4(imgOffset + imgBytes)

  const bin = new ArrayBuffer(binLength)
  const binU8 = new Uint8Array(bin)
  binU8.set(
    new Uint8Array(mesh.positions.buffer, mesh.positions.byteOffset, posBytes),
    posOffset,
  )
  binU8.set(
    new Uint8Array(normals.buffer, normals.byteOffset, normBytes),
    normOffset,
  )
  binU8.set(
    new Uint8Array(mesh.uvs.buffer, mesh.uvs.byteOffset, uvBytes),
    uvOffset,
  )
  binU8.set(
    new Uint8Array(mesh.indices.buffer, mesh.indices.byteOffset, idxBytes),
    idxOffset,
  )
  binU8.set(mesh.textureBytes, imgOffset)

  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  for (let i = 0; i < vertCount; i++) {
    const x = mesh.positions[i * 3]!
    const y = mesh.positions[i * 3 + 1]!
    const z = mesh.positions[i * 3 + 2]!
    if (x < minX) minX = x
    if (y < minY) minY = y
    if (z < minZ) minZ = z
    if (x > maxX) maxX = x
    if (y > maxY) maxY = y
    if (z > maxZ) maxZ = z
  }

  const json = {
    asset: { version: '2.0', generator: 'Photo3D' },
    scenes: [{ nodes: [0] }],
    scene: 0,
    nodes: [{ mesh: 0 }],
    samplers: [
      {
        magFilter: 9729, // LINEAR
        minFilter: 9987, // LINEAR_MIPMAP_LINEAR
        wrapS: 33071, // CLAMP_TO_EDGE
        wrapT: 33071,
      },
    ],
    images: [
      {
        bufferView: 4,
        mimeType: mesh.mimeType ?? 'image/jpeg',
      },
    ],
    textures: [{ sampler: 0, source: 0 }],
    materials: [
      {
        name: 'TripoSRTextured',
        pbrMetallicRoughness: {
          baseColorTexture: { index: 0 },
          baseColorFactor: [1, 1, 1, 1],
          metallicFactor: 0,
          roughnessFactor: mesh.roughnessFactor ?? 0.58,
        },
      },
    ],
    meshes: [
      {
        primitives: [
          {
            attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 },
            indices: 3,
            material: 0,
            mode: 4,
          },
        ],
      },
    ],
    accessors: [
      {
        bufferView: 0,
        componentType: 5126,
        count: vertCount,
        type: 'VEC3',
        max: [maxX, maxY, maxZ],
        min: [minX, minY, minZ],
      },
      {
        bufferView: 1,
        componentType: 5126,
        count: vertCount,
        type: 'VEC3',
      },
      {
        bufferView: 2,
        componentType: 5126,
        count: vertCount,
        type: 'VEC2',
      },
      {
        bufferView: 3,
        componentType: 5125,
        count: indexCount,
        type: 'SCALAR',
      },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: posOffset, byteLength: posBytes, target: 34962 },
      { buffer: 0, byteOffset: normOffset, byteLength: normBytes, target: 34962 },
      { buffer: 0, byteOffset: uvOffset, byteLength: uvBytes, target: 34962 },
      { buffer: 0, byteOffset: idxOffset, byteLength: idxBytes, target: 34963 },
      { buffer: 0, byteOffset: imgOffset, byteLength: imgBytes },
    ],
    buffers: [{ byteLength: binLength }],
  }

  let jsonBytes = encodeJson(json)
  const jsonPadding = align4(jsonBytes.length) - jsonBytes.length
  if (jsonPadding) {
    const padded = new Uint8Array(jsonBytes.length + jsonPadding)
    padded.set(jsonBytes)
    padded.fill(0x20, jsonBytes.length)
    jsonBytes = padded
  }

  const totalLength = 12 + 8 + jsonBytes.length + 8 + binLength
  const out = new ArrayBuffer(totalLength)
  const view = new DataView(out)
  const u8 = new Uint8Array(out)

  view.setUint32(0, 0x46546c67, true)
  view.setUint32(4, 2, true)
  view.setUint32(8, totalLength, true)

  let o = 12
  view.setUint32(o, jsonBytes.length, true)
  view.setUint32(o + 4, 0x4e4f534a, true)
  u8.set(jsonBytes, o + 8)
  o += 8 + jsonBytes.length

  view.setUint32(o, binLength, true)
  view.setUint32(o + 4, 0x004e4942, true)
  u8.set(binU8, o + 8)

  return out
}
