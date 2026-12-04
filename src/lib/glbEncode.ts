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
  /** Optional MikkTSpace-compatible VEC4 tangents [vertCount * 4] (tx, ty, tz, w) */
  tangents?: Float32Array
  /** UV texture coordinates [vertCount * 2] in 0..1 */
  uvs: Float32Array
  /** Triangle indices [triCount * 3] */
  indices: Uint32Array
  /** Encoded baseColor image bytes (image/jpeg or image/png) */
  textureBytes: Uint8Array
  /** MIME type of textureBytes (default 'image/jpeg') */
  mimeType?: 'image/jpeg' | 'image/png'
  /** Optional encoded tangent-space normal map bytes (recommended image/png) */
  normalTextureBytes?: Uint8Array
  /** MIME type of normalTextureBytes (default 'image/png') */
  normalMimeType?: 'image/jpeg' | 'image/png'
  /** Normal map scale (default 1.0) */
  normalScale?: number
  /** Optional encoded ORM map bytes (R=AO, G=Roughness, B=Metallic; recommended image/png) */
  ormTextureBytes?: Uint8Array
  /** MIME type of ormTextureBytes (default 'image/png') */
  ormMimeType?: 'image/jpeg' | 'image/png'
  /** Ambient occlusion strength when ormTextureBytes is provided (default 0.85) */
  occlusionStrength?: number
  /** Fallback scalar PBR roughness factor when ormTextureBytes is omitted (default 0.58) */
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
 * Encode a glTF 2.0 binary (GLB) with smooth NORMALs, optional VEC4 TANGENTs,
 * TEXCOORD_0 UVs, embedded baseColorTexture, and optional PBR normalTexture +
 * shared ORM (occlusionTexture + metallicRoughnessTexture) maps.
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

  const hasTangents = Boolean(
    mesh.tangents && mesh.tangents.length >= vertCount * 4,
  )
  const hasNormalTex = Boolean(
    mesh.normalTextureBytes && mesh.normalTextureBytes.byteLength > 0,
  )
  const hasOrmTex = Boolean(
    mesh.ormTextureBytes && mesh.ormTextureBytes.byteLength > 0,
  )

  type BinChunk = { bytes: Uint8Array; target?: number }
  const chunks: BinChunk[] = []
  const pushChunk = (bytes: Uint8Array, target?: number): number => {
    const idx = chunks.length
    chunks.push({ bytes, target })
    return idx
  }

  const posBv = pushChunk(
    new Uint8Array(
      mesh.positions.buffer,
      mesh.positions.byteOffset,
      mesh.positions.byteLength,
    ),
    34962,
  )
  const normBv = pushChunk(
    new Uint8Array(normals.buffer, normals.byteOffset, normals.byteLength),
    34962,
  )
  const uvBv = pushChunk(
    new Uint8Array(mesh.uvs.buffer, mesh.uvs.byteOffset, mesh.uvs.byteLength),
    34962,
  )
  const tanBv = hasTangents
    ? pushChunk(
        new Uint8Array(
          mesh.tangents!.buffer,
          mesh.tangents!.byteOffset,
          vertCount * 4 * 4,
        ),
        34962,
      )
    : -1
  const idxBv = pushChunk(
    new Uint8Array(
      mesh.indices.buffer,
      mesh.indices.byteOffset,
      mesh.indices.byteLength,
    ),
    34963,
  )

  const baseImgBv = pushChunk(mesh.textureBytes)
  const normalImgBv = hasNormalTex ? pushChunk(mesh.normalTextureBytes!) : -1
  const ormImgBv = hasOrmTex ? pushChunk(mesh.ormTextureBytes!) : -1

  // Compute 4-byte aligned offsets and pack BIN buffer
  const offsets: number[] = []
  let cursor = 0
  for (const ch of chunks) {
    offsets.push(cursor)
    cursor = align4(cursor + ch.bytes.byteLength)
  }
  const binLength = cursor
  const bin = new ArrayBuffer(binLength)
  const binU8 = new Uint8Array(bin)
  for (let i = 0; i < chunks.length; i++) {
    binU8.set(chunks[i]!.bytes, offsets[i]!)
  }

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

  const bufferViews = chunks.map((ch, i) => {
    const bv: Record<string, number> = {
      buffer: 0,
      byteOffset: offsets[i]!,
      byteLength: ch.bytes.byteLength,
    }
    if (ch.target !== undefined) bv.target = ch.target
    return bv
  })

  const accessors: Array<Record<string, unknown>> = [
    {
      bufferView: posBv,
      componentType: 5126,
      count: vertCount,
      type: 'VEC3',
      max: [maxX, maxY, maxZ],
      min: [minX, minY, minZ],
    },
    {
      bufferView: normBv,
      componentType: 5126,
      count: vertCount,
      type: 'VEC3',
    },
    {
      bufferView: uvBv,
      componentType: 5126,
      count: vertCount,
      type: 'VEC2',
    },
  ]

  const attributes: Record<string, number> = {
    POSITION: 0,
    NORMAL: 1,
    TEXCOORD_0: 2,
  }
  if (hasTangents) {
    attributes.TANGENT = accessors.length
    accessors.push({
      bufferView: tanBv,
      componentType: 5126,
      count: vertCount,
      type: 'VEC4',
    })
  }
  const indicesAccessorIdx = accessors.length
  accessors.push({
    bufferView: idxBv,
    componentType: 5125,
    count: indexCount,
    type: 'SCALAR',
  })

  const images: Array<{ bufferView: number; mimeType: string }> = [
    { bufferView: baseImgBv, mimeType: mesh.mimeType ?? 'image/jpeg' },
  ]
  const textures: Array<{ sampler: number; source: number }> = [
    { sampler: 0, source: 0 },
  ]

  let normalTexIdx = -1
  if (hasNormalTex) {
    normalTexIdx = textures.length
    const imgIdx = images.length
    images.push({
      bufferView: normalImgBv,
      mimeType: mesh.normalMimeType ?? 'image/png',
    })
    textures.push({ sampler: 0, source: imgIdx })
  }

  let ormTexIdx = -1
  if (hasOrmTex) {
    ormTexIdx = textures.length
    const imgIdx = images.length
    images.push({
      bufferView: ormImgBv,
      mimeType: mesh.ormMimeType ?? 'image/png',
    })
    textures.push({ sampler: 0, source: imgIdx })
  }

  const pbrMetallicRoughness: Record<string, unknown> = {
    baseColorTexture: { index: 0 },
    baseColorFactor: [1, 1, 1, 1],
    metallicFactor: hasOrmTex ? 1.0 : 0.0,
    roughnessFactor: hasOrmTex ? 1.0 : (mesh.roughnessFactor ?? 0.58),
  }
  if (hasOrmTex) {
    pbrMetallicRoughness.metallicRoughnessTexture = { index: ormTexIdx }
  }

  const material: Record<string, unknown> = {
    name: hasNormalTex || hasOrmTex ? 'Photo3DPBR' : 'TripoSRTextured',
    pbrMetallicRoughness,
  }
  if (hasNormalTex) {
    material.normalTexture = {
      index: normalTexIdx,
      scale: mesh.normalScale ?? 1.0,
    }
  }
  if (hasOrmTex) {
    material.occlusionTexture = {
      index: ormTexIdx,
      strength: mesh.occlusionStrength ?? 0.85,
    }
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
    images,
    textures,
    materials: [material],
    meshes: [
      {
        primitives: [
          {
            attributes,
            indices: indicesAccessorIdx,
            material: 0,
            mode: 4,
          },
        ],
      },
    ],
    accessors,
    bufferViews,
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

export interface SceneGlbCamera {
  /** Vertical field of view in radians */
  yfovRad: number
  aspectRatio: number
  znear: number
  zfar: number
}

export interface SceneGlbInput {
  /** Y-up glTF positions [vertCount * 3] */
  positions: Float32Array
  /** Optional Y-up normals [vertCount * 3]; computed from triangles when omitted */
  normals?: Float32Array
  /** glTF-convention UVs (origin top-left) [vertCount * 2] */
  uvs: Float32Array
  indices: Uint32Array
  textureBytes: Uint8Array
  mimeType: 'image/jpeg' | 'image/png'
  /** Hero camera; looks down -Z like glTF cameras */
  camera: SceneGlbCamera
  /** Camera centers in the same Y-up frame as positions, one per captured view */
  cameraPath: Array<[number, number, number]>
  pathDurationSec: number
}

/**
 * Encode a Blender-ready glTF 2.0 scene: the textured Hero surface mesh, a perspective
 * camera at the Hero pose, and a LINEAR translation animation that walks the camera
 * through the captured views. Blender imports the camera and its animation directly.
 */
export function encodeSceneGlb(scene: SceneGlbInput): ArrayBuffer {
  const vertCount = scene.positions.length / 3
  const indexCount = scene.indices.length
  if (vertCount < 3 || indexCount < 3) {
    throw new Error('Hero surface is empty — nothing to export.')
  }
  if (scene.uvs.length < vertCount * 2) {
    throw new Error('UV coordinates are shorter than positions.')
  }
  if (scene.textureBytes.byteLength === 0) {
    throw new Error('Texture image buffer is empty.')
  }
  const { camera } = scene
  if (!(camera.yfovRad > 0 && camera.yfovRad < Math.PI)) {
    throw new Error('Camera vertical field of view is out of range.')
  }

  const normals =
    scene.normals && scene.normals.length >= vertCount * 3
      ? scene.normals
      : computeVertexNormals(scene.positions, scene.indices)

  const bytesOf = (a: ArrayBufferView) =>
    new Uint8Array(a.buffer, a.byteOffset, a.byteLength)

  const chunks: Array<{ bytes: Uint8Array; target?: number }> = []
  const addChunk = (bytes: Uint8Array, target?: number): number => {
    chunks.push({ bytes, target })
    return chunks.length - 1
  }

  const posBv = addChunk(bytesOf(scene.positions), 34962)
  const normBv = addChunk(bytesOf(normals), 34962)
  const uvBv = addChunk(bytesOf(scene.uvs), 34962)
  const idxBv = addChunk(bytesOf(scene.indices), 34963)
  const imgBv = addChunk(scene.textureBytes)

  const pathLen = scene.cameraPath.length
  const hasPath = pathLen >= 2
  let timesBv = -1
  let pathBv = -1
  let times = new Float32Array(0)
  let path = new Float32Array(0)
  const duration = Math.max(0.1, scene.pathDurationSec)
  if (hasPath) {
    times = new Float32Array(pathLen)
    path = new Float32Array(pathLen * 3)
    for (let i = 0; i < pathLen; i++) {
      times[i] = (i / (pathLen - 1)) * duration
      const p = scene.cameraPath[i]!
      path[i * 3] = p[0]
      path[i * 3 + 1] = p[1]
      path[i * 3 + 2] = p[2]
    }
    timesBv = addChunk(bytesOf(times))
    pathBv = addChunk(bytesOf(path))
  }

  const offsets: number[] = []
  let cursor = 0
  for (const ch of chunks) {
    offsets.push(cursor)
    cursor = align4(cursor + ch.bytes.byteLength)
  }
  const binLength = cursor
  const binU8 = new Uint8Array(binLength)
  chunks.forEach((ch, i) => binU8.set(ch.bytes, offsets[i]!))

  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  for (let i = 0; i < vertCount; i++) {
    const x = scene.positions[i * 3]!
    const y = scene.positions[i * 3 + 1]!
    const z = scene.positions[i * 3 + 2]!
    if (x < minX) minX = x
    if (y < minY) minY = y
    if (z < minZ) minZ = z
    if (x > maxX) maxX = x
    if (y > maxY) maxY = y
    if (z > maxZ) maxZ = z
  }

  const accessors: Array<Record<string, unknown>> = [
    {
      bufferView: posBv,
      componentType: 5126,
      count: vertCount,
      type: 'VEC3',
      max: [maxX, maxY, maxZ],
      min: [minX, minY, minZ],
    },
    { bufferView: normBv, componentType: 5126, count: vertCount, type: 'VEC3' },
    { bufferView: uvBv, componentType: 5126, count: vertCount, type: 'VEC2' },
    { bufferView: idxBv, componentType: 5125, count: indexCount, type: 'SCALAR' },
  ]
  let timesAcc = -1
  let pathAcc = -1
  if (hasPath) {
    timesAcc = accessors.length
    accessors.push({
      bufferView: timesBv,
      componentType: 5126,
      count: pathLen,
      type: 'SCALAR',
      max: [duration],
      min: [0],
    })
    pathAcc = accessors.length
    accessors.push({
      bufferView: pathBv,
      componentType: 5126,
      count: pathLen,
      type: 'VEC3',
    })
  }

  const bufferViews = chunks.map((ch, i) => {
    const bv: Record<string, number> = {
      buffer: 0,
      byteOffset: offsets[i]!,
      byteLength: ch.bytes.byteLength,
    }
    if (ch.target !== undefined) bv.target = ch.target
    return bv
  })

  const startPos: [number, number, number] =
    pathLen >= 1 ? [scene.cameraPath[0]![0], scene.cameraPath[0]![1], scene.cameraPath[0]![2]] : [0, 0, 0]

  const json: Record<string, unknown> = {
    asset: { version: '2.0', generator: 'Photo3D' },
    scene: 0,
    scenes: [{ name: 'Photo3DSpace', nodes: [0, 1] }],
    nodes: [
      { name: 'HeroSurface', mesh: 0 },
      {
        name: 'HeroCamera',
        camera: 0,
        translation: startPos,
      },
    ],
    cameras: [
      {
        name: 'HeroCamera',
        type: 'perspective',
        perspective: {
          aspectRatio: camera.aspectRatio,
          yfov: camera.yfovRad,
          znear: camera.znear,
          zfar: camera.zfar,
        },
      },
    ],
    meshes: [
      {
        name: 'HeroSurface',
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
    materials: [
      {
        name: 'HeroPhoto',
        doubleSided: true,
        pbrMetallicRoughness: {
          baseColorTexture: { index: 0 },
          baseColorFactor: [1, 1, 1, 1],
          metallicFactor: 0,
          roughnessFactor: 1,
        },
      },
    ],
    samplers: [
      { magFilter: 9729, minFilter: 9987, wrapS: 33071, wrapT: 33071 },
    ],
    images: [{ bufferView: imgBv, mimeType: scene.mimeType }],
    textures: [{ sampler: 0, source: 0 }],
    accessors,
    bufferViews,
    buffers: [{ byteLength: binLength }],
  }

  if (hasPath) {
    json.animations = [
      {
        name: 'HeroCameraPath',
        samplers: [
          { input: timesAcc, output: pathAcc, interpolation: 'LINEAR' },
        ],
        channels: [
          { sampler: 0, target: { node: 1, path: 'translation' } },
        ],
      },
    ]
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
