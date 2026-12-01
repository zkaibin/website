/**
 * Minimal glTF 2.0 binary (GLB) encoder for a single triangle mesh
 * with float POSITION + COLOR_0 and uint32 indices.
 */

export interface GlbMeshBuffers {
  positions: Float32Array
  colors: Float32Array
  indices: Uint32Array
}

function align4(n: number): number {
  return (n + 3) & ~3
}

function encodeJson(obj: unknown): Uint8Array {
  return new TextEncoder().encode(JSON.stringify(obj))
}

/**
 * Flip 180° about X (matches DepthViewer solid mesh) so +Y is up.
 */
export function flipMeshX180(solid: GlbMeshBuffers): GlbMeshBuffers {
  const positions = solid.positions.slice()
  for (let i = 0; i < positions.length; i += 3) {
    positions[i + 1]! *= -1
    positions[i + 2]! *= -1
  }
  return {
    positions,
    colors: solid.colors,
    indices: solid.indices,
  }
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

  const posBytes = solid.positions.byteLength
  const colBytes = solid.colors.byteLength
  const idxBytes = solid.indices.byteLength

  const posOffset = 0
  const colOffset = align4(posOffset + posBytes)
  const idxOffset = align4(colOffset + colBytes)
  const binLength = align4(idxOffset + idxBytes)

  const bin = new ArrayBuffer(binLength)
  const binU8 = new Uint8Array(bin)
  binU8.set(new Uint8Array(solid.positions.buffer, solid.positions.byteOffset, posBytes), posOffset)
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
    meshes: [
      {
        primitives: [
          {
            attributes: { POSITION: 0, COLOR_0: 1 },
            indices: 2,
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
        componentType: 5125,
        count: indexCount,
        type: 'SCALAR',
      },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: posOffset, byteLength: posBytes, target: 34962 },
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
