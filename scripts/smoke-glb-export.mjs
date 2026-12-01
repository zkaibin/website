/** Pure-JS smoke test mirroring src/lib/glbEncode.ts */

function align4(n) {
  return (n + 3) & ~3
}

function encodeGlb(solid) {
  const vertCount = solid.positions.length / 3
  const indexCount = solid.indices.length
  const posBytes = solid.positions.byteLength
  const colBytes = solid.colors.byteLength
  const idxBytes = solid.indices.byteLength
  const posOffset = 0
  const colOffset = align4(posOffset + posBytes)
  const idxOffset = align4(colOffset + colBytes)
  const binLength = align4(idxOffset + idxBytes)
  const bin = new ArrayBuffer(binLength)
  const binU8 = new Uint8Array(bin)
  binU8.set(
    new Uint8Array(solid.positions.buffer, solid.positions.byteOffset, posBytes),
    posOffset,
  )
  binU8.set(
    new Uint8Array(solid.colors.buffer, solid.colors.byteOffset, colBytes),
    colOffset,
  )
  binU8.set(
    new Uint8Array(solid.indices.buffer, solid.indices.byteOffset, idxBytes),
    idxOffset,
  )

  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity,
    maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity
  for (let i = 0; i < vertCount; i++) {
    const x = solid.positions[i * 3]
    const y = solid.positions[i * 3 + 1]
    const z = solid.positions[i * 3 + 2]
    minX = Math.min(minX, x)
    minY = Math.min(minY, y)
    minZ = Math.min(minZ, z)
    maxX = Math.max(maxX, x)
    maxY = Math.max(maxY, y)
    maxZ = Math.max(maxZ, z)
  }

  const json = {
    asset: { version: '2.0', generator: 'Photo3D' },
    scenes: [{ nodes: [0] }],
    scene: 0,
    nodes: [{ mesh: 0 }],
    meshes: [
      {
        primitives: [
          { attributes: { POSITION: 0, COLOR_0: 1 }, indices: 2, mode: 4 },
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
      { bufferView: 1, componentType: 5126, count: vertCount, type: 'VEC3' },
      { bufferView: 2, componentType: 5125, count: indexCount, type: 'SCALAR' },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: posOffset, byteLength: posBytes, target: 34962 },
      { buffer: 0, byteOffset: colOffset, byteLength: colBytes, target: 34962 },
      { buffer: 0, byteOffset: idxOffset, byteLength: idxBytes, target: 34963 },
    ],
    buffers: [{ byteLength: binLength }],
  }

  let jsonBytes = new TextEncoder().encode(JSON.stringify(json))
  const pad = align4(jsonBytes.length) - jsonBytes.length
  if (pad) {
    const padded = new Uint8Array(jsonBytes.length + pad)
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

const positions = new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0, 0.5, 0])
const colors = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1])
const indices = new Uint32Array([0, 1, 2])
for (let i = 0; i < positions.length; i += 3) {
  positions[i + 1] *= -1
  positions[i + 2] *= -1
}
const buf = encodeGlb({ positions, colors, indices })
const magic = Buffer.from(buf.slice(0, 4)).toString('utf8')
if (magic !== 'glTF') throw new Error(`bad magic: ${magic}`)
const view = new DataView(buf)
if (view.getUint32(4, true) !== 2) throw new Error('bad version')
if (view.getUint32(8, true) !== buf.byteLength) throw new Error('bad length')
console.log(`ok glb ${buf.byteLength} bytes`)
