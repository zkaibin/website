import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  glbPointCloudToGaussianPly,
  parseGlbPointCloud,
} from '../src/space/glbToGaussianPly'
import { isPlyOpenGlYUp, parsePlyVertexCount } from '../src/space/cloudSplat'

function buildTestPointCloudGlb(): Uint8Array {
  // 4 points (float32 VEC3) + 4 RGBA colors (uint8 VEC4) + 2 frustum line verts
  const positions = new Float32Array([
    -0.5, -0.2, 0.0,
    0.5, -0.2, 0.0,
    0.0, 0.6, -0.4,
    0.2, 0.1, 0.3,
  ])
  const colors = new Uint8Array([
    255, 0, 0, 255,
    0, 255, 0, 255,
    0, 0, 255, 255,
    255, 255, 255, 255,
  ])
  const camLine = new Float32Array([
    0.0, 0.0, 1.5,
    0.1, 0.0, 1.5,
  ])

  const posBytes = new Uint8Array(positions.buffer)
  const colBytes = colors
  const camBytes = new Uint8Array(camLine.buffer)
  const binLen = posBytes.byteLength + colBytes.byteLength + camBytes.byteLength
  const binPad = (4 - (binLen % 4)) % 4
  const bin = new Uint8Array(binLen + binPad)
  bin.set(posBytes, 0)
  bin.set(colBytes, posBytes.byteLength)
  bin.set(camBytes, posBytes.byteLength + colBytes.byteLength)

  const gltf = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posBytes.byteLength },
      { buffer: 0, byteOffset: posBytes.byteLength, byteLength: colBytes.byteLength },
      {
        buffer: 0,
        byteOffset: posBytes.byteLength + colBytes.byteLength,
        byteLength: camBytes.byteLength,
      },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3' },
      { bufferView: 1, componentType: 5121, count: 4, type: 'VEC4', normalized: true },
      { bufferView: 2, componentType: 5126, count: 2, type: 'VEC3' },
    ],
    meshes: [
      {
        primitives: [{ mode: 0, attributes: { POSITION: 0, COLOR_0: 1 } }],
      },
      {
        primitives: [{ mode: 1, attributes: { POSITION: 2 } }],
      },
    ],
  }

  const jsonRaw = new TextEncoder().encode(JSON.stringify(gltf))
  const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4
  const jsonChunk = new Uint8Array(jsonRaw.byteLength + jsonPad)
  jsonChunk.set(jsonRaw, 0)
  jsonChunk.fill(0x20, jsonRaw.byteLength)

  const totalLen = 12 + 8 + jsonChunk.byteLength + 8 + bin.byteLength
  const out = new Uint8Array(totalLen)
  const dv = new DataView(out.buffer)
  dv.setUint32(0, 0x46546c67, true) // glTF
  dv.setUint32(4, 2, true)
  dv.setUint32(8, totalLen, true)
  dv.setUint32(12, jsonChunk.byteLength, true)
  dv.setUint32(16, 0x4e4f534a, true) // JSON
  out.set(jsonChunk, 20)
  const binOff = 20 + jsonChunk.byteLength
  dv.setUint32(binOff, bin.byteLength, true)
  dv.setUint32(binOff + 4, 0x004e4942, true) // BIN
  out.set(bin, binOff + 8)
  return out
}

describe('glbToGaussianPly', () => {
  it('parses POINTS and camera frustum LINES from a GLB', () => {
    const glb = buildTestPointCloudGlb()
    const parsed = parseGlbPointCloud(glb)
    assert.equal(parsed.pointCount, 4)
    assert.equal(parsed.positions.length, 12)
    assert.equal(parsed.colors.length, 12)
    assert.equal(parsed.cameraPositions.length, 1)
    assert.ok(Math.abs(parsed.cameraPositions[0][2] - 1.5) < 1e-5)
    assert.ok(Math.abs(parsed.colors[0] - 1.0) < 1e-5)
    assert.ok(Math.abs(parsed.colors[1] - 0.0) < 1e-5)
  })

  it('encodes a valid standard INRIA binary 3DGS PLY buffer', () => {
    const glb = buildTestPointCloudGlb()
    const converted = glbPointCloudToGaussianPly(glb, { viewCount: 2 })
    assert.equal(converted.splatCount, 4)
    assert.equal(parsePlyVertexCount(converted.plyBytes), 4)
    assert.equal(isPlyOpenGlYUp(converted.plyBytes), true)
    assert.equal(converted.cameraPositions.length, 1)

    const headerEnd = new TextDecoder().decode(converted.plyBytes).indexOf('end_header\n')
    assert.ok(headerEnd > 0)
    const dataOffset = headerEnd + 'end_header\n'.length
    assert.equal(converted.plyBytes.byteLength - dataOffset, 4 * 56)

    // First Gaussian position & unit quaternion check
    const dv = new DataView(
      converted.plyBytes.buffer,
      converted.plyBytes.byteOffset + dataOffset,
    )
    assert.ok(Math.abs(dv.getFloat32(0, true) - -0.5) < 1e-5)
    assert.ok(Math.abs(dv.getFloat32(40, true) - 1.0) < 1e-5) // rot_0
  })
})
