import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { buildSpaceSceneGlb, type HeroSurfaceExportPayload } from '../src/space/spaceGlbExport.ts'

function heroPayload(width: number, height: number): HeroSurfaceExportPayload {
  const depth = new Float32Array(width * height)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      depth[y * width + x] = 2 + 0.05 * x + 0.02 * y
    }
  }
  return {
    depth,
    depthWidth: width,
    depthHeight: height,
    intrinsicsNorm: { fxNorm: 0.9, fyNorm: 1.2, cxNorm: 0.5, cyNorm: 0.5 },
    medOffset: [0, 0, 0],
    heroCamPos: [0, 0, 0],
    medianDepth: 2,
    gridLongEdge: 8,
    tearRatio: 1.1,
    allowGrazingDiscard: false,
  }
}

function parseGlb(buf: ArrayBuffer) {
  const view = new DataView(buf)
  assert.equal(view.getUint32(0, true), 0x46546c67)
  assert.equal(view.getUint32(8, true), buf.byteLength)
  const jsonLen = view.getUint32(12, true)
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen))) as {
    nodes: Array<{ mesh?: number; camera?: number; translation?: number[] }>
    cameras: Array<{ type: string; perspective: { yfov: number; aspectRatio: number } }>
    animations?: Array<{
      samplers: Array<{ input: number; output: number; interpolation: string }>
      channels: Array<{ sampler: number; target: { node: number; path: string } }>
    }>
    accessors: Array<{ bufferView: number; count: number; type: string; componentType: number }>
    bufferViews: Array<{ byteOffset: number; byteLength: number }>
    images: Array<{ mimeType: string }>
    meshes: Array<{ primitives: Array<{ attributes: Record<string, number> }> }>
  }
  const binOffset = 20 + jsonLen + 8
  const readAccessor = (idx: number): Float32Array => {
    const acc = doc.accessors[idx]!
    const bv = doc.bufferViews[acc.bufferView]!
    const size = acc.type === 'VEC3' ? 3 : acc.type === 'VEC2' ? 2 : 1
    return new Float32Array(buf.slice(binOffset + bv.byteOffset, binOffset + bv.byteOffset + acc.count * size * 4))
  }
  return { doc, readAccessor }
}

describe('buildSpaceSceneGlb', () => {
  it('exports the Hero mesh with a Hero-pose camera and an animated camera path', () => {
    const payload = heroPayload(8, 6)
    const path: Array<[number, number, number]> = [
      [0, 0, 0],
      [0.2, 0, 0],
      [0.4, 0.05, 0],
    ]
    const glb = buildSpaceSceneGlb(payload, {
      textureBytes: new Uint8Array([0xff, 0xd8, 0xff, 0xd9]),
      mimeType: 'image/jpeg',
      heroFovY: 60,
      cameraPath: path,
      pathDurationSec: 6,
    })
    const { doc, readAccessor } = parseGlb(glb)

    assert.equal(doc.cameras.length, 1)
    assert.equal(doc.cameras[0]!.type, 'perspective')
    assert.ok(Math.abs(doc.cameras[0]!.perspective.yfov - (60 * Math.PI) / 180) < 1e-6)
    assert.ok(Math.abs(doc.cameras[0]!.perspective.aspectRatio - 8 / 6) < 1e-6)

    const meshNode = doc.nodes.find((n) => n.mesh !== undefined)
    const camNode = doc.nodes.find((n) => n.camera !== undefined)
    assert.ok(meshNode && camNode, 'scene needs a mesh node and a camera node')
    assert.deepEqual(camNode!.translation, [0, 0, 0])

    const anim = doc.animations![0]!
    assert.equal(anim.channels[0]!.target.path, 'translation')
    const sampler = anim.samplers[0]!
    assert.equal(sampler.interpolation, 'LINEAR')
    assert.equal(doc.accessors[sampler.input]!.count, path.length)
    assert.equal(doc.accessors[sampler.output]!.count, path.length)
    assert.equal(doc.accessors[sampler.output]!.type, 'VEC3')
    const times = readAccessor(sampler.input)
    assert.ok(Math.abs(times[times.length - 1]! - 6) < 1e-5)
    const keyed = readAccessor(sampler.output)
    assert.ok(Math.abs(keyed[3]! - 0.2) < 1e-6)
    assert.ok(Math.abs(keyed[6]! - 0.4) < 1e-6)

    assert.equal(doc.images[0]!.mimeType, 'image/jpeg')
    const attrs = doc.meshes[0]!.primitives[0]!.attributes
    assert.ok('TEXCOORD_0' in attrs && 'NORMAL' in attrs && 'POSITION' in attrs)
  })

  it('converts three.js bottom-left UVs to glTF top-left UVs', () => {
    const payload = heroPayload(8, 6)
    const glb = buildSpaceSceneGlb(payload, {
      textureBytes: new Uint8Array([0xff, 0xd8, 0xff, 0xd9]),
      mimeType: 'image/jpeg',
    })
    const { doc, readAccessor } = parseGlb(glb)
    const uvAccessor = doc.meshes[0]!.primitives[0]!.attributes.TEXCOORD_0!
    const uvs = readAccessor(uvAccessor)
    // Top-left Hero pixel (row 0) must sample the top of the photo: glTF v = 0
    assert.ok(Math.abs(uvs[0]!) < 1e-6)
    assert.ok(Math.abs(uvs[1]!) < 1e-6)
    const last = uvs.length - 2
    assert.ok(Math.abs(uvs[last + 1]! - 1) < 1e-6)
  })

  it('omits the animation when only one camera pose is available while preserving the Hero camera translation', () => {
    const payload = { ...heroPayload(6, 6), heroCamPos: [0.1, -0.05, 2.2] as [number, number, number] }
    const glb = buildSpaceSceneGlb(payload, {
      textureBytes: new Uint8Array([1, 2, 3]),
      mimeType: 'image/jpeg',
      cameraPath: [[0.1, -0.05, 2.2]],
    })
    const { doc } = parseGlb(glb)
    assert.equal(doc.animations, undefined)
    const camNode = doc.nodes.find((n) => n.camera !== undefined)
    assert.ok(camNode?.translation)
    assert.ok(Math.abs(camNode!.translation![2]! - 2.2) < 1e-5)
  })
})
