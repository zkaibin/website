import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { encodeGlb, encodeTexturedGlb } from '../src/lib/glbEncode.ts'
import { inspectGlb, isGlbBytes, isGlbFileName } from '../src/lib/glbLoad.ts'
import { buildSpaceSceneGlb } from '../src/space/spaceGlbExport.ts'

describe('glbLoad detection & inspection', () => {
  it('detects GLB v2 magic bytes and filenames (including Safari suffixes)', () => {
    const simple = new Uint8Array(
      encodeGlb({
        positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
        colors: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
        indices: new Uint32Array([0, 1, 2]),
      }),
    )
    assert.equal(isGlbBytes(simple), true)
    assert.equal(isGlbBytes(new Uint8Array([0x70, 0x6c, 0x79, 0x0a, 0, 0, 0, 0, 0, 0, 0, 0])), false)
    assert.equal(isGlbBytes(new Uint8Array([0x67, 0x6c, 0x54, 0x46, 1, 0, 0, 0, 12, 0, 0, 0])), false)

    assert.equal(isGlbFileName('photo-photo3d.glb'), true)
    assert.equal(isGlbFileName('space-blender.GLB'), true)
    assert.equal(isGlbFileName('space-blender.glb.bin'), true)
    assert.equal(isGlbFileName('photo.jpg'), false)
    assert.equal(isGlbFileName('space.ply'), false)
  })

  it('inspects Photo-to-3D PBR GLB exports accurately', () => {
    const fakeJpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xd9])
    const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47])
    const bytes = new Uint8Array(
      encodeTexturedGlb({
        positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]),
        normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
        tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
        uvs: new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        textureBytes: fakeJpeg,
        mimeType: 'image/jpeg',
        normalTextureBytes: fakePng,
        ormTextureBytes: fakePng,
      }),
    )

    const info = inspectGlb(bytes)
    assert.equal(info.meshCount, 1)
    assert.equal(info.vertexCount, 4)
    assert.equal(info.triangleCount, 2)
    assert.equal(info.textureCount, 3)
    assert.equal(info.hasTangents, true)
    assert.equal(info.hasNormalMap, true)
    assert.equal(info.hasOrmMap, true)
    assert.equal(info.hasCamera, false)
    assert.equal(info.hasAnimation, false)
    assert.equal(info.isSpaceScene, false)
  })

  it('inspects 3D Space Blender GLB exports with HeroCamera and path animation', () => {
    const w = 6
    const h = 6
    const depth = new Float32Array(w * h).fill(2.5)
    const bytes = new Uint8Array(
      buildSpaceSceneGlb(
        {
          depth,
          depthWidth: w,
          depthHeight: h,
          intrinsicsNorm: { fxNorm: 0.9, fyNorm: 0.9, cxNorm: 0.5, cyNorm: 0.5 },
          medOffset: [0, 0, 0],
          heroCamPos: [0, 0, 0],
          medianDepth: 2.5,
          gridLongEdge: 6,
          tearRatio: 1.1,
          allowGrazingDiscard: false,
        },
        {
          textureBytes: new Uint8Array([0xff, 0xd8, 0xff, 0xd9]),
          mimeType: 'image/jpeg',
          heroFovY: 56,
          cameraPath: [
            [0, 0, 0],
            [0.2, 0, 0.05],
          ],
          pathDurationSec: 4,
        },
      ),
    )

    const info = inspectGlb(bytes)
    assert.equal(info.isSpaceScene, true)
    assert.equal(info.hasCamera, true)
    assert.equal(info.hasAnimation, true)
    assert.deepEqual(info.animationNames, ['HeroCameraPath'])
    assert.ok(info.triangleCount > 20)
    assert.ok(info.vertexCount > 20)
  })

  it('rejects non-GLB and truncated buffers with descriptive errors', () => {
    assert.throws(() => inspectGlb(new Uint8Array(10)), /too small/i)
    assert.throws(() => inspectGlb(new Uint8Array(64)), /not a binary glTF/i)
  })
})
