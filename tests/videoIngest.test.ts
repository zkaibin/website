import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  classifyUploadBatch,
  computeFrameSharpness,
  computeThumbLuma,
  detectSplatFileKind,
  inspectHeicBytes,
  planSinglePassBins,
  selectHeroKeyframeIndex,
  selectSharpestFrameIndices,
  selectViewsWithHeroAndParallax,
  thumbLumaDistance,
} from '../src/space/videoIngest'

function asciiBytes(s: string): Uint8Array {
  return new TextEncoder().encode(s)
}

describe('detectSplatFileKind', () => {
  it('detects PLY, SPZ, SOG/ZIP, and RAD from leading magic bytes', () => {
    assert.equal(detectSplatFileKind(asciiBytes('ply\nformat binary'), 'x.bin'), 'ply')
    assert.equal(
      detectSplatFileKind(new Uint8Array([0x1f, 0x8b, 0x08, 0x00]), 'room.spz'),
      'spz',
    )
    assert.equal(
      detectSplatFileKind(new Uint8Array([0x50, 0x4b, 0x03, 0x04]), 'scene.sog'),
      'sog',
    )
    assert.equal(detectSplatFileKind(asciiBytes('RAD\0header'), 'world.rad'), 'rad')
  })

  it('falls back to extension for headerless .splat and .ksplat formats', () => {
    const zeros = new Uint8Array(16)
    assert.equal(detectSplatFileKind(zeros, 'garden.splat'), 'splat')
    assert.equal(detectSplatFileKind(zeros, 'studio.ksplat'), 'ksplat')
    assert.equal(detectSplatFileKind(zeros, 'clip.mov'), null)
  })

  it('recognizes saved .spz and .ply files even when Safari/iOS appends .gz/.bin/.dat', () => {
    const gzipHead = new Uint8Array([0x1f, 0x8b, 0x08, 0x00])
    assert.equal(detectSplatFileKind(gzipHead, 'space-local-3dgs.spz.gz'), 'spz')
    assert.equal(detectSplatFileKind(gzipHead, 'space-local-3dgs.spz.bin'), 'spz')
    assert.equal(detectSplatFileKind(gzipHead, 'SPACE.SPZ'), 'spz')
    assert.equal(detectSplatFileKind(asciiBytes('ply\nformat binary'), 'space.ply.dat'), 'ply')
    assert.equal(detectSplatFileKind(new Uint8Array(16), 'saved.ply.bin'), 'ply')
  })
})

describe('inspectHeicBytes', () => {
  it('detects HEIC ftyp brand, Apple auxiliary depth map, and HDR gain map', () => {
    const header = new Uint8Array([
      0x00, 0x00, 0x00, 0x18, // box size 24
      0x66, 0x74, 0x79, 0x70, // "ftyp"
      0x68, 0x65, 0x69, 0x63, // "heic"
      0x00, 0x00, 0x00, 0x00, // minor version
      0x6d, 0x69, 0x66, 0x31, // "mif1"
      0x68, 0x65, 0x69, 0x63, // "heic"
    ])
    const meta = asciiBytes(
      '...urn:mpeg:mpegB:cicp:systems:auxiliary:depth...urn:com:apple:photo:2020:aux:hdrgainmap...ContentIdentifier...',
    )
    const full = new Uint8Array(header.length + meta.length)
    full.set(header, 0)
    full.set(meta, header.length)

    const info = inspectHeicBytes(full)
    assert.equal(info.isHeic, true)
    assert.ok(info.brands.includes('heic'))
    assert.equal(info.hasDepthAux, true)
    assert.equal(info.hasHdrGainMap, true)
    assert.equal(info.hasContentIdentifier, true)
  })

  it('reports non-HEIC files cleanly', () => {
    const jpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46])
    const info = inspectHeicBytes(jpeg)
    assert.equal(info.isHeic, false)
    assert.equal(info.hasDepthAux, false)
  })
})

describe('classifyUploadBatch', () => {
  it('pairs Apple Live Photo .HEIC + .MOV files and flags embedded depth', async () => {
    const heicBytes = new Uint8Array([
      0x00, 0x00, 0x00, 0x14, 0x66, 0x74, 0x79, 0x70, 0x68, 0x65, 0x69, 0x63,
      0x00, 0x00, 0x00, 0x00, 0x6d, 0x69, 0x66, 0x31,
      ...asciiBytes('urn:mpeg:mpegB:cicp:systems:auxiliary:depth'),
    ])
    const heic = new File([heicBytes], 'IMG_1024.HEIC', { type: 'image/heic' })
    const mov = new File([new Uint8Array(32)], 'IMG_1024.MOV', {
      type: 'video/quicktime',
    })

    const summary = await classifyUploadBatch([heic, mov])
    assert.equal(summary.kind, 'live-photo')
    assert.equal(summary.livePhotoPaired, true)
    assert.equal(summary.heicInfo?.hasDepthAux, true)
    assert.equal(summary.videoFile?.name, 'IMG_1024.MOV')
    assert.equal(summary.stillFile?.name, 'IMG_1024.HEIC')
  })

  it('pairs converted Live Photo .JPG + .MOV files as live-photo with stillFile', async () => {
    const jpg = new File([new Uint8Array([0xff, 0xd8, 0xff, 0xe0])], 'IMG_2048.JPG', {
      type: 'image/jpeg',
    })
    const mov = new File([new Uint8Array(32)], 'IMG_2048.MOV', {
      type: 'video/quicktime',
    })
    const summary = await classifyUploadBatch([jpg, mov])
    assert.equal(summary.kind, 'live-photo')
    assert.equal(summary.livePhotoPaired, true)
    assert.equal(summary.stillFile?.name, 'IMG_2048.JPG')
    assert.equal(summary.videoFile?.name, 'IMG_2048.MOV')
  })

  it('routes existing .ply files directly to splat viewing', async () => {
    const ply = new File(
      [asciiBytes('ply\nformat binary_little_endian 1.0\nelement vertex 10\nend_header\n')],
      'living-room.ply',
      { type: 'application/octet-stream' },
    )
    const summary = await classifyUploadBatch([ply])
    assert.equal(summary.kind, 'splat')
    assert.equal(summary.splatFormat, 'ply')
  })
})

describe('frame sharpness & temporal bin selection', () => {
  it('scores crisp checkerboard edges much higher than a uniform/blurred frame', () => {
    const w = 32
    const h = 32
    const flat = new Uint8ClampedArray(w * h * 4).fill(128)
    const sharp = new Uint8ClampedArray(w * h * 4)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = (x + y) % 2 === 0 ? 240 : 20
        const i = (y * w + x) * 4
        sharp[i] = v
        sharp[i + 1] = v
        sharp[i + 2] = v
        sharp[i + 3] = 255
      }
    }

    const flatScore = computeFrameSharpness(flat, w, h)
    const sharpScore = computeFrameSharpness(sharp, w, h)
    assert.equal(flatScore, 0)
    assert.ok(sharpScore > 1000, `expected sharp score > 1000, got ${sharpScore}`)
  })

  it('picks the sharpest candidate index from each temporal bin', () => {
    const scores = [5, 42, 10, 8, 95, 12, 3, 7, 88, 14]
    const chosen = selectSharpestFrameIndices(scores, 3)
    assert.deepEqual(chosen, [1, 4, 8])
  })

  it('plans strictly monotonic single-pass bins spaced for iOS seeking', () => {
    const plans = planSinglePassBins(3.0, 10, 2)
    assert.equal(plans.length, 10)
    const flat = plans.flatMap((b) => b.timestamps)
    assert.ok(flat.length >= 10)
    for (let i = 1; i < flat.length; i++) {
      assert.ok(
        flat[i] > flat[i - 1] + 0.03,
        `expected monotonic spacing >0.03s, got ${flat[i - 1]} -> ${flat[i]}`,
      )
    }
    assert.ok(flat[flat.length - 1] <= 3.0 - 0.14 + 1e-4)
  })
})

describe('Hero & parallax-aware keyframe selection', () => {
  it('picks explicit isHero frame first, or sharpest central 30-70% frame for video clips', () => {
    // Video clip: frame 0 and 9 are sharp boundary frames, frame 5 is sharpest in central window
    const videoFrames = Array.from({ length: 10 }, (_, i) => ({
      timestampSec: i * 0.3,
      sharpness: i === 0 ? 500 : i === 5 ? 240 : i === 9 ? 450 : 100,
    }))
    assert.equal(selectHeroKeyframeIndex(videoFrames, { isVideoClip: true }), 5)

    // Explicit Hero still photo wins regardless of sharpness
    const withExplicit = videoFrames.map((f, i) => ({
      ...f,
      isHero: i === 2,
    }))
    assert.equal(selectHeroKeyframeIndex(withExplicit, { isVideoClip: true }), 2)
  })

  it('places Hero at index 0, rejects blurry frames, and prefers high-parallax distinct views', () => {
    const makeThumb = (val: number) => new Uint8Array(24 * 18).fill(val)
    const frames = [
      { timestampSec: 0.0, sharpness: 10, thumbLuma: makeThumb(10) }, // blurry end
      { timestampSec: 0.4, sharpness: 120, thumbLuma: makeThumb(40) }, // distinct parallax
      { timestampSec: 0.8, sharpness: 115, thumbLuma: makeThumb(120) }, // static clone of hero
      { timestampSec: 1.2, sharpness: 150, thumbLuma: makeThumb(120), isHero: true }, // Hero
      { timestampSec: 1.6, sharpness: 118, thumbLuma: makeThumb(122) }, // near-static clone of hero
      { timestampSec: 2.0, sharpness: 130, thumbLuma: makeThumb(220) }, // distinct parallax
      { timestampSec: 2.4, sharpness: 12, thumbLuma: makeThumb(250) }, // blurry end
    ]

    const picked = selectViewsWithHeroAndParallax(frames, 3, { isVideoClip: true })
    assert.equal(picked[0], 3, 'Hero must always be View 0')
    assert.equal(picked.length, 3)
    assert.ok(picked.includes(1), 'Should select crisp left-parallax view 1')
    assert.ok(picked.includes(5), 'Should select crisp right-parallax view 5')
    assert.ok(!picked.includes(0) && !picked.includes(6), 'Should reject motion-blurred ends')
  })

  it('for photo bursts maximizes visual coverage over arbitrary file order', () => {
    const makeThumb = (val: number) => new Uint8Array(24 * 18).fill(val)
    // Unordered multi-angle stills: near-duplicate neighbours + far-left / far-right
    const frames = [
      { timestampSec: 0, sharpness: 140, thumbLuma: makeThumb(120), isHero: true }, // Hero
      { timestampSec: 1, sharpness: 130, thumbLuma: makeThumb(122) }, // near-duplicate
      { timestampSec: 2, sharpness: 135, thumbLuma: makeThumb(30) }, // far left
      { timestampSec: 3, sharpness: 128, thumbLuma: makeThumb(124) }, // near-duplicate
      { timestampSec: 4, sharpness: 132, thumbLuma: makeThumb(230) }, // far right
      { timestampSec: 5, sharpness: 125, thumbLuma: makeThumb(118) }, // near-duplicate
      { timestampSec: 6, sharpness: 138, thumbLuma: makeThumb(160) }, // mid-distinct
    ]
    const picked = selectViewsWithHeroAndParallax(frames, 4, {
      isVideoClip: false,
    })
    assert.equal(picked[0], 0, 'Hero must always be View 0')
    assert.equal(picked.length, 4)
    assert.ok(picked.includes(2), 'Should keep far-left angle')
    assert.ok(picked.includes(4), 'Should keep far-right angle')
    // Should not waste all slots on near-duplicates of the Hero
    const nearDupCount = [1, 3, 5].filter((i) => picked.includes(i)).length
    assert.ok(nearDupCount <= 1, `too many near-duplicates selected: ${picked}`)
  })

  it('computes compact thumbLuma signatures and L1 visual distance', () => {
    const black = new Uint8ClampedArray(32 * 24 * 4)
    const white = new Uint8ClampedArray(32 * 24 * 4).fill(255)
    const tBlack = computeThumbLuma(black, 32, 24)
    const tWhite = computeThumbLuma(white, 32, 24)
    assert.equal(tBlack.length, 24 * 18)
    assert.equal(thumbLumaDistance(tBlack, tBlack), 0)
    assert.ok(thumbLumaDistance(tBlack, tWhite) > 0.99)
  })

  it('classifies saved .glb files in Space upload batches by magic bytes or extension', async () => {
    const glbHead = new Uint8Array([0x67, 0x6c, 0x54, 0x46, 2, 0, 0, 0, 20, 0, 0, 0])
    const file = new File([glbHead], 'scene-blender.glb', { type: '' })
    const batch = await classifyUploadBatch([file])
    assert.equal(batch.kind, 'glb')
    assert.equal(batch.glbFile, file)
  })
})
