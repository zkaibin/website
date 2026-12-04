import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { synthesizeHeroBackgroundLayer } from '../src/space/heroDisocclusionFill'
import {
  buildAlignedSceneGeometry,
  cameraAnchorsFromMeta,
  parsePlyCameraMeta,
  parsePlyVertexCount,
  StreamingDisocclusionAccumulator,
} from '../src/space/depthViewsToGaussianPly'
import { buildHeroTearMask } from '../src/space/heroDepthRefine'

describe('Hero background disocclusion synthesis', () => {
  it('synthesizes clean background-only 2DGS surfels behind a foreground subject with zero FG color bleed', () => {
    const w = 48
    const h = 48
    const heroDepth = new Float32Array(w * h)
    const heroRgba = new Uint8ClampedArray(w * h * 4)

    // Smoothly receding wooden floor background (invZ linear in y: z from 4.0 top to 8.0... wait: closer at bottom!)
    // Top y=0 -> z=8.0 (invZ=0.125), bottom y=47 -> z=4.0 (invZ=0.25)
    // Background color: warm brown (120, 80, 50)
    // Foreground subject box in center [x=18..29, y=14..33]: bright red (250, 20, 20) at z=2.0
    for (let y = 0; y < h; y++) {
      const bgInvZ = 0.125 + (y / (h - 1)) * 0.125
      const bgZ = 1 / bgInvZ
      for (let x = 0; x < w; x++) {
        const idx = y * w + x
        const isFg = x >= 18 && x <= 29 && y >= 14 && y <= 33
        heroDepth[idx] = isFg ? 2.0 : bgZ
        heroRgba[idx * 4] = isFg ? 250 : 120
        heroRgba[idx * 4 + 1] = isFg ? 20 : 80
        heroRgba[idx * 4 + 2] = isFg ? 20 : 50
        heroRgba[idx * 4 + 3] = 255
      }
    }

    const layer = synthesizeHeroBackgroundLayer({
      heroDepth,
      heroRgba,
      width: w,
      height: h,
      heroIntrinsicsNorm: { fxNorm: 1.0, fyNorm: 1.0, cxNorm: 0.5, cyNorm: 0.5 },
      tearRatio: 1.12,
      maxFillRadius: 24,
    })

    assert.ok(layer.count > 200, `Expected background fill surfels behind FG box, got ${layer.count}`)

    // Center of foreground subject (24, 24) should be filled with mask === 2 and bgDepth matching background (~5.33)
    const centerIdx = 24 * w + 24
    assert.equal(layer.mask[centerIdx], 2)
    const expectedCenterBgZ = 1 / (0.125 + (24 / (h - 1)) * 0.125)
    assert.ok(
      Math.abs(layer.bgDepth[centerIdx]! - expectedCenterBgZ) < 0.35,
      `Expected linear inverse-depth floor continuation ~${expectedCenterBgZ.toFixed(2)}, got ${layer.bgDepth[centerIdx]!.toFixed(2)}`,
    )
    assert.ok(layer.bgDepth[centerIdx]! > heroDepth[centerIdx]! * 1.035)

    // Far background corner (2, 2) has no occluder and should not be marked
    assert.equal(layer.mask[2 * w + 2], 0)

    // Zero bright red foreground color bleeding into any synthesized background surfel
    for (let i = 0; i < layer.count; i++) {
      const r = layer.colors[i * 3]!
      const g = layer.colors[i * 3 + 1]!
      const b = layer.colors[i * 3 + 2]!
      assert.ok(r < 0.7 && g > 0.2, `Foreground red bled into background surfel #${i}: (${r}, ${g}, ${b})`)
      // Valid finite positions, normals, and scales
      assert.ok(Number.isFinite(layer.positions[i * 3]!))
      assert.ok(Number.isFinite(layer.normals[i * 3]!))
      assert.ok(layer.scales[i * 2]! > 0 && layer.scales[i * 2 + 1]! > 0)
    }
  })

  it('integrates synthesized background into StreamingDisocclusionAccumulator while yielding to real multi-view observations', () => {
    const w = 24
    const h = 24
    const hw = w * h
    const depths = new Float32Array(hw).fill(6.0)
    const heroRgba = new Uint8ClampedArray(hw * 4)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x
        const fg = x >= 8 && x <= 15 && y >= 6 && y <= 17
        depths[idx] = fg ? 2.0 : 6.0
        heroRgba[idx * 4] = fg ? 240 : 60
        heroRgba[idx * 4 + 1] = fg ? 240 : 120
        heroRgba[idx * 4 + 2] = fg ? 240 : 180
        heroRgba[idx * 4 + 3] = 255
      }
    }
    const confidences = new Float32Array(hw).fill(4.0)
    const extrinsics = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0])
    const intrinsics = new Float32Array([24, 0, 12, 0, 24, 12, 0, 0, 1])

    const heroTearMask = buildHeroTearMask(depths, w, h, 1.12)
    const geo = buildAlignedSceneGeometry({
      numViews: 1,
      da3Width: w,
      da3Height: h,
      depths,
      confidences,
      extrinsics,
      intrinsics,
      heroDepth: depths,
      heroDepthWidth: w,
      heroDepthHeight: h,
    })

    const acc = new StreamingDisocclusionAccumulator({
      geometry: geo,
      heroDepth: depths,
      heroTearMask,
      heroWidth: w,
      heroHeight: h,
      maxSplats: 10_000,
      use2DGS: true,
    })

    const bgLayer = synthesizeHeroBackgroundLayer({
      heroDepth: depths,
      heroRgba,
      width: w,
      height: h,
      heroIntrinsicsNorm: geo.heroIntrinsicsNorm,
      tearRatio: 1.12,
      maxFillRadius: 12,
    })
    acc.ingestSynthesizedBackgroundSurfels(bgLayer)

    assert.ok(acc.stats.synthesizedBackground > 50, 'Expected synthesized background surfels to populate single-view accumulator')
    const hybrid = acc.finalizeHybridPly()
    assert.ok(hybrid.splatCount > 50, 'Expected single-view hybrid PLY to contain background disocclusion splats instead of 1 sentinel')
  })

  it('exports Hero surfels plus three invisible camera anchors that round-trip the Hero framing', () => {
    const w = 16
    const h = 16
    const hw = w * h
    const depths = new Float32Array(hw).fill(2.5)
    const heroRgba = new Uint8ClampedArray(hw * 4).fill(180)
    const confidences = new Float32Array(hw).fill(4.0)
    const extrinsics = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0])
    const intrinsics = new Float32Array([16, 0, 8, 0, 16, 8, 0, 0, 1])
    const geo = buildAlignedSceneGeometry({
      numViews: 1,
      da3Width: w,
      da3Height: h,
      depths,
      confidences,
      extrinsics,
      intrinsics,
      heroDepth: depths,
      heroDepthWidth: w,
      heroDepthHeight: h,
    })
    const acc = new StreamingDisocclusionAccumulator({
      geometry: geo,
      heroDepth: depths,
      heroTearMask: buildHeroTearMask(depths, w, h, 1.12),
      heroWidth: w,
      heroHeight: h,
      maxSplats: 10_000,
      use2DGS: true,
    })
    const exported = acc.buildPure2DgsExportPly({
      heroRgba,
      heroRgbWidth: w,
      heroRgbHeight: h,
      maxExportSplats: 10_000,
    })
    assert.equal(parsePlyVertexCount(exported.plyBytes), exported.splatCount + 3)

    const meta = parsePlyCameraMeta(exported.plyBytes)
    assert.ok(meta?.heroPosition)
    assert.ok(meta?.heroLookTarget)
    assert.equal(meta?.heroAspect, 1)

    const anchors = cameraAnchorsFromMeta({
      heroPosition: geo.heroPosition,
      heroLookTarget: geo.heroLookTarget,
      heroFovY: geo.heroFovY,
      heroAspect: 1,
      baselineRatio: geo.baselineRatio,
    })
    assert.deepEqual(anchors.map((a) => a.role), [0, 1, 2])
    assert.deepEqual(anchors[0]!.position, geo.heroPosition)
    assert.deepEqual(anchors[1]!.position, geo.heroLookTarget)
  })
})
