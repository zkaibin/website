import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  alignDa2ToDa3Depth,
  buildHeroTearMask,
  fitDa2DisparityToDa3InverseDepth,
  jointBilateralRefineDepth,
} from '../src/space/heroDepthRefine'
import { buildHeroSurfaceGeometry } from '../src/space/heroSurface'

describe('Hero inverse-depth affine alignment & bilateral edge snap', () => {
  it('recovers exact affine inverse-depth mapping between DA2 disparity and DA3 depth', () => {
    const w = 32
    const h = 24
    const n = w * h
    const da2Disp = new Float32Array(n)
    const da3Depth = new Float32Array(n)
    const da3Conf = new Float32Array(n).fill(5.0)

    // True relation: invZ = 0.4 * disp + 0.1  =>  Z = 1 / (0.4 * disp + 0.1)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const disp = x / (w - 1)
        const idx = y * w + x
        da2Disp[idx] = disp
        da3Depth[idx] = 1 / (0.4 * disp + 0.1)
      }
    }
    // Inject a few corrupted outlier pixels to verify Huber IRLS robustness
    da3Depth[0] = 50.0
    da3Depth[1] = 0.05

    const fit = fitDa2DisparityToDa3InverseDepth({
      da2Disparity: da2Disp,
      da2Width: w,
      da2Height: h,
      da3Depth,
      da3Confidence: da3Conf,
      da3Width: w,
      da3Height: h,
    })

    assert.equal(fit.valid, true)
    assert.ok(Math.abs(fit.scale - 0.4) < 0.02, `expected scale ~0.4, got ${fit.scale}`)
    assert.ok(Math.abs(fit.shift - 0.1) < 0.02, `expected shift ~0.1, got ${fit.shift}`)

    const aligned = alignDa2ToDa3Depth({
      da2Disparity: da2Disp,
      da2Width: w,
      da2Height: h,
      da3Depth,
      da3Confidence: da3Conf,
      da3Width: w,
      da3Height: h,
    })
    assert.equal(aligned.usedDa2, true)
    const midIdx = Math.floor(h / 2) * w + Math.floor(w / 2)
    assert.ok(
      Math.abs(aligned.depth[midIdx]! - da3Depth[midIdx]!) < 0.12,
      `aligned midpoint depth ${aligned.depth[midIdx]} drifted from ${da3Depth[midIdx]}`,
    )
  })

  it('preserves sharp depth discontinuity along a high-contrast guide photo edge during bilateral refinement', () => {
    const w = 24
    const h = 16
    const depth = new Float32Array(w * h)
    const luma = new Float32Array(w * h)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x
        const fg = x < 12
        depth[idx] = fg ? 1.5 : 4.5
        luma[idx] = fg ? 0.15 : 0.9
      }
    }

    const refined = jointBilateralRefineDepth({
      depth,
      width: w,
      height: h,
      guideLuma: luma,
    })

    // Foreground pixel right next to edge (x=11) stays close to 1.5; background (x=12) stays close to 4.5
    const row = 8 * w
    assert.ok(refined[row + 11]! < 1.65, `FG edge bled too far: ${refined[row + 11]}`)
    assert.ok(refined[row + 12]! > 4.2, `BG edge bled too close: ${refined[row + 12]}`)

    const tearMask = buildHeroTearMask(refined, w, h, 1.12)
    assert.equal(tearMask[row + 11], 1, 'Expected silhouette cliff pixel marked in tear mask')
    assert.equal(tearMask[row + 2], 0, 'Interior flat FG pixel should not be torn')
  })

  it('builds a foreground-preserving Hero surface mesh that tears only across silhouette cliffs', () => {
    const w = 32
    const h = 24
    const depth = new Float32Array(w * h)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        depth[y * w + x] = x < 16 ? 1.5 : 4.0
      }
    }

    const geo = buildHeroSurfaceGeometry({
      depth,
      depthWidth: w,
      depthHeight: h,
      intrinsicsNorm: { fxNorm: 0.9, fyNorm: 0.9, cxNorm: 0.5, cyNorm: 0.5 },
      medOffset: [0, 0, -2],
      heroCamPos: [0, 0, 2],
      medianDepth: 2.0,
      gridLongEdge: 32,
      tearRatio: 1.12,
    })

    const totalQuads = 32 * 24
    const indexCount = geo.index?.count ?? 0
    const keptQuads = indexCount / 6
    // Should drop only the ~2 cliff columns (48 quads) while keeping all flat FG & BG quads
    assert.ok(keptQuads < totalQuads, 'Expected cliff quads to be torn')
    assert.ok(keptQuads >= totalQuads - 72, `Over-torn mesh: kept ${keptQuads}/${totalQuads}`)
    geo.dispose()
  })
})
