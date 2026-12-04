import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  alignDa2ToDa3Depth,
  buildHeroTearMask,
  fitDa2DisparityToDa3InverseDepth,
  jointBilateralRefineDepth,
  snapDepthTransitionPixels,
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

  it('trilateral RGB joint bilateral preserves depth cliffs even on matching FG/BG colors', () => {
    const w = 20
    const h = 16
    const depth = new Float32Array(w * h)
    // Identical bright white color on both sides (e.g. white romper in front of white cooler)
    const guideRgba = new Uint8ClampedArray(w * h * 4).fill(240)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        depth[y * w + x] = x < 10 ? 2.0 : 8.0
      }
    }

    const refined = jointBilateralRefineDepth({
      depth,
      width: w,
      height: h,
      guideRgba,
      sigmaSpatial: 1.5,
      sigmaRange: 0.08,
      sigmaRelInvDepth: 0.14,
    })

    const row = 8 * w
    assert.ok(refined[row + 9]! < 2.15, `FG bled into matching-color BG: ${refined[row + 9]}`)
    assert.ok(refined[row + 10]! > 7.4, `BG bled into matching-color FG: ${refined[row + 10]}`)
  })

  it('snapDepthTransitionPixels collapses silhouette ramps to RGB-matched FG/BG without disturbing smooth planes', () => {
    const w = 24
    const h = 20
    const depth = new Float32Array(w * h)
    const guideRgba = new Uint8ClampedArray(w * h * 4)

    // Left (x <= 10): red FG at z=2.0; Right (x >= 13): green BG at z=8.0
    // Transition ramp at x=11 (red FG color, intermediate z=3.2) and x=12 (green BG color, intermediate z=5.0)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x
        const isFgColor = x <= 11
        guideRgba[idx * 4] = isFgColor ? 220 : 40
        guideRgba[idx * 4 + 1] = isFgColor ? 40 : 180
        guideRgba[idx * 4 + 2] = 40
        guideRgba[idx * 4 + 3] = 255
        if (x <= 10) depth[idx] = 2.0
        else if (x === 11) depth[idx] = 3.2
        else if (x === 12) depth[idx] = 5.0
        else depth[idx] = 8.0
      }
    }

    const snapped = snapDepthTransitionPixels({
      depth,
      guideRgba,
      width: w,
      height: h,
      minJumpRatio: 1.18,
      passes: 3,
    })

    const row = 10 * w
    assert.ok(snapped[row + 11]! < 2.2, `FG-colored ramp pixel should snap to FG (~2.0), got ${snapped[row + 11]}`)
    assert.ok(snapped[row + 12]! > 7.2, `BG-colored ramp pixel should snap to BG (~8.0), got ${snapped[row + 12]}`)

    // Smooth tilted floor (linear inverse depth) should remain unchanged
    const planeDepth = new Float32Array(w * h)
    const planeRgba = new Uint8ClampedArray(w * h * 4).fill(140)
    for (let y = 0; y < h; y++) {
      const invZ = 0.2 + (y / (h - 1)) * 0.3 // z from 5.0 down to 2.0 smoothly
      for (let x = 0; x < w; x++) {
        planeDepth[y * w + x] = 1 / invZ
      }
    }
    const snappedPlane = snapDepthTransitionPixels({
      depth: planeDepth,
      guideRgba: planeRgba,
      width: w,
      height: h,
    })
    for (let i = 0; i < w * h; i++) {
      assert.ok(
        Math.abs(snappedPlane[i]! - planeDepth[i]!) < 1e-4,
        `Smooth floor plane should not be altered at idx ${i}`,
      )
    }
  })

  it('diagonal-aware splitting preserves 3-corner foreground triangles along curved silhouettes', () => {
    const w = 17
    const h = 17
    const depth = new Float32Array(w * h).fill(8.0)
    // Diagonal foreground wedge: x + y <= 14 is FG (z=2.0), rest is BG (z=8.0)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (x + y <= 14) depth[y * w + x] = 2.0
      }
    }

    const geo = buildHeroSurfaceGeometry({
      depth,
      depthWidth: w,
      depthHeight: h,
      intrinsicsNorm: { fxNorm: 0.9, fyNorm: 0.9, cxNorm: 0.5, cyNorm: 0.5 },
      medOffset: [0, 0, -4],
      heroCamPos: [0, 0, 4],
      medianDepth: 4.0,
      gridLongEdge: 16,
      tearRatio: 1.12,
    })

    // Pure FG (91 quads) + pure BG (136 quads) = 227 quads = 454 triangles.
    // Along the diagonal there are 14 quads with 3 FG + 1 BG corners and 15 quads
    // with 1 FG + 3 BG corners (29 boundary quads total). Diagonal-aware splitting
    // preserves 1 valid triangle in every boundary quad -> exact 454 + 29 = 483 tris.
    const keptTriangles = (geo.index?.count ?? 0) / 3
    assert.equal(
      keptTriangles,
      483,
      `Expected diagonal splitting to preserve all 29 boundary triangles (483 total), got ${keptTriangles}`,
    )
    geo.dispose()
  })
})
