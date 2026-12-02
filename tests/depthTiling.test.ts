import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  blendAlignedTileIntoBuffer,
  featherWeight2D,
  finalizeTiledDepth,
  fitAffineScaleShift,
  planDepthTiles,
  sampleGridBilinear,
  snapToPatchMultiple,
} from '../src/lib/depthTiling.ts'

describe('depthTiling', () => {
  it('plans overlapping tiles covering full target image within maxTileEdge', () => {
    const targetW = 518
    const targetH = 392
    const maxEdge = 336
    const tiles = planDepthTiles(targetW, targetH, maxEdge, 0.25)

    assert.equal(tiles.length, 4)
    for (const t of tiles) {
      assert.ok(t.width <= maxEdge, `tile width ${t.width} <= ${maxEdge}`)
      assert.ok(t.height <= maxEdge, `tile height ${t.height} <= ${maxEdge}`)
      assert.ok(t.x >= 0 && t.x + t.width <= targetW)
      assert.ok(t.y >= 0 && t.y + t.height <= targetH)
    }

    // Verify every target pixel is covered by at least one tile, and interior pixels have overlap.
    const counts = new Uint8Array(targetW * targetH)
    for (const t of tiles) {
      for (let y = t.y; y < t.y + t.height; y++) {
        for (let x = t.x; x < t.x + t.width; x++) {
          counts[y * targetW + x] = counts[y * targetW + x]! + 1
        }
      }
    }
    let minCov = Infinity
    let maxCov = 0
    for (let i = 0; i < counts.length; i++) {
      if (counts[i]! < minCov) minCov = counts[i]!
      if (counts[i]! > maxCov) maxCov = counts[i]!
    }
    assert.equal(minCov, 1, 'every pixel must be covered')
    assert.equal(maxCov, 4, 'center overlap region should be covered by all 4 tiles')
  })

  it('returns a single tile when target already fits maxTileEdge', () => {
    const tiles = planDepthTiles(308, 224, 336, 0.25)
    assert.equal(tiles.length, 1)
    assert.equal(tiles[0]!.x, 0)
    assert.equal(tiles[0]!.y, 0)
    assert.equal(tiles[0]!.width, 308)
    assert.equal(tiles[0]!.height, 224)
    assert.equal(tiles[0]!.hasLeft, false)
    assert.equal(tiles[0]!.hasRight, false)
    assert.equal(tiles[0]!.hasTop, false)
    assert.equal(tiles[0]!.hasBottom, false)
  })

  it('snaps dimensions to positive patch multiples', () => {
    assert.equal(snapToPatchMultiple(518, 14), 518)
    assert.equal(snapToPatchMultiple(333, 14), 336)
    assert.equal(snapToPatchMultiple(3, 14), 14)
  })

  it('recovers exact affine scale & shift and guards flat tiles against NaN', () => {
    const w = 64
    const h = 64
    const coarse = new Float32Array(w * h)
    const tile = new Float32Array(w * h)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const gt = 0.2 + 0.6 * (x / (w - 1)) + 0.15 * Math.sin((y / h) * Math.PI)
        coarse[y * w + x] = gt
        // Tile has shifted & scaled relative disparity: tile = (gt - 0.15) / 1.8
        tile[y * w + x] = (gt - 0.15) / 1.8
      }
    }

    const fit = fitAffineScaleShift(
      tile,
      w,
      h,
      coarse,
      w,
      h,
      { x: 0, y: 0, width: w, height: h },
      w,
      h,
    )
    assert.ok(Math.abs(fit.scale - 1.8) < 1e-3, `expected scale ~1.8, got ${fit.scale}`)
    assert.ok(Math.abs(fit.shift - 0.15) < 1e-3, `expected shift ~0.15, got ${fit.shift}`)

    // Flat tile guard: variance = 0 -> should return shift-only (scale=1), no NaN.
    const flatTile = new Float32Array(w * h).fill(0.4)
    const flatCoarse = new Float32Array(w * h).fill(0.75)
    const flatFit = fitAffineScaleShift(
      flatTile,
      w,
      h,
      flatCoarse,
      w,
      h,
      { x: 0, y: 0, width: w, height: h },
      w,
      h,
    )
    assert.equal(flatFit.scale, 1)
    assert.ok(Math.abs(flatFit.shift - 0.35) < 1e-5)
  })

  it('keeps outer boundaries at weight 1.0 and smoothly feathers interior edges', () => {
    const wOuter = featherWeight2D(
      0,
      0,
      100,
      100,
      { hasLeft: false, hasRight: true, hasTop: false, hasBottom: true },
      0.25,
    )
    assert.equal(wOuter, 1)

    const wInteriorEdge = featherWeight2D(
      99,
      50,
      100,
      100,
      { hasLeft: false, hasRight: true, hasTop: false, hasBottom: false },
      0.25,
    )
    const wInteriorMid = featherWeight2D(
      87,
      50,
      100,
      100,
      { hasLeft: false, hasRight: true, hasTop: false, hasBottom: false },
      0.25,
    )
    const wCenter = featherWeight2D(
      50,
      50,
      100,
      100,
      { hasLeft: false, hasRight: true, hasTop: false, hasBottom: false },
      0.25,
    )
    assert.ok(wInteriorEdge < 0.05)
    assert.ok(wInteriorMid > 0.4 && wInteriorMid < 0.65)
    assert.equal(wCenter, 1)
  })

  it('stitches multi-tile depth with arbitrary per-tile scale/shift seamlessly', () => {
    const targetW = 224
    const targetH = 168
    const gt = new Float32Array(targetW * targetH)
    for (let y = 0; y < targetH; y++) {
      for (let x = 0; x < targetW; x++) {
        const nx = x / (targetW - 1)
        const ny = y / (targetH - 1)
        const dome = Math.exp(-((nx - 0.5) ** 2 + (ny - 0.45) ** 2) * 8)
        const bg = 0.25 * (1 - ny) + 0.1 * nx
        gt[y * targetW + x] = 0.15 + 0.65 * dome + 0.2 * bg
      }
    }

    // Normalize ground truth to [0, 1]
    let gMin = Infinity
    let gMax = -Infinity
    for (let i = 0; i < gt.length; i++) {
      if (gt[i]! < gMin) gMin = gt[i]!
      if (gt[i]! > gMax) gMax = gt[i]!
    }
    for (let i = 0; i < gt.length; i++) {
      gt[i] = (gt[i]! - gMin) / (gMax - gMin)
    }

    // Coarse global pass at half resolution
    const coarseW = 112
    const coarseH = 84
    const coarse = new Float32Array(coarseW * coarseH)
    for (let y = 0; y < coarseH; y++) {
      for (let x = 0; x < coarseW; x++) {
        coarse[y * coarseW + x] = sampleGridBilinear(
          gt,
          targetW,
          targetH,
          x / (coarseW - 1),
          y / (coarseH - 1),
        )
      }
    }

    const tiles = planDepthTiles(targetW, targetH, 140, 0.25)
    assert.equal(tiles.length, 4)

    const accumSum = new Float32Array(targetW * targetH)
    const accumWeight = new Float32Array(targetW * targetH)

    // Each tile receives a completely different relative scale & offset (simulating
    // independent monocular depth estimation outputs per crop).
    const distort = [
      { a: 0.65, b: 0.22 },
      { a: 1.45, b: -0.3 },
      { a: 0.85, b: 0.55 },
      { a: 1.9, b: -0.1 },
    ]

    for (let i = 0; i < tiles.length; i++) {
      const tile = tiles[i]!
      const { a, b } = distort[i]!
      const tileDepth = new Float32Array(tile.width * tile.height)
      for (let ly = 0; ly < tile.height; ly++) {
        for (let lx = 0; lx < tile.width; lx++) {
          const v = gt[(tile.y + ly) * targetW + (tile.x + lx)]!
          tileDepth[ly * tile.width + lx] = v * a + b
        }
      }

      const fit = fitAffineScaleShift(
        tileDepth,
        tile.width,
        tile.height,
        coarse,
        coarseW,
        coarseH,
        tile,
        targetW,
        targetH,
      )
      blendAlignedTileIntoBuffer(
        accumSum,
        accumWeight,
        targetW,
        targetH,
        tileDepth,
        tile.width,
        tile.height,
        tile,
        fit,
        0.25,
      )
    }

    const stitched = finalizeTiledDepth(accumSum, accumWeight)
    let mse = 0
    let maxErr = 0
    for (let i = 0; i < gt.length; i++) {
      const err = Math.abs(stitched[i]! - gt[i]!)
      mse += err * err
      if (err > maxErr) maxErr = err
    }
    const rmse = Math.sqrt(mse / gt.length)
    assert.ok(rmse < 0.005, `expected stitched RMSE < 0.005, got ${rmse}`)
    assert.ok(maxErr < 0.02, `expected stitched maxErr < 0.02, got ${maxErr}`)
  })
})
