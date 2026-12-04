import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { synthesizeHeroBackgroundLayer } from '../src/space/heroDisocclusionFill.ts'

function buildScene(w: number, h: number) {
  const heroDepth = new Float32Array(w * h)
  const heroRgba = new Uint8ClampedArray(w * h * 4)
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
  return { heroDepth, heroRgba }
}

describe('neural background colours for occluded fill', () => {
  it('uses supplied MI-GAN colours for occluded interior surfels while geometry stays procedural', () => {
    const w = 48
    const h = 48
    const { heroDepth, heroRgba } = buildScene(w, h)
    const intrinsics = { fxNorm: 1.0, fyNorm: 1.0, cxNorm: 0.5, cyNorm: 0.5 }
    const procedural = synthesizeHeroBackgroundLayer({
      heroDepth,
      heroRgba,
      width: w,
      height: h,
      heroIntrinsicsNorm: intrinsics,
      tearRatio: 1.12,
      maxFillRadius: 24,
    })

    const neuralFill = new Uint8Array(w * h * 3)
    for (let i = 0; i < w * h; i++) {
      neuralFill[i * 3] = 30
      neuralFill[i * 3 + 1] = 200
      neuralFill[i * 3 + 2] = 90
    }
    const neural = synthesizeHeroBackgroundLayer({
      heroDepth,
      heroRgba,
      width: w,
      height: h,
      heroIntrinsicsNorm: intrinsics,
      tearRatio: 1.12,
      maxFillRadius: 24,
      neuralFill,
    })

    assert.equal(neural.count, procedural.count, 'surfel count is unchanged')
    assert.deepEqual(Array.from(neural.positions.slice(0, 30)), Array.from(procedural.positions.slice(0, 30)))

    const centerIdx = 24 * w + 24
    assert.equal(neural.mask[centerIdx], 2)
    let occludedSurfels = 0
    let slot = 0
    for (let i = 0; i < w * h; i++) {
      if (neural.mask[i] === 0) continue
      if (neural.bgDepth[i]! <= 1e-4 || !Number.isFinite(neural.bgDepth[i]!)) continue
      if (neural.mask[i] === 2) {
        occludedSurfels++
        assert.ok(Math.abs(neural.colors[slot * 3]! - 30 / 255) < 1e-6, 'occluded surfel uses MI-GAN red')
        assert.ok(Math.abs(neural.colors[slot * 3 + 1]! - 200 / 255) < 1e-6, 'occluded surfel uses MI-GAN green')
      }
      slot++
    }
    assert.ok(occludedSurfels > 50, `expected occluded interior surfels, got ${occludedSurfels}`)
  })
})
