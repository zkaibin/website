import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { fitPhotometricGain, PHOTOMETRIC_MIN_PAIRS } from '../src/space/depthViewsToGaussianPly.ts'

function pairs(count: number, scale: [number, number, number]) {
  const hero = new Float32Array(count * 3)
  const view = new Float32Array(count * 3)
  for (let i = 0; i < count; i++) {
    const t = 0.15 + (0.7 * i) / Math.max(1, count - 1)
    for (let c = 0; c < 3; c++) {
      const h = Math.min(0.9, t * (0.8 + 0.1 * c))
      hero[i * 3 + c] = h
      view[i * 3 + c] = h / scale[c]!
    }
  }
  return { hero, view }
}

describe('fitPhotometricGain', () => {
  it('recovers a per-channel exposure and white-balance gain from matched Hero pixels', () => {
    const { hero, view } = pairs(400, [1.25, 1.1, 0.9])
    const gain = fitPhotometricGain(hero, view, 400)
    assert.ok(Math.abs(gain[0] - 1.25) < 0.02, `R gain ${gain[0]}`)
    assert.ok(Math.abs(gain[1] - 1.1) < 0.02, `G gain ${gain[1]}`)
    assert.ok(Math.abs(gain[2] - 0.9) < 0.02, `B gain ${gain[2]}`)
  })

  it('stays at identity when there are too few correspondences', () => {
    const { hero, view } = pairs(PHOTOMETRIC_MIN_PAIRS - 1, [1.5, 1.5, 1.5])
    assert.deepEqual(fitPhotometricGain(hero, view, PHOTOMETRIC_MIN_PAIRS - 1), [1, 1, 1])
  })

  it('ignores clipped pixels and clamps extreme outliers', () => {
    const count = 400
    const hero = new Float32Array(count * 3).fill(0.6)
    const view = new Float32Array(count * 3).fill(0.6)
    for (let i = 0; i < count; i++) {
      if (i % 2 === 0) view[i * 3] = 0.98
    }
    for (let i = 0; i < count; i++) {
      view[i * 3 + 1] = 0.02
    }
    const gain = fitPhotometricGain(hero, view, count)
    assert.equal(gain[0], 1)
    assert.equal(gain[1], 1)
    assert.equal(gain[2], 1)
    const extreme = new Float32Array(count * 3).fill(0.2)
    const heroBright = new Float32Array(count * 3).fill(0.9)
    const g = fitPhotometricGain(heroBright, extreme, count)
    assert.ok(g[0] <= 1.4 + 1e-6 && g[0] >= 0.7 - 1e-6)
  })
})
