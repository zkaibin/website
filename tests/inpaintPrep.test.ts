import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { countHoles, fillHoleColors, prepareInpaintInput } from '../src/lib/inpaintPrep.ts'

function solidRgba(w: number, h: number, r: number, g: number, b: number): Uint8ClampedArray {
  const out = new Uint8ClampedArray(w * h * 4)
  for (let i = 0; i < w * h; i++) {
    out[i * 4] = r
    out[i * 4 + 1] = g
    out[i * 4 + 2] = b
    out[i * 4 + 3] = 255
  }
  return out
}

describe('MI-GAN input preparation', () => {
  it('uses mask 0 for holes and 255 for kept pixels, in CHW uint8 layout', () => {
    const w = 64
    const h = 48
    const hole = new Uint8Array(w * h)
    for (let y = 16; y < 32; y++) for (let x = 24; x < 40; x++) hole[y * w + x] = 1
    const input = prepareInpaintInput(solidRgba(w, h, 200, 80, 50), w, h, hole, 512)

    assert.equal(input.width, w)
    assert.equal(input.height, h)
    assert.equal(input.image.length, 3 * w * h)
    assert.equal(input.mask.length, w * h)
    assert.equal(input.mask[0], 255)
    assert.equal(input.mask[(24 * w) + 30], 0)
    assert.equal(input.image[0], 200)
    assert.equal(input.image[w * h], 80)
    assert.equal(input.image[2 * w * h], 50)
  })

  it('downsamples to the inference edge and marks cells as hole when most of their pixels are hole', () => {
    const w = 1024
    const h = 512
    const hole = new Uint8Array(w * h)
    for (let y = 0; y < h; y++) for (let x = 0; x < 600; x++) hole[y * w + x] = 1
    const input = prepareInpaintInput(solidRgba(w, h, 10, 20, 30), w, h, hole, 512)
    assert.equal(input.width, 512)
    assert.equal(input.height, 256)
    assert.equal(input.mask[0], 0, 'left cells are mostly hole')
    assert.equal(input.mask[511], 255, 'right edge is known')
  })

  it('counts hole pixels', () => {
    assert.equal(countHoles(new Uint8Array([0, 1, 1, 0, 1])), 3)
  })
})

describe('MI-GAN output compositing', () => {
  it('writes colours only for hole pixels and upsamples them to Hero resolution', () => {
    const outW = 8
    const outH = 8
    const output = new Uint8Array(3 * outW * outH)
    output.fill(90, 0, outW * outH)
    output.fill(140, outW * outH, 2 * outW * outH)
    output.fill(40, 2 * outW * outH)

    const w = 16
    const h = 16
    const hole = new Uint8Array(w * h)
    hole[5 * w + 7] = 1
    const colours = fillHoleColors(output, outW, outH, w, h, hole)

    const i = (5 * w + 7) * 3
    assert.deepEqual([colours[i], colours[i + 1], colours[i + 2]], [90, 140, 40])
    assert.equal(colours[0], 0, 'known pixels are not written')
    assert.equal(colours[(5 * w + 8) * 3], 0)
  })
})
