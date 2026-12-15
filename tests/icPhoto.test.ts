import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  ICA_ASPECT,
  ICA_DIGITAL_HEIGHT_PX,
  ICA_DIGITAL_WIDTH_PX,
  ICA_PRINT_HEIGHT_MM,
  ICA_PRINT_WIDTH_MM,
  ICA_TARGET_FACE_MM,
  adjustIcCrop,
  cropRectFromFaceGuide,
  estimateBackgroundWhiteness,
  estimateHeadGuide,
  faceHeightMmInCrop,
  fallbackCenterCrop,
  validateFaceHeightMm,
  type FaceBox,
} from '../src/paper/icPhoto.ts'

describe('icPhoto ICA geometry', () => {
  it('keeps digital upload aspect equal to 35×45 mm', () => {
    assert.equal(ICA_PRINT_WIDTH_MM, 35)
    assert.equal(ICA_PRINT_HEIGHT_MM, 45)
    assert.equal(ICA_DIGITAL_WIDTH_PX, 400)
    assert.equal(ICA_DIGITAL_HEIGHT_PX, 514)
    assert.ok(Math.abs(ICA_ASPECT - 35 / 45) < 1e-9)
    assert.ok(
      Math.abs(ICA_DIGITAL_WIDTH_PX / ICA_DIGITAL_HEIGHT_PX - ICA_ASPECT) < 0.002,
    )
  })

  it('builds a 35:45 crop from a face box with chin–crown near the target band', () => {
    const imageW = 1200
    const imageH = 1600
    const face: FaceBox = {
      x1: 450,
      y1: 420,
      x2: 750,
      y2: 820,
      score: 0.97,
    }
    const guide = estimateHeadGuide(face)
    const crop = cropRectFromFaceGuide(imageW, imageH, guide)
    assert.ok(Math.abs(crop.width / crop.height - ICA_ASPECT) < 1e-6)
    assert.ok(crop.x >= 0 && crop.y >= 0)
    assert.ok(crop.x + crop.width <= imageW + 1e-6)
    assert.ok(crop.y + crop.height <= imageH + 1e-6)
    const faceMm = faceHeightMmInCrop(crop, guide)
    assert.ok(
      Math.abs(faceMm - ICA_TARGET_FACE_MM) < 0.75,
      `expected ~${ICA_TARGET_FACE_MM} mm, got ${faceMm}`,
    )
    assert.equal(validateFaceHeightMm(faceMm).ok, true)
  })

  it('falls back to a centered 35:45 crop', () => {
    const crop = fallbackCenterCrop(2000, 1200)
    assert.ok(Math.abs(crop.width / crop.height - ICA_ASPECT) < 1e-6)
    assert.equal(crop.height, 1200)
    assert.ok(Math.abs(crop.x - (2000 - crop.width) / 2) < 1e-6)
  })

  it('keeps aspect and clamps when panning / scaling', () => {
    const base = fallbackCenterCrop(900, 1200)
    const zoomed = adjustIcCrop(900, 1200, base, { scale: 0.85 })
    assert.ok(zoomed.height < base.height)
    assert.ok(Math.abs(zoomed.width / zoomed.height - ICA_ASPECT) < 1e-6)
    const panned = adjustIcCrop(900, 1200, zoomed, { panX: -400, panY: 500 })
    assert.equal(panned.x, 0)
    assert.ok(panned.y + panned.height <= 1200 + 1e-6)
  })

  it('flags face height outside the ICA 25–35 mm band', () => {
    assert.equal(validateFaceHeightMm(22).ok, false)
    assert.equal(validateFaceHeightMm(36).ok, false)
    assert.equal(validateFaceHeightMm(30).ok, true)
  })

  it('scores bright low-chroma borders as likely white', () => {
    const w = 40
    const h = 50
    const rgba = new Uint8ClampedArray(w * h * 4)
    for (let i = 0; i < w * h; i++) {
      rgba[i * 4] = 245
      rgba[i * 4 + 1] = 245
      rgba[i * 4 + 2] = 245
      rgba[i * 4 + 3] = 255
    }
    // Dark subject in the middle should not spoil the border score.
    for (let y = 15; y < 35; y++) {
      for (let x = 12; x < 28; x++) {
        const i = (y * w + x) * 4
        rgba[i] = 40
        rgba[i + 1] = 30
        rgba[i + 2] = 25
      }
    }
    const white = estimateBackgroundWhiteness(rgba, w, h)
    assert.equal(white.likelyWhite, true)

    for (let i = 0; i < w * h; i++) {
      rgba[i * 4] = 30
      rgba[i * 4 + 1] = 90
      rgba[i * 4 + 2] = 160
      rgba[i * 4 + 3] = 255
    }
    const blue = estimateBackgroundWhiteness(rgba, w, h)
    assert.equal(blue.likelyWhite, false)
  })
})
