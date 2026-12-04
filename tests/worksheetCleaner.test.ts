import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  applyBoxToEditMask,
  applyBrushStrokeToEditMask,
  cleanWorksheetRgba,
  DEFAULT_CLEAN_SETTINGS,
  detectBorderTrim,
  EDIT_MASK_ERASE,
  EDIT_MASK_RESTORE,
  PRESET_SETTINGS,
} from '../src/paper/worksheetCleaner.ts'

function makeBlankImage(
  w: number,
  h: number,
  r = 250,
  g = 248,
  b = 242,
): Uint8ClampedArray {
  const buf = new Uint8ClampedArray(w * h * 4)
  for (let i = 0; i < w * h; i++) {
    buf[i * 4] = r
    buf[i * 4 + 1] = g
    buf[i * 4 + 2] = b
    buf[i * 4 + 3] = 255
  }
  return buf
}

function drawRect(
  buf: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  rw: number,
  rh: number,
  r: number,
  g: number,
  b: number,
): void {
  for (let y = Math.max(0, y0); y < Math.min(h, y0 + rh); y++) {
    for (let x = Math.max(0, x0); x < Math.min(w, x0 + rw); x++) {
      const i = (y * w + x) * 4
      buf[i] = r
      buf[i + 1] = g
      buf[i + 2] = b
      buf[i + 3] = 255
    }
  }
}

function meanLumaInRect(
  buf: Uint8ClampedArray,
  w: number,
  x0: number,
  y0: number,
  rw: number,
  rh: number,
): number {
  let sum = 0
  let count = 0
  for (let y = y0; y < y0 + rh; y++) {
    for (let x = x0; x < x0 + rw; x++) {
      const i = (y * w + x) * 4
      sum += 0.299 * buf[i]! + 0.587 * buf[i + 1]! + 0.114 * buf[i + 2]!
      count++
    }
  }
  return count > 0 ? sum / count : 255
}

describe('worksheetCleaner', () => {
  it('removes blue pen, red grading marks, and green highlighter while keeping black printed questions & answer lines', () => {
    const w = 240
    const h = 180
    const img = makeBlankImage(w, h, 240, 234, 222)

    // Printed black question glyphs (multiple dark strokes)
    drawRect(img, w, h, 20, 20, 40, 12, 18, 18, 18)
    // Printed black horizontal answer underline
    drawRect(img, w, h, 20, 72, 140, 2, 22, 22, 22)
    // Blue ballpoint answer above underline
    drawRect(img, w, h, 40, 50, 36, 10, 28, 68, 185)
    // Red teacher tick / mark
    drawRect(img, w, h, 175, 45, 22, 18, 210, 38, 46)
    // Green highlighter band
    drawRect(img, w, h, 30, 110, 80, 16, 155, 232, 130)

    const res = cleanWorksheetRgba(img, w, h, DEFAULT_CLEAN_SETTINGS)

    // Printed black question text stays dark
    const printedLuma = meanLumaInRect(res.cleanedRgba, w, 22, 22, 36, 8)
    assert.ok(printedLuma < 40, `Expected printed text dark, got ${printedLuma}`)

    // Printed horizontal answer line stays dark
    const lineLuma = meanLumaInRect(res.cleanedRgba, w, 30, 72, 120, 2)
    assert.ok(lineLuma < 50, `Expected answer line dark, got ${lineLuma}`)

    // Blue pen answer cleanly erased to white paper
    const blueLuma = meanLumaInRect(res.cleanedRgba, w, 42, 52, 32, 6)
    assert.ok(blueLuma > 250, `Expected blue pen erased to white, got ${blueLuma}`)

    // Red grading mark cleanly erased
    const redLuma = meanLumaInRect(res.cleanedRgba, w, 177, 47, 18, 14)
    assert.ok(redLuma > 250, `Expected red mark erased to white, got ${redLuma}`)

    // Green highlighter cleanly erased
    const hlLuma = meanLumaInRect(res.cleanedRgba, w, 34, 114, 70, 10)
    assert.ok(hlLuma > 250, `Expected highlighter erased to white, got ${hlLuma}`)

    assert.ok(res.stats.removedPixelCount > 500)
    assert.ok(res.stats.keptInkPixelCount > 400)
  })

  it('erases graphite pencil working steps while preserving crisp black printed text & anti-aliased edges', () => {
    const w = 220
    const h = 160
    const img = makeBlankImage(w, h, 248, 246, 240)

    // Printed black letter block with 1px grey anti-aliased halo
    drawRect(img, w, h, 24, 24, 18, 20, 145, 145, 145)
    drawRect(img, w, h, 25, 25, 16, 18, 20, 20, 20)

    // Graphite pencil working stroke (light/medium neutral grey) far from printed core
    drawRect(img, w, h, 70, 95, 75, 8, 152, 152, 150)

    const res = cleanWorksheetRgba(img, w, h, DEFAULT_CLEAN_SETTINGS)

    const printedCore = meanLumaInRect(res.cleanedRgba, w, 26, 26, 14, 16)
    assert.ok(printedCore < 35, `Printed text core should stay dark, got ${printedCore}`)

    const pencilArea = meanLumaInRect(res.cleanedRgba, w, 72, 96, 70, 6)
    assert.ok(pencilArea > 250, `Pencil stroke should be erased, got ${pencilArea}`)

    // In color-only mode, graphite grey is preserved (useful for grey diagrams)
    const colorOnly = cleanWorksheetRgba(img, w, h, PRESET_SETTINGS['color-only'])
    const pencilKept = meanLumaInRect(colorOnly.cleanedRgba, w, 72, 96, 70, 6)
    assert.ok(pencilKept < 180, `Color-only preset should preserve grey diagrams, got ${pencilKept}`)
  })

  it('normalizes uneven shadows and warm lighting into crisp uniform white paper', () => {
    const w = 200
    const h = 160
    const img = new Uint8ClampedArray(w * h * 4)
    // Strong diagonal shadow from bright warm top-left to dark shaded bottom-right
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const t = (x / w + y / h) * 0.5
        const i = (y * w + x) * 4
        img[i] = Math.round(240 - t * 95)
        img[i + 1] = Math.round(230 - t * 92)
        img[i + 2] = Math.round(205 - t * 88)
        img[i + 3] = 255
      }
    }
    // Printed text inside the shadowed corner
    drawRect(img, w, h, 140, 115, 30, 14, 20, 18, 16)

    const res = cleanWorksheetRgba(img, w, h, PRESET_SETTINGS['scan-only'])

    // Shaded paper background becomes crisp white
    const shadowBg = meanLumaInRect(res.cleanedRgba, w, 150, 140, 30, 12)
    assert.ok(shadowBg > 245, `Shaded corner background should whiten, got ${shadowBg}`)

    // Printed text in shaded corner stays crisp and dark
    const shadowText = meanLumaInRect(res.cleanedRgba, w, 142, 117, 26, 10)
    assert.ok(shadowText < 55, `Printed text in shadow should stay dark, got ${shadowText}`)
  })

  it('removes loose oversized black-pen working steps in heavy mode while keeping printed text line rows', () => {
    const w = 320
    const h = 240
    const img = makeBlankImage(w, h, 250, 250, 250)

    // Printed text row of 12 compact glyphs (each ~8x12) along y=30..42
    for (let k = 0; k < 12; k++) {
      drawRect(img, w, h, 20 + k * 18, 30, 9, 12, 16, 16, 16)
    }

    // Large loose black-pen diagonal scribble / working step in open answer space (y=105..175)
    for (let t = 0; t < 70; t++) {
      drawRect(img, w, h, 80 + t, 105 + Math.round(t * 0.9), 3, 3, 18, 18, 18)
      drawRect(img, w, h, 150 - t, 105 + Math.round(t * 0.9), 3, 3, 18, 18, 18)
    }

    const res = cleanWorksheetRgba(img, w, h, PRESET_SETTINGS.heavy)

    // Printed text row glyphs remain dark
    const rowGlyphLuma = meanLumaInRect(res.cleanedRgba, w, 21, 31, 7, 10)
    assert.ok(rowGlyphLuma < 40, `Printed line glyph should survive heavy mode, got ${rowGlyphLuma}`)

    // Loose black-pen X-scribble in open answer area is erased
    const scribbleCenter = meanLumaInRect(res.cleanedRgba, w, 110, 132, 12, 12)
    assert.ok(scribbleCenter > 250, `Loose black-pen scribble should be removed, got ${scribbleCenter}`)
  })

  it('applies manual brush erase and box restore overrides cleanly', () => {
    const w = 120
    const h = 100
    const img = makeBlankImage(w, h, 252, 252, 252)

    // Black printed block we will manually erase with brush
    drawRect(img, w, h, 15, 20, 20, 20, 15, 15, 15)
    // Blue diagram block that auto cleaner erases, which we will manually restore with box
    drawRect(img, w, h, 70, 20, 24, 24, 30, 80, 210)

    const mask = new Uint8Array(w * h)
    applyBrushStrokeToEditMask(mask, w, h, 15, 30, 35, 30, 14, EDIT_MASK_ERASE)
    applyBoxToEditMask(mask, w, h, 68, 18, 96, 46, EDIT_MASK_RESTORE)

    const res = cleanWorksheetRgba(img, w, h, DEFAULT_CLEAN_SETTINGS, mask)

    const erasedBlock = meanLumaInRect(res.cleanedRgba, w, 17, 22, 16, 16)
    assert.ok(erasedBlock > 250, `Manual erase brush should wipe pixels, got ${erasedBlock}`)

    const restoredBlue = meanLumaInRect(res.cleanedRgba, w, 74, 24, 16, 16)
    assert.ok(restoredBlue < 140, `Manual restore box should keep colored diagram, got ${restoredBlue}`)
  })

  it('preserves printed black text underneath a translucent highlighter while erasing the highlighter band', () => {
    const w = 220
    const h = 120
    const img = makeBlankImage(w, h, 248, 246, 240)

    // Translucent green highlighter band over paper (mimics rgba(130, 232, 95, 0.36))
    drawRect(img, w, h, 30, 40, 150, 32, 206, 241, 188)
    // Printed black text glyphs sitting underneath the green highlighter
    // (0.64 * #151515 + 0.36 * rgb(130,232,95) ≈ rgb(60, 97, 48))
    drawRect(img, w, h, 50, 48, 12, 16, 60, 97, 48)
    drawRect(img, w, h, 72, 48, 12, 16, 60, 97, 48)
    drawRect(img, w, h, 94, 48, 12, 16, 60, 97, 48)

    const res = cleanWorksheetRgba(img, w, h, DEFAULT_CLEAN_SETTINGS)

    // Highlighter paper background around the letters turns clean white
    const hlPaperLuma = meanLumaInRect(res.cleanedRgba, w, 125, 48, 45, 16)
    assert.ok(hlPaperLuma > 250, `Highlighter background should turn white, got ${hlPaperLuma}`)

    // Printed letters underneath the highlighter stay crisp dark neutral black
    const glyphLuma = meanLumaInRect(res.cleanedRgba, w, 52, 50, 8, 12)
    assert.ok(glyphLuma < 70, `Printed text under highlighter must stay dark, got ${glyphLuma}`)
  })

  it('detects dark desk margins safely in detectBorderTrim', () => {
    const w = 200
    const h = 200
    // Dark wood desk background
    const img = makeBlankImage(w, h, 42, 34, 28)
    // White worksheet inside [20..180, 16..184]
    drawRect(img, w, h, 20, 16, 160, 168, 242, 238, 230)

    const trim = detectBorderTrim(img, w, h)
    assert.ok(trim.left >= 18 && trim.left <= 22, `Expected left ~20, got ${trim.left}`)
    assert.ok(trim.top >= 14 && trim.top <= 18, `Expected top ~16, got ${trim.top}`)
    assert.ok(trim.width >= 156 && trim.width <= 164, `Expected width ~160, got ${trim.width}`)
    assert.ok(trim.height >= 164 && trim.height <= 172, `Expected height ~168, got ${trim.height}`)
  })
})
