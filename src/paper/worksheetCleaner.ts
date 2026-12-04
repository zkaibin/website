export type CleanPresetId = 'auto' | 'color-only' | 'heavy' | 'scan-only'

export interface CleanSettings {
  preset: CleanPresetId
  /** Flatten uneven lighting/shadows and whiten paper background */
  whitenPaper: boolean
  /** Paper whitening strength 0..100 */
  paperStrength: number
  /** Remove blue / indigo / cyan pen handwriting */
  removeBlueInk: boolean
  /** Remove red / pink / orange grading marks & pen */
  removeRedInk: boolean
  /** Remove green / purple / yellow highlighter & pen marks */
  removeOtherColor: boolean
  /** Color detection sensitivity 0..100 */
  colorSensitivity: number
  /** Remove grey graphite pencil handwriting & working steps */
  removePencil: boolean
  /** Pencil cutoff 0..100 (higher removes darker pencil) */
  pencilStrength: number
  /** Remove loose black-pen handwriting & working steps via layout/component analysis */
  removeBlackHandwriting: boolean
  /** Black handwriting aggressiveness 0..100 */
  blackHandwritingStrength: number
  /** Sharpen & darken surviving printed questions for crisp printing */
  enhancePrint: boolean
  /** Automatically trim dark desk/table borders around the photographed paper */
  autoTrimBorders: boolean
}

export const PRESET_SETTINGS: Record<CleanPresetId, CleanSettings> = {
  auto: {
    preset: 'auto',
    whitenPaper: true,
    paperStrength: 92,
    removeBlueInk: true,
    removeRedInk: true,
    removeOtherColor: true,
    colorSensitivity: 62,
    removePencil: true,
    pencilStrength: 52,
    removeBlackHandwriting: false,
    blackHandwritingStrength: 45,
    enhancePrint: true,
    autoTrimBorders: false,
  },
  'color-only': {
    preset: 'color-only',
    whitenPaper: true,
    paperStrength: 90,
    removeBlueInk: true,
    removeRedInk: true,
    removeOtherColor: true,
    colorSensitivity: 64,
    removePencil: false,
    pencilStrength: 40,
    removeBlackHandwriting: false,
    blackHandwritingStrength: 35,
    enhancePrint: true,
    autoTrimBorders: false,
  },
  heavy: {
    preset: 'heavy',
    whitenPaper: true,
    paperStrength: 95,
    removeBlueInk: true,
    removeRedInk: true,
    removeOtherColor: true,
    colorSensitivity: 72,
    removePencil: true,
    pencilStrength: 68,
    removeBlackHandwriting: true,
    blackHandwritingStrength: 58,
    enhancePrint: true,
    autoTrimBorders: false,
  },
  'scan-only': {
    preset: 'scan-only',
    whitenPaper: true,
    paperStrength: 92,
    removeBlueInk: false,
    removeRedInk: false,
    removeOtherColor: false,
    colorSensitivity: 55,
    removePencil: false,
    pencilStrength: 40,
    removeBlackHandwriting: false,
    blackHandwritingStrength: 40,
    enhancePrint: true,
    autoTrimBorders: false,
  },
}

export const DEFAULT_CLEAN_SETTINGS: CleanSettings = { ...PRESET_SETTINGS.auto }

/**
 * Manual edit mask cell values:
 * - 0: automatic cleaner decision
 * - 1: force erase to clean white paper
 * - 2: force restore / keep illumination-normalized original pixel
 */
export const EDIT_MASK_AUTO = 0
export const EDIT_MASK_ERASE = 1
export const EDIT_MASK_RESTORE = 2

export interface BorderTrimRect {
  left: number
  top: number
  width: number
  height: number
}

export interface CleanWorksheetResult {
  /** Final cleaned RGBA pixels ready to draw onto a canvas or encode to PDF */
  cleanedRgba: Uint8ClampedArray
  /** Illumination-normalized RGBA pixels (useful for restore inspection) */
  normalizedRgba: Uint8ClampedArray
  /** Per-pixel binary mask: 1 = removed handwriting/marking, 0 = kept */
  removedMask: Uint8Array
  /** Overlay visualization RGBA showing removed marks highlighted in coral */
  maskOverlayRgba: Uint8ClampedArray
  width: number
  height: number
  stats: {
    removedPixelCount: number
    keptInkPixelCount: number
    removedInkRatio: number
  }
}

function clampByte(v: number): number {
  return v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v)
}

/**
 * Detect dark desk/table margins framing a lighter paper sheet.
 * Strictly guards against over-cropping (max 20% per edge, must keep >=60% W/H).
 */
export function detectBorderTrim(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): BorderTrimRect {
  if (width < 40 || height < 40) {
    return { left: 0, top: 0, width, height }
  }

  // Estimate paper luminance from central 60% of the image (80th percentile)
  const hist = new Uint32Array(256)
  let centralCount = 0
  const x0 = Math.floor(width * 0.2)
  const x1 = Math.ceil(width * 0.8)
  const y0 = Math.floor(height * 0.2)
  const y1 = Math.ceil(height * 0.8)
  const stepX = Math.max(1, Math.floor((x1 - x0) / 120))
  const stepY = Math.max(1, Math.floor((y1 - y0) / 120))

  for (let y = y0; y < y1; y += stepY) {
    const rowOff = y * width * 4
    for (let x = x0; x < x1; x += stepX) {
      const i = rowOff + x * 4
      const l = Math.round(
        0.299 * rgba[i]! + 0.587 * rgba[i + 1]! + 0.114 * rgba[i + 2]!,
      )
      hist[l] = (hist[l] ?? 0) + 1
      centralCount++
    }
  }

  let acc = 0
  let paperLuma = 220
  const target = centralCount * 0.8
  for (let v = 0; v < 256; v++) {
    acc += hist[v]!
    if (acc >= target) {
      paperLuma = v
      break
    }
  }

  // If the page itself is already very dark, do not trim
  if (paperLuma < 110) {
    return { left: 0, top: 0, width, height }
  }

  const brightThresh = paperLuma * 0.68
  const maxInsetX = Math.floor(width * 0.2)
  const maxInsetY = Math.floor(height * 0.2)
  const rowStep = Math.max(1, Math.floor(width / 160))
  const colStep = Math.max(1, Math.floor(height / 160))

  const rowBrightRatio = (y: number): number => {
    let bright = 0
    let total = 0
    const rowOff = y * width * 4
    for (let x = maxInsetX; x < width - maxInsetX; x += rowStep) {
      const i = rowOff + x * 4
      const l = 0.299 * rgba[i]! + 0.587 * rgba[i + 1]! + 0.114 * rgba[i + 2]!
      if (l >= brightThresh) bright++
      total++
    }
    return total > 0 ? bright / total : 1
  }

  const colBrightRatio = (x: number): number => {
    let bright = 0
    let total = 0
    for (let y = maxInsetY; y < height - maxInsetY; y += colStep) {
      const i = (y * width + x) * 4
      const l = 0.299 * rgba[i]! + 0.587 * rgba[i + 1]! + 0.114 * rgba[i + 2]!
      if (l >= brightThresh) bright++
      total++
    }
    return total > 0 ? bright / total : 1
  }

  let top = 0
  while (top < maxInsetY && rowBrightRatio(top) < 0.62) top++
  let bottom = height - 1
  while (height - 1 - bottom < maxInsetY && rowBrightRatio(bottom) < 0.62) {
    bottom--
  }
  let left = 0
  while (left < maxInsetX && colBrightRatio(left) < 0.62) left++
  let right = width - 1
  while (width - 1 - right < maxInsetX && colBrightRatio(right) < 0.62) {
    right--
  }

  // Only trim edges with meaningful dark border (>= 4px)
  if (top < 4) top = 0
  if (height - 1 - bottom < 4) bottom = height - 1
  if (left < 4) left = 0
  if (width - 1 - right < 4) right = width - 1

  const outW = right - left + 1
  const outH = bottom - top + 1
  if (outW < width * 0.6 || outH < height * 0.6) {
    return { left: 0, top: 0, width, height }
  }
  return { left, top, width: outW, height: outH }
}

/**
 * Estimate smooth local paper background illumination (R, G, B) on a coarse grid
 * and normalize every pixel so shadows and warm tungsten paper tints disappear
 * while ink chroma and printed contrast remain faithful.
 */
function normalizeIllumination(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Uint8ClampedArray {
  // Use ~28 coarse cells across the longest edge so illumination estimation tracks
  // smooth lighting/shadow gradients without washing out solid diagrams or headers.
  const targetGrid = 28
  const scale = Math.max(4, Math.ceil(Math.max(width, height) / targetGrid))
  const gw = Math.max(1, Math.ceil(width / scale))
  const gh = Math.max(1, Math.ceil(height / scale))
  const gLen = gw * gh

  const bgR = new Float32Array(gLen)
  const bgG = new Float32Array(gLen)
  const bgB = new Float32Array(gLen)

  // Step 1: For each coarse cell, estimate paper color from the brightest
  // pixels within the cell so text strokes do not pull down paper white.
  const cellLumas = new Float32Array(gLen)
  for (let gy = 0; gy < gh; gy++) {
    const yStart = gy * scale
    const yEnd = Math.min(height, yStart + scale)
    const sampleStepY = Math.max(1, Math.floor((yEnd - yStart) / 6))
    for (let gx = 0; gx < gw; gx++) {
      const xStart = gx * scale
      const xEnd = Math.min(width, xStart + scale)
      const sampleStepX = Math.max(1, Math.floor((xEnd - xStart) / 6))

      let bestLuma = -1
      let bestR = 255
      let bestG = 255
      let bestB = 255
      let secondLuma = -1
      let secR = 255
      let secG = 255
      let secB = 255

      for (let y = yStart; y < yEnd; y += sampleStepY) {
        const rowOff = y * width * 4
        for (let x = xStart; x < xEnd; x += sampleStepX) {
          const idx = rowOff + x * 4
          const r = rgba[idx]!
          const g = rgba[idx + 1]!
          const b = rgba[idx + 2]!
          const l = 0.299 * r + 0.587 * g + 0.114 * b
          if (l > bestLuma) {
            secondLuma = bestLuma
            secR = bestR
            secG = bestG
            secB = bestB
            bestLuma = l
            bestR = r
            bestG = g
            bestB = b
          } else if (l > secondLuma) {
            secondLuma = l
            secR = r
            secG = g
            secB = b
          }
        }
      }

      const gi = gy * gw + gx
      if (secondLuma >= 0) {
        bgR[gi] = (bestR + secR) * 0.5
        bgG[gi] = (bestG + secG) * 0.5
        bgB[gi] = (bestB + secB) * 0.5
      } else {
        bgR[gi] = bestR
        bgG[gi] = bestG
        bgB[gi] = bestB
      }
      cellLumas[gi] = 0.299 * bgR[gi]! + 0.587 * bgG[gi]! + 0.114 * bgB[gi]!
    }
  }

  // Guard cells completely covered by a large dark/colored illustration using
  // the 75th-percentile global paper illumination as a safe floor.
  const sortedIdx = Array.from({ length: gLen }, (_, i) => i).sort(
    (a, b) => cellLumas[a]! - cellLumas[b]!,
  )
  const refIdx = sortedIdx[Math.min(gLen - 1, Math.floor(gLen * 0.75))]!
  const refR = bgR[refIdx]!
  const refG = bgG[refIdx]!
  const refB = bgB[refIdx]!
  const refLuma = cellLumas[refIdx]!
  for (let i = 0; i < gLen; i++) {
    const ch =
      Math.max(bgR[i]!, bgG[i]!, bgB[i]!) - Math.min(bgR[i]!, bgG[i]!, bgB[i]!)
    if (cellLumas[i]! < refLuma * 0.52 || ch > 38) {
      bgR[i] = refR
      bgG[i] = refG
      bgB[i] = refB
    }
  }

  // Step 2: 2-pass separable box blur (radius 2) for smooth illumination field
  const tmpR = new Float32Array(gLen)
  const tmpG = new Float32Array(gLen)
  const tmpB = new Float32Array(gLen)
  const blurR = 2
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < gh; y++) {
      const row = y * gw
      for (let x = 0; x < gw; x++) {
        const x0 = Math.max(0, x - blurR)
        const x1 = Math.min(gw - 1, x + blurR)
        const inv = 1 / (x1 - x0 + 1)
        let sr = 0
        let sg = 0
        let sb = 0
        for (let xx = x0; xx <= x1; xx++) {
          const i = row + xx
          sr += bgR[i]!
          sg += bgG[i]!
          sb += bgB[i]!
        }
        tmpR[row + x] = sr * inv
        tmpG[row + x] = sg * inv
        tmpB[row + x] = sb * inv
      }
    }
    for (let y = 0; y < gh; y++) {
      const y0 = Math.max(0, y - blurR)
      const y1 = Math.min(gh - 1, y + blurR)
      const inv = 1 / (y1 - y0 + 1)
      for (let x = 0; x < gw; x++) {
        let sr = 0
        let sg = 0
        let sb = 0
        for (let yy = y0; yy <= y1; yy++) {
          const i = yy * gw + x
          sr += tmpR[i]!
          sg += tmpG[i]!
          sb += tmpB[i]!
        }
        bgR[y * gw + x] = sr * inv
        bgG[y * gw + x] = sg * inv
        bgB[y * gw + x] = sb * inv
      }
    }
  }

  // Step 4: Bilinearly sample smooth background & divide each pixel
  const out = new Uint8ClampedArray(rgba.length)
  const invScale = 1 / scale

  for (let y = 0; y < height; y++) {
    const gyF = (y + 0.5) * invScale - 0.5
    const gy0 = Math.max(0, Math.min(gh - 1, Math.floor(gyF)))
    const gy1 = Math.min(gh - 1, gy0 + 1)
    const fy = Math.max(0, Math.min(1, gyF - gy0))
    const row0 = gy0 * gw
    const row1 = gy1 * gw
    const imgRow = y * width * 4

    for (let x = 0; x < width; x++) {
      const gxF = (x + 0.5) * invScale - 0.5
      const gx0 = Math.max(0, Math.min(gw - 1, Math.floor(gxF)))
      const gx1 = Math.min(gw - 1, gx0 + 1)
      const fx = Math.max(0, Math.min(1, gxF - gx0))

      const w00 = (1 - fx) * (1 - fy)
      const w10 = fx * (1 - fy)
      const w01 = (1 - fx) * fy
      const w11 = fx * fy

      const i00 = row0 + gx0
      const i10 = row0 + gx1
      const i01 = row1 + gx0
      const i11 = row1 + gx1

      const br = Math.max(
        38,
        bgR[i00]! * w00 + bgR[i10]! * w10 + bgR[i01]! * w01 + bgR[i11]! * w11,
      )
      const bg = Math.max(
        38,
        bgG[i00]! * w00 + bgG[i10]! * w10 + bgG[i01]! * w01 + bgG[i11]! * w11,
      )
      const bb = Math.max(
        38,
        bgB[i00]! * w00 + bgB[i10]! * w10 + bgB[i01]! * w01 + bgB[i11]! * w11,
      )

      const pi = imgRow + x * 4
      out[pi] = clampByte((rgba[pi]! * 255) / br)
      out[pi + 1] = clampByte((rgba[pi + 1]! * 255) / bg)
      out[pi + 2] = clampByte((rgba[pi + 2]! * 255) / bb)
      out[pi + 3] = 255
    }
  }

  return out
}

function rgbToHueDeg(
  r: number,
  g: number,
  b: number,
  maxC: number,
  chroma: number,
): number {
  if (chroma <= 0) return 0
  let h = 0
  if (maxC === r) {
    h = ((g - b) / chroma) % 6
  } else if (maxC === g) {
    h = (b - r) / chroma + 2
  } else {
    h = (r - g) / chroma + 4
  }
  h *= 60
  return h < 0 ? h + 360 : h
}

function matchesSelectedColorBucket(
  hue: number,
  settings: CleanSettings,
): boolean {
  const isBlue = hue >= 180 && hue <= 275
  if (isBlue) return settings.removeBlueInk
  const isRed = hue >= 325 || hue <= 45
  if (isRed) return settings.removeRedInk
  return settings.removeOtherColor
}

/**
 * Detect straight horizontal and vertical printed rule pixels (answer lines,
 * table borders, underlines, grid axes) so connected-component handwriting
 * removal never merges handwriting with printed lines or deletes rules.
 */
function detectPrintedStraightLines(
  luma: Uint8Array,
  colorRemoved: Uint8Array,
  width: number,
  height: number,
  darkThresh: number,
): Uint8Array {
  const lineMask = new Uint8Array(width * height)
  const minRunH = Math.max(16, Math.round(width * 0.025))
  const minRunV = Math.max(16, Math.round(height * 0.025))

  // Horizontal straight runs
  for (let y = 0; y < height; y++) {
    const row = y * width
    let run = 0
    for (let x = 0; x <= width; x++) {
      const dark =
        x < width && colorRemoved[row + x] === 0 && luma[row + x]! <= darkThresh
      if (dark) {
        run++
      } else {
        if (run >= minRunH) {
          for (let xx = x - run; xx < x; xx++) {
            lineMask[row + xx] = 1
          }
        }
        run = 0
      }
    }
  }

  // Vertical straight runs
  for (let x = 0; x < width; x++) {
    let run = 0
    for (let y = 0; y <= height; y++) {
      const idx = y * width + x
      const dark =
        y < height && colorRemoved[idx] === 0 && luma[idx]! <= darkThresh
      if (dark) {
        run++
      } else {
        if (run >= minRunV) {
          for (let yy = y - run; yy < y; yy++) {
            lineMask[yy * width + x] = 1
          }
        }
        run = 0
      }
    }
  }

  return lineMask
}

interface ComponentMeta {
  id: number
  minX: number
  maxX: number
  minY: number
  maxY: number
  area: number
  lumaSum: number
  darkCoreCount: number
  touchesProtectedLine: boolean
}

/**
 * Iterative 8-connected component labeling using typed arrays (zero per-pixel
 * JS object allocation) for fast, GC-friendly analysis in the browser.
 */
function labelConnectedComponents(
  mask: Uint8Array,
  luma: Uint8Array,
  protectedLines: Uint8Array,
  width: number,
  height: number,
  coreDarkThresh: number,
): { labels: Int32Array; components: ComponentMeta[] } {
  const n = width * height
  const labels = new Int32Array(n)
  const queue = new Int32Array(n)
  const components: ComponentMeta[] = []
  let nextLabel = 1

  for (let start = 0; start < n; start++) {
    if (mask[start] === 0 || labels[start] !== 0) continue

    const id = nextLabel++
    let head = 0
    let tail = 0
    queue[tail++] = start
    labels[start] = id

    let minX = start % width
    let maxX = minX
    let minY = (start - minX) / width
    let maxY = minY
    let area = 0
    let lumaSum = 0
    let darkCoreCount = 0
    let touchesProtectedLine = false

    while (head < tail) {
      const p = queue[head++]!
      const px = p % width
      const py = (p - px) / width

      area++
      const lum = luma[p]!
      lumaSum += lum
      if (lum <= coreDarkThresh) darkCoreCount++
      if (protectedLines[p] === 1) touchesProtectedLine = true

      if (px < minX) minX = px
      if (px > maxX) maxX = px
      if (py < minY) minY = py
      if (py > maxY) maxY = py

      const y0 = py > 0 ? py - 1 : 0
      const y1 = py + 1 < height ? py + 1 : height - 1
      const x0 = px > 0 ? px - 1 : 0
      const x1 = px + 1 < width ? px + 1 : width - 1

      for (let ny = y0; ny <= y1; ny++) {
        const nRow = ny * width
        for (let nx = x0; nx <= x1; nx++) {
          const np = nRow + nx
          if (mask[np] !== 0 && labels[np] === 0) {
            labels[np] = id
            queue[tail++] = np
          }
        }
      }
    }

    components.push({
      id,
      minX,
      maxX,
      minY,
      maxY,
      area,
      lumaSum,
      darkCoreCount,
      touchesProtectedLine,
    })
  }

  return { labels, components }
}

/**
 * Clean a student worksheet RGBA image: normalize uneven lighting, remove
 * colored pen/highlighter, graphite pencil, and optionally loose black-pen
 * working steps while preserving printed questions, diagrams, and lines.
 */
export function cleanWorksheetRgba(
  sourceRgba: Uint8ClampedArray,
  width: number,
  height: number,
  settings: CleanSettings = DEFAULT_CLEAN_SETTINGS,
  manualEditMask?: Uint8Array | null,
): CleanWorksheetResult {
  const n = width * height
  const normalizedRgba = normalizeIllumination(sourceRgba, width, height)

  const luma = new Uint8Array(n)
  const chroma = new Uint8Array(n)
  const colorRemoved = new Uint8Array(n)
  const highlighterPaper = new Uint8Array(n)
  const desaturateKeep = new Uint8Array(n)
  const removedMask = new Uint8Array(n)

  const anyColorRemoval =
    settings.removeBlueInk ||
    settings.removeRedInk ||
    settings.removeOtherColor
  const colorSens = Math.max(0, Math.min(100, settings.colorSensitivity)) / 100
  const chromaThresh = 46 - colorSens * 30 // 46 .. 16
  const satThresh = 0.25 - colorSens * 0.14 // 0.25 .. 0.11
  const pastelChromaThresh = Math.max(12, chromaThresh * 0.65)
  const darkProtectChroma = Math.max(20, chromaThresh * 0.85)

  // Pass 1a: Compute normalized luma/chroma & detect bright translucent
  // highlighter bands on paper first, so dark printed text underneath a
  // highlighter can be preserved and neutralized instead of erased.
  for (let p = 0; p < n; p++) {
    const i = p * 4
    const r = normalizedRgba[i]!
    const g = normalizedRgba[i + 1]!
    const b = normalizedRgba[i + 2]!

    const maxC = r >= g ? (r >= b ? r : b) : g >= b ? g : b
    const minC = r <= g ? (r <= b ? r : b) : g <= b ? g : b
    const ch = maxC - minC
    const lum = Math.round(0.299 * r + 0.587 * g + 0.114 * b)
    luma[p] = lum
    chroma[p] = ch

    if (!anyColorRemoval || ch < pastelChromaThresh) continue
    if (lum >= 165) {
      const sat = maxC > 0 ? ch / maxC : 0
      if (sat >= 0.08) {
        const hue = rgbToHueDeg(r, g, b, maxC, ch)
        if (matchesSelectedColorBucket(hue, settings)) {
          highlighterPaper[p] = 1
        }
      }
    }
  }

  // Dilate bright highlighter paper regions slightly (radius 6px) using two
  // fast 1D sliding-window passes so printed letters sitting inside a
  // highlighter band know they are overlaid by a translucent highlighter.
  const nearHighlighter = new Uint8Array(n)
  if (anyColorRemoval) {
    const hlRad = 6
    const tmpHl = new Uint8Array(n)
    for (let y = 0; y < height; y++) {
      const row = y * width
      let count = 0
      for (let x = 0; x < Math.min(width, hlRad + 1); x++) {
        count += highlighterPaper[row + x]!
      }
      for (let x = 0; x < width; x++) {
        if (count > 0) tmpHl[row + x] = 1
        const outX = x - hlRad
        const inX = x + hlRad + 1
        if (outX >= 0) count -= highlighterPaper[row + outX]!
        if (inX < width) count += highlighterPaper[row + inX]!
      }
    }
    for (let x = 0; x < width; x++) {
      let count = 0
      for (let y = 0; y < Math.min(height, hlRad + 1); y++) {
        count += tmpHl[y * width + x]!
      }
      for (let y = 0; y < height; y++) {
        if (count > 0) nearHighlighter[y * width + x] = 1
        const outY = y - hlRad
        const inY = y + hlRad + 1
        if (outY >= 0) count -= tmpHl[outY * width + x]!
        if (inY < height) count += tmpHl[inY * width + x]!
      }
    }
  }

  // Pass 1b: Classify colored ink + highlighters while preserving dark printed
  // text beneath translucent highlighters.
  for (let p = 0; p < n; p++) {
    if (!anyColorRemoval) break
    const ch = chroma[p]!
    const lum = luma[p]!

    if (highlighterPaper[p] === 1) {
      colorRemoved[p] = 1
      removedMask[p] = 1
      continue
    }

    if (ch < 10) continue
    if (lum > 246 && ch < pastelChromaThresh) continue

    // Protect deep neutral black printed ink from camera chromatic noise
    if (lum < 44 && ch < darkProtectChroma) continue

    // Protect dark printed text underneath a translucent highlighter and mark
    // it for color-tint neutralization rather than erasure.
    if (nearHighlighter[p] === 1 && lum <= 145 && ch <= 96) {
      desaturateKeep[p] = 1
      continue
    }

    const i = p * 4
    const r = normalizedRgba[i]!
    const g = normalizedRgba[i + 1]!
    const b = normalizedRgba[i + 2]!
    const maxC = r >= g ? (r >= b ? r : b) : g >= b ? g : b
    const sat = maxC > 0 ? ch / maxC : 0
    const isVividInk = ch >= chromaThresh && sat >= satThresh
    const isDarkColoredPen =
      lum < 120 && ch >= Math.max(18, chromaThresh * 0.78) && sat >= 0.28

    if (isVividInk || isDarkColoredPen) {
      const hue = rgbToHueDeg(r, g, b, maxC, ch)
      if (matchesSelectedColorBucket(hue, settings)) {
        colorRemoved[p] = 1
        removedMask[p] = 1
      }
    }
  }

  // Detect straight dark printed lines (underlines, table borders, axes)
  const pSensForLines = Math.max(0, Math.min(100, settings.pencilStrength)) / 100
  const lineDetectThresh = settings.removePencil
    ? Math.min(125, Math.round(148 - pSensForLines * 74))
    : 135
  const protectedLines = detectPrintedStraightLines(
    luma,
    colorRemoved,
    width,
    height,
    lineDetectThresh,
  )

  // Pass 2: Graphite pencil / light grey working-steps removal with dark-core
  // anti-aliasing protection so printed text stays crisp and un-eroded.
  if (settings.removePencil) {
    const pSens = Math.max(0, Math.min(100, settings.pencilStrength)) / 100
    const coreDarkCutoff = Math.round(148 - pSens * 74) // 148 .. 74 (default 52 -> ~110)
    const greyBgCutoff = 236

    // Mark strong printed dark cores
    const darkCore = new Uint8Array(n)
    for (let p = 0; p < n; p++) {
      if (removedMask[p] === 0 && luma[p]! <= coreDarkCutoff) {
        darkCore[p] = 1
      }
    }

    // 2px dilation of strong dark cores protects anti-aliased printed edges
    const nearDarkCore = new Uint8Array(n)
    for (let y = 0; y < height; y++) {
      const y0 = Math.max(0, y - 2)
      const y1 = Math.min(height - 1, y + 2)
      for (let x = 0; x < width; x++) {
        const p = y * width + x
        if (darkCore[p] === 0) continue
        const x0 = Math.max(0, x - 2)
        const x1 = Math.min(width - 1, x + 2)
        for (let ny = y0; ny <= y1; ny++) {
          const nRow = ny * width
          for (let nx = x0; nx <= x1; nx++) {
            nearDarkCore[nRow + nx] = 1
          }
        }
      }
    }

    // Grey pixels not touching any strong printed dark core are graphite pencil
    for (let p = 0; p < n; p++) {
      if (
        removedMask[p] === 0 &&
        protectedLines[p] === 0 &&
        luma[p]! > coreDarkCutoff &&
        luma[p]! < greyBgCutoff &&
        nearDarkCore[p] === 0
      ) {
        removedMask[p] = 1
      }
    }

    // Also remove pencil strokes that have a few darker graphite pressure spots:
    // inspect connected components of non-line neutral ink; if a component's
    // average luminance is clearly pencil-grey and very few of its pixels reach
    // printed-black darkness, erase the whole stroke cleanly.
    const neutralInk = new Uint8Array(n)
    for (let p = 0; p < n; p++) {
      if (
        colorRemoved[p] === 0 &&
        protectedLines[p] === 0 &&
        luma[p]! < 226
      ) {
        neutralInk[p] = 1
      }
    }
    const { labels, components } = labelConnectedComponents(
      neutralInk,
      luma,
      protectedLines,
      width,
      height,
      coreDarkCutoff,
    )
    const pencilCompRemove = new Uint8Array(components.length + 1)
    const meanPencilThresh = coreDarkCutoff + 20
    const maxCoreFrac = 0.16 + pSens * 0.16 // 0.16 .. 0.32

    for (const c of components) {
      if (c.area < 4) continue
      const meanLuma = c.lumaSum / c.area
      const coreFrac = c.darkCoreCount / c.area
      if (meanLuma >= meanPencilThresh && coreFrac <= maxCoreFrac) {
        pencilCompRemove[c.id] = 1
      }
    }
    for (let p = 0; p < n; p++) {
      const id = labels[p]!
      if (id > 0 && pencilCompRemove[id] === 1) {
        removedMask[p] = 1
      }
    }
  }

  // Pass 3: Optional black-pen handwriting / working-steps removal using
  // connected-component layout & stroke-solidity analysis.
  if (settings.removeBlackHandwriting) {
    const bSens =
      Math.max(0, Math.min(100, settings.blackHandwritingStrength)) / 100
    const darkInk = new Uint8Array(n)
    for (let p = 0; p < n; p++) {
      if (
        removedMask[p] === 0 &&
        protectedLines[p] === 0 &&
        luma[p]! < 185
      ) {
        darkInk[p] = 1
      }
    }

    const { labels, components } = labelConnectedComponents(
      darkInk,
      luma,
      protectedLines,
      width,
      height,
      120,
    )

    // Estimate printed glyph median height H_print from compact row-aligned glyphs
    const minGlyphH = Math.max(5, Math.round(height * 0.004))
    const maxGlyphH = Math.max(24, Math.round(height * 0.036))

    const compactGlyphs: ComponentMeta[] = []
    for (const c of components) {
      const w = c.maxX - c.minX + 1
      const h = c.maxY - c.minY + 1
      if (h >= minGlyphH && h <= maxGlyphH && w >= 2 && w <= maxGlyphH * 2.5) {
        const solidity = c.area / (w * h)
        if (solidity >= 0.14) {
          compactGlyphs.push(c)
        }
      }
    }

    // Build horizontal line occupancy from compact glyphs to identify printed text rows
    const rowBins = new Uint16Array(height)
    for (const g of compactGlyphs) {
      const midY = (g.minY + g.maxY) >> 1
      rowBins[midY] = (rowBins[midY] ?? 0) + 1
    }

    // Smooth row occupancy vertically so a text line forms a coherent band
    const bandRadius = Math.max(4, Math.round(height * 0.006))
    const rowScore = new Uint16Array(height)
    for (let y = 0; y < height; y++) {
      let sum = 0
      const y0 = Math.max(0, y - bandRadius)
      const y1 = Math.min(height - 1, y + bandRadius)
      for (let yy = y0; yy <= y1; yy++) sum += rowBins[yy]!
      rowScore[y] = sum
    }

    // Gather heights of glyphs sitting on strong printed lines (>= 5 sibling glyphs)
    const lineGlyphHeights: number[] = []
    for (const g of compactGlyphs) {
      const midY = (g.minY + g.maxY) >> 1
      if (rowScore[midY]! >= 5) {
        lineGlyphHeights.push(g.maxY - g.minY + 1)
      }
    }
    lineGlyphHeights.sort((a, b) => a - b)
    const hPrint =
      lineGlyphHeights.length >= 4
        ? lineGlyphHeights[lineGlyphHeights.length >> 1]!
        : Math.max(10, Math.round(height * 0.015))

    const removeComp = new Uint8Array(components.length + 1)

    // Thresholds tuned smoothly by blackHandwritingStrength (0..1)
    const oversizeFactorH = 2.6 - bSens * 0.9 // 2.6x .. 1.7x printed height
    const oversizeFactorW = 3.4 - bSens * 1.1 // 3.4x .. 2.3x printed height
    const maxHandwritingSolidity = 0.22 + bSens * 0.14 // 0.22 .. 0.36
    const maxRectAreaFrac = 0.08 // never remove huge diagrams/charts (>8% of page)

    for (const c of components) {
      if (c.area < 10) continue
      const w = c.maxX - c.minX + 1
      const h = c.maxY - c.minY + 1
      const boxArea = w * h
      if (boxArea > n * maxRectAreaFrac) continue

      const solidity = c.area / boxArea
      const aspect = w / Math.max(1, h)
      const midY = (c.minY + c.maxY) >> 1

      // Protect straight thin printed lines/rules or solid filled printed icons
      if ((aspect > 8 && h <= 5) || (aspect < 0.125 && w <= 5)) continue
      if (solidity > 0.65 && Math.max(w, h) < hPrint * 2.5) continue

      const onPrintedTextLine = rowScore[midY]! >= 5 && h <= hPrint * 1.55
      if (onPrintedTextLine) continue

      // Case A: Large loose cursive / handwritten equation / scrawl
      const isLooseOversized =
        (h >= hPrint * oversizeFactorH || w >= hPrint * oversizeFactorW) &&
        solidity <= maxHandwritingSolidity

      // Case B: Medium-large isolated handwritten stroke in open answer whitespace
      const isIsolatedAnswer =
        rowScore[midY]! <= 2 &&
        (h >= hPrint * (1.85 - bSens * 0.5) ||
          w >= hPrint * (2.3 - bSens * 0.6)) &&
        solidity <= maxHandwritingSolidity + 0.06 &&
        !c.touchesProtectedLine

      if (isLooseOversized || isIsolatedAnswer) {
        removeComp[c.id] = 1
      }
    }

    for (let p = 0; p < n; p++) {
      const id = labels[p]!
      if (id > 0 && removeComp[id] === 1) {
        removedMask[p] = 1
      }
    }
  }

  // Pass 4: 1-pixel halo cleanup around auto-removed marks (only cleans light
  // or tinted anti-aliased fringe, strictly preserving dark neutral printed cores
  // and printed text recovered from underneath translucent highlighters)
  const haloMask = new Uint8Array(removedMask)
  for (let y = 1; y < height - 1; y++) {
    const row = y * width
    for (let x = 1; x < width - 1; x++) {
      const p = row + x
      if (removedMask[p] !== 0) continue
      if (desaturateKeep[p] === 1) continue
      // Protect deep neutral printed ink cores
      if (luma[p]! <= 122 && chroma[p]! <= 14) continue
      if (luma[p]! >= 248) continue

      // Check 4-neighbors first, then diagonals
      if (
        removedMask[p - 1] === 1 ||
        removedMask[p + 1] === 1 ||
        removedMask[p - width] === 1 ||
        removedMask[p + width] === 1 ||
        removedMask[p - width - 1] === 1 ||
        removedMask[p - width + 1] === 1 ||
        removedMask[p + width - 1] === 1 ||
        removedMask[p + width + 1] === 1
      ) {
        haloMask[p] = 1
      }
    }
  }

  // Pass 5: Apply manual brush/box overrides (erase = 1, restore = 2)
  const finalRemoved = haloMask
  if (manualEditMask && manualEditMask.length === n) {
    for (let p = 0; p < n; p++) {
      const edit = manualEditMask[p]!
      if (edit === EDIT_MASK_ERASE) {
        finalRemoved[p] = 1
      } else if (edit === EDIT_MASK_RESTORE) {
        finalRemoved[p] = 0
      }
    }
  }

  // Pass 6: Synthesize clean output RGBA and mask inspection overlay
  const cleanedRgba = new Uint8ClampedArray(n * 4)
  const maskOverlayRgba = new Uint8ClampedArray(n * 4)

  const whitenAlpha = settings.whitenPaper
    ? Math.max(0, Math.min(100, settings.paperStrength)) / 100
    : 0
  const enhance = settings.enhancePrint

  let removedPixelCount = 0
  let keptInkPixelCount = 0

  for (let p = 0; p < n; p++) {
    const i = p * 4
    const nr = normalizedRgba[i]!
    const ng = normalizedRgba[i + 1]!
    const nb = normalizedRgba[i + 2]!

    const isRemoved = finalRemoved[p] === 1
    const wasInk = luma[p]! < 228 || chroma[p]! >= 16

    if (isRemoved) {
      if (wasInk) removedPixelCount++
      cleanedRgba[i] = 255
      cleanedRgba[i + 1] = 255
      cleanedRgba[i + 2] = 255
      cleanedRgba[i + 3] = 255

      // Coral-red translucent highlight on removed ink so user can inspect easily
      maskOverlayRgba[i] = clampByte(nr * 0.35 + 255 * 0.65)
      maskOverlayRgba[i + 1] = clampByte(ng * 0.35 + 88 * 0.65)
      maskOverlayRgba[i + 2] = clampByte(nb * 0.35 + 102 * 0.65)
      maskOverlayRgba[i + 3] = 255
    } else {
      if (wasInk) keptInkPixelCount++

      let outR: number
      let outG: number
      let outB: number

      if (whitenAlpha >= 0.999) {
        outR = nr
        outG = ng
        outB = nb
      } else if (whitenAlpha <= 0.001) {
        outR = sourceRgba[i]!
        outG = sourceRgba[i + 1]!
        outB = sourceRgba[i + 2]!
      } else {
        const inv = 1 - whitenAlpha
        outR = sourceRgba[i]! * inv + nr * whitenAlpha
        outG = sourceRgba[i + 1]! * inv + ng * whitenAlpha
        outB = sourceRgba[i + 2]! * inv + nb * whitenAlpha
      }

      // Neutralize highlighter color tint on preserved dark printed text
      if (desaturateKeep[p] === 1) {
        const neutralLum = 0.299 * outR + 0.587 * outG + 0.114 * outB
        // Slightly deepen so highlighted black text matches unhighlighted black text
        const deepLum = Math.max(0, neutralLum * 0.72)
        outR = deepLum
        outG = deepLum
        outB = deepLum
      }

      if (enhance) {
        // Crisp print-ready tone curve: snap near-white paper cleanly to 255,
        // deepen dark printed text smoothly for razor-sharp printing.
        const lum = 0.299 * outR + 0.587 * outG + 0.114 * outB
        const isManualRestored =
          manualEditMask && manualEditMask[p] === EDIT_MASK_RESTORE
        if (lum >= 232 && !isManualRestored) {
          outR = 255
          outG = 255
          outB = 255
        } else if (lum < 155) {
          // Darken printed strokes gently toward rich black while keeping color ratios
          const t = lum / 155
          const targetLum = Math.pow(t, 1.38) * 145
          const factor = lum > 1 ? targetLum / lum : 0
          outR *= factor
          outG *= factor
          outB *= factor
        } else if (lum >= 195 && lum < 232) {
          // Gently push pale paper grain toward white
          const t = (lum - 195) / (232 - 195)
          const boost = t * t
          outR = outR + (255 - outR) * boost * 0.7
          outG = outG + (255 - outG) * boost * 0.7
          outB = outB + (255 - outB) * boost * 0.7
        }
      }

      cleanedRgba[i] = clampByte(outR)
      cleanedRgba[i + 1] = clampByte(outG)
      cleanedRgba[i + 2] = clampByte(outB)
      cleanedRgba[i + 3] = 255

      maskOverlayRgba[i] = nr
      maskOverlayRgba[i + 1] = ng
      maskOverlayRgba[i + 2] = nb
      maskOverlayRgba[i + 3] = 255
    }
  }

  const totalInk = removedPixelCount + keptInkPixelCount
  return {
    cleanedRgba,
    normalizedRgba,
    removedMask: finalRemoved,
    maskOverlayRgba,
    width,
    height,
    stats: {
      removedPixelCount,
      keptInkPixelCount,
      removedInkRatio: totalInk > 0 ? removedPixelCount / totalInk : 0,
    },
  }
}

/**
 * Paint a circular brush stroke (interpolated along segment from (x0,y0) to (x1,y1))
 * onto a manual edit mask (`EDIT_MASK_ERASE` or `EDIT_MASK_RESTORE`).
 */
export function applyBrushStrokeToEditMask(
  mask: Uint8Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  radius: number,
  value: number,
): void {
  const r = Math.max(1, radius)
  const r2 = r * r
  const dist = Math.hypot(x1 - x0, y1 - y0)
  const steps = Math.max(1, Math.ceil(dist / Math.max(1, r * 0.35)))

  for (let s = 0; s <= steps; s++) {
    const t = s / steps
    const cx = x0 + (x1 - x0) * t
    const cy = y0 + (y1 - y0) * t
    const minX = Math.max(0, Math.floor(cx - r))
    const maxX = Math.min(width - 1, Math.ceil(cx + r))
    const minY = Math.max(0, Math.floor(cy - r))
    const maxY = Math.min(height - 1, Math.ceil(cy + r))

    for (let y = minY; y <= maxY; y++) {
      const dy = y - cy
      const dy2 = dy * dy
      const row = y * width
      for (let x = minX; x <= maxX; x++) {
        const dx = x - cx
        if (dx * dx + dy2 <= r2) {
          mask[row + x] = value
        }
      }
    }
  }
}

/**
 * Fill a rectangular region onto a manual edit mask (`EDIT_MASK_ERASE` or
 * `EDIT_MASK_RESTORE`) for rapid box-wiping of working steps or restoring charts.
 */
export function applyBoxToEditMask(
  mask: Uint8Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  value: number,
): void {
  const minX = Math.max(0, Math.min(width - 1, Math.floor(Math.min(x0, x1))))
  const maxX = Math.max(0, Math.min(width - 1, Math.ceil(Math.max(x0, x1))))
  const minY = Math.max(0, Math.min(height - 1, Math.floor(Math.min(y0, y1))))
  const maxY = Math.max(0, Math.min(height - 1, Math.ceil(Math.max(y0, y1))))

  for (let y = minY; y <= maxY; y++) {
    const row = y * width
    for (let x = minX; x <= maxX; x++) {
      mask[row + x] = value
    }
  }
}
