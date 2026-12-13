import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  detectPageQuad,
  orderCorners,
  type ScanPoint,
} from '../src/paper/pageDetect.ts'
import {
  quadPixelSize,
  solveHomography,
  suggestPdfPageSize,
  warpPerspective,
} from '../src/paper/perspectiveWarp.ts'
import { applyDocumentFilter } from '../src/paper/scanFilter.ts'
import { buildPdfFromJpegs } from '../src/paper/pdfExport.ts'

function applyH(h: number[], x: number, y: number): [number, number] {
  const d = h[6]! * x + h[7]! * y + 1
  return [(h[0]! * x + h[1]! * y + h[2]!) / d, (h[3]! * x + h[4]! * y + h[5]!) / d]
}

function paintDeskPhoto(
  width: number,
  height: number,
  corners: [ScanPoint, ScanPoint, ScanPoint, ScanPoint],
  opts: { lighting?: 'day' | 'warm' | 'dim'; clutter?: boolean; desk?: 'wood' | 'pale' } = {},
): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(width * height * 4)
  const lighting = opts.lighting ?? 'day'
  const desk = opts.desk ?? 'wood'
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const grain = Math.sin(x * 0.07 + y * 0.02) * 8 + Math.sin(y * 0.15) * 5
      const n = ((x * 13 + y * 29) ^ (x * 3 + y)) & 15
      let r: number
      let g: number
      let b: number
      if (desk === 'pale') {
        r = 214 + grain * 0.3 + (n % 5)
        g = 210 + grain * 0.25
        b = 202 + grain * 0.2
      } else {
        r = 118 + grain + n
        g = 82 + grain * 0.65 + (n % 6)
        b = 52 + grain * 0.3
      }
      if (lighting === 'warm') {
        r += 22
        g += 6
        b -= 4
      } else if (lighting === 'dim') {
        r *= 0.48
        g *= 0.45
        b *= 0.42
      }
      const nx = (x / width - 0.5) * 2
      const ny = (y / height - 0.5) * 2
      const vig = 1 - 0.22 * (nx * nx + ny * ny)
      const i = (y * width + x) * 4
      rgba[i] = byte(r * vig)
      rgba[i + 1] = byte(g * vig)
      rgba[i + 2] = byte(b * vig)
      rgba[i + 3] = 255
    }
  }

  const unit = [
    { x: 0, y: 0 },
    { x: 1, y: 0 },
    { x: 1, y: 1 },
    { x: 0, y: 1 },
  ]
  const toImage = solveHomography(unit, corners)
  const toPage = solveHomography(corners, unit)

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [u, v] = applyH(toPage, x, y)
      if (u < -0.01 || u > 1.01 || v < -0.01 || v > 1.01) {
        // soft shadow just outside the sheet
        if (u > -0.03 && u < 1.04 && v > -0.035 && v < 1.05) {
          const i = (y * width + x) * 4
          rgba[i] = byte(rgba[i]! * 0.62)
          rgba[i + 1] = byte(rgba[i + 1]! * 0.62)
          rgba[i + 2] = byte(rgba[i + 2]! * 0.62)
        }
        continue
      }
      let shade = 1
      if (lighting === 'day') shade = 0.9 + 0.12 * (1 - v * 0.45)
      if (lighting === 'warm') shade = 0.86 + 0.16 * u
      if (lighting === 'dim') shade = 0.55 + 0.38 * (1 - v)
      const margin = u > 0.08 && u < 0.92 && v > 0.07 && v < 0.95
      const line = (v * 36) % 1
      let pr = 246
      let pg = 243
      let pb = 236
      if (margin && v > 0.06 && v < 0.12 && u < 0.72) {
        pr = pg = pb = 24
      } else if (margin && line > 0.78 && line < 0.86 && Math.floor(v * 36) % 5 !== 0) {
        pr = pg = pb = 36
      } else if (margin && v > 0.22 && v < 0.25 && u > 0.14 && u < 0.68) {
        pr = 36
        pg = 78
        pb = 190
      }
      // Red marker exactly at the page center so the warp can be checked.
      if (Math.abs(u - 0.5) < 0.015 && Math.abs(v - 0.5) < 0.015) {
        pr = 220
        pg = 30
        pb = 40
      }
      const i = (y * width + x) * 4
      rgba[i] = byte(pr * shade)
      rgba[i + 1] = byte(pg * shade)
      rgba[i + 2] = byte(pb * shade)
      rgba[i + 3] = 255
    }
  }

  if (opts.clutter !== false && desk === 'wood') {
    fillCircle(rgba, width, height, Math.round(width * 0.1), Math.round(height * 0.82), Math.round(width * 0.045), [36, 96, 150])
    fillRect(rgba, width, height, Math.round(width * 0.74), Math.round(height * 0.08), Math.round(width * 0.16), Math.round(height * 0.02), [28, 28, 32])
    fillRect(rgba, width, height, Math.round(width * 0.78), Math.round(height * 0.72), Math.round(width * 0.1), Math.round(height * 0.12), [240, 214, 70])
  }

  // Touch the homography so unused-import lint stays quiet if paint changes.
  void toImage
  return rgba
}

function byte(v: number): number {
  return v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v)
}

function fillRect(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  rw: number,
  rh: number,
  col: [number, number, number],
): void {
  for (let y = y0; y < y0 + rh; y++) {
    if (y < 0 || y >= h) continue
    for (let x = x0; x < x0 + rw; x++) {
      if (x < 0 || x >= w) continue
      const i = (y * w + x) * 4
      rgba[i] = col[0]
      rgba[i + 1] = col[1]
      rgba[i + 2] = col[2]
      rgba[i + 3] = 255
    }
  }
}

function fillCircle(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rad: number,
  col: [number, number, number],
): void {
  for (let y = cy - rad; y <= cy + rad; y++) {
    if (y < 0 || y >= h) continue
    for (let x = cx - rad; x <= cx + rad; x++) {
      if (x < 0 || x >= w) continue
      if ((x - cx) ** 2 + (y - cy) ** 2 > rad * rad) continue
      const i = (y * w + x) * 4
      rgba[i] = col[0]
      rgba[i + 1] = col[1]
      rgba[i + 2] = col[2]
      rgba[i + 3] = 255
    }
  }
}

function meanCornerError(
  found: readonly ScanPoint[],
  truth: readonly ScanPoint[],
): number {
  const a = orderCorners(found)
  const b = orderCorners(truth)
  let acc = 0
  for (let i = 0; i < 4; i++) {
    acc += Math.hypot(a[i]!.x - b[i]!.x, a[i]!.y - b[i]!.y)
  }
  return acc / 4
}

const scenes: Array<{
  name: string
  w: number
  h: number
  corners: [ScanPoint, ScanPoint, ScanPoint, ScanPoint]
  lighting?: 'day' | 'warm' | 'dim'
  desk?: 'wood' | 'pale'
  tolerance: number
}> = [
  {
    name: 'angled daylight desk',
    w: 960,
    h: 720,
    corners: [
      { x: 210, y: 120 },
      { x: 780, y: 168 },
      { x: 740, y: 640 },
      { x: 170, y: 590 },
    ],
    tolerance: 0.035,
  },
  {
    name: 'steep warm light',
    w: 1000,
    h: 640,
    corners: [
      { x: 300, y: 70 },
      { x: 860, y: 130 },
      { x: 760, y: 580 },
      { x: 140, y: 470 },
    ],
    lighting: 'warm',
    tolerance: 0.045,
  },
  {
    name: 'dim cluttered portrait',
    w: 720,
    h: 960,
    corners: [
      { x: 130, y: 180 },
      { x: 600, y: 150 },
      { x: 640, y: 820 },
      { x: 100, y: 780 },
    ],
    lighting: 'dim',
    tolerance: 0.045,
  },
  {
    name: 'pale desk with a shadow edge',
    w: 880,
    h: 660,
    corners: [
      { x: 160, y: 90 },
      { x: 720, y: 130 },
      { x: 690, y: 570 },
      { x: 140, y: 530 },
    ],
    desk: 'pale',
    tolerance: 0.05,
  },
]

describe('page corner detection', () => {
  for (const scene of scenes) {
    it(`finds the sheet on ${scene.name}`, () => {
      const rgba = paintDeskPhoto(scene.w, scene.h, scene.corners, {
        lighting: scene.lighting,
        desk: scene.desk,
        clutter: scene.desk !== 'pale',
      })
      const found = detectPageQuad(rgba, scene.w, scene.h)
      assert.ok(found.corners, `${scene.name}: no corners (confidence ${found.confidence.toFixed(2)})`)
      const err = meanCornerError(found.corners!, scene.corners)
      const limit = scene.tolerance * Math.max(scene.w, scene.h)
      assert.ok(
        err <= limit,
        `${scene.name}: mean corner error ${err.toFixed(1)}px exceeds ${limit.toFixed(1)}px (confidence ${found.confidence.toFixed(2)}, coverage ${found.coverage.toFixed(2)})`,
      )
      assert.ok(found.confidence >= 0.45, `${scene.name}: confidence ${found.confidence}`)
      assert.equal(found.fillsFrame, false)
    })
  }

  it('does not invent a page on an empty wooden desk', () => {
    const rgba = paintDeskPhoto(
      640,
      480,
      [
        { x: -200, y: -200 },
        { x: -100, y: -200 },
        { x: -100, y: -100 },
        { x: -200, y: -100 },
      ],
      { clutter: false },
    )
    const found = detectPageQuad(rgba, 640, 480)
    assert.ok(
      found.corners === null || found.confidence < 0.45,
      `empty desk should not look like a page (confidence ${found.confidence})`,
    )
  })

  it('treats a full-bleed sheet as the whole frame', () => {
    const w = 600
    const h = 800
    const rgba = new Uint8ClampedArray(w * h * 4)
    for (let i = 0; i < w * h; i++) {
      const o = i * 4
      rgba[o] = 242
      rgba[o + 1] = 240
      rgba[o + 2] = 234
      rgba[o + 3] = 255
    }
    const found = detectPageQuad(rgba, w, h)
    assert.ok(found.confidence < 0.55 || found.fillsFrame || found.corners === null)
  })
})

describe('perspective warp', () => {
  it('lays the page flat and keeps the center marker', () => {
    const w = 960
    const h = 720
    const corners: [ScanPoint, ScanPoint, ScanPoint, ScanPoint] = [
      { x: 210, y: 120 },
      { x: 780, y: 168 },
      { x: 740, y: 640 },
      { x: 170, y: 590 },
    ]
    const rgba = paintDeskPhoto(w, h, corners, { clutter: true })
    const detected = detectPageQuad(rgba, w, h)
    assert.ok(detected.corners)
    const warped = warpPerspective(rgba, w, h, detected.corners!, 1400)
    assert.ok(warped.width < w || warped.height < h)
    const measured = quadPixelSize(detected.corners!)
    const portrait = measured.height >= measured.width
    assert.equal(warped.height >= warped.width, portrait)

    const cx = (warped.width / 2) | 0
    const cy = (warped.height / 2) | 0
    const o = (cy * warped.width + cx) * 4
    assert.ok(warped.rgba[o]! > 150, 'center marker should stay reddish')
    assert.ok(warped.rgba[o + 2]! < 120)

    // Corners of the flattened page are paper, not the wooden desk.
    for (const [x, y] of [
      [4, 4],
      [warped.width - 5, 4],
      [4, warped.height - 5],
      [warped.width - 5, warped.height - 5],
    ] as const) {
      const i = (y * warped.width + x) * 4
      assert.ok(
        warped.rgba[i]! > 180 && warped.rgba[i + 2]! > 160,
        `corner ${x},${y} is not paper (${warped.rgba[i]},${warped.rgba[i + 1]},${warped.rgba[i + 2]})`,
      )
    }

    assert.equal(suggestPdfPageSize(warped.width, warped.height), warped.suggestedPageSize)
  })

  it('builds a portrait PDF page from the cropped sheet, not the landscape photo', () => {
    const w = 1000
    const h = 640
    // A portrait sheet photographed sideways in a landscape frame.
    const corners: [ScanPoint, ScanPoint, ScanPoint, ScanPoint] = [
      { x: 360, y: 48 },
      { x: 690, y: 86 },
      { x: 760, y: 590 },
      { x: 280, y: 548 },
    ]
    assert.ok(w > h, 'the source photo itself is landscape')
    const rgba = paintDeskPhoto(w, h, corners, { lighting: 'warm', clutter: true })
    const detected = detectPageQuad(rgba, w, h)
    assert.ok(detected.corners)
    const err = meanCornerError(detected.corners!, corners)
    assert.ok(err < 0.05 * w, `corner error ${err}`)
    const warped = warpPerspective(rgba, w, h, detected.corners!, 1600)
    assert.ok(warped.height > warped.width, 'extracted sheet should be portrait')
    assert.notEqual(warped.width, w)
    assert.notEqual(warped.height, h)

    const payload = 2400
    const header = [
      0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01,
      0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xff, 0xda, 0x00, 0x08,
      0x01, 0x01, 0x00, 0x00, 0x3f, 0x00,
    ]
    const jpegBytes = new Uint8Array(header.length + payload + 2)
    jpegBytes.set(header, 0)
    for (let i = 0; i < payload; i++) jpegBytes[header.length + i] = (i % 200) + 1
    jpegBytes[jpegBytes.length - 2] = 0xff
    jpegBytes[jpegBytes.length - 1] = 0xd9

    const pdf = buildPdfFromJpegs(
      [
        {
          jpegBytes,
          width: warped.width,
          height: warped.height,
        },
      ],
      {
        title: 'Scanned page',
        pageSize: warped.suggestedPageSize === 'fit' ? 'a4' : warped.suggestedPageSize,
        orientation: 'auto',
        margin: 'none',
        pagesPerSheet: 1,
      },
    )
    const text = Buffer.from(pdf).toString('latin1')
    assert.match(text, new RegExp(`/Width ${warped.width}`))
    assert.match(text, new RegExp(`/Height ${warped.height}`))
    const box = text.match(/\/MediaBox \[([^\]]+)\]/)
    assert.ok(box)
    const parts = box[1]!.trim().split(/\s+/).map(Number)
    const pageW = parts[2]!
    const pageH = parts[3]!
    assert.ok(pageH > pageW, `PDF page should be portrait, got ${pageW}x${pageH}`)
    assert.ok(!text.includes(`/Width ${w}`))
  })
})

describe('document filter', () => {
  it('turns a gray stroke into black and the paper into white', () => {
    const w = 80
    const h = 80
    const rgba = new Uint8ClampedArray(w * h * 4)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const o = (y * w + x) * 4
        const ink = x > 30 && x < 36
        const shade = 200 - y * 0.4
        rgba[o] = ink ? 70 : shade
        rgba[o + 1] = ink ? 70 : shade
        rgba[o + 2] = ink ? 80 : shade
        rgba[o + 3] = 255
      }
    }
    const bw = applyDocumentFilter(rgba, w, h, 'bw')
    const paper = bw[(10 * w + 10) * 4]!
    const ink = bw[(10 * w + 33) * 4]!
    assert.ok(paper > 200, `paper ${paper}`)
    assert.ok(ink < 80, `ink ${ink}`)
    const enhanced = applyDocumentFilter(rgba, w, h, 'enhance')
    assert.ok(enhanced[(10 * w + 10) * 4]! > rgba[(10 * w + 10) * 4]!)
  })
})
