/**
 * Client-side document quad detector.
 *
 * Runs entirely in JS on a downscaled copy of the photo (no OpenCV). Two
 * cues are scored and the stronger one wins:
 *   1. The largest low-saturation bright region (the sheet), simplified to a
 *      quadrilateral via its convex hull.
 *   2. The outermost strong edges along the two dominant gradient directions,
 *      for pages that sit on a similarly light surface.
 * Corners are returned in source pixels, ordered top-left, top-right,
 * bottom-right, bottom-left. Low confidence means the caller should let the
 * user drag the handles or keep the full photo.
 */

export interface ScanPoint {
  x: number
  y: number
}

export interface PageDetection {
  /** TL, TR, BR, BL. Null when nothing page-like was found. */
  corners: [ScanPoint, ScanPoint, ScanPoint, ScanPoint] | null
  /** 0..1. Below ~0.5 the outline is a weak guess. */
  confidence: number
  /** Quad area divided by the image area. */
  coverage: number
  /** The guess is essentially the whole frame (already a flat scan). */
  fillsFrame: boolean
}

const DETECT_EDGE = 420

export function fullFrameCorners(
  width: number,
  height: number,
): [ScanPoint, ScanPoint, ScanPoint, ScanPoint] {
  const w = Math.max(1, width - 1)
  const h = Math.max(1, height - 1)
  return [
    { x: 0, y: 0 },
    { x: w, y: 0 },
    { x: w, y: h },
    { x: 0, y: h },
  ]
}

/** File uploads of an already-flat scan should skip the crop review. */
export function shouldOfferCropReview(detection: PageDetection): boolean {
  if (!detection.corners) return false
  if (detection.fillsFrame) return false
  if (detection.confidence < 0.5) return false
  if (detection.coverage > 0.9 || detection.coverage < 0.08) return false
  return true
}

export function detectPageQuad(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): PageDetection {
  if (width < 8 || height < 8 || rgba.length < width * height * 4) {
    return { corners: null, confidence: 0, coverage: 0, fillsFrame: false }
  }

  const small = downscale(rgba, width, height)
  const blurred = boxBlur(small.gray, small.dw, small.dh, 1)
  const illum = boxBlur(
    blurred,
    small.dw,
    small.dh,
    Math.max(6, Math.round(Math.min(small.dw, small.dh) / 9)),
  )
  let meanIllum = 0
  for (let i = 0; i < illum.length; i++) meanIllum += illum[i]!
  meanIllum /= illum.length || 1

  const score = new Float32Array(small.dw * small.dh)
  for (let i = 0; i < score.length; i++) {
    const corrected = (blurred[i]! * meanIllum) / (illum[i]! + 10)
    const sat = small.sat[i]!
    // Paper is bright and nearly neutral. Wood, pens, and sticky notes are not.
    const neutral = sat < 0.42 ? 1 : sat < 0.55 ? (0.55 - sat) / 0.13 : 0
    score[i] = corrected * neutral
  }

  const mag = sobelMag(blurred, small.dw, small.dh)
  const maskCandidate = quadFromPaperMask(score, small.sat, small.dw, small.dh, mag)
  const edgeCandidate = quadFromOuterEdges(blurred, mag, small.dw, small.dh, score)

  const best =
    !maskCandidate
      ? edgeCandidate
      : !edgeCandidate
        ? maskCandidate
        : edgeCandidate.confidence > maskCandidate.confidence + 0.04
          ? edgeCandidate
          : maskCandidate

  if (!best || best.confidence < 0.22 || !best.corners) {
    return {
      corners: null,
      confidence: best?.confidence ?? 0,
      coverage: best?.coverage ?? 0,
      fillsFrame: false,
    }
  }

  const corners = best.corners.map((p) => ({
    x: clamp(p.x * small.mapX, -width * 0.04, width * 1.04),
    y: clamp(p.y * small.mapY, -height * 0.04, height * 1.04),
  })) as [ScanPoint, ScanPoint, ScanPoint, ScanPoint]

  const ordered = orderCorners(corners)
  const coverage = quadCoverage(ordered, width, height)
  const fillsFrame = coverage > 0.9 || cornersTouchFrame(ordered, width, height)
  let confidence = best.confidence
  if (fillsFrame) confidence = Math.min(confidence, 0.46)

  return { corners: ordered, confidence, coverage, fillsFrame }
}

interface SmallImage {
  gray: Float32Array
  sat: Float32Array
  dw: number
  dh: number
  mapX: number
  mapY: number
}

function downscale(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): SmallImage {
  const scale = Math.min(1, DETECT_EDGE / Math.max(width, height))
  const dw = Math.max(2, Math.round(width * scale))
  const dh = Math.max(2, Math.round(height * scale))
  const gray = new Float32Array(dw * dh)
  const sat = new Float32Array(dw * dh)

  for (let y = 0; y < dh; y++) {
    const y0 = Math.floor((y * height) / dh)
    const y1 = Math.max(y0 + 1, Math.floor(((y + 1) * height) / dh))
    const yStep = Math.max(1, Math.floor((y1 - y0) / 3))
    for (let x = 0; x < dw; x++) {
      const x0 = Math.floor((x * width) / dw)
      const x1 = Math.max(x0 + 1, Math.floor(((x + 1) * width) / dw))
      const xStep = Math.max(1, Math.floor((x1 - x0) / 3))
      let acc = 0
      let accS = 0
      let n = 0
      for (let yy = y0; yy < y1; yy += yStep) {
        const row = yy * width
        for (let xx = x0; xx < x1; xx += xStep) {
          const i = (row + xx) * 4
          const r = rgba[i] ?? 0
          const g = rgba[i + 1] ?? 0
          const b = rgba[i + 2] ?? 0
          const maxC = r > g ? (r > b ? r : b) : g > b ? g : b
          const minC = r < g ? (r < b ? r : b) : g < b ? g : b
          acc += 0.299 * r + 0.587 * g + 0.114 * b
          accS += maxC <= 0 ? 0 : (maxC - minC) / maxC
          n++
        }
      }
      const o = y * dw + x
      gray[o] = n > 0 ? acc / n : 0
      sat[o] = n > 0 ? accS / n : 0
    }
  }

  return { gray, sat, dw, dh, mapX: width / dw, mapY: height / dh }
}

interface QuadCandidate {
  corners: [ScanPoint, ScanPoint, ScanPoint, ScanPoint]
  confidence: number
  coverage: number
}

function quadFromPaperMask(
  score: Float32Array,
  sat: Float32Array,
  w: number,
  h: number,
  mag: Float32Array,
): QuadCandidate | null {
  const threshold = otsu(score)
  const mask = new Uint8Array(w * h)
  let count = 0
  for (let i = 0; i < mask.length; i++) {
    if (score[i]! >= threshold && sat[i]! < 0.58) {
      mask[i] = 1
      count++
    }
  }
  if (count < w * h * 0.04 || count > w * h * 0.97) return null

  const closed = morphClose(mask, w, h, Math.max(2, Math.round(Math.min(w, h) / 110)))
  const component = largestComponent(closed, w, h)
  if (!component || component.area < w * h * 0.05) return null

  const boundary = boundaryPoints(component.mask, w, h)
  if (boundary.length < 12) return null
  const hull = convexHull(boundary)
  const simplified = simplifyLoop(hull, Math.max(1.2, Math.min(w, h) * 0.012), 18)
  const quad = maxAreaQuad(simplified.length >= 4 ? simplified : hull)
  if (!quad) return null
  const refined = refineQuad(quad, component.mask, w, h, mag)
  return evaluateQuad(refined, w, h, mag, component.mask)
}

function quadFromOuterEdges(
  gray: Float32Array,
  mag: Float32Array,
  w: number,
  h: number,
  score: Float32Array,
): QuadCandidate | null {
  const magThresh = percentile(mag, 0.9)
  if (magThresh < 8) return null

  const bins = 36
  const hist = new Float64Array(bins)
  let edgeCount = 0
  const angles = new Float32Array(mag.length)
  angles.fill(-1)
  for (let i = 0; i < mag.length; i++) {
    if (mag[i]! < magThresh) continue
    const x = i % w
    const y = (i / w) | 0
    if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) continue
    const gx =
      -gray[i - w - 1]! +
      gray[i - w + 1]! -
      2 * gray[i - 1]! +
      2 * gray[i + 1]! -
      gray[i + w - 1]! +
      gray[i + w + 1]!
    const gy =
      -gray[i - w - 1]! -
      2 * gray[i - w]! -
      gray[i - w + 1]! +
      gray[i + w - 1]! +
      2 * gray[i + w]! +
      gray[i + w + 1]!
    let ang = Math.atan2(gy, gx)
    if (ang < 0) ang += Math.PI
    angles[i] = ang
    hist[Math.min(bins - 1, (ang / Math.PI) * bins) | 0] += mag[i]!
    edgeCount++
  }
  if (edgeCount < 40) return null

  const smooth = new Float64Array(bins)
  for (let i = 0; i < bins; i++) {
    smooth[i] =
      hist[(i + bins - 1) % bins]! * 0.25 +
      hist[i]! * 0.5 +
      hist[(i + 1) % bins]! * 0.25
  }
  let first = 0
  for (let i = 1; i < bins; i++) if (smooth[i]! > smooth[first]!) first = i
  let second = -1
  for (let i = 0; i < bins; i++) {
    const sep = angleSep((i / bins) * Math.PI, (first / bins) * Math.PI)
    if (sep < 0.55 || sep > Math.PI / 2 + 0.2) continue
    if (second < 0 || smooth[i]! > smooth[second]!) second = i
  }
  if (second < 0) return null

  const n1 = (first + 0.5) / bins * Math.PI
  const n2 = (second + 0.5) / bins * Math.PI
  const line1 = outerLines(angles, mag, magThresh, w, h, n1)
  const line2 = outerLines(angles, mag, magThresh, w, h, n2)
  if (!line1 || !line2) return null

  const pts: ScanPoint[] = []
  for (const p1 of [line1.lo, line1.hi]) {
    for (const p2 of [line2.lo, line2.hi]) {
      const hit = intersectLines(line1.nx, line1.ny, p1, line2.nx, line2.ny, p2)
      if (!hit) return null
      pts.push(hit)
    }
  }
  if (pts.length !== 4) return null

  const margin = Math.max(w, h) * 0.12
  for (const p of pts) {
    if (p.x < -margin || p.y < -margin || p.x > w + margin || p.y > h + margin) {
      return null
    }
  }

  const paperMask = new Uint8Array(w * h)
  const t = otsu(score)
  for (let i = 0; i < score.length; i++) {
    paperMask[i] = score[i]! >= t ? 1 : 0
  }
  return evaluateQuad(orderCorners(pts as [ScanPoint, ScanPoint, ScanPoint, ScanPoint]), w, h, mag, paperMask)
}

function outerLines(
  angles: Float32Array,
  mag: Float32Array,
  magThresh: number,
  w: number,
  h: number,
  normal: number,
): { nx: number; ny: number; lo: number; hi: number } | null {
  const nx = Math.cos(normal)
  const ny = Math.sin(normal)
  const proj: number[] = []
  for (let i = 0; i < mag.length; i++) {
    if (mag[i]! < magThresh || angles[i]! < 0) continue
    if (angleSep(angles[i]!, normal) > 0.42) continue
    const x = i % w
    const y = (i / w) | 0
    proj.push(x * nx + y * ny)
  }
  if (proj.length < 24) return null
  proj.sort((a, b) => a - b)
  const lo = proj[Math.max(0, Math.floor(proj.length * 0.04))]!
  const hi = proj[Math.min(proj.length - 1, Math.floor(proj.length * 0.96))]!
  if (hi - lo < Math.min(w, h) * 0.18) return null
  return { nx, ny, lo, hi }
}

function evaluateQuad(
  corners: [ScanPoint, ScanPoint, ScanPoint, ScanPoint],
  w: number,
  h: number,
  mag: Float32Array,
  paperMask: Uint8Array,
): QuadCandidate | null {
  if (!isConvex(corners)) return null
  const area = polyArea(corners)
  const coverage = area / (w * h)
  if (coverage < 0.05 || coverage > 0.985) return null

  const minEdge = Math.min(
    dist(corners[0], corners[1]),
    dist(corners[1], corners[2]),
    dist(corners[2], corners[3]),
    dist(corners[3], corners[0]),
  )
  if (minEdge < Math.min(w, h) * 0.12) return null

  let angleScore = 0
  for (let i = 0; i < 4; i++) {
    const deg = interiorAngle(
      corners[(i + 3) % 4]!,
      corners[i]!,
      corners[(i + 1) % 4]!,
    )
    if (deg < 35 || deg > 155) return null
    angleScore += deg >= 55 && deg <= 125 ? 1 : deg < 55 ? (deg - 35) / 20 : (155 - deg) / 30
  }
  angleScore /= 4

  const magCut = Math.max(18, percentile(mag, 0.86) * 0.45)
  let support = 0
  let samples = 0
  for (let e = 0; e < 4; e++) {
    const a = corners[e]!
    const b = corners[(e + 1) % 4]!
    const len = dist(a, b) || 1
    const px = -(b.y - a.y) / len
    const py = (b.x - a.x) / len
    for (let s = 0; s <= 18; s++) {
      const t = s / 18
      const x = a.x + (b.x - a.x) * t
      const y = a.y + (b.y - a.y) * t
      let best = 0
      for (let d = -7; d <= 7; d++) {
        const sx = Math.round(x + px * d)
        const sy = Math.round(y + py * d)
        if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue
        const m = mag[sy * w + sx]!
        if (m > best) best = m
      }
      samples++
      if (best >= magCut) support++
    }
  }
  const edgeScore = samples > 0 ? support / samples : 0

  let paperHits = 0
  let paperSamples = 0
  for (let gy = 1; gy <= 7; gy++) {
    for (let gx = 1; gx <= 7; gx++) {
      const u = gx / 8
      const v = gy / 8
      const p = bilinearPoint(corners, u, v)
      const x = Math.round(p.x)
      const y = Math.round(p.y)
      if (x < 0 || y < 0 || x >= w || y >= h) continue
      paperSamples++
      if (paperMask[y * w + x]) paperHits++
    }
  }
  const maskScore = paperSamples > 0 ? paperHits / paperSamples : 0

  let confidence = 0.08 + edgeScore * 0.46 + maskScore * 0.28 + angleScore * 0.18
  if (coverage < 0.1) confidence *= 0.55
  if (maskScore < 0.45) confidence *= 0.62
  if (edgeScore < 0.35) confidence *= 0.7
  confidence = clamp(confidence, 0, 1)

  return { corners, confidence, coverage }
}

function refineQuad(
  corners: ScanPoint[],
  mask: Uint8Array,
  w: number,
  h: number,
  mag: Float32Array,
): [ScanPoint, ScanPoint, ScanPoint, ScanPoint] {
  const ordered = orderCorners(corners as [ScanPoint, ScanPoint, ScanPoint, ScanPoint])
  const boundary = boundaryPoints(mask, w, h)
  const lines: Array<{ a: number; b: number; c: number } | null> = []
  for (let e = 0; e < 4; e++) {
    const a = ordered[e]!
    const b = ordered[(e + 1) % 4]!
    const assigned: ScanPoint[] = []
    const band = Math.max(4, Math.round(Math.min(w, h) * 0.025))
    for (const p of boundary) {
      if (distToSegment(p, a, b) <= band) assigned.push(p)
    }
    lines.push(assigned.length >= 10 ? fitLine(assigned, a, b) : lineThrough(a, b))
  }

  const next: ScanPoint[] = []
  let ok = true
  for (let i = 0; i < 4; i++) {
    const l0 = lines[(i + 3) % 4]
    const l1 = lines[i]
    if (!l0 || !l1) {
      ok = false
      break
    }
    const hit = intersectAbc(l0, l1)
    if (!hit) {
      ok = false
      break
    }
    const orig = ordered[i]!
    if (Math.hypot(hit.x - orig.x, hit.y - orig.y) > Math.max(w, h) * 0.12) {
      ok = false
      break
    }
    next.push(hit)
  }
  if (!ok || next.length !== 4) return ordered
  const refined = orderCorners(next as [ScanPoint, ScanPoint, ScanPoint, ScanPoint])
  if (!isConvex(refined)) return ordered
  // Keep the refinement only when it still sits on strong edges.
  const before = edgeEnergy(ordered, mag, w, h)
  const after = edgeEnergy(refined, mag, w, h)
  return after + 1 >= before * 0.92 ? refined : ordered
}

function edgeEnergy(
  corners: readonly ScanPoint[],
  mag: Float32Array,
  w: number,
  h: number,
): number {
  let acc = 0
  for (let e = 0; e < 4; e++) {
    const a = corners[e]!
    const b = corners[(e + 1) % 4]!
    for (let s = 0; s <= 12; s++) {
      const t = s / 12
      const x = Math.round(a.x + (b.x - a.x) * t)
      const y = Math.round(a.y + (b.y - a.y) * t)
      if (x < 0 || y < 0 || x >= w || y >= h) continue
      acc += mag[y * w + x] ?? 0
    }
  }
  return acc
}

export function orderCorners(
  pts: readonly ScanPoint[],
): [ScanPoint, ScanPoint, ScanPoint, ScanPoint] {
  const sum = pts.map((p) => ({ p, s: p.x + p.y, d: p.x - p.y }))
  const tl = sum.reduce((a, b) => (a.s <= b.s ? a : b)).p
  const br = sum.reduce((a, b) => (a.s >= b.s ? a : b)).p
  const tr = sum.reduce((a, b) => (a.d >= b.d ? a : b)).p
  const bl = sum.reduce((a, b) => (a.d <= b.d ? a : b)).p
  return [tl, tr, br, bl]
}

function quadCoverage(corners: readonly ScanPoint[], w: number, h: number): number {
  return polyArea(corners) / (w * h)
}

function cornersTouchFrame(
  corners: readonly ScanPoint[],
  w: number,
  h: number,
): boolean {
  const frame = fullFrameCorners(w, h)
  let near = 0
  for (let i = 0; i < 4; i++) {
    if (Math.hypot(corners[i]!.x - frame[i]!.x, corners[i]!.y - frame[i]!.y) < Math.max(w, h) * 0.035) {
      near++
    }
  }
  return near >= 3
}

function largestComponent(
  mask: Uint8Array,
  w: number,
  h: number,
): { mask: Uint8Array; area: number } | null {
  const parent = new Int32Array(mask.length)
  for (let i = 0; i < parent.length; i++) parent[i] = i
  const rank = new Uint8Array(mask.length)

  const find = (a: number): number => {
    let p = a
    while (parent[p] !== p) p = parent[p]!
    while (parent[a] !== p) {
      const n = parent[a]!
      parent[a] = p
      a = n
    }
    return p
  }
  const union = (a: number, b: number) => {
    let pa = find(a)
    let pb = find(b)
    if (pa === pb) return
    if (rank[pa]! < rank[pb]!) {
      const tmp = pa
      pa = pb
      pb = tmp
    }
    parent[pb] = pa
    if (rank[pa] === rank[pb]) rank[pa] = (rank[pa] ?? 0) + 1
  }

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x
      if (!mask[i]) continue
      if (x + 1 < w && mask[i + 1]) union(i, i + 1)
      if (y + 1 < h && mask[i + w]) union(i, i + w)
    }
  }

  const area = new Map<number, number>()
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue
    const r = find(i)
    area.set(r, (area.get(r) ?? 0) + 1)
  }
  let bestRoot = -1
  let bestArea = 0
  for (const [root, n] of area) {
    if (n > bestArea) {
      bestArea = n
      bestRoot = root
    }
  }
  if (bestRoot < 0) return null
  const out = new Uint8Array(mask.length)
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] && find(i) === bestRoot) out[i] = 1
  }
  return { mask: out, area: bestArea }
}

function boundaryPoints(mask: Uint8Array, w: number, h: number): ScanPoint[] {
  const pts: ScanPoint[] = []
  let count = 0
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x
      if (!mask[i]) continue
      const edge =
        x === 0 ||
        y === 0 ||
        x === w - 1 ||
        y === h - 1 ||
        !mask[i - 1] ||
        !mask[i + 1] ||
        !mask[i - w] ||
        !mask[i + w]
      if (edge) count++
    }
  }
  const stride = Math.max(1, Math.floor(count / 2500))
  let seen = 0
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x
      if (!mask[i]) continue
      const edge =
        x === 0 ||
        y === 0 ||
        x === w - 1 ||
        y === h - 1 ||
        !mask[i - 1] ||
        !mask[i + 1] ||
        !mask[i - w] ||
        !mask[i + w]
      if (!edge) continue
      if (seen++ % stride === 0) pts.push({ x, y })
    }
  }
  return pts
}

function convexHull(points: ScanPoint[]): ScanPoint[] {
  if (points.length < 4) return points.slice()
  const pts = points
    .slice()
    .sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x))
  const unique: ScanPoint[] = []
  for (const p of pts) {
    const prev = unique[unique.length - 1]
    if (prev && prev.x === p.x && prev.y === p.y) continue
    unique.push(p)
  }
  if (unique.length < 4) return unique
  const cross = (o: ScanPoint, a: ScanPoint, b: ScanPoint) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
  const lower: ScanPoint[] = []
  for (const p of unique) {
    while (
      lower.length >= 2 &&
      cross(lower[lower.length - 2]!, lower[lower.length - 1]!, p) <= 0
    ) {
      lower.pop()
    }
    lower.push(p)
  }
  const upper: ScanPoint[] = []
  for (let i = unique.length - 1; i >= 0; i--) {
    const p = unique[i]!
    while (
      upper.length >= 2 &&
      cross(upper[upper.length - 2]!, upper[upper.length - 1]!, p) <= 0
    ) {
      upper.pop()
    }
    upper.push(p)
  }
  lower.pop()
  upper.pop()
  return lower.concat(upper)
}

function simplifyLoop(points: ScanPoint[], eps: number, maxPoints: number): ScanPoint[] {
  if (points.length <= 4) return points.slice()
  let current = points.slice()
  let tol = eps
  for (let attempt = 0; attempt < 8 && current.length > maxPoints; attempt++) {
    const ring = current.concat(current[0]!)
    const simplified = douglasPeucker(ring, tol)
    if (
      simplified.length > 1 &&
      simplified[0]!.x === simplified[simplified.length - 1]!.x &&
      simplified[0]!.y === simplified[simplified.length - 1]!.y
    ) {
      simplified.pop()
    }
    current = simplified.length >= 4 ? simplified : current
    tol *= 1.6
  }
  return current
}

function douglasPeucker(points: ScanPoint[], eps: number): ScanPoint[] {
  if (points.length < 3) return points.slice()
  const keep = new Uint8Array(points.length)
  keep[0] = 1
  keep[points.length - 1] = 1
  const stack: Array<[number, number]> = [[0, points.length - 1]]
  while (stack.length) {
    const [s, e] = stack.pop()!
    let maxD = 0
    let idx = -1
    for (let i = s + 1; i < e; i++) {
      const d = distToSegment(points[i]!, points[s]!, points[e]!)
      if (d > maxD) {
        maxD = d
        idx = i
      }
    }
    if (idx >= 0 && maxD > eps) {
      keep[idx] = 1
      stack.push([s, idx], [idx, e])
    }
  }
  const out: ScanPoint[] = []
  for (let i = 0; i < points.length; i++) if (keep[i]) out.push(points[i]!)
  return out
}

function maxAreaQuad(hull: ScanPoint[]): ScanPoint[] | null {
  const n = hull.length
  if (n < 4) return null
  if (n === 4) return hull.slice()
  let bestA = 0
  let best: ScanPoint[] | null = null
  const limit = Math.min(n, 16)
  const step = n > limit ? n / limit : 1
  const idx: number[] = []
  for (let i = 0; i < n; i += step) idx.push(Math.min(n - 1, Math.round(i)))
  const m = idx.length
  for (let a = 0; a < m - 3; a++) {
    for (let b = a + 1; b < m - 2; b++) {
      for (let c = b + 1; c < m - 1; c++) {
        for (let d = c + 1; d < m; d++) {
          const q = [hull[idx[a]!]!, hull[idx[b]!]!, hull[idx[c]!]!, hull[idx[d]!]!]
          const area = polyArea(q)
          if (area > bestA) {
            bestA = area
            best = q
          }
        }
      }
    }
  }
  return best
}

function morphClose(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  return erode(dilate(mask, w, h, r), w, h, r)
}

function dilate(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const ii = buildIntegral(maskAsFloat(mask), w, h)
  const out = new Uint8Array(mask.length)
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r)
    const y1 = Math.min(h - 1, y + r)
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r)
      const x1 = Math.min(w - 1, x + r)
      if (rectSum(ii, w, x0, y0, x1, y1) > 0) out[y * w + x] = 1
    }
  }
  return out
}

function erode(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const ii = buildIntegral(maskAsFloat(mask), w, h)
  const out = new Uint8Array(mask.length)
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r)
    const y1 = Math.min(h - 1, y + r)
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r)
      const x1 = Math.min(w - 1, x + r)
      const need = (x1 - x0 + 1) * (y1 - y0 + 1)
      if (rectSum(ii, w, x0, y0, x1, y1) >= need - 0.5) out[y * w + x] = 1
    }
  }
  return out
}

function maskAsFloat(mask: Uint8Array): Float32Array {
  const f = new Float32Array(mask.length)
  for (let i = 0; i < mask.length; i++) f[i] = mask[i]!
  return f
}

function boxBlur(src: Float32Array, w: number, h: number, r: number): Float32Array {
  if (r <= 0) return src
  const ii = buildIntegral(src, w, h)
  const out = new Float32Array(src.length)
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r)
    const y1 = Math.min(h - 1, y + r)
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r)
      const x1 = Math.min(w - 1, x + r)
      const n = (x1 - x0 + 1) * (y1 - y0 + 1)
      out[y * w + x] = rectSum(ii, w, x0, y0, x1, y1) / n
    }
  }
  return out
}

function buildIntegral(src: Float32Array, w: number, h: number): Float64Array {
  const ii = new Float64Array((w + 1) * (h + 1))
  const stride = w + 1
  for (let y = 1; y <= h; y++) {
    let row = 0
    const srcRow = (y - 1) * w
    for (let x = 1; x <= w; x++) {
      row += src[srcRow + x - 1]!
      ii[y * stride + x] = ii[(y - 1) * stride + x]! + row
    }
  }
  return ii
}

function rectSum(
  ii: Float64Array,
  w: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): number {
  const stride = w + 1
  const a = ii[y0 * stride + x0]!
  const b = ii[y0 * stride + (x1 + 1)]!
  const c = ii[(y1 + 1) * stride + x0]!
  const d = ii[(y1 + 1) * stride + (x1 + 1)]!
  return d - b - c + a
}

function sobelMag(gray: Float32Array, w: number, h: number): Float32Array {
  const mag = new Float32Array(w * h)
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x
      const gx =
        -gray[i - w - 1]! +
        gray[i - w + 1]! -
        2 * gray[i - 1]! +
        2 * gray[i + 1]! -
        gray[i + w - 1]! +
        gray[i + w + 1]!
      const gy =
        -gray[i - w - 1]! -
        2 * gray[i - w]! -
        gray[i - w + 1]! +
        gray[i + w - 1]! +
        2 * gray[i + w]! +
        gray[i + w + 1]!
      mag[i] = Math.hypot(gx, gy)
    }
  }
  return mag
}

function otsu(values: Float32Array): number {
  const hist = new Uint32Array(256)
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!
    const b = v <= 0 ? 0 : v >= 255 ? 255 : (v + 0.5) | 0
    hist[b] = (hist[b] ?? 0) + 1
  }
  let sum = 0
  for (let i = 0; i < 256; i++) sum += i * hist[i]!
  let sumB = 0
  let wB = 0
  const total = values.length
  let max = -1
  let threshold = 127
  for (let t = 0; t < 256; t++) {
    wB += hist[t]!
    if (wB === 0) continue
    const wF = total - wB
    if (wF === 0) break
    sumB += t * hist[t]!
    const mB = sumB / wB
    const mF = (sum - sumB) / wF
    const between = wB * wF * (mB - mF) * (mB - mF)
    if (between > max) {
      max = between
      threshold = t
    }
  }
  return threshold
}

function percentile(values: Float32Array, p: number): number {
  // Reservoir of strided samples — magnitude maps are smooth enough.
  const step = Math.max(1, Math.floor(values.length / 4000))
  const sample: number[] = []
  for (let i = 0; i < values.length; i += step) sample.push(values[i]!)
  sample.sort((a, b) => a - b)
  const idx = Math.min(sample.length - 1, Math.max(0, Math.floor(p * (sample.length - 1))))
  return sample[idx] ?? 0
}

function polyArea(pts: readonly ScanPoint[]): number {
  let a = 0
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length
    a += pts[i]!.x * pts[j]!.y - pts[j]!.x * pts[i]!.y
  }
  return Math.abs(a) * 0.5
}

function dist(a: ScanPoint, b: ScanPoint): number {
  return Math.hypot(a.x - b.x, a.y - b.y)
}

function distToSegment(p: ScanPoint, a: ScanPoint, b: ScanPoint): number {
  const dx = b.x - a.x
  const dy = b.y - a.y
  const len2 = dx * dx + dy * dy
  if (len2 < 1e-6) return Math.hypot(p.x - a.x, p.y - a.y)
  let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2
  t = t < 0 ? 0 : t > 1 ? 1 : t
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy))
}

function isConvex(corners: readonly ScanPoint[]): boolean {
  let sign = 0
  for (let i = 0; i < corners.length; i++) {
    const a = corners[i]!
    const b = corners[(i + 1) % corners.length]!
    const c = corners[(i + 2) % corners.length]!
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
    if (Math.abs(cross) < 1e-3) continue
    const s = cross > 0 ? 1 : -1
    if (sign === 0) sign = s
    else if (s !== sign) return false
  }
  return sign !== 0
}

function interiorAngle(prev: ScanPoint, cur: ScanPoint, next: ScanPoint): number {
  const v1x = prev.x - cur.x
  const v1y = prev.y - cur.y
  const v2x = next.x - cur.x
  const v2y = next.y - cur.y
  const mag = Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y)
  if (mag < 1e-6) return 0
  const cos = clamp((v1x * v2x + v1y * v2y) / mag, -1, 1)
  return (Math.acos(cos) * 180) / Math.PI
}

function bilinearPoint(
  corners: readonly ScanPoint[],
  u: number,
  v: number,
): ScanPoint {
  const tl = corners[0]!
  const tr = corners[1]!
  const br = corners[2]!
  const bl = corners[3]!
  const x =
    tl.x * (1 - u) * (1 - v) +
    tr.x * u * (1 - v) +
    br.x * u * v +
    bl.x * (1 - u) * v
  const y =
    tl.y * (1 - u) * (1 - v) +
    tr.y * u * (1 - v) +
    br.y * u * v +
    bl.y * (1 - u) * v
  return { x, y }
}

function lineThrough(a: ScanPoint, b: ScanPoint): { a: number; b: number; c: number } {
  // (y2-y1) x - (x2-x1) y = x1*(y2-y1) - y1*(x2-x1) wait:
  // ax + by = c with a = y1-y2, b = x2-x1, c = a*x1 + b*y1
  const aa = a.y - b.y
  const bb = b.x - a.x
  const cc = aa * a.x + bb * a.y
  return { a: aa, b: bb, c: cc }
}

function fitLine(
  pts: ScanPoint[],
  a: ScanPoint,
  b: ScanPoint,
): { a: number; b: number; c: number } {
  const vertical = Math.abs(b.x - a.x) < Math.abs(b.y - a.y)
  let sx = 0
  let sy = 0
  for (const p of pts) {
    sx += p.x
    sy += p.y
  }
  const n = pts.length
  const mx = sx / n
  const my = sy / n
  if (vertical) {
    let num = 0
    let den = 0
    for (const p of pts) {
      num += (p.y - my) * (p.x - mx)
      den += (p.y - my) * (p.y - my)
    }
    const slope = Math.abs(den) < 1e-6 ? 0 : num / den // x = slope * y + intercept
    const intercept = mx - slope * my
    // x - slope*y = intercept
    return { a: 1, b: -slope, c: intercept }
  }
  let num = 0
  let den = 0
  for (const p of pts) {
    num += (p.x - mx) * (p.y - my)
    den += (p.x - mx) * (p.x - mx)
  }
  const slope = Math.abs(den) < 1e-6 ? 0 : num / den
  const intercept = my - slope * mx
  // slope*x - y = -intercept → wait: y = slope*x + intercept → slope*x - y = -intercept
  return { a: slope, b: -1, c: -intercept }
}

function intersectLines(
  n1x: number,
  n1y: number,
  p1: number,
  n2x: number,
  n2y: number,
  p2: number,
): ScanPoint | null {
  return intersectAbc({ a: n1x, b: n1y, c: p1 }, { a: n2x, b: n2y, c: p2 })
}

function intersectAbc(
  l1: { a: number; b: number; c: number },
  l2: { a: number; b: number; c: number },
): ScanPoint | null {
  const det = l1.a * l2.b - l2.a * l1.b
  if (Math.abs(det) < 1e-6) return null
  return {
    x: (l1.c * l2.b - l2.c * l1.b) / det,
    y: (l1.a * l2.c - l2.a * l1.c) / det,
  }
}

function angleSep(a: number, b: number): number {
  let d = Math.abs(a - b) % Math.PI
  if (d > Math.PI / 2) d = Math.PI - d
  return d
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v
}
