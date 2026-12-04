/**
 * Garland–Heckbert Quadric Error Metric (QEM) edge-collapse mesh decimation.
 *
 * Reduces dense marching-cubes triangle soup (~100k–200k sliver tris) into a clean,
 * manifold, Blender-ready mesh (~30k–48k well-shaped tris) while preserving sharp
 * silhouettes, curvature, and vertex attributes. Pure typed-array implementation
 * (0 MB WASM, unit-testable in Node, safe on iOS Safari).
 */

export interface DecimateMeshInput {
  positions: Float32Array
  indices: Uint32Array
  /** Optional per-vertex RGB colors [vertCount * 3] interpolated on collapse */
  colors?: Float32Array
  /** Target triangle count (will stop early if no safe collapses remain) */
  targetTriangles: number
  /** Optional max quadric error threshold (stops early if exceeded) */
  maxError?: number
}

export interface DecimateMeshResult {
  positions: Float32Array
  indices: Uint32Array
  colors?: Float32Array
  originalTriangles: number
  finalTriangles: number
}

/** Flat min-heap storing candidate edge collapses with version stamps for O(log E) lazy updates. */
class CollapseMinHeap {
  private costs: Float64Array
  private uArr: Int32Array
  private vArr: Int32Array
  private verUArr: Int32Array
  private verVArr: Int32Array
  private txArr: Float32Array
  private tyArr: Float32Array
  private tzArr: Float32Array
  size = 0

  constructor(initialCap: number) {
    const cap = Math.max(256, initialCap)
    this.costs = new Float64Array(cap)
    this.uArr = new Int32Array(cap)
    this.vArr = new Int32Array(cap)
    this.verUArr = new Int32Array(cap)
    this.verVArr = new Int32Array(cap)
    this.txArr = new Float32Array(cap)
    this.tyArr = new Float32Array(cap)
    this.tzArr = new Float32Array(cap)
  }

  private grow(): void {
    const nextCap = this.costs.length * 2
    const growF64 = (a: Float64Array) => {
      const b = new Float64Array(nextCap)
      b.set(a)
      return b
    }
    const growI32 = (a: Int32Array) => {
      const b = new Int32Array(nextCap)
      b.set(a)
      return b
    }
    const growF32 = (a: Float32Array) => {
      const b = new Float32Array(nextCap)
      b.set(a)
      return b
    }
    this.costs = growF64(this.costs)
    this.uArr = growI32(this.uArr)
    this.vArr = growI32(this.vArr)
    this.verUArr = growI32(this.verUArr)
    this.verVArr = growI32(this.verVArr)
    this.txArr = growF32(this.txArr)
    this.tyArr = growF32(this.tyArr)
    this.tzArr = growF32(this.tzArr)
  }

  push(
    cost: number,
    u: number,
    v: number,
    verU: number,
    verV: number,
    tx: number,
    ty: number,
    tz: number,
  ): void {
    if (this.size >= this.costs.length) this.grow()
    let i = this.size++
    const costs = this.costs
    while (i > 0) {
      const p = (i - 1) >>> 1
      if (costs[p]! <= cost) break
      costs[i] = costs[p]!
      this.uArr[i] = this.uArr[p]!
      this.vArr[i] = this.vArr[p]!
      this.verUArr[i] = this.verUArr[p]!
      this.verVArr[i] = this.verVArr[p]!
      this.txArr[i] = this.txArr[p]!
      this.tyArr[i] = this.tyArr[p]!
      this.tzArr[i] = this.tzArr[p]!
      i = p
    }
    costs[i] = cost
    this.uArr[i] = u
    this.vArr[i] = v
    this.verUArr[i] = verU
    this.verVArr[i] = verV
    this.txArr[i] = tx
    this.tyArr[i] = ty
    this.tzArr[i] = tz
  }

  popInto(out: {
    cost: number
    u: number
    v: number
    verU: number
    verV: number
    tx: number
    ty: number
    tz: number
  }): boolean {
    if (this.size === 0) return false
    out.cost = this.costs[0]!
    out.u = this.uArr[0]!
    out.v = this.vArr[0]!
    out.verU = this.verUArr[0]!
    out.verV = this.verVArr[0]!
    out.tx = this.txArr[0]!
    out.ty = this.tyArr[0]!
    out.tz = this.tzArr[0]!

    const last = --this.size
    if (last === 0) return true

    const lCost = this.costs[last]!
    const lU = this.uArr[last]!
    const lV = this.vArr[last]!
    const lVerU = this.verUArr[last]!
    const lVerV = this.verVArr[last]!
    const lTx = this.txArr[last]!
    const lTy = this.tyArr[last]!
    const lTz = this.tzArr[last]!

    let i = 0
    const half = last >>> 1
    const costs = this.costs
    while (i < half) {
      let c = (i << 1) + 1
      const r = c + 1
      if (r < last && costs[r]! < costs[c]!) c = r
      if (lCost <= costs[c]!) break
      costs[i] = costs[c]!
      this.uArr[i] = this.uArr[c]!
      this.vArr[i] = this.vArr[c]!
      this.verUArr[i] = this.verUArr[c]!
      this.verVArr[i] = this.verVArr[c]!
      this.txArr[i] = this.txArr[c]!
      this.tyArr[i] = this.tyArr[c]!
      this.tzArr[i] = this.tzArr[c]!
      i = c
    }
    costs[i] = lCost
    this.uArr[i] = lU
    this.vArr[i] = lV
    this.verUArr[i] = lVerU
    this.verVArr[i] = lVerV
    this.txArr[i] = lTx
    this.tyArr[i] = lTy
    this.tzArr[i] = lTz
    return true
  }
}

/** Add symmetric plane quadric w * [a,b,c,d]^T [a,b,c,d] into Q[v*10..v*10+9]. */
function addPlaneQuadric(
  Q: Float64Array,
  v: number,
  a: number,
  b: number,
  c: number,
  d: number,
  w: number,
): void {
  const o = v * 10
  const wa = w * a
  const wb = w * b
  const wc = w * c
  const wd = w * d
  Q[o]! += wa * a
  Q[o + 1]! += wa * b
  Q[o + 2]! += wa * c
  Q[o + 3]! += wa * d
  Q[o + 4]! += wb * b
  Q[o + 5]! += wb * c
  Q[o + 6]! += wb * d
  Q[o + 7]! += wc * c
  Q[o + 8]! += wc * d
  Q[o + 9]! += wd * d
}

/** Evaluate v^T Q v for 10-element symmetric quadric. */
function evalQuadric(
  q00: number,
  q01: number,
  q02: number,
  q03: number,
  q11: number,
  q12: number,
  q13: number,
  q22: number,
  q23: number,
  q33: number,
  x: number,
  y: number,
  z: number,
): number {
  const err =
    q00 * x * x +
    2 * q01 * x * y +
    2 * q02 * x * z +
    2 * q03 * x +
    q11 * y * y +
    2 * q12 * y * z +
    2 * q13 * y +
    q22 * z * z +
    2 * q23 * z +
    q33
  return err < 0 ? 0 : err
}

/**
 * Decimate a triangle mesh using Garland–Heckbert Quadric Error Metrics with
 * strict manifold link-condition and normal-flip guards.
 */
export function decimateMeshQem(input: DecimateMeshInput): DecimateMeshResult {
  const { positions, indices, colors } = input
  const origVertCount = Math.floor(positions.length / 3)
  const origFaceCount = Math.floor(indices.length / 3)
  const targetTriangles = Math.max(4, Math.floor(input.targetTriangles))

  if (origVertCount < 4 || origFaceCount <= targetTriangles) {
    return {
      positions: Float32Array.from(positions),
      indices: Uint32Array.from(indices),
      colors: colors ? Float32Array.from(colors) : undefined,
      originalTriangles: origFaceCount,
      finalTriangles: origFaceCount,
    }
  }

  const pos = Float32Array.from(positions)
  const col = colors && colors.length >= origVertCount * 3 ? Float32Array.from(colors) : null
  const faces = Uint32Array.from(indices)
  const faceAlive = new Uint8Array(origFaceCount)
  faceAlive.fill(1)
  const vertAlive = new Uint8Array(origVertCount)
  vertAlive.fill(1)
  const vertVer = new Int32Array(origVertCount)

  // Per-vertex incident face lists (compact JS arrays — fast mutation on collapse, ~2 MB at 80k verts)
  const vFaces: number[][] = new Array(origVertCount)
  for (let i = 0; i < origVertCount; i++) vFaces[i] = []

  // Symmetric 4x4 quadrics (10 doubles per vertex)
  const Q = new Float64Array(origVertCount * 10)

  // Accumulate area-weighted face plane quadrics and build incidence lists
  const edgeFaceCount = new Map<number, number>()
  const edgeFirstFace = new Map<number, number>()
  const edgeKey = (a: number, b: number) => (a < b ? a * 4194304 + b : b * 4194304 + a)

  let meanAreaSum = 0
  let validFaceCount = 0

  for (let f = 0; f < origFaceCount; f++) {
    const ia = faces[f * 3]!
    const ib = faces[f * 3 + 1]!
    const ic = faces[f * 3 + 2]!
    if (ia === ib || ib === ic || ic === ia) {
      faceAlive[f] = 0
      continue
    }
    vFaces[ia]!.push(f)
    vFaces[ib]!.push(f)
    vFaces[ic]!.push(f)

    const ax = pos[ia * 3]!
    const ay = pos[ia * 3 + 1]!
    const az = pos[ia * 3 + 2]!
    const bx = pos[ib * 3]!
    const by = pos[ib * 3 + 1]!
    const bz = pos[ib * 3 + 2]!
    const cx = pos[ic * 3]!
    const cy = pos[ic * 3 + 1]!
    const cz = pos[ic * 3 + 2]!

    const abx = bx - ax
    const aby = by - ay
    const abz = bz - az
    const acx = cx - ax
    const acy = cy - ay
    const acz = cz - az

    const nx = aby * acz - abz * acy
    const ny = abz * acx - abx * acz
    const nz = abx * acy - aby * acx
    const len = Math.hypot(nx, ny, nz)
    if (len > 1e-12) {
      const invL = 1 / len
      const ux = nx * invL
      const uy = ny * invL
      const uz = nz * invL
      const d = -(ux * ax + uy * ay + uz * az)
      const area = 0.5 * len
      meanAreaSum += area
      validFaceCount++
      addPlaneQuadric(Q, ia, ux, uy, uz, d, area)
      addPlaneQuadric(Q, ib, ux, uy, uz, d, area)
      addPlaneQuadric(Q, ic, ux, uy, uz, d, area)
    }

    const pairs: Array<[number, number]> = [
      [ia, ib],
      [ib, ic],
      [ic, ia],
    ]
    for (const [u, v] of pairs) {
      const k = edgeKey(u, v)
      const cnt = (edgeFaceCount.get(k) ?? 0) + 1
      edgeFaceCount.set(k, cnt)
      if (cnt === 1) edgeFirstFace.set(k, f)
    }
  }

  const meanArea = Math.max(1e-8, meanAreaSum / Math.max(1, validFaceCount))
  const boundaryWeight = meanArea * 80

  // Lock open boundary edges with perpendicular penalty planes
  const isBoundaryVert = new Uint8Array(origVertCount)
  for (const [k, cnt] of edgeFaceCount) {
    if (cnt !== 1) continue
    const f = edgeFirstFace.get(k)!
    const u = Math.floor(k / 4194304)
    const v = k - u * 4194304
    isBoundaryVert[u] = 1
    isBoundaryVert[v] = 1

    const ia = faces[f * 3]!
    const ib = faces[f * 3 + 1]!
    const ic = faces[f * 3 + 2]!
    const abx = pos[ib * 3]! - pos[ia * 3]!
    const aby = pos[ib * 3 + 1]! - pos[ia * 3 + 1]!
    const abz = pos[ib * 3 + 2]! - pos[ia * 3 + 2]!
    const acx = pos[ic * 3]! - pos[ia * 3]!
    const acy = pos[ic * 3 + 1]! - pos[ia * 3 + 1]!
    const acz = pos[ic * 3 + 2]! - pos[ia * 3 + 2]!
    const fnx = aby * acz - abz * acy
    const fny = abz * acx - abx * acz
    const fnz = abx * acy - aby * acx

    const ex = pos[v * 3]! - pos[u * 3]!
    const ey = pos[v * 3 + 1]! - pos[u * 3 + 1]!
    const ez = pos[v * 3 + 2]! - pos[u * 3 + 2]!
    const px = ey * fnz - ez * fny
    const py = ez * fnx - ex * fnz
    const pz = ex * fny - ey * fnx
    const pLen = Math.hypot(px, py, pz)
    if (pLen > 1e-12) {
      const invP = 1 / pLen
      const bx = px * invP
      const by = py * invP
      const bz = pz * invP
      const bd = -(bx * pos[u * 3]! + by * pos[u * 3 + 1]! + bz * pos[u * 3 + 2]!)
      addPlaneQuadric(Q, u, bx, by, bz, bd, boundaryWeight)
      addPlaneQuadric(Q, v, bx, by, bz, bd, boundaryWeight)
    }
  }

  // Compute optimal collapse target and cost for edge (u, v)
  const evalEdgeCollapse = (
    u: number,
    v: number,
    out: { cost: number; tx: number; ty: number; tz: number },
  ): void => {
    const ou = u * 10
    const ov = v * 10
    const q00 = Q[ou]! + Q[ov]!
    const q01 = Q[ou + 1]! + Q[ov + 1]!
    const q02 = Q[ou + 2]! + Q[ov + 2]!
    const q03 = Q[ou + 3]! + Q[ov + 3]!
    const q11 = Q[ou + 4]! + Q[ov + 4]!
    const q12 = Q[ou + 5]! + Q[ov + 5]!
    const q13 = Q[ou + 6]! + Q[ov + 6]!
    const q22 = Q[ou + 7]! + Q[ov + 7]!
    const q23 = Q[ou + 8]! + Q[ov + 8]!
    const q33 = Q[ou + 9]! + Q[ov + 9]!

    const ux = pos[u * 3]!
    const uy = pos[u * 3 + 1]!
    const uz = pos[u * 3 + 2]!
    const vx = pos[v * 3]!
    const vy = pos[v * 3 + 1]!
    const vz = pos[v * 3 + 2]!
    const mx = 0.5 * (ux + vx)
    const my = 0.5 * (uy + vy)
    const mz = 0.5 * (uz + vz)
    const edgeLen = Math.hypot(vx - ux, vy - uy, vz - uz)

    let bestCost = evalQuadric(q00, q01, q02, q03, q11, q12, q13, q22, q23, q33, mx, my, mz)
    let bestX = mx
    let bestY = my
    let bestZ = mz

    const cU = evalQuadric(q00, q01, q02, q03, q11, q12, q13, q22, q23, q33, ux, uy, uz)
    if (cU < bestCost) {
      bestCost = cU
      bestX = ux
      bestY = uy
      bestZ = uz
    }
    const cV = evalQuadric(q00, q01, q02, q03, q11, q12, q13, q22, q23, q33, vx, vy, vz)
    if (cV < bestCost) {
      bestCost = cV
      bestX = vx
      bestY = vy
      bestZ = vz
    }

    // Solve 3x3 symmetric system A * x = -b
    const c00 = q11 * q22 - q12 * q12
    const c01 = -(q01 * q22 - q12 * q02)
    const c02 = q01 * q12 - q11 * q02
    const det = q00 * c00 + q01 * c01 + q02 * c02

    if (Math.abs(det) > 1e-12) {
      const invDet = 1 / det
      const c11 = q00 * q22 - q02 * q02
      const c12 = -(q00 * q12 - q01 * q02)
      const c22 = q00 * q11 - q01 * q01

      const sx = -(c00 * q03 + c01 * q13 + c02 * q23) * invDet
      const sy = -(c01 * q03 + c11 * q13 + c12 * q23) * invDet
      const sz = -(c02 * q03 + c12 * q13 + c22 * q23) * invDet

      if (
        Number.isFinite(sx) &&
        Number.isFinite(sy) &&
        Number.isFinite(sz) &&
        Math.hypot(sx - mx, sy - my, sz - mz) <= Math.max(1e-4, edgeLen * 1.15)
      ) {
        const cS = evalQuadric(q00, q01, q02, q03, q11, q12, q13, q22, q23, q33, sx, sy, sz)
        if (cS < bestCost) {
          bestCost = cS
          bestX = sx
          bestY = sy
          bestZ = sz
        }
      }
    }

    // Mild regularizer preferring shorter edges when quadric error is near-zero (flat regions)
    // so marching-cubes sliver triangles collapse into uniform, isotropic triangles.
    const lengthTieBreak = edgeLen * edgeLen * meanArea * 0.02
    out.cost = bestCost + lengthTieBreak
    out.tx = bestX
    out.ty = bestY
    out.tz = bestZ
  }

  const heap = new CollapseMinHeap(edgeFaceCount.size + 64)
  const tmpEval = { cost: 0, tx: 0, ty: 0, tz: 0 }

  for (const k of edgeFaceCount.keys()) {
    const u = Math.floor(k / 4194304)
    const v = k - u * 4194304
    evalEdgeCollapse(u, v, tmpEval)
    heap.push(tmpEval.cost, u, v, 0, 0, tmpEval.tx, tmpEval.ty, tmpEval.tz)
  }
  edgeFaceCount.clear()
  edgeFirstFace.clear()

  // Reusable scratch sets/arrays for topology checks
  const neighborU = new Set<number>()
  const neighborV = new Set<number>()
  const uniqueNeighbors = new Set<number>()
  const maxError = input.maxError ?? Infinity

  const canCollapseSafely = (
    u: number,
    v: number,
    tx: number,
    ty: number,
    tz: number,
  ): boolean => {
    // Avoid collapsing an interior vertex onto a boundary edge that would pinch a corner
    if (isBoundaryVert[u] && isBoundaryVert[v]) {
      // Only allow if (u, v) itself is a boundary edge (1 shared face)
    }

    neighborU.clear()
    neighborV.clear()
    const fu = vFaces[u]!
    const fv = vFaces[v]!
    let sharedFaceCount = 0

    for (let i = 0; i < fu.length; i++) {
      const f = fu[i]!
      if (!faceAlive[f]) continue
      const a = faces[f * 3]!
      const b = faces[f * 3 + 1]!
      const c = faces[f * 3 + 2]!
      const hasV = a === v || b === v || c === v
      if (hasV) sharedFaceCount++
      if (a !== u) neighborU.add(a)
      if (b !== u) neighborU.add(b)
      if (c !== u) neighborU.add(c)
    }

    if (sharedFaceCount === 0 || sharedFaceCount > 2) return false
    if (isBoundaryVert[u] && isBoundaryVert[v] && sharedFaceCount !== 1) return false

    for (let i = 0; i < fv.length; i++) {
      const f = fv[i]!
      if (!faceAlive[f]) continue
      const a = faces[f * 3]!
      const b = faces[f * 3 + 1]!
      const c = faces[f * 3 + 2]!
      if (a !== v) neighborV.add(a)
      if (b !== v) neighborV.add(b)
      if (c !== v) neighborV.add(c)
    }

    // Link condition: |N(u) ∩ N(v)| must equal sharedFaceCount (prevents non-manifold pinches)
    let commonCount = 0
    for (const n of neighborU) {
      if (neighborV.has(n)) commonCount++
    }
    if (commonCount !== sharedFaceCount) return false

    // Normal-flip & degeneracy check on all surviving triangles incident to u or v
    const checkList = (fList: number[], movingVert: number, otherVert: number): boolean => {
      for (let i = 0; i < fList.length; i++) {
        const f = fList[i]!
        if (!faceAlive[f]) continue
        const a = faces[f * 3]!
        const b = faces[f * 3 + 1]!
        const c = faces[f * 3 + 2]!
        if (a === otherVert || b === otherVert || c === otherVert) continue

        const ax = pos[a * 3]!
        const ay = pos[a * 3 + 1]!
        const az = pos[a * 3 + 2]!
        const bx = pos[b * 3]!
        const by = pos[b * 3 + 1]!
        const bz = pos[b * 3 + 2]!
        const cx = pos[c * 3]!
        const cy = pos[c * 3 + 1]!
        const cz = pos[c * 3 + 2]!

        const oabx = bx - ax
        const oaby = by - ay
        const oabz = bz - az
        const oacx = cx - ax
        const oacy = cy - ay
        const oacz = cz - az
        const onx = oaby * oacz - oabz * oacy
        const ony = oabz * oacx - oabx * oacz
        const onz = oabx * oacy - oaby * oacx
        const oLen = Math.hypot(onx, ony, onz)

        const nax = a === movingVert ? tx : ax
        const nay = a === movingVert ? ty : ay
        const naz = a === movingVert ? tz : az
        const nbx = b === movingVert ? tx : bx
        const nby = b === movingVert ? ty : by
        const nbz = b === movingVert ? tz : bz
        const ncx = c === movingVert ? tx : cx
        const ncy = c === movingVert ? ty : cy
        const ncz = c === movingVert ? tz : cz

        const nabx = nbx - nax
        const naby = nby - nay
        const nabz = nbz - naz
        const nacx = ncx - nax
        const nacy = ncy - nay
        const nacz = ncz - naz
        const nnx = naby * nacz - nabz * nacy
        const nny = nabz * nacx - nabx * nacz
        const nnz = nabx * nacy - naby * nacx
        const nLen = Math.hypot(nnx, nny, nnz)

        if (nLen < 1e-12) return false
        if (oLen > 1e-12) {
          const dot = (onx * nnx + ony * nny + onz * nnz) / (oLen * nLen)
          if (dot < 0.2) return false
        }
      }
      return true
    }

    if (!checkList(fu, u, v)) return false
    if (!checkList(fv, v, u)) return false
    return true
  }

  let liveFaces = origFaceCount
  for (let f = 0; f < origFaceCount; f++) {
    if (!faceAlive[f]) liveFaces--
  }

  const popped = { cost: 0, u: 0, v: 0, verU: 0, verV: 0, tx: 0, ty: 0, tz: 0 }

  while (liveFaces > targetTriangles && heap.popInto(popped)) {
    const { cost, u, v, verU, verV, tx, ty, tz } = popped
    if (cost > maxError) break
    if (!vertAlive[u] || !vertAlive[v] || u === v) continue
    if (vertVer[u] !== verU || vertVer[v] !== verV) continue

    if (!canCollapseSafely(u, v, tx, ty, tz)) continue

    // Interpolate vertex color before overwriting u's position
    if (col) {
      const ux = pos[u * 3]!
      const uy = pos[u * 3 + 1]!
      const uz = pos[u * 3 + 2]!
      const ex = pos[v * 3]! - ux
      const ey = pos[v * 3 + 1]! - uy
      const ez = pos[v * 3 + 2]! - uz
      const e2 = ex * ex + ey * ey + ez * ez
      const t =
        e2 > 1e-12
          ? Math.max(0, Math.min(1, ((tx - ux) * ex + (ty - uy) * ey + (tz - uz) * ez) / e2))
          : 0.5
      const invT = 1 - t
      col[u * 3] = col[u * 3]! * invT + col[v * 3]! * t
      col[u * 3 + 1] = col[u * 3 + 1]! * invT + col[v * 3 + 1]! * t
      col[u * 3 + 2] = col[u * 3 + 2]! * invT + col[v * 3 + 2]! * t
    }

    // Move u to optimal position, merge quadric, kill v
    pos[u * 3] = tx
    pos[u * 3 + 1] = ty
    pos[u * 3 + 2] = tz
    const ou = u * 10
    const ov = v * 10
    for (let k = 0; k < 10; k++) Q[ou + k]! += Q[ov + k]!
    if (isBoundaryVert[v]) isBoundaryVert[u] = 1
    vertAlive[v] = 0
    vertVer[u] = vertVer[u]! + 1

    // Update faces of u and v; delete degenerate faces sharing both u and v
    const fu = vFaces[u]!
    const fv = vFaces[v]!
    let write = 0
    for (let i = 0; i < fu.length; i++) {
      const f = fu[i]!
      if (!faceAlive[f]) continue
      const a = faces[f * 3]!
      const b = faces[f * 3 + 1]!
      const c = faces[f * 3 + 2]!
      if (a === v || b === v || c === v) {
        faceAlive[f] = 0
        liveFaces--
      } else {
        fu[write++] = f
      }
    }
    fu.length = write

    for (let i = 0; i < fv.length; i++) {
      const f = fv[i]!
      if (!faceAlive[f]) continue
      const o = f * 3
      if (faces[o] === v) faces[o] = u
      if (faces[o + 1] === v) faces[o + 1] = u
      if (faces[o + 2] === v) faces[o + 2] = u
      const a = faces[o]!
      const b = faces[o + 1]!
      const c = faces[o + 2]!
      if (a === b || b === c || c === a) {
        faceAlive[f] = 0
        liveFaces--
      } else {
        fu.push(f)
      }
    }
    fv.length = 0

    // Re-evaluate edges incident to u
    uniqueNeighbors.clear()
    for (let i = 0; i < fu.length; i++) {
      const f = fu[i]!
      const o = f * 3
      const a = faces[o]!
      const b = faces[o + 1]!
      const c = faces[o + 2]!
      if (a !== u && vertAlive[a]) uniqueNeighbors.add(a)
      if (b !== u && vertAlive[b]) uniqueNeighbors.add(b)
      if (c !== u && vertAlive[c]) uniqueNeighbors.add(c)
    }

    const newVerU = vertVer[u]!
    for (const nb of uniqueNeighbors) {
      evalEdgeCollapse(u, nb, tmpEval)
      heap.push(tmpEval.cost, u, nb, newVerU, vertVer[nb]!, tmpEval.tx, tmpEval.ty, tmpEval.tz)
    }
  }

  // Compact surviving vertices and triangles
  const remap = new Int32Array(origVertCount)
  remap.fill(-1)
  let outVerts = 0
  let outFaceCount = 0
  for (let f = 0; f < origFaceCount; f++) {
    if (!faceAlive[f]) continue
    const a = faces[f * 3]!
    const b = faces[f * 3 + 1]!
    const c = faces[f * 3 + 2]!
    if (a === b || b === c || c === a) continue
    if (remap[a] === -1) remap[a] = outVerts++
    if (remap[b] === -1) remap[b] = outVerts++
    if (remap[c] === -1) remap[c] = outVerts++
    outFaceCount++
  }

  if (outVerts < 3 || outFaceCount < 1) {
    return {
      positions: Float32Array.from(positions),
      indices: Uint32Array.from(indices),
      colors: colors ? Float32Array.from(colors) : undefined,
      originalTriangles: origFaceCount,
      finalTriangles: origFaceCount,
    }
  }

  const outPos = new Float32Array(outVerts * 3)
  const outCol = col ? new Float32Array(outVerts * 3) : undefined
  for (let i = 0; i < origVertCount; i++) {
    const nv = remap[i]!
    if (nv < 0) continue
    outPos[nv * 3] = pos[i * 3]!
    outPos[nv * 3 + 1] = pos[i * 3 + 1]!
    outPos[nv * 3 + 2] = pos[i * 3 + 2]!
    if (outCol && col) {
      outCol[nv * 3] = col[i * 3]!
      outCol[nv * 3 + 1] = col[i * 3 + 1]!
      outCol[nv * 3 + 2] = col[i * 3 + 2]!
    }
  }

  const outIdx = new Uint32Array(outFaceCount * 3)
  let w = 0
  for (let f = 0; f < origFaceCount; f++) {
    if (!faceAlive[f]) continue
    const a = faces[f * 3]!
    const b = faces[f * 3 + 1]!
    const c = faces[f * 3 + 2]!
    if (a === b || b === c || c === a) continue
    outIdx[w++] = remap[a]!
    outIdx[w++] = remap[b]!
    outIdx[w++] = remap[c]!
  }

  return {
    positions: outPos,
    indices: outIdx,
    colors: outCol,
    originalTriangles: origFaceCount,
    finalTriangles: outFaceCount,
  }
}
