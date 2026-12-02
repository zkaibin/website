/**
 * Marching Cubes with sliding 2-slice topological edge cache and Z-slab streaming.
 * Auto-adapted tables from Mikola Lysenko's marching cubes (MIT).
 *
 * Compared to a full-volume string-keyed vertex cache (~150+ MB at 256³), the
 * sliding 2-slice integer cache keeps peak cache memory under ~100 KB and welds
 * vertices seamlessly across consecutive Z-slab chunks (bit-for-bit identical to
 * single-pass extraction).
 */
const EDGE_TABLE = new Uint32Array([0,265,515,778,1030,1295,1541,1804,2060,2309,2575,2822,3082,3331,3593,3840,400,153,915,666,1430,1183,1941,1692,2460,2197,2975,2710,3482,3219,3993,3728,560,825,51,314,1590,1855,1077,1340,2620,2869,2111,2358,3642,3891,3129,3376,928,681,419,170,1958,1711,1445,1196,2988,2725,2479,2214,4010,3747,3497,3232,1120,1385,1635,1898,102,367,613,876,3180,3429,3695,3942,2154,2403,2665,2912,1520,1273,2035,1786,502,255,1013,764,3580,3317,4095,3830,2554,2291,3065,2800,1616,1881,1107,1370,598,863,85,348,3676,3925,3167,3414,2650,2899,2137,2384,1984,1737,1475,1226,966,719,453,204,4044,3781,3535,3270,3018,2755,2505,2240,2240,2505,2755,3018,3270,3535,3781,4044,204,453,719,966,1226,1475,1737,1984,2384,2137,2899,2650,3414,3167,3925,3676,348,85,863,598,1370,1107,1881,1616,2800,3065,2291,2554,3830,4095,3317,3580,764,1013,255,502,1786,2035,1273,1520,2912,2665,2403,2154,3942,3695,3429,3180,876,613,367,102,1898,1635,1385,1120,3232,3497,3747,4010,2214,2479,2725,2988,1196,1445,1711,1958,170,419,681,928,3376,3129,3891,3642,2358,2111,2869,2620,1340,1077,1855,1590,314,51,825,560,3728,3993,3219,3482,2710,2975,2197,2460,1692,1941,1183,1430,666,915,153,400,3840,3593,3331,3082,2822,2575,2309,2060,1804,1541,1295,1030,778,515,265,0])
const TRI_TABLE: number[][] = [[],[0,8,3],[0,1,9],[1,8,3,9,8,1],[1,2,10],[0,8,3,1,2,10],[9,2,10,0,2,9],[2,8,3,2,10,8,10,9,8],[3,11,2],[0,11,2,8,11,0],[1,9,0,2,3,11],[1,11,2,1,9,11,9,8,11],[3,10,1,11,10,3],[0,10,1,0,8,10,8,11,10],[3,9,0,3,11,9,11,10,9],[9,8,10,10,8,11],[4,7,8],[4,3,0,7,3,4],[0,1,9,8,4,7],[4,1,9,4,7,1,7,3,1],[1,2,10,8,4,7],[3,4,7,3,0,4,1,2,10],[9,2,10,9,0,2,8,4,7],[2,10,9,2,9,7,2,7,3,7,9,4],[8,4,7,3,11,2],[11,4,7,11,2,4,2,0,4],[9,0,1,8,4,7,2,3,11],[4,7,11,9,4,11,9,11,2,9,2,1],[3,10,1,3,11,10,7,8,4],[1,11,10,1,4,11,1,0,4,7,11,4],[4,7,8,9,0,11,9,11,10,11,0,3],[4,7,11,4,11,9,9,11,10],[9,5,4],[9,5,4,0,8,3],[0,5,4,1,5,0],[8,5,4,8,3,5,3,1,5],[1,2,10,9,5,4],[3,0,8,1,2,10,4,9,5],[5,2,10,5,4,2,4,0,2],[2,10,5,3,2,5,3,5,4,3,4,8],[9,5,4,2,3,11],[0,11,2,0,8,11,4,9,5],[0,5,4,0,1,5,2,3,11],[2,1,5,2,5,8,2,8,11,4,8,5],[10,3,11,10,1,3,9,5,4],[4,9,5,0,8,1,8,10,1,8,11,10],[5,4,0,5,0,11,5,11,10,11,0,3],[5,4,8,5,8,10,10,8,11],[9,7,8,5,7,9],[9,3,0,9,5,3,5,7,3],[0,7,8,0,1,7,1,5,7],[1,5,3,3,5,7],[9,7,8,9,5,7,10,1,2],[10,1,2,9,5,0,5,3,0,5,7,3],[8,0,2,8,2,5,8,5,7,10,5,2],[2,10,5,2,5,3,3,5,7],[7,9,5,7,8,9,3,11,2],[9,5,7,9,7,2,9,2,0,2,7,11],[2,3,11,0,1,8,1,7,8,1,5,7],[11,2,1,11,1,7,7,1,5],[9,5,8,8,5,7,10,1,3,10,3,11],[5,7,0,5,0,9,7,11,0,1,0,10,11,10,0],[11,10,0,11,0,3,10,5,0,8,0,7,5,7,0],[11,10,5,7,11,5],[10,6,5],[0,8,3,5,10,6],[9,0,1,5,10,6],[1,8,3,1,9,8,5,10,6],[1,6,5,2,6,1],[1,6,5,1,2,6,3,0,8],[9,6,5,9,0,6,0,2,6],[5,9,8,5,8,2,5,2,6,3,2,8],[2,3,11,10,6,5],[11,0,8,11,2,0,10,6,5],[0,1,9,2,3,11,5,10,6],[5,10,6,1,9,2,9,11,2,9,8,11],[6,3,11,6,5,3,5,1,3],[0,8,11,0,11,5,0,5,1,5,11,6],[3,11,6,0,3,6,0,6,5,0,5,9],[6,5,9,6,9,11,11,9,8],[5,10,6,4,7,8],[4,3,0,4,7,3,6,5,10],[1,9,0,5,10,6,8,4,7],[10,6,5,1,9,7,1,7,3,7,9,4],[6,1,2,6,5,1,4,7,8],[1,2,5,5,2,6,3,0,4,3,4,7],[8,4,7,9,0,5,0,6,5,0,2,6],[7,3,9,7,9,4,3,2,9,5,9,6,2,6,9],[3,11,2,7,8,4,10,6,5],[5,10,6,4,7,2,4,2,0,2,7,11],[0,1,9,4,7,8,2,3,11,5,10,6],[9,2,1,9,11,2,9,4,11,7,11,4,5,10,6],[8,4,7,3,11,5,3,5,1,5,11,6],[5,1,11,5,11,6,1,0,11,7,11,4,0,4,11],[0,5,9,0,6,5,0,3,6,11,6,3,8,4,7],[6,5,9,6,9,11,4,7,9,7,11,9],[10,4,9,6,4,10],[4,10,6,4,9,10,0,8,3],[10,0,1,10,6,0,6,4,0],[8,3,1,8,1,6,8,6,4,6,1,10],[1,4,9,1,2,4,2,6,4],[3,0,8,1,2,9,2,4,9,2,6,4],[0,2,4,4,2,6],[8,3,2,8,2,4,4,2,6],[10,4,9,10,6,4,11,2,3],[0,8,2,2,8,11,4,9,10,4,10,6],[3,11,2,0,1,6,0,6,4,6,1,10],[6,4,1,6,1,10,4,8,1,2,1,11,8,11,1],[9,6,4,9,3,6,9,1,3,11,6,3],[8,11,1,8,1,0,11,6,1,9,1,4,6,4,1],[3,11,6,3,6,0,0,6,4],[6,4,8,11,6,8],[7,10,6,7,8,10,8,9,10],[0,7,3,0,10,7,0,9,10,6,7,10],[10,6,7,1,10,7,1,7,8,1,8,0],[10,6,7,10,7,1,1,7,3],[1,2,6,1,6,8,1,8,9,8,6,7],[2,6,9,2,9,1,6,7,9,0,9,3,7,3,9],[7,8,0,7,0,6,6,0,2],[7,3,2,6,7,2],[2,3,11,10,6,8,10,8,9,8,6,7],[2,0,7,2,7,11,0,9,7,6,7,10,9,10,7],[1,8,0,1,7,8,1,10,7,6,7,10,2,3,11],[11,2,1,11,1,7,10,6,1,6,7,1],[8,9,6,8,6,7,9,1,6,11,6,3,1,3,6],[0,9,1,11,6,7],[7,8,0,7,0,6,3,11,0,11,6,0],[7,11,6],[7,6,11],[3,0,8,11,7,6],[0,1,9,11,7,6],[8,1,9,8,3,1,11,7,6],[10,1,2,6,11,7],[1,2,10,3,0,8,6,11,7],[2,9,0,2,10,9,6,11,7],[6,11,7,2,10,3,10,8,3,10,9,8],[7,2,3,6,2,7],[7,0,8,7,6,0,6,2,0],[2,7,6,2,3,7,0,1,9],[1,6,2,1,8,6,1,9,8,8,7,6],[10,7,6,10,1,7,1,3,7],[10,7,6,1,7,10,1,8,7,1,0,8],[0,3,7,0,7,10,0,10,9,6,10,7],[7,6,10,7,10,8,8,10,9],[6,8,4,11,8,6],[3,6,11,3,0,6,0,4,6],[8,6,11,8,4,6,9,0,1],[9,4,6,9,6,3,9,3,1,11,3,6],[6,8,4,6,11,8,2,10,1],[1,2,10,3,0,11,0,6,11,0,4,6],[4,11,8,4,6,11,0,2,9,2,10,9],[10,9,3,10,3,2,9,4,3,11,3,6,4,6,3],[8,2,3,8,4,2,4,6,2],[0,4,2,4,6,2],[1,9,0,2,3,4,2,4,6,4,3,8],[1,9,4,1,4,2,2,4,6],[8,1,3,8,6,1,8,4,6,6,10,1],[10,1,0,10,0,6,6,0,4],[4,6,3,4,3,8,6,10,3,0,3,9,10,9,3],[10,9,4,6,10,4],[4,9,5,7,6,11],[0,8,3,4,9,5,11,7,6],[5,0,1,5,4,0,7,6,11],[11,7,6,8,3,4,3,5,4,3,1,5],[9,5,4,10,1,2,7,6,11],[6,11,7,1,2,10,0,8,3,4,9,5],[7,6,11,5,4,10,4,2,10,4,0,2],[3,4,8,3,5,4,3,2,5,10,5,2,11,7,6],[7,2,3,7,6,2,5,4,9],[9,5,4,0,8,6,0,6,2,6,8,7],[3,6,2,3,7,6,1,5,0,5,4,0],[6,2,8,6,8,7,2,1,8,4,8,5,1,5,8],[9,5,4,10,1,6,1,7,6,1,3,7],[1,6,10,1,7,6,1,0,7,8,7,0,9,5,4],[4,0,10,4,10,5,0,3,10,6,10,7,3,7,10],[7,6,10,7,10,8,5,4,10,4,8,10],[6,9,5,6,11,9,11,8,9],[3,6,11,0,6,3,0,5,6,0,9,5],[0,11,8,0,5,11,0,1,5,5,6,11],[6,11,3,6,3,5,5,3,1],[1,2,10,9,5,11,9,11,8,11,5,6],[0,11,3,0,6,11,0,9,6,5,6,9,1,2,10],[11,8,5,11,5,6,8,0,5,10,5,2,0,2,5],[6,11,3,6,3,5,2,10,3,10,5,3],[5,8,9,5,2,8,5,6,2,3,8,2],[9,5,6,9,6,0,0,6,2],[1,5,8,1,8,0,5,6,8,3,8,2,6,2,8],[1,5,6,2,1,6],[1,3,6,1,6,10,3,8,6,5,6,9,8,9,6],[10,1,0,10,0,6,9,5,0,5,6,0],[0,3,8,5,6,10],[10,5,6],[11,5,10,7,5,11],[11,5,10,11,7,5,8,3,0],[5,11,7,5,10,11,1,9,0],[10,7,5,10,11,7,9,8,1,8,3,1],[11,1,2,11,7,1,7,5,1],[0,8,3,1,2,7,1,7,5,7,2,11],[9,7,5,9,2,7,9,0,2,2,11,7],[7,5,2,7,2,11,5,9,2,3,2,8,9,8,2],[2,5,10,2,3,5,3,7,5],[8,2,0,8,5,2,8,7,5,10,2,5],[9,0,1,5,10,3,5,3,7,3,10,2],[9,8,2,9,2,1,8,7,2,10,2,5,7,5,2],[1,3,5,3,7,5],[0,8,7,0,7,1,1,7,5],[9,0,3,9,3,5,5,3,7],[9,8,7,5,9,7],[5,8,4,5,10,8,10,11,8],[5,0,4,5,11,0,5,10,11,11,3,0],[0,1,9,8,4,10,8,10,11,10,4,5],[10,11,4,10,4,5,11,3,4,9,4,1,3,1,4],[2,5,1,2,8,5,2,11,8,4,5,8],[0,4,11,0,11,3,4,5,11,2,11,1,5,1,11],[0,2,5,0,5,9,2,11,5,4,5,8,11,8,5],[9,4,5,2,11,3],[2,5,10,3,5,2,3,4,5,3,8,4],[5,10,2,5,2,4,4,2,0],[3,10,2,3,5,10,3,8,5,4,5,8,0,1,9],[5,10,2,5,2,4,1,9,2,9,4,2],[8,4,5,8,5,3,3,5,1],[0,4,5,1,0,5],[8,4,5,8,5,3,9,0,5,0,3,5],[9,4,5],[4,11,7,4,9,11,9,10,11],[0,8,3,4,9,7,9,11,7,9,10,11],[1,10,11,1,11,4,1,4,0,7,4,11],[3,1,4,3,4,8,1,10,4,7,4,11,10,11,4],[4,11,7,9,11,4,9,2,11,9,1,2],[9,7,4,9,11,7,9,1,11,2,11,1,0,8,3],[11,7,4,11,4,2,2,4,0],[11,7,4,11,4,2,8,3,4,3,2,4],[2,9,10,2,7,9,2,3,7,7,4,9],[9,10,7,9,7,4,10,2,7,8,7,0,2,0,7],[3,7,10,3,10,2,7,4,10,1,10,0,4,0,10],[1,10,2,8,7,4],[4,9,1,4,1,7,7,1,3],[4,9,1,4,1,7,0,8,1,8,7,1],[4,0,3,7,4,3],[4,8,7],[9,10,8,10,11,8],[3,0,9,3,9,11,11,9,10],[0,1,10,0,10,8,8,10,11],[3,1,10,11,3,10],[1,2,11,1,11,9,9,11,8],[3,0,9,3,9,11,1,2,9,2,11,9],[0,2,11,8,0,11],[3,2,11],[2,3,8,2,8,10,10,8,9],[9,10,2,0,9,2],[2,3,8,2,8,10,0,1,8,1,10,8],[1,10,2],[1,3,8,9,1,8],[0,9,1],[0,3,8],[]]
const CUBE_VERTS: Array<[number, number, number]> = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]]
const EDGE_INDEX: Array<[number, number]> = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]

export interface MarchingCubesMesh {
  positions: Float32Array
  indices: Uint32Array
}

class GrowableFloat32 {
  private buf: Float32Array
  length = 0

  constructor(initialCapacity = 16384) {
    this.buf = new Float32Array(initialCapacity)
  }

  push3(x: number, y: number, z: number): void {
    if (this.length + 3 > this.buf.length) {
      const next = new Float32Array(this.buf.length * 2)
      next.set(this.buf)
      this.buf = next
    }
    this.buf[this.length++] = x
    this.buf[this.length++] = y
    this.buf[this.length++] = z
  }

  toFloat32Array(): Float32Array {
    return this.buf.slice(0, this.length)
  }
}

class GrowableUint32 {
  private buf: Uint32Array
  length = 0

  constructor(initialCapacity = 32768) {
    this.buf = new Uint32Array(initialCapacity)
  }

  push3(a: number, b: number, c: number): void {
    if (this.length + 3 > this.buf.length) {
      const next = new Uint32Array(this.buf.length * 2)
      next.set(this.buf)
      this.buf = next
    }
    this.buf[this.length++] = a
    this.buf[this.length++] = b
    this.buf[this.length++] = c
  }

  toUint32Array(): Uint32Array {
    return this.buf.slice(0, this.length)
  }
}

/**
 * Watertight streaming marching cubes over consecutive Z-slab chunks.
 * Only holds edge-vertex IDs for two adjacent Z-planes at any time (~<100 KB),
 * automatically welding vertices across slab boundaries.
 */
export class MarchingCubesStream {
  private readonly nx: number
  private readonly ny: number
  private readonly iso: number
  private readonly minX: number
  private readonly minY: number
  private readonly minZ: number
  private readonly stepX: number
  private readonly stepY: number
  private readonly stepZ: number

  private readonly positions = new GrowableFloat32()
  private readonly indices = new GrowableUint32()
  private curPlaneEdges = new Map<number, number>()
  private nextPlaneEdges = new Map<number, number>()
  private readonly vertEdges = new Map<number, number>()
  private readonly grid = new Float32Array(8)
  private readonly edgeVertIds = new Int32Array(12)
  private expectedNextZ: number | null = null

  constructor(
    nx: number,
    ny: number,
    iso: number,
    minX: number,
    minY: number,
    minZ: number,
    stepX: number,
    stepY = stepX,
    stepZ = stepX,
  ) {
    this.nx = nx
    this.ny = ny
    this.iso = iso
    this.minX = minX
    this.minY = minY
    this.minZ = minZ
    this.stepX = stepX
    this.stepY = stepY
    this.stepZ = stepZ
  }

  private emitVertex(wx: number, wy: number, wz: number): number {
    const id = this.positions.length / 3
    this.positions.push3(wx, wy, wz)
    return id
  }

  private getEdgeVertex(
    edgeIdx: number,
    x: number,
    y: number,
    zGlobal: number,
  ): number {
    const nx = this.nx
    let map: Map<number, number>
    let key: number

    switch (edgeIdx) {
      case 0:
        map = this.curPlaneEdges
        key = (y * nx + x) * 2
        break
      case 1:
        map = this.curPlaneEdges
        key = (y * nx + (x + 1)) * 2 + 1
        break
      case 2:
        map = this.curPlaneEdges
        key = ((y + 1) * nx + x) * 2
        break
      case 3:
        map = this.curPlaneEdges
        key = (y * nx + x) * 2 + 1
        break
      case 4:
        map = this.nextPlaneEdges
        key = (y * nx + x) * 2
        break
      case 5:
        map = this.nextPlaneEdges
        key = (y * nx + (x + 1)) * 2 + 1
        break
      case 6:
        map = this.nextPlaneEdges
        key = ((y + 1) * nx + x) * 2
        break
      case 7:
        map = this.nextPlaneEdges
        key = (y * nx + x) * 2 + 1
        break
      case 8:
        map = this.vertEdges
        key = y * nx + x
        break
      case 9:
        map = this.vertEdges
        key = y * nx + (x + 1)
        break
      case 10:
        map = this.vertEdges
        key = (y + 1) * nx + (x + 1)
        break
      default:
        map = this.vertEdges
        key = (y + 1) * nx + x
        break
    }

    const hit = map.get(key)
    if (hit !== undefined) return hit

    const [a, b] = EDGE_INDEX[edgeIdx]!
    const va = this.grid[a]!
    const vb = this.grid[b]!
    const [ax, ay, az] = CUBE_VERTS[a]!
    const [bx, by, bz] = CUBE_VERTS[b]!
    const t = va - vb === 0 ? 0 : va / (va - vb)

    const px = x + ax + t * (bx - ax)
    const py = y + ay + t * (by - ay)
    const pz = zGlobal + az + t * (bz - az)

    const id = this.emitVertex(
      this.minX + px * this.stepX,
      this.minY + py * this.stepY,
      this.minZ + pz * this.stepZ,
    )
    map.set(key, id)
    return id
  }

  /**
   * Append one Z-slab of `slabNz` slices (`slabNz - 1` cell layers) starting at
   * global slice index `zStartGlobal`. For consecutive slabs, slice `0` of slab
   * `k+1` must equal the final slice (`slabNz - 1`) of slab `k`.
   */
  appendSlab(volume: Float32Array, slabNz: number, zStartGlobal: number): void {
    const nx = this.nx
    const ny = this.ny
    const slice = nx * ny
    if (slabNz < 2) return
    if (volume.length < slice * slabNz) {
      throw new Error('Density slab is smaller than nx*ny*slabNz.')
    }
    if (this.expectedNextZ !== null && this.expectedNextZ !== zStartGlobal) {
      // Discontinuous jump — boundary cache is no longer valid.
      this.curPlaneEdges.clear()
    }

    const iso = this.iso
    const grid = this.grid
    const edgeVertIds = this.edgeVertIds

    for (let zl = 0; zl < slabNz - 1; zl++) {
      const zGlobal = zStartGlobal + zl
      const z0 = zl * slice
      const z1 = (zl + 1) * slice
      this.nextPlaneEdges.clear()
      this.vertEdges.clear()

      for (let y = 0; y < ny - 1; y++) {
        const y0 = y * nx
        const y1 = (y + 1) * nx
        for (let x = 0; x < nx - 1; x++) {
          const s0 = volume[z0 + y0 + x]! - iso
          const s1 = volume[z0 + y0 + x + 1]! - iso
          const s2 = volume[z0 + y1 + x + 1]! - iso
          const s3 = volume[z0 + y1 + x]! - iso
          const s4 = volume[z1 + y0 + x]! - iso
          const s5 = volume[z1 + y0 + x + 1]! - iso
          const s6 = volume[z1 + y1 + x + 1]! - iso
          const s7 = volume[z1 + y1 + x]! - iso

          let cubeIndex = 0
          if (s0 > 0) cubeIndex |= 1
          if (s1 > 0) cubeIndex |= 2
          if (s2 > 0) cubeIndex |= 4
          if (s3 > 0) cubeIndex |= 8
          if (s4 > 0) cubeIndex |= 16
          if (s5 > 0) cubeIndex |= 32
          if (s6 > 0) cubeIndex |= 64
          if (s7 > 0) cubeIndex |= 128

          const edgeMask = EDGE_TABLE[cubeIndex]!
          if (edgeMask === 0) continue

          grid[0] = s0
          grid[1] = s1
          grid[2] = s2
          grid[3] = s3
          grid[4] = s4
          grid[5] = s5
          grid[6] = s6
          grid[7] = s7

          for (let i = 0; i < 12; i++) {
            if (edgeMask & (1 << i)) {
              edgeVertIds[i] = this.getEdgeVertex(i, x, y, zGlobal)
            }
          }

          const tris = TRI_TABLE[cubeIndex]!
          for (let i = 0; i + 2 < tris.length; i += 3) {
            const v0 = edgeVertIds[tris[i]!]!
            const v1 = edgeVertIds[tris[i + 1]!]!
            const v2 = edgeVertIds[tris[i + 2]!]!
            // Reverse TRI_TABLE winding because cubeIndex marks inside (value > iso),
            // so swapping (1, 2) produces outward-facing CCW triangles.
            this.indices.push3(v0, v2, v1)
          }
        }
      }

      // Advance sliding 2-slice cache: drop finished z slice immediately.
      const prev = this.curPlaneEdges
      this.curPlaneEdges = this.nextPlaneEdges
      this.nextPlaneEdges = prev
    }

    this.expectedNextZ = zStartGlobal + slabNz - 1
  }

  finish(): MarchingCubesMesh {
    this.curPlaneEdges.clear()
    this.nextPlaneEdges.clear()
    this.vertEdges.clear()
    return {
      positions: this.positions.toFloat32Array(),
      indices: this.indices.toUint32Array(),
    }
  }
}

/**
 * Extract a triangle mesh from a 3D density box (nx × ny × nz), indexed
 * z * (nx * ny) + y * nx + x (x fastest).
 * Corners with (value - iso) > 0 are inside; triangle winding is outward-facing.
 */
export function marchingCubesBox(
  volume: Float32Array,
  nx: number,
  ny: number,
  nz: number,
  iso: number,
  minX: number,
  minY: number,
  minZ: number,
  stepX: number,
  stepY = stepX,
  stepZ = stepX,
): MarchingCubesMesh {
  const stream = new MarchingCubesStream(
    nx,
    ny,
    iso,
    minX,
    minY,
    minZ,
    stepX,
    stepY,
    stepZ,
  )
  stream.appendSlab(volume, nz, 0)
  return stream.finish()
}

/**
 * Extract a triangle mesh from a cubic density volume.
 * volume indexed as z * res² + y * res + x (x fastest).
 */
export function marchingCubes(
  volume: Float32Array,
  resolution: number,
  iso: number,
  minBound = -0.87,
  maxBound = 0.87,
): MarchingCubesMesh {
  const step = (maxBound - minBound) / Math.max(1, resolution - 1)
  return marchingCubesBox(
    volume,
    resolution,
    resolution,
    resolution,
    iso,
    minBound,
    minBound,
    minBound,
    step,
  )
}

function taubinPass(
  positions: Float32Array,
  indices: Uint32Array,
  accum: Float32Array,
  counts: Uint32Array,
  vertCount: number,
  weight: number,
): void {
  accum.fill(0)
  counts.fill(0)
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i]!
    const b = indices[i + 1]!
    const c = indices[i + 2]!
    const ax = positions[a * 3]!
    const ay = positions[a * 3 + 1]!
    const az = positions[a * 3 + 2]!
    const bx = positions[b * 3]!
    const by = positions[b * 3 + 1]!
    const bz = positions[b * 3 + 2]!
    const cx = positions[c * 3]!
    const cy = positions[c * 3 + 1]!
    const cz = positions[c * 3 + 2]!

    accum[a * 3]! += bx + cx
    accum[a * 3 + 1]! += by + cy
    accum[a * 3 + 2]! += bz + cz
    counts[a]! += 2

    accum[b * 3]! += ax + cx
    accum[b * 3 + 1]! += ay + cy
    accum[b * 3 + 2]! += az + cz
    counts[b]! += 2

    accum[c * 3]! += ax + bx
    accum[c * 3 + 1]! += ay + by
    accum[c * 3 + 2]! += az + bz
    counts[c]! += 2
  }
  for (let v = 0; v < vertCount; v++) {
    const n = counts[v]!
    if (n === 0) continue
    const inv = 1 / n
    const o = v * 3
    positions[o]! += weight * (accum[o]! * inv - positions[o]!)
    positions[o + 1]! += weight * (accum[o + 1]! * inv - positions[o + 1]!)
    positions[o + 2]! += weight * (accum[o + 2]! * inv - positions[o + 2]!)
  }
}

/**
 * Non-shrinking Taubin smoothing (alternating positive lambda and negative mu
 * Laplacian steps) to suppress marching-cubes stair-stepping without eroding features.
 */
export function taubinSmooth(
  positions: Float32Array,
  indices: Uint32Array,
  iterations = 4,
  lambda = 0.5,
  mu = -0.53,
): void {
  const vertCount = positions.length / 3
  if (vertCount < 3 || indices.length < 3 || iterations <= 0) return

  const accum = new Float32Array(vertCount * 3)
  const counts = new Uint32Array(vertCount)

  for (let it = 0; it < iterations; it++) {
    taubinPass(positions, indices, accum, counts, vertCount, lambda)
    taubinPass(positions, indices, accum, counts, vertCount, mu)
  }
}

/** Async Taubin smoothing that yields between passes so mobile browsers stay responsive. */
export async function taubinSmoothAsync(
  positions: Float32Array,
  indices: Uint32Array,
  iterations = 2,
  onYield?: () => Promise<void>,
  lambda = 0.5,
  mu = -0.53,
): Promise<void> {
  const vertCount = positions.length / 3
  if (vertCount < 3 || indices.length < 3 || iterations <= 0) return

  const accum = new Float32Array(vertCount * 3)
  const counts = new Uint32Array(vertCount)

  for (let it = 0; it < iterations; it++) {
    taubinPass(positions, indices, accum, counts, vertCount, lambda)
    if (onYield) await onYield()
    taubinPass(positions, indices, accum, counts, vertCount, mu)
    if (onYield) await onYield()
  }
}

/**
 * Separable 2-pass [0.25, 0.5, 0.25] (= 5-tap binomial [1,4,6,4,1]/16) XY filter
 * on a single 2D slice (nx × ny), writing the result into `dst`.
 */
function smoothSliceXY(
  src: Float32Array,
  dst: Float32Array,
  tmp: Float32Array,
  nx: number,
  ny: number,
): void {
  // Pass 1+2 along X: 5-tap [1,4,6,4,1]/16 with clamped edges
  for (let y = 0; y < ny; y++) {
    const row = y * nx
    for (let x = 0; x < nx; x++) {
      const xm2 = x >= 2 ? x - 2 : 0
      const xm1 = x >= 1 ? x - 1 : 0
      const xp1 = x + 1 < nx ? x + 1 : nx - 1
      const xp2 = x + 2 < nx ? x + 2 : nx - 1
      tmp[row + x] =
        (src[row + xm2]! +
          4 * src[row + xm1]! +
          6 * src[row + x]! +
          4 * src[row + xp1]! +
          src[row + xp2]!) *
        0.0625
    }
  }
  // Pass 1+2 along Y: 5-tap [1,4,6,4,1]/16 with clamped edges
  for (let y = 0; y < ny; y++) {
    const ym2 = (y >= 2 ? y - 2 : 0) * nx
    const ym1 = (y >= 1 ? y - 1 : 0) * nx
    const y0 = y * nx
    const yp1 = (y + 1 < ny ? y + 1 : ny - 1) * nx
    const yp2 = (y + 2 < ny ? y + 2 : ny - 1) * nx
    for (let x = 0; x < nx; x++) {
      dst[y0 + x] =
        (tmp[ym2 + x]! +
          4 * tmp[ym1 + x]! +
          6 * tmp[y0 + x]! +
          4 * tmp[yp1 + x]! +
          tmp[yp2 + x]!) *
        0.0625
    }
  }
}

/**
 * Low-RAM streaming 3D separable binomial smoother ([1,4,6,4,1]/16 along X, Y, Z,
 * matching 2 passes of [0.25, 0.5, 0.25] / Gaussian σ ≈ 0.71) that feeds smoothed
 * consecutive Z-slice pairs directly into a MarchingCubesStream using a fixed
 * 5-slice ring buffer (~1.5 MB at 256²).
 */
export class StreamingVolumeSmoother {
  private readonly nx: number
  private readonly ny: number
  private readonly sliceLen: number
  private readonly mc: MarchingCubesStream
  private readonly ring: Float32Array[]
  private readonly xyTmp: Float32Array
  private readonly pairBuf: Float32Array
  private received = 0
  private emitted = 0

  constructor(nx: number, ny: number, mc: MarchingCubesStream) {
    this.nx = nx
    this.ny = ny
    this.sliceLen = nx * ny
    this.mc = mc
    this.ring = Array.from({ length: 5 }, () => new Float32Array(this.sliceLen))
    this.xyTmp = new Float32Array(this.sliceLen)
    this.pairBuf = new Float32Array(this.sliceLen * 2)
  }

  private emitSmoothedZ(zOut: number, totalSlices: number): void {
    const n = this.sliceLen
    const clampZ = (z: number) => Math.max(0, Math.min(totalSlices - 1, z))
    const s0 = this.ring[clampZ(zOut - 2) % 5]!
    const s1 = this.ring[clampZ(zOut - 1) % 5]!
    const s2 = this.ring[clampZ(zOut) % 5]!
    const s3 = this.ring[clampZ(zOut + 1) % 5]!
    const s4 = this.ring[clampZ(zOut + 2) % 5]!

    const targetOff = this.emitted === 0 ? 0 : n
    if (this.emitted >= 2) {
      this.pairBuf.copyWithin(0, n, n * 2)
    }
    for (let i = 0; i < n; i++) {
      this.pairBuf[targetOff + i] =
        (s0[i]! + 4 * s1[i]! + 6 * s2[i]! + 4 * s3[i]! + s4[i]!) * 0.0625
    }
    this.emitted++
    if (this.emitted >= 2) {
      this.mc.appendSlab(this.pairBuf, 2, this.emitted - 2)
    }
  }

  /** Push the next raw Z-slice (length >= nx * ny) in global Z order. */
  pushSlice(rawSlice: Float32Array): void {
    const z = this.received
    const slot = this.ring[z % 5]!
    smoothSliceXY(rawSlice, slot, this.xyTmp, this.nx, this.ny)
    this.received++
    // Once z >= 2, slice (z - 2) has all 5 neighbors [z-4..z] available (clamped at 0).
    if (z >= 2) {
      this.emitSmoothedZ(z - 2, this.received + 10)
    }
  }

  /** Flush the final 2 boundary Z-slices after all input slices have been pushed. */
  flush(): void {
    const total = this.received
    if (total === 0) return
    while (this.emitted < total) {
      this.emitSmoothedZ(this.emitted, total)
    }
  }
}

/**
 * Remove tiny disconnected floating mesh fragments (< max(16, largest * minRatio)
 * vertices) via iterative union-find and compact vertex/index buffers.
 */
export function keepMainComponents(
  positions: Float32Array,
  indices: Uint32Array,
  minRatio = 0.01,
): MarchingCubesMesh {
  const vertCount = positions.length / 3
  if (vertCount < 3 || indices.length < 3) return { positions, indices }

  const parent = new Int32Array(vertCount)
  for (let i = 0; i < vertCount; i++) parent[i] = i

  const find = (x: number): number => {
    let r = x
    while (parent[r]! !== r) r = parent[r]!
    let cur = x
    while (parent[cur]! !== r) {
      const next = parent[cur]!
      parent[cur] = r
      cur = next
    }
    return r
  }

  for (let i = 0; i + 2 < indices.length; i += 3) {
    const ra = find(indices[i]!)
    const rb = find(indices[i + 1]!)
    const rc = find(indices[i + 2]!)
    if (ra !== rb) parent[rb] = ra
    if (ra !== rc) parent[rc] = ra
  }

  const counts = new Int32Array(vertCount)
  let maxComp = 0
  for (let i = 0; i < vertCount; i++) {
    const r = find(i)
    const c = (counts[r] = counts[r]! + 1)
    if (c > maxComp) maxComp = c
  }

  const threshold = Math.max(16, Math.floor(maxComp * minRatio))
  // Fast path: everything kept (single component or all components above threshold).
  let allKept = true
  for (let i = 0; i < vertCount; i++) {
    if (counts[parent[i]!]! < threshold) {
      allKept = false
      break
    }
  }
  if (allKept) return { positions, indices }

  const remap = new Int32Array(vertCount)
  remap.fill(-1)
  let newVertCount = 0
  let keptIndexCount = 0
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i]!
    if (counts[parent[a]!]! < threshold) continue
    const b = indices[i + 1]!
    const c = indices[i + 2]!
    if (remap[a] === -1) remap[a] = newVertCount++
    if (remap[b] === -1) remap[b] = newVertCount++
    if (remap[c] === -1) remap[c] = newVertCount++
    keptIndexCount += 3
  }
  if (newVertCount < 3 || keptIndexCount < 3) return { positions, indices }

  const outPos = new Float32Array(newVertCount * 3)
  for (let i = 0; i < vertCount; i++) {
    const nv = remap[i]!
    if (nv < 0) continue
    outPos[nv * 3] = positions[i * 3]!
    outPos[nv * 3 + 1] = positions[i * 3 + 1]!
    outPos[nv * 3 + 2] = positions[i * 3 + 2]!
  }
  const outIdx = new Uint32Array(keptIndexCount)
  let w = 0
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i]!
    if (counts[parent[a]!]! < threshold) continue
    outIdx[w++] = remap[a]!
    outIdx[w++] = remap[indices[i + 1]!]!
    outIdx[w++] = remap[indices[i + 2]!]!
  }
  return { positions: outPos, indices: outIdx }
}

/**
 * Feature-preserving bilateral face-normal denoising (Zheng et al.) + vertex
 * position update (Sun et al.). Flattens marching-cubes & triplane surface noise
 * on smooth regions (cheeks, limbs, torso) while keeping sharp creases and spikes.
 */
export async function bilateralNormalSmoothAsync(
  positions: Float32Array,
  indices: Uint32Array,
  normalIters = 4,
  posIters = 4,
  sigmaS = 0.35,
  onYield?: () => Promise<void>,
): Promise<void> {
  const vertCount = positions.length / 3
  const faceCount = Math.floor(indices.length / 3)
  if (vertCount < 3 || faceCount < 2 || (normalIters <= 0 && posIters <= 0)) {
    return
  }

  // Build face-to-face adjacency across shared undirected edges using an open-addressed hash table.
  // Each triangle has 3 edges; in a closed manifold mesh each edge appears twice.
  const edgeCount = faceCount * 3
  let tableSize = 1
  while (tableSize < edgeCount * 2) tableSize <<= 1
  const mask = tableSize - 1
  const edgeKeys = new Float64Array(tableSize)
  edgeKeys.fill(-1)
  const edgeFace = new Int32Array(tableSize)

  // Flat adjacency list: up to 3 neighbors per face (faceCount * 3).
  const adjFaces = new Int32Array(faceCount * 3)
  adjFaces.fill(-1)
  const adjCount = new Uint8Array(faceCount)

  const insertEdge = (u: number, v: number, f: number) => {
    const lo = u < v ? u : v
    const hi = u < v ? v : u
    // Unique exact integer key (up to 2^53): vertCount is ~50k-200k << 2^26.
    const key = lo * 4194304 + hi
    let h = ((lo * 73856093) ^ (hi * 19349663)) & mask
    while (true) {
      const k = edgeKeys[h]!
      if (k === -1) {
        edgeKeys[h] = key
        edgeFace[h] = f
        return
      }
      if (k === key) {
        const other = edgeFace[h]!
        if (other >= 0 && other !== f) {
          const cf = adjCount[f]!
          if (cf < 3) {
            adjFaces[f * 3 + cf] = other
            adjCount[f] = cf + 1
          }
          const co = adjCount[other]!
          if (co < 3) {
            adjFaces[other * 3 + co] = f
            adjCount[other] = co + 1
          }
          edgeFace[h] = -2 // mark paired
        }
        return
      }
      h = (h + 1) & mask
    }
  }

  for (let f = 0; f < faceCount; f++) {
    const a = indices[f * 3]!
    const b = indices[f * 3 + 1]!
    const c = indices[f * 3 + 2]!
    insertEdge(a, b, f)
    insertEdge(b, c, f)
    insertEdge(c, a, f)
  }

  // Compute initial face normals and areas.
  let fnCur = new Float32Array(faceCount * 3)
  let fnNext = new Float32Array(faceCount * 3)
  const areas = new Float32Array(faceCount)
  for (let f = 0; f < faceCount; f++) {
    const a = indices[f * 3]! * 3
    const b = indices[f * 3 + 1]! * 3
    const c = indices[f * 3 + 2]! * 3
    const abx = positions[b]! - positions[a]!
    const aby = positions[b + 1]! - positions[a + 1]!
    const abz = positions[b + 2]! - positions[a + 2]!
    const acx = positions[c]! - positions[a]!
    const acy = positions[c + 1]! - positions[a + 1]!
    const acz = positions[c + 2]! - positions[a + 2]!
    const nx = aby * acz - abz * acy
    const ny = abz * acx - abx * acz
    const nz = abx * acy - aby * acx
    const len = Math.hypot(nx, ny, nz)
    areas[f] = 0.5 * len
    if (len > 1e-10) {
      fnCur[f * 3] = nx / len
      fnCur[f * 3 + 1] = ny / len
      fnCur[f * 3 + 2] = nz / len
    }
  }

  if (onYield) await onYield()

  // Bilateral filter on face normals.
  const inv2s2 = 1 / (2 * sigmaS * sigmaS)
  for (let it = 0; it < normalIters; it++) {
    for (let f = 0; f < faceCount; f++) {
      const fo = f * 3
      const fx = fnCur[fo]!
      const fy = fnCur[fo + 1]!
      const fz = fnCur[fo + 2]!
      const af = areas[f]!
      let ax = fx * af
      let ay = fy * af
      let az = fz * af
      const cnt = adjCount[f]!
      for (let k = 0; k < cnt; k++) {
        const nb = adjFaces[fo + k]!
        if (nb < 0) continue
        const no = nb * 3
        const nx = fnCur[no]!
        const ny = fnCur[no + 1]!
        const nz = fnCur[no + 2]!
        const dot = Math.max(-1, Math.min(1, fx * nx + fy * ny + fz * nz))
        const w = areas[nb]! * Math.exp(-2 * (1 - dot) * inv2s2)
        ax += nx * w
        ay += ny * w
        az += nz * w
      }
      const len = Math.hypot(ax, ay, az)
      if (len > 1e-10) {
        fnNext[fo] = ax / len
        fnNext[fo + 1] = ay / len
        fnNext[fo + 2] = az / len
      } else {
        fnNext[fo] = fx
        fnNext[fo + 1] = fy
        fnNext[fo + 2] = fz
      }
    }
    const swap = fnCur
    fnCur = fnNext
    fnNext = swap
    if (onYield) await onYield()
  }

  // Update vertex positions to align faces with filtered target normals.
  const deg = new Uint32Array(vertCount)
  for (let i = 0; i < indices.length; i++) {
    deg[indices[i]!] = deg[indices[i]!]! + 1
  }
  const delta = new Float32Array(vertCount * 3)

  for (let it = 0; it < posIters; it++) {
    delta.fill(0)
    for (let f = 0; f < faceCount; f++) {
      const ia = indices[f * 3]!
      const ib = indices[f * 3 + 1]!
      const ic = indices[f * 3 + 2]!
      const a = ia * 3
      const b = ib * 3
      const c = ic * 3
      const cx = (positions[a]! + positions[b]! + positions[c]!) / 3
      const cy = (positions[a + 1]! + positions[b + 1]! + positions[c + 1]!) / 3
      const cz = (positions[a + 2]! + positions[b + 2]! + positions[c + 2]!) / 3
      const nx = fnCur[f * 3]!
      const ny = fnCur[f * 3 + 1]!
      const nz = fnCur[f * 3 + 2]!

      const da = (cx - positions[a]!) * nx + (cy - positions[a + 1]!) * ny + (cz - positions[a + 2]!) * nz
      delta[a]! += da * nx
      delta[a + 1]! += da * ny
      delta[a + 2]! += da * nz

      const db = (cx - positions[b]!) * nx + (cy - positions[b + 1]!) * ny + (cz - positions[b + 2]!) * nz
      delta[b]! += db * nx
      delta[b + 1]! += db * ny
      delta[b + 2]! += db * nz

      const dc = (cx - positions[c]!) * nx + (cy - positions[c + 1]!) * ny + (cz - positions[c + 2]!) * nz
      delta[c]! += dc * nx
      delta[c + 1]! += dc * ny
      delta[c + 2]! += dc * nz
    }

    for (let v = 0; v < vertCount; v++) {
      const d = deg[v]!
      if (d === 0) continue
      const inv = 1 / d
      const o = v * 3
      positions[o]! += delta[o]! * inv
      positions[o + 1]! += delta[o + 1]! * inv
      positions[o + 2]! += delta[o + 2]! * inv
    }
    if (onYield) await onYield()
  }
}

export function bilateralNormalSmooth(
  positions: Float32Array,
  indices: Uint32Array,
  normalIters = 4,
  posIters = 4,
  sigmaS = 0.35,
): void {
  // Synchronous wrapper (promise resolves immediately with no onYield callback).
  void bilateralNormalSmoothAsync(positions, indices, normalIters, posIters, sigmaS)
}
