import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  MarchingCubesStream,
  StreamingVolumeSmoother,
  bilateralNormalSmoothAsync,
  keepMainComponents,
  marchingCubesBox,
  taubinSmooth,
  taubinSmoothAsync,
} from '../src/lib/marchingCubes.ts'

/** Build a smooth closed 3D implicit test volume (two merged spheres) well inside bounds. */
function buildTestVolume(nx: number, ny: number, nz: number): Float32Array {
  const vol = new Float32Array(nx * ny * nz)
  const slice = nx * ny
  for (let z = 0; z < nz; z++) {
    const wz = (z / (nz - 1)) * 2 - 1
    for (let y = 0; y < ny; y++) {
      const wy = (y / (ny - 1)) * 2 - 1
      for (let x = 0; x < nx; x++) {
        const wx = (x / (nx - 1)) * 2 - 1
        const d1 = Math.hypot(wx - 0.18, wy, wz - 0.12)
        const d2 = Math.hypot(wx + 0.22, wy - 0.1, wz + 0.18)
        // Positive (> iso=15) inside a sizable closed surface, negative outside
        const s1 = 80 * (0.55 - d1)
        const s2 = 80 * (0.48 - d2)
        vol[z * slice + y * nx + x] = Math.max(s1, s2)
      }
    }
  }
  return vol
}

/** Count open / non-manifold boundary edges (should be 0 for a closed watertight surface). */
function countBoundaryEdges(indices: Uint32Array): number {
  const edgeCounts = new Map<string, number>()
  const addEdge = (a: number, b: number) => {
    const lo = a < b ? a : b
    const hi = a < b ? b : a
    const key = `${lo}:${hi}`
    edgeCounts.set(key, (edgeCounts.get(key) ?? 0) + 1)
  }
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i]!
    const b = indices[i + 1]!
    const c = indices[i + 2]!
    addEdge(a, b)
    addEdge(b, c)
    addEdge(c, a)
  }
  let boundary = 0
  for (const count of edgeCounts.values()) {
    if (count !== 2) boundary++
  }
  return boundary
}

describe('MarchingCubesStream Z-slab chunking', () => {
  it('produces bit-for-bit identical watertight meshes across 1, 2, 4, and 8 Z-slabs', () => {
    const nx = 34
    const ny = 32
    const nz = 33
    const iso = 15
    const step = 1.74 / 32
    const fullVol = buildTestVolume(nx, ny, nz)
    const slice = nx * ny

    const baseline = marchingCubesBox(
      fullVol,
      nx,
      ny,
      nz,
      iso,
      -0.87,
      -0.87,
      -0.87,
      step,
    )
    assert.ok(baseline.positions.length > 300)
    assert.ok(baseline.indices.length > 300)
    assert.equal(
      countBoundaryEdges(baseline.indices),
      0,
      'baseline closed surface must be watertight (0 boundary edges)',
    )

    for (const slabCells of [16, 8, 4, 2]) {
      const stream = new MarchingCubesStream(
        nx,
        ny,
        iso,
        -0.87,
        -0.87,
        -0.87,
        step,
      )
      const totalCells = nz - 1
      for (let zStart = 0; zStart < totalCells; zStart += slabCells) {
        const cells = Math.min(slabCells, totalCells - zStart)
        const slabNz = cells + 1
        // Copy only this slab's slices (simulating low-RAM slab buffer)
        const slabBuf = fullVol.slice(
          zStart * slice,
          (zStart + slabNz) * slice,
        )
        stream.appendSlab(slabBuf, slabNz, zStart)
      }
      const chunked = stream.finish()

      assert.equal(
        chunked.positions.length,
        baseline.positions.length,
        `slabCells=${slabCells} vertex count mismatch`,
      )
      assert.equal(
        chunked.indices.length,
        baseline.indices.length,
        `slabCells=${slabCells} triangle index count mismatch`,
      )
      assert.equal(
        countBoundaryEdges(chunked.indices),
        0,
        `slabCells=${slabCells} must remain watertight across slab seams`,
      )

      // Exact float/index identity with single-pass marchingCubesBox
      for (let i = 0; i < baseline.positions.length; i++) {
        assert.equal(chunked.positions[i], baseline.positions[i])
      }
      for (let i = 0; i < baseline.indices.length; i++) {
        assert.equal(chunked.indices[i], baseline.indices[i])
      }
    }
  })

  it('taubinSmoothAsync matches sync taubinSmooth and yields between passes', async () => {
    const vol = buildTestVolume(20, 20, 20)
    const meshA = marchingCubesBox(vol, 20, 20, 20, 15, -0.87, -0.87, -0.87, 0.09)
    const meshB = {
      positions: Float32Array.from(meshA.positions),
      indices: Uint32Array.from(meshA.indices),
    }

    taubinSmooth(meshA.positions, meshA.indices, 2)
    let yields = 0
    await taubinSmoothAsync(meshB.positions, meshB.indices, 2, async () => {
      yields++
    })

    assert.equal(yields, 4, '2 iterations × (lambda + mu) = 4 yield points')
    for (let i = 0; i < meshA.positions.length; i++) {
      assert.ok(Math.abs(meshA.positions[i]! - meshB.positions[i]!) < 1e-6)
    }
  })

  it('StreamingVolumeSmoother produces watertight meshes matching full-volume 5-tap smoothing', () => {
    const nx = 24
    const ny = 24
    const nz = 24
    const vol = buildTestVolume(nx, ny, nz)
    const slice = nx * ny
    const step = 1.74 / 23

    // Reference full-volume 5-tap binomial [1,4,6,4,1]/16 smoothing along X, Y, Z
    const smoothAxis = (src: Float32Array, axis: 0 | 1 | 2): Float32Array => {
      const dst = new Float32Array(src.length)
      for (let z = 0; z < nz; z++) {
        for (let y = 0; y < ny; y++) {
          for (let x = 0; x < nx; x++) {
            const get = (dx: number, dy: number, dz: number) => {
              const cx = Math.max(0, Math.min(nx - 1, x + dx))
              const cy = Math.max(0, Math.min(ny - 1, y + dy))
              const cz = Math.max(0, Math.min(nz - 1, z + dz))
              return src[cz * slice + cy * nx + cx]!
            }
            const o = z * slice + y * nx + x
            if (axis === 0) {
              dst[o] =
                (get(-2, 0, 0) + 4 * get(-1, 0, 0) + 6 * get(0, 0, 0) + 4 * get(1, 0, 0) + get(2, 0, 0)) *
                0.0625
            } else if (axis === 1) {
              dst[o] =
                (get(0, -2, 0) + 4 * get(0, -1, 0) + 6 * get(0, 0, 0) + 4 * get(0, 1, 0) + get(0, 2, 0)) *
                0.0625
            } else {
              dst[o] =
                (get(0, 0, -2) + 4 * get(0, 0, -1) + 6 * get(0, 0, 0) + 4 * get(0, 0, 1) + get(0, 0, 2)) *
                0.0625
            }
          }
        }
      }
      return dst
    }
    const refVol = smoothAxis(smoothAxis(smoothAxis(vol, 0), 1), 2)
    const refMesh = marchingCubesBox(refVol, nx, ny, nz, 20, -0.87, -0.87, -0.87, step)

    const stream = new MarchingCubesStream(nx, ny, 20, -0.87, -0.87, -0.87, step)
    const smoother = new StreamingVolumeSmoother(nx, ny, stream)
    for (let z = 0; z < nz; z++) {
      smoother.pushSlice(vol.subarray(z * slice, (z + 1) * slice))
    }
    smoother.flush()
    const streamedMesh = stream.finish()

    assert.equal(streamedMesh.positions.length, refMesh.positions.length)
    assert.equal(streamedMesh.indices.length, refMesh.indices.length)
    assert.equal(countBoundaryEdges(streamedMesh.indices), 0)
    for (let i = 0; i < refMesh.positions.length; i++) {
      assert.ok(Math.abs(streamedMesh.positions[i]! - refMesh.positions[i]!) < 1e-6)
    }
  })

  it('keepMainComponents drops tiny floating fragments and bilateralNormalSmoothAsync smooths noise', async () => {
    const vol = buildTestVolume(22, 22, 22)
    const main = marchingCubesBox(vol, 22, 22, 22, 20, -0.87, -0.87, -0.87, 0.08)
    const mainVerts = main.positions.length / 3
    // Append a disconnected 3-vertex floating dust triangle
    const combinedPos = new Float32Array((mainVerts + 3) * 3)
    combinedPos.set(main.positions)
    combinedPos.set([0.8, 0.8, 0.8, 0.82, 0.8, 0.8, 0.8, 0.82, 0.8], main.positions.length)
    const combinedIdx = new Uint32Array(main.indices.length + 3)
    combinedIdx.set(main.indices)
    combinedIdx.set([mainVerts, mainVerts + 1, mainVerts + 2], main.indices.length)

    const cleaned = keepMainComponents(combinedPos, combinedIdx, 0.01)
    assert.equal(cleaned.positions.length, main.positions.length)
    assert.equal(cleaned.indices.length, main.indices.length)

    // Perturb vertices slightly and verify bilateral normal denoising runs & yields cleanly
    for (let i = 0; i < cleaned.positions.length; i++) {
      cleaned.positions[i]! += (((i * 1103515245) & 255) / 255 - 0.5) * 0.008
    }
    let yields = 0
    await bilateralNormalSmoothAsync(cleaned.positions, cleaned.indices, 3, 3, 0.35, async () => {
      yields++
    })
    assert.equal(yields, 7, '1 adjacency yield + 3 normal + 3 position yields')
    for (let i = 0; i < cleaned.positions.length; i++) {
      assert.ok(Number.isFinite(cleaned.positions[i]!))
    }
  })
})
