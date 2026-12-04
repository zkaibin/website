import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { marchingCubesBox } from '../src/lib/marchingCubes.ts'
import { decimateMeshQem } from '../src/lib/meshDecimate.ts'

function buildSphereMesh(res = 32) {
  const vol = new Float32Array(res * res * res)
  const slice = res * res
  for (let z = 0; z < res; z++) {
    const wz = -0.87 + (z / (res - 1)) * 1.74
    for (let y = 0; y < res; y++) {
      const wy = -0.87 + (y / (res - 1)) * 1.74
      for (let x = 0; x < res; x++) {
        const wx = -0.87 + (x / (res - 1)) * 1.74
        vol[z * slice + y * res + x] = 80 * (0.65 - Math.hypot(wx, wy, wz))
      }
    }
  }
  return marchingCubesBox(vol, res, res, res, 20, -0.87, -0.87, -0.87, 1.74 / (res - 1))
}

describe('decimateMeshQem', () => {
  it('simplifies a dense marching-cubes sphere while preserving manifoldness, radius, and vertex colors', () => {
    const mesh = buildSphereMesh(32)
    const origTris = mesh.indices.length / 3
    const origVerts = mesh.positions.length / 3
    const colors = new Float32Array(origVerts * 3)
    for (let i = 0; i < origVerts; i++) {
      const x = mesh.positions[i * 3]!
      colors[i * 3] = Math.max(0, Math.min(1, 0.5 + x))
      colors[i * 3 + 1] = 0.4
      colors[i * 3 + 2] = 0.7
    }

    const target = Math.floor(origTris * 0.35)
    const dec = decimateMeshQem({
      positions: mesh.positions,
      indices: mesh.indices,
      colors,
      targetTriangles: target,
    })

    assert.equal(dec.originalTriangles, origTris)
    assert.ok(
      dec.finalTriangles <= target + 4 && dec.finalTriangles >= target * 0.7,
      `expected ~${target} tris, got ${dec.finalTriangles}`,
    )
    assert.ok(dec.colors && dec.colors.length === dec.positions.length)

    // Verify spherical radius (~0.40) and outward orientation are preserved
    const vCount = dec.positions.length / 3
    let meanR = 0
    for (let i = 0; i < vCount; i++) {
      const x = dec.positions[i * 3]!
      const y = dec.positions[i * 3 + 1]!
      const z = dec.positions[i * 3 + 2]!
      assert.ok(Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z))
      meanR += Math.hypot(x, y, z)
      assert.ok(dec.colors[i * 3]! >= 0 && dec.colors[i * 3]! <= 1)
    }
    meanR /= vCount
    assert.ok(Math.abs(meanR - 0.4) < 0.025, `expected radius ~0.40, got ${meanR}`)

    // Verify closed 2-manifold topology (every undirected edge shared by exactly 2 faces)
    const edgeCounts = new Map<number, number>()
    let outwardFaces = 0
    for (let f = 0; f < dec.finalTriangles; f++) {
      const a = dec.indices[f * 3]!
      const b = dec.indices[f * 3 + 1]!
      const c = dec.indices[f * 3 + 2]!
      assert.ok(a !== b && b !== c && c !== a)
      for (const [u, v] of [
        [a, b],
        [b, c],
        [c, a],
      ] as const) {
        const key = u < v ? u * 4194304 + v : v * 4194304 + u
        edgeCounts.set(key, (edgeCounts.get(key) ?? 0) + 1)
      }
      const ax = dec.positions[a * 3]!
      const ay = dec.positions[a * 3 + 1]!
      const az = dec.positions[a * 3 + 2]!
      const bx = dec.positions[b * 3]!
      const by = dec.positions[b * 3 + 1]!
      const bz = dec.positions[b * 3 + 2]!
      const cx = dec.positions[c * 3]!
      const cy = dec.positions[c * 3 + 1]!
      const cz = dec.positions[c * 3 + 2]!
      const nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay)
      const ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az)
      const nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
      const dot = nx * (ax + bx + cx) + ny * (ay + by + cy) + nz * (az + bz + cz)
      if (dot > 0) outwardFaces++
    }

    assert.equal(outwardFaces, dec.finalTriangles, 'all faces should remain outward-facing')
    let nonManifold = 0
    for (const cnt of edgeCounts.values()) {
      if (cnt !== 2) nonManifold++
    }
    assert.equal(nonManifold, 0, `expected closed manifold mesh, found ${nonManifold} non-manifold edges`)
  })

  it('passes through small meshes unchanged when already under targetTriangles', () => {
    const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1])
    const indices = new Uint32Array([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3])
    const res = decimateMeshQem({ positions, indices, targetTriangles: 100 })
    assert.equal(res.finalTriangles, 4)
    assert.equal(res.positions.length, positions.length)
  })
})
