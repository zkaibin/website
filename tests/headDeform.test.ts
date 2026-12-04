import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { smoothHeadDeform } from '../src/lib/headDeform.ts'
import { alignFrontCamera } from '../src/lib/meshPostProcess.ts'
import { marchingCubesBox } from '../src/lib/marchingCubes.ts'

function buildHeadMesh() {
  const n = 40
  const vol = new Float32Array(n * n * n)
  const slice = n * n
  for (let z = 0; z < n; z++) {
    const wz = -0.87 + (z / (n - 1)) * 1.74
    for (let y = 0; y < n; y++) {
      const wy = -0.87 + (y / (n - 1)) * 1.74
      for (let x = 0; x < n; x++) {
        const wx = -0.87 + (x / (n - 1)) * 1.74
        const d = Math.hypot(wx - 0.05, wy * 1.7, wz - 0.2)
        vol[z * slice + y * n + x] = 80 * (0.5 - d)
      }
    }
  }
  return marchingCubesBox(vol, n, n, n, 20, -0.87, -0.87, -0.87, 1.74 / (n - 1))
}

/** Square projection alpha of side `size`, opaque where `keep(u, v)` is true. */
function alphaMask(size: number, keep: (u: number, v: number) => boolean): Uint8Array {
  const out = new Uint8Array(size * size)
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      out[y * size + x] = keep(x / (size - 1), y / (size - 1)) ? 255 : 0
    }
  }
  return out
}

const CONTOUR = (() => {
  const pts = new Float32Array(66)
  for (let k = 0; k < 33; k++) {
    const t = (k / 32) * Math.PI * 2
    pts[k * 2] = 0.5 + 0.04 * Math.cos(t)
    pts[k * 2 + 1] = 0.5 + 0.06 * Math.sin(t)
  }
  return pts
})()

describe('smoothHeadDeform', () => {
  it('leaves the mesh untouched when the whole head projects inside the target', () => {
    const mesh = buildHeadMesh()
    const before = Float32Array.from(mesh.positions)
    const opaque = alphaMask(256, () => true)
    smoothHeadDeform(mesh.positions, mesh.indices, opaque, 256, CONTOUR)
    for (let i = 0; i < before.length; i++) assert.equal(mesh.positions[i], before[i])
  })

  it('reports the camera distance its projection parameters were solved for', () => {
    const mesh = buildHeadMesh()
    const narrow = alphaMask(256, (u, v) => Math.hypot(u - 0.5, (v - 0.5) * 1.4) < 0.22)
    const { u, v, params } = alignFrontCamera(mesh.positions, narrow, 256, 1.9)
    assert.ok(params.camDist > 0)
    for (let i = 0; i < u.length; i++) {
      const x = mesh.positions[i * 3]!
      const y = mesh.positions[i * 3 + 1]!
      const z = mesh.positions[i * 3 + 2]!
      const denom = Math.max(0.25, params.camDist - x)
      const expectU = (y / denom) * params.sc + params.du
      const expectV = (-z / denom) * params.sc + params.dv
      assert.ok(Math.abs(u[i]! - expectU) < 1e-5, 'u must follow the reported camera')
      assert.ok(Math.abs(v[i]! - expectV) < 1e-5, 'v must follow the reported camera')
    }
  })

  it('moves outside head vertices inward with bounded, finite displacement', () => {
    const mesh = buildHeadMesh()
    const before = Float32Array.from(mesh.positions)
    const narrow = alphaMask(256, (u, v) => Math.hypot(u - 0.5, (v - 0.5) * 1.4) < 0.22)
    smoothHeadDeform(mesh.positions, mesh.indices, narrow, 256, CONTOUR)
    let moved = 0
    for (let i = 0; i < before.length; i++) {
      assert.ok(Number.isFinite(mesh.positions[i]!), 'position must stay finite')
      const d = Math.abs(mesh.positions[i]! - before[i]!)
      assert.ok(d <= 0.05 + 1e-6, `displacement ${d} exceeds the 0.05 cap`)
      if (d > 1e-6) moved++
    }
    assert.ok(moved > 0, 'vertices projecting outside the target should move')
  })
})
