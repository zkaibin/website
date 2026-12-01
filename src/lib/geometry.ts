import * as THREE from 'three'
import { sampleDepth } from './occlusion'

export interface DepthMeshOptions {
  depth: Float32Array
  depthWidth: number
  depthHeight: number
  /** World width of the mesh (height derived from aspect) */
  worldWidth?: number
  /** How strongly depth displaces along camera-facing Z */
  depthScale?: number
  /** Grid resolution for triangulation (independent of depth map) */
  grid?: number
  /**
   * When true, discard triangles that cross steep depth jumps (holes instead of stretch).
   * When false, keep all triangles (legacy MVP rubber-sheet).
   */
  tearSteep?: boolean
  /** Max Z jump as fraction of depthScale to keep a triangle (tear mode) */
  tearThreshold?: number
  /** Optional per-grid mask: if center sample > 0.5, drop triangle (FG-only holes) */
  dropMask?: Float32Array
  dropMaskWidth?: number
  dropMaskHeight?: number
  /**
   * When true with dropMask, also drop if any cell corner is masked —
   * reduces sawtooth stubs on coarse mobile grids.
   */
  dropSampleCorners?: boolean
  /** Z bias added to all vertices (background layer sits farther) */
  zBias?: number
}

/**
 * Build a textured displacement mesh from a depth map.
 * Depth is treated as relative disparity: higher = closer (pushed toward camera).
 */
export function buildDepthGeometry(options: DepthMeshOptions): THREE.BufferGeometry {
  const {
    depth,
    depthWidth,
    depthHeight,
    worldWidth = 2.4,
    depthScale = 0.55,
    grid = 192,
    tearSteep = false,
    tearThreshold = 0.38,
    dropMask,
    dropMaskWidth,
    dropMaskHeight,
    dropSampleCorners = false,
    zBias = 0,
  } = options

  const aspect = depthWidth / Math.max(1, depthHeight)
  const worldHeight = worldWidth / aspect
  const gw = Math.max(8, Math.min(grid, depthWidth))
  const gh = Math.max(8, Math.min(Math.round(grid / aspect), depthHeight))

  const positions = new Float32Array((gw + 1) * (gh + 1) * 3)
  const uvs = new Float32Array((gw + 1) * (gh + 1) * 2)
  const indices: number[] = []

  let i = 0
  let ui = 0
  for (let gy = 0; gy <= gh; gy++) {
    const v = gy / gh
    for (let gx = 0; gx <= gw; gx++) {
      const u = gx / gw
      const d = sampleDepth(depth, depthWidth, depthHeight, u, v)
      // Closer (high d) → positive Z toward camera (camera looks from +Z)
      const z = (d - 0.5) * depthScale + zBias
      positions[i++] = (u - 0.5) * worldWidth
      positions[i++] = (0.5 - v) * worldHeight
      positions[i++] = z
      uvs[ui++] = u
      uvs[ui++] = 1 - v
    }
  }

  const maxJump = depthScale * tearThreshold

  const sampleDrop = (u: number, v: number): number => {
    if (!dropMask || !dropMaskWidth || !dropMaskHeight) return 0
    const x = Math.min(
      dropMaskWidth - 1,
      Math.max(0, Math.round(u * (dropMaskWidth - 1))),
    )
    const y = Math.min(
      dropMaskHeight - 1,
      Math.max(0, Math.round(v * (dropMaskHeight - 1))),
    )
    return dropMask[y * dropMaskWidth + x]
  }

  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      const a = gy * (gw + 1) + gx
      const b = a + 1
      const c = a + (gw + 1)
      const d = c + 1

      const u0 = gx / gw
      const u1 = (gx + 1) / gw
      const v0 = gy / gh
      const v1 = (gy + 1) / gh
      const uMid = (gx + 0.5) / gw
      const vMid = (gy + 0.5) / gh
      const dropHit =
        sampleDrop(uMid, vMid) > 0.55 ||
        (dropSampleCorners &&
          (sampleDrop(u0, v0) > 0.55 ||
            sampleDrop(u1, v0) > 0.55 ||
            sampleDrop(u0, v1) > 0.55 ||
            sampleDrop(u1, v1) > 0.55))
      if (dropHit) {
        // Intentionally omit — show layer behind
        continue
      }

      const za = positions[a * 3 + 2]
      const zb = positions[b * 3 + 2]
      const zc = positions[c * 3 + 2]
      const zd = positions[d * 3 + 2]
      const steep =
        Math.abs(za - zb) >= maxJump ||
        Math.abs(za - zc) >= maxJump ||
        Math.abs(zb - zd) >= maxJump ||
        Math.abs(zc - zd) >= maxJump

      if (tearSteep && steep) {
        // F0+: discard bridging triangles (clean hole / reveal BG)
        continue
      }

      indices.push(a, c, b, b, c, d)
    }
  }

  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2))
  geometry.setIndex(indices)
  geometry.computeVertexNormals()
  return geometry
}

/**
 * Flat-ish background card using filled texture (slight depth for parallax).
 * worldWidth should account for side padding (larger than FG).
 */
export function buildBackgroundGeometry(options: DepthMeshOptions): THREE.BufferGeometry {
  // Flatter card reduces rubber-sheet on invented side/behind pixels
  return buildDepthGeometry({
    ...options,
    tearSteep: true,
    tearThreshold: 0.55,
    depthScale: (options.depthScale ?? 0.55) * 0.45,
    zBias: (options.zBias ?? 0) - 0.12,
  })
}

export function createPhotoTexture(
  source: HTMLCanvasElement | ImageBitmap | HTMLImageElement,
  options?: { mipmaps?: boolean },
): THREE.Texture {
  const texture = new THREE.Texture(source as HTMLCanvasElement)
  texture.colorSpace = THREE.SRGBColorSpace
  const mipmaps = options?.mipmaps !== false
  if (mipmaps) {
    texture.minFilter = THREE.LinearMipmapLinearFilter
    texture.generateMipmaps = true
  } else {
    // iOS: mip chain ≈ +33% GPU memory per layer texture — skip on mobile fill.
    texture.minFilter = THREE.LinearFilter
    texture.generateMipmaps = false
  }
  texture.magFilter = THREE.LinearFilter
  texture.needsUpdate = true
  return texture
}

/**
 * Soft alpha map from a float matte (0..1) for FG hair/fur compositing.
 * Returns a small canvas-backed texture (no mipmaps).
 */
export function createAlphaTexture(
  alpha: Float32Array,
  width: number,
  height: number,
): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = width
  c.height = height
  const ctx = c.getContext('2d')
  if (!ctx) {
    const empty = new THREE.CanvasTexture(c)
    empty.generateMipmaps = false
    return empty
  }
  const img = ctx.createImageData(width, height)
  for (let i = 0; i < width * height; i++) {
    const a = Math.max(0, Math.min(255, Math.round(alpha[i] * 255)))
    const p = i * 4
    img.data[p] = a
    img.data[p + 1] = a
    img.data[p + 2] = a
    img.data[p + 3] = 255
  }
  ctx.putImageData(img, 0, 0)
  const texture = new THREE.CanvasTexture(c)
  texture.colorSpace = THREE.NoColorSpace
  texture.generateMipmaps = false
  texture.minFilter = THREE.LinearFilter
  texture.magFilter = THREE.LinearFilter
  texture.needsUpdate = true
  return texture
}
