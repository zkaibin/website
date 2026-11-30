import * as THREE from 'three'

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
  } = options

  const aspect = depthWidth / Math.max(1, depthHeight)
  const worldHeight = worldWidth / aspect
  const gw = Math.max(8, Math.min(grid, depthWidth))
  const gh = Math.max(8, Math.min(Math.round(grid / aspect), depthHeight))

  const positions = new Float32Array((gw + 1) * (gh + 1) * 3)
  const uvs = new Float32Array((gw + 1) * (gh + 1) * 2)
  const indices: number[] = []

  const sampleDepth = (u: number, v: number): number => {
    const x = Math.min(depthWidth - 1, Math.max(0, u * (depthWidth - 1)))
    const y = Math.min(depthHeight - 1, Math.max(0, v * (depthHeight - 1)))
    const x0 = Math.floor(x)
    const y0 = Math.floor(y)
    const x1 = Math.min(depthWidth - 1, x0 + 1)
    const y1 = Math.min(depthHeight - 1, y0 + 1)
    const tx = x - x0
    const ty = y - y0
    const d00 = depth[y0 * depthWidth + x0]
    const d10 = depth[y0 * depthWidth + x1]
    const d01 = depth[y1 * depthWidth + x0]
    const d11 = depth[y1 * depthWidth + x1]
    const d0 = d00 * (1 - tx) + d10 * tx
    const d1 = d01 * (1 - tx) + d11 * tx
    return d0 * (1 - ty) + d1 * ty
  }

  let i = 0
  let ui = 0
  for (let gy = 0; gy <= gh; gy++) {
    const v = gy / gh
    for (let gx = 0; gx <= gw; gx++) {
      const u = gx / gw
      const d = sampleDepth(u, v)
      // Closer (high d) → positive Z toward camera (camera looks from +Z)
      const z = (d - 0.5) * depthScale
      positions[i++] = (u - 0.5) * worldWidth
      positions[i++] = (0.5 - v) * worldHeight
      positions[i++] = z
      uvs[ui++] = u
      uvs[ui++] = 1 - v
    }
  }

  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      const a = gy * (gw + 1) + gx
      const b = a + 1
      const c = a + (gw + 1)
      const d = c + 1
      // Skip very steep triangles (occlusion stretch) lightly
      const za = positions[a * 3 + 2]
      const zb = positions[b * 3 + 2]
      const zc = positions[c * 3 + 2]
      const zd = positions[d * 3 + 2]
      const maxJump = depthScale * 0.45
      if (
        Math.abs(za - zb) < maxJump &&
        Math.abs(za - zc) < maxJump &&
        Math.abs(zb - zd) < maxJump &&
        Math.abs(zc - zd) < maxJump
      ) {
        indices.push(a, c, b, b, c, d)
      } else {
        // Keep connectivity but accept stretch — still better than holes for MVP
        indices.push(a, c, b, b, c, d)
      }
    }
  }

  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2))
  geometry.setIndex(indices)
  geometry.computeVertexNormals()
  return geometry
}

export function createPhotoTexture(
  source: HTMLCanvasElement | ImageBitmap | HTMLImageElement,
): THREE.Texture {
  const texture = new THREE.Texture(source as HTMLCanvasElement)
  texture.colorSpace = THREE.SRGBColorSpace
  texture.minFilter = THREE.LinearMipmapLinearFilter
  texture.magFilter = THREE.LinearFilter
  texture.generateMipmaps = true
  texture.needsUpdate = true
  return texture
}
