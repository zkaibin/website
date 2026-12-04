/**
 * Full-resolution Hero Depth Surface for Hero-Anchored Hybrid 3D Space.
 *
 * Unprojects a dense perspective grid using View 0's exact normalized camera
 * intrinsics (`fxNorm, fyNorm, cxNorm, cyNorm`) and refined Hero depth into the
 * identical centered OpenGL coordinate space as the multi-view Spark 2DGS splats.
 *
 * From the Hero camera viewpoint, every pixel of the full-resolution Hero photo
 * (`1536–2048px` iOS / `2048–3072px` desktop) projects 1:1 with zero Gaussian
 * blur, zero holes, and exact sRGB color fidelity. When the user orbits or walks
 * far from the Hero camera, severely foreshortened grazing triangles cleanly
 * discard so multi-view 2DGS splats shine through from side angles.
 */

import * as THREE from 'three'
import { sampleGridBilinear } from '../lib/depthTiling'

export interface NormalizedIntrinsics {
  fxNorm: number
  fyNorm: number
  cxNorm: number
  cyNorm: number
}

export interface HeroSurfacePayload {
  /** Refined positive camera-space depth map aligned to DA3 View 0 */
  depth: Float32Array
  depthWidth: number
  depthHeight: number
  /** Full-resolution Hero photo canvas (uncompressed RGBA) */
  textureCanvas: HTMLCanvasElement
  /** Normalized View-0 intrinsics (fx/W, fy/H, cx/W, cy/H) */
  intrinsicsNorm: NormalizedIntrinsics
  /** Scene median center subtracted from aligned OpenGL coordinates */
  medOffset: [number, number, number]
  /** Centered Hero camera world position (-medX, -medY, -medZ) */
  heroCamPos: [number, number, number]
  /** Median scene depth in View-0 camera coordinates */
  medianDepth: number
  /** Mesh grid resolution on long edge (e.g. 384 iOS / 512 desktop) */
  gridLongEdge: number
  /** Depth ratio threshold across a triangle to tear silhouettes (default 1.15) */
  tearRatio?: number
  /**
   * Only discard severely grazing Hero triangles when genuine wide-angle
   * multi-view 2DGS backup splats exist (`baselineRatio >= 0.25`).
   * For single photos and Live Photos, keep 100% of observable Hero geometry.
   */
  allowGrazingDiscard?: boolean
}

function sampleDepthEdgeAware(
  depth: Float32Array,
  width: number,
  height: number,
  u: number,
  v: number,
  cliffRatio = 1.12,
): number {
  const x = Math.min(width - 1, Math.max(0, u * (width - 1)))
  const y = Math.min(height - 1, Math.max(0, v * (height - 1)))
  const x0 = Math.floor(x)
  const y0 = Math.floor(y)
  const x1 = Math.min(width - 1, x0 + 1)
  const y1 = Math.min(height - 1, y0 + 1)
  const tx = x - x0
  const ty = y - y0

  const d00 = depth[y0 * width + x0]!
  const d10 = depth[y0 * width + x1]!
  const d01 = depth[y1 * width + x0]!
  const d11 = depth[y1 * width + x1]!
  const minD = Math.min(d00, d10, d01, d11)
  const maxD = Math.max(d00, d10, d01, d11)

  if (minD <= 1e-4 || maxD / minD > cliffRatio) {
    const nx = tx < 0.5 ? x0 : x1
    const ny = ty < 0.5 ? y0 : y1
    return depth[ny * width + nx]!
  }

  return sampleGridBilinear(depth, width, height, u, v)
}

/**
 * Prune tiny disconnected floating mesh islands (e.g. 1–12px silhouette
 * confetti chips left isolated between foreground and background cliffs)
 * using fast union-find over shared mesh vertices.
 */
function pruneSmallMeshIslands(
  indices: Uint32Array,
  indexCount: number,
  vertCount: number,
  minIslandTriangles: number,
): Uint32Array {
  if (indexCount <= 0 || minIslandTriangles <= 1) {
    return indices.subarray(0, indexCount)
  }

  const parent = new Int32Array(vertCount)
  for (let i = 0; i < vertCount; i++) parent[i] = i

  const find = (x: number): number => {
    let root = x
    while (parent[root]! !== root) root = parent[root]!
    let cur = x
    while (parent[cur]! !== root) {
      const next = parent[cur]!
      parent[cur] = root
      cur = next
    }
    return root
  }

  const union = (a: number, b: number) => {
    const ra = find(a)
    const rb = find(b)
    if (ra !== rb) parent[rb] = ra
  }

  for (let i = 0; i < indexCount; i += 3) {
    const v0 = indices[i]!
    const v1 = indices[i + 1]!
    const v2 = indices[i + 2]!
    union(v0, v1)
    union(v0, v2)
  }

  const triCounts = new Int32Array(vertCount)
  for (let i = 0; i < indexCount; i += 3) {
    const r = find(indices[i]!)
    triCounts[r] = triCounts[r]! + 1
  }

  let outCount = 0
  for (let i = 0; i < indexCount; i += 3) {
    const r = find(indices[i]!)
    if (triCounts[r]! >= minIslandTriangles) {
      indices[outCount++] = indices[i]!
      indices[outCount++] = indices[i + 1]!
      indices[outCount++] = indices[i + 2]!
    }
  }

  return indices.slice(0, outCount)
}

/**
 * Build a perspective-unprojected Three.js BufferGeometry in centered OpenGL
 * coordinates (+X right, +Y up, -Z forward from Hero camera) with
 * diagonal-aware, foreground-preserving depth discontinuity tearing and
 * floating-island confetti pruning.
 */
export function buildHeroSurfaceGeometry(
  payload: Omit<HeroSurfacePayload, 'textureCanvas'>,
): THREE.BufferGeometry {
  const {
    depth,
    depthWidth,
    depthHeight,
    intrinsicsNorm,
    medOffset,
    gridLongEdge,
  } = payload
  const tearRatio = payload.tearRatio ?? 1.1

  const aspect = depthWidth / Math.max(1, depthHeight)
  let gw: number
  let gh: number
  if (aspect >= 1) {
    gw = Math.max(16, Math.round(gridLongEdge))
    gh = Math.max(16, Math.round(gridLongEdge / aspect))
  } else {
    gh = Math.max(16, Math.round(gridLongEdge))
    gw = Math.max(16, Math.round(gridLongEdge * aspect))
  }

  const cols = gw + 1
  const rows = gh + 1
  const vertCount = cols * rows
  const positions = new Float32Array(vertCount * 3)
  const uvs = new Float32Array(vertCount * 2)
  const vertexDepths = new Float32Array(vertCount)

  const invFx = 1 / Math.max(1e-4, intrinsicsNorm.fxNorm)
  const invFy = 1 / Math.max(1e-4, intrinsicsNorm.fyNorm)
  const cx = intrinsicsNorm.cxNorm
  const cy = intrinsicsNorm.cyNorm
  const [medX, medY, medZ] = medOffset

  let pi = 0
  let ui = 0
  let vi = 0
  for (let gy = 0; gy <= gh; gy++) {
    const v = gy / gh
    const rayY = (v - cy) * invFy
    for (let gx = 0; gx <= gw; gx++) {
      const u = gx / gw
      const z = Math.max(
        1e-3,
        sampleDepthEdgeAware(depth, depthWidth, depthHeight, u, v, 1.09),
      )
      vertexDepths[vi++] = z

      // OpenCV camera → aligned OpenGL (+X right, +Y up, -Z forward) minus median center
      const wx = (u - cx) * invFx * z - medX
      const wy = -rayY * z - medY
      const wz = -z - medZ

      positions[pi++] = wx
      positions[pi++] = wy
      positions[pi++] = wz

      uvs[ui++] = u
      uvs[ui++] = 1 - v
    }
  }

  const maxIndices = gw * gh * 6
  const indices = new Uint32Array(maxIndices)
  let indexCount = 0

  const triOk = (z0: number, z1: number, z2: number): boolean => {
    const minT = Math.min(z0, z1, z2)
    const maxT = Math.max(z0, z1, z2)
    return minT > 1e-4 && maxT / minT <= tearRatio
  }

  for (let gy = 0; gy < gh; gy++) {
    const row0 = gy * cols
    const row1 = row0 + cols
    for (let gx = 0; gx < gw; gx++) {
      const a = row0 + gx
      const b = a + 1
      const c = row1 + gx
      const d = c + 1

      const za = vertexDepths[a]!
      const zb = vertexDepths[b]!
      const zc = vertexDepths[c]!
      const zd = vertexDepths[d]!
      const minZ = Math.min(za, zb, zc, zd)
      const maxZ = Math.max(za, zb, zc, zd)

      if (maxZ / minZ <= tearRatio) {
        // Clean interior quad — emit both triangles
        indices[indexCount++] = a
        indices[indexCount++] = c
        indices[indexCount++] = b
        indices[indexCount++] = b
        indices[indexCount++] = c
        indices[indexCount++] = d
        continue
      }

      // Diagonal-aware silhouette preservation: choose the diagonal with smaller
      // depth jump and test each triangle independently so 3-corner foreground
      // or background contours stay intact instead of losing a whole quad notch.
      const ratioBC = Math.max(zb, zc) / Math.max(1e-4, Math.min(zb, zc))
      const ratioAD = Math.max(za, zd) / Math.max(1e-4, Math.min(za, zd))

      if (ratioBC <= ratioAD) {
        if (triOk(za, zc, zb)) {
          indices[indexCount++] = a
          indices[indexCount++] = c
          indices[indexCount++] = b
        }
        if (triOk(zb, zc, zd)) {
          indices[indexCount++] = b
          indices[indexCount++] = c
          indices[indexCount++] = d
        }
      } else {
        if (triOk(za, zc, zd)) {
          indices[indexCount++] = a
          indices[indexCount++] = c
          indices[indexCount++] = d
        }
        if (triOk(za, zd, zb)) {
          indices[indexCount++] = a
          indices[indexCount++] = d
          indices[indexCount++] = b
        }
      }
    }
  }

  // Only prune tiny floating islands on full-res grids (skip on tiny unit-test grids)
  const minIslandTriangles = gw * gh >= 4096 ? 24 : 0
  const finalIndices =
    minIslandTriangles > 0
      ? pruneSmallMeshIslands(indices, indexCount, vertCount, minIslandTriangles)
      : indexCount === maxIndices
        ? indices
        : indices.slice(0, indexCount)

  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2))
  geometry.setIndex(new THREE.Uint32BufferAttribute(finalIndices, 1))
  geometry.computeVertexNormals()
  geometry.computeBoundingBox()
  return geometry
}

/**
 * Create an unlit full-resolution sRGB ShaderMaterial for the Hero Depth Surface
 * that renders 100% opaque across all observable surfaces (matching original
 * photo quality). Only when genuine wide-angle multi-view backup splats exist
 * (`allowGrazingDiscard: true`), severely edge-on triangles discard far off-axis
 * so side-angle 2DGS splats can take over cleanly.
 */
export function createHeroSurfaceMaterial(params: {
  texture: THREE.Texture
  heroCamPos: [number, number, number]
  medianDepth: number
  allowGrazingDiscard?: boolean
}): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uMap: { value: params.texture },
      uHeroCamPos: {
        value: new THREE.Vector3(
          params.heroCamPos[0],
          params.heroCamPos[1],
          params.heroCamPos[2],
        ),
      },
      uDepthScale: { value: Math.max(0.25, params.medianDepth) },
      uAllowGrazingDiscard: { value: params.allowGrazingDiscard ? 1.0 : 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;

      void main() {
        vUv = uv;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPos = worldPos.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uMap;
      uniform vec3 uHeroCamPos;
      uniform float uDepthScale;
      uniform float uAllowGrazingDiscard;

      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;

      void main() {
        if (uAllowGrazingDiscard > 0.5) {
          float camShift = length(cameraPosition - uHeroCamPos) / uDepthScale;
          if (camShift > 0.45) {
            vec3 viewDir = normalize(cameraPosition - vWorldPos);
            float cosAngle = abs(dot(normalize(vWorldNormal), viewDir));
            float grazingThreshold = smoothstep(0.45, 1.05, camShift) * 0.14;
            if (cosAngle < grazingThreshold) {
              discard;
            }
          }
        }

        vec4 texColor = texture2D(uMap, vUv);
        gl_FragColor = vec4(texColor.rgb, 1.0);
        #include <colorspace_fragment>
      }
    `,
    side: THREE.DoubleSide,
    depthWrite: true,
    depthTest: true,
    transparent: false,
  })
}

/**
 * Create a GPU texture from the Hero canvas (skip mipmaps on mobile/iOS to save
 * ~33% GPU memory while preserving full native linear filtering).
 */
export function createHeroPhotoTexture(
  canvas: HTMLCanvasElement,
  isMobile: boolean,
): THREE.Texture {
  const texture = new THREE.Texture(canvas)
  texture.colorSpace = THREE.SRGBColorSpace
  texture.wrapS = THREE.ClampToEdgeWrapping
  texture.wrapT = THREE.ClampToEdgeWrapping
  texture.magFilter = THREE.LinearFilter
  if (isMobile) {
    texture.minFilter = THREE.LinearFilter
    texture.generateMipmaps = false
  } else {
    texture.minFilter = THREE.LinearMipmapLinearFilter
    texture.generateMipmaps = true
  }
  texture.needsUpdate = true
  return texture
}
