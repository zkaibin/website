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
  /** Depth ratio threshold across a grid cell to tear silhouettes (default 1.12) */
  tearRatio?: number
}

/**
 * Build a perspective-unprojected Three.js BufferGeometry in centered OpenGL
 * coordinates (+X right, +Y up, -Z forward from Hero camera) with
 * foreground-preserving depth discontinuity tearing.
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
  const tearRatio = payload.tearRatio ?? 1.12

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
        sampleGridBilinear(depth, depthWidth, depthHeight, u, v),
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

      // Foreground-preserving tear: drop only quads that actually bridge a silhouette cliff.
      if (maxZ / minZ > tearRatio) continue

      indices[indexCount++] = a
      indices[indexCount++] = c
      indices[indexCount++] = b
      indices[indexCount++] = b
      indices[indexCount++] = c
      indices[indexCount++] = d
    }
  }

  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2))
  geometry.setIndex(
    new THREE.Uint32BufferAttribute(
      indexCount === maxIndices ? indices : indices.slice(0, indexCount),
      1,
    ),
  )
  geometry.computeVertexNormals()
  geometry.computeBoundingBox()
  return geometry
}

/**
 * Create an unlit full-resolution sRGB ShaderMaterial for the Hero Depth Surface
 * that renders 100% opaque near the primary camera (matching original photo
 * quality) and cleanly discards severely grazing/stretched triangles when the
 * camera moves far to the side, revealing multi-view 2DGS splats seamlessly.
 */
export function createHeroSurfaceMaterial(params: {
  texture: THREE.Texture
  heroCamPos: [number, number, number]
  medianDepth: number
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

      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;

      void main() {
        // Normalized camera departure from the Hero viewpoint
        float camShift = length(cameraPosition - uHeroCamPos) / uDepthScale;
        if (camShift > 0.28) {
          vec3 viewDir = normalize(cameraPosition - vWorldPos);
          float cosAngle = abs(dot(normalize(vWorldNormal), viewDir));
          // Discard severely grazing Hero triangles only when far off-axis so
          // multi-view side-angle 2DGS splats appear cleanly without stretching.
          float grazingThreshold = smoothstep(0.28, 0.85, camShift) * 0.24;
          if (cosAngle < grazingThreshold) {
            discard;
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
