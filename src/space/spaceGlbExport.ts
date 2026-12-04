import { encodeSceneGlb } from '../lib/glbEncode'
import { buildHeroSurfaceGeometry, type HeroSurfacePayload } from './heroSurface'

export type HeroSurfaceExportPayload = Omit<HeroSurfacePayload, 'textureCanvas'>

export interface SpaceGlbOptions {
  /** Encoded Hero photo (JPEG or PNG) */
  textureBytes: Uint8Array
  mimeType: 'image/jpeg' | 'image/png'
  /** Hero camera vertical field of view in degrees */
  heroFovY?: number
  /** Captured camera centers in the Hero coordinate frame, first entry is View 0 */
  cameraPath?: Array<[number, number, number]>
  pathDurationSec?: number
}

/**
 * Build a Blender-ready .glb from the full-resolution Hero Depth Surface: the textured
 * mesh, a camera at the Hero pose, and the captured camera path as an animation.
 * Hero geometry is already in glTF's Y-up, right-handed, -Z-forward convention, so only
 * the UV origin needs converting (three.js uses bottom-left, glTF uses top-left).
 */
export function buildSpaceSceneGlb(
  payload: HeroSurfaceExportPayload,
  options: SpaceGlbOptions,
): ArrayBuffer {
  const geometry = buildHeroSurfaceGeometry(payload)
  try {
    const positionAttr = geometry.getAttribute('position')
    const uvAttr = geometry.getAttribute('uv')
    const normalAttr = geometry.getAttribute('normal')
    const index = geometry.getIndex()
    if (!positionAttr || !uvAttr || !index) {
      throw new Error('Hero surface has no triangles to export.')
    }

    const positions = positionAttr.array as Float32Array
    const srcUv = uvAttr.array as Float32Array
    const uvs = new Float32Array(srcUv.length)
    for (let i = 0; i < srcUv.length; i += 2) {
      uvs[i] = srcUv[i]!
      uvs[i + 1] = 1 - srcUv[i + 1]!
    }
    const normals = normalAttr ? (normalAttr.array as Float32Array) : undefined
    const indices = index.array as Uint32Array

    const fovDeg = Math.max(20, Math.min(100, options.heroFovY ?? 54))
    const rawPath = options.cameraPath ?? []
    const path: Array<[number, number, number]> =
      rawPath.length > 0 ? rawPath : [payload.heroCamPos]
    const duration = options.pathDurationSec ?? Math.max(4, path.length * 1.25)

    return encodeSceneGlb({
      positions,
      normals,
      uvs,
      indices,
      textureBytes: options.textureBytes,
      mimeType: options.mimeType,
      camera: {
        yfovRad: (fovDeg * Math.PI) / 180,
        aspectRatio: payload.depthWidth / Math.max(1, payload.depthHeight),
        znear: 0.05,
        zfar: 250,
      },
      cameraPath: path,
      pathDurationSec: duration,
    })
  } finally {
    geometry.dispose()
  }
}

export async function canvasToJpegBytes(
  canvas: HTMLCanvasElement,
  quality = 0.92,
): Promise<Uint8Array> {
  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob((b) => resolve(b), 'image/jpeg', quality),
  )
  if (!blob || blob.size === 0) {
    throw new Error('Could not encode the Hero photo for export.')
  }
  return new Uint8Array(await blob.arrayBuffer())
}
