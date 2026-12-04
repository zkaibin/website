/**
 * Export on-device TripoSR solid mesh data to a binary GLB (glTF 2.0).
 * Encodes a Blender-ready PBR glTF 2.0 GLB with smooth NORMALs, VEC4 TANGENTs,
 * TEXCOORD_0 UVs, embedded JPEG baseColorTexture, lossless PNG normalTexture,
 * and lossless PNG ORM (occlusionTexture + metallicRoughnessTexture).
 * Falls back to linear vertex-color GLB for untextured meshes (e.g. dev fixtures).
 */

import {
  encodeGlb,
  encodeTexturedGlb,
  tripoToYUp,
  type GlbMeshBuffers,
} from './glbEncode'
import { releaseCanvas } from './memory'

export interface SolidGlbSource extends GlbMeshBuffers {
  /** Smooth Y-up vertex normals (present when baked by buildTexturedMesh) */
  normals?: Float32Array
  /** MikkTSpace-compatible VEC4 vertex tangents */
  tangents?: Float32Array
  /** Per-vertex UV coordinates into atlasRgba */
  uvs?: Float32Array
  /** Baked sRGB RGBA baseColor atlas pixels [atlasSize * atlasSize * 4] */
  atlasRgba?: Uint8Array
  /** Baked linear tangent-space normal map RGBA [atlasSize * atlasSize * 4] */
  normalRgba?: Uint8Array
  /** Baked linear ORM texture RGBA (R=AO, G=Roughness, B=Metallic) [atlasSize * atlasSize * 4] */
  ormRgba?: Uint8Array
  /** Atlas side in pixels (e.g. 1024 or 2048) */
  atlasSize?: number
  /** True when positions are already in Y-up glTF coordinates */
  alreadyYUp?: boolean
}

async function encodeRgbaBytes(
  rgba: Uint8Array,
  size: number,
  format: 'image/jpeg' | 'image/png',
  quality = 0.93,
): Promise<{ bytes: Uint8Array; mimeType: 'image/jpeg' | 'image/png' }> {
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  try {
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('2D canvas unavailable for texture encoding.')
    const imgData = ctx.createImageData(size, size)
    imgData.data.set(rgba)
    ctx.putImageData(imgData, 0, 0)

    if (format === 'image/jpeg') {
      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob((b) => resolve(b), 'image/jpeg', quality),
      )
      if (blob && blob.size > 0) {
        return {
          bytes: new Uint8Array(await blob.arrayBuffer()),
          mimeType: 'image/jpeg',
        }
      }
    }

    const pngBlob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), 'image/png'),
    )
    if (!pngBlob || pngBlob.size === 0) {
      throw new Error('Browser failed to encode texture atlas.')
    }
    return {
      bytes: new Uint8Array(await pngBlob.arrayBuffer()),
      mimeType: 'image/png',
    }
  } finally {
    releaseCanvas(canvas)
  }
}

/**
 * Build a binary .glb ArrayBuffer from TripoSR solid mesh buffers.
 */
export async function solidMeshToGlb(
  solid: SolidGlbSource,
): Promise<ArrayBuffer> {
  if (
    solid.uvs &&
    solid.atlasRgba &&
    solid.atlasSize &&
    solid.uvs.length >= (solid.positions.length / 3) * 2
  ) {
    // Encode maps sequentially so temporary canvases are freed immediately on iOS.
    const albedo = await encodeRgbaBytes(
      solid.atlasRgba,
      solid.atlasSize,
      'image/jpeg',
      0.93,
    )
    const normalEnc = solid.normalRgba
      ? await encodeRgbaBytes(solid.normalRgba, solid.atlasSize, 'image/png')
      : null
    const ormEnc = solid.ormRgba
      ? await encodeRgbaBytes(solid.ormRgba, solid.atlasSize, 'image/png')
      : null

    return encodeTexturedGlb({
      positions: solid.positions,
      normals: solid.normals ?? new Float32Array(0),
      tangents: solid.tangents,
      uvs: solid.uvs,
      indices: solid.indices,
      textureBytes: albedo.bytes,
      mimeType: albedo.mimeType,
      normalTextureBytes: normalEnc?.bytes,
      normalMimeType: normalEnc?.mimeType,
      normalScale: 1.0,
      ormTextureBytes: ormEnc?.bytes,
      ormMimeType: ormEnc?.mimeType,
      occlusionStrength: 0.85,
      roughnessFactor: 0.58,
    })
  }

  return encodeGlb(solid.alreadyYUp ? solid : tripoToYUp(solid))
}

export async function solidMeshToGlbBlob(solid: SolidGlbSource): Promise<Blob> {
  const buffer = await solidMeshToGlb(solid)
  return new Blob([buffer as BlobPart], { type: 'model/gltf-binary' })
}
