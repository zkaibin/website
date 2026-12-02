/**
 * Export on-device TripoSR solid mesh data to a binary GLB (glTF 2.0).
 * When a baked 1024² UV texture atlas is present, encodes a textured glTF 2.0 GLB
 * with smooth normals, TEXCOORD_0 UVs, embedded JPEG baseColorTexture, and satin PBR.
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
  /** Per-vertex UV coordinates into atlasRgba */
  uvs?: Float32Array
  /** Baked sRGB RGBA atlas pixels [atlasSize * atlasSize * 4] */
  atlasRgba?: Uint8Array
  /** Atlas side in pixels (e.g. 1024) */
  atlasSize?: number
  /** True when positions are already in Y-up glTF coordinates */
  alreadyYUp?: boolean
}

async function encodeRgbaToJpegBytes(
  rgba: Uint8Array,
  size: number,
  quality = 0.92,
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

    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), 'image/jpeg', quality),
    )
    if (blob && blob.size > 0) {
      return {
        bytes: new Uint8Array(await blob.arrayBuffer()),
        mimeType: 'image/jpeg',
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
    const { bytes, mimeType } = await encodeRgbaToJpegBytes(
      solid.atlasRgba,
      solid.atlasSize,
      0.92,
    )
    return encodeTexturedGlb({
      positions: solid.positions,
      normals: solid.normals ?? new Float32Array(0),
      uvs: solid.uvs,
      indices: solid.indices,
      textureBytes: bytes,
      mimeType,
      roughnessFactor: 0.58,
    })
  }

  return encodeGlb(solid.alreadyYUp ? solid : tripoToYUp(solid))
}

export async function solidMeshToGlbBlob(solid: SolidGlbSource): Promise<Blob> {
  const buffer = await solidMeshToGlb(solid)
  return new Blob([buffer as BlobPart], { type: 'model/gltf-binary' })
}
