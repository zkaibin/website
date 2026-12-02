/**
 * Export on-device TripoSR solid mesh data to a binary GLB (glTF 2.0).
 * Vertex colours are converted from sRGB to linear (per glTF 2.0) and coordinates
 * are rotated from TripoSR (+X front, +Z up) to standard Y-up (+Z front).
 */

import { encodeGlb, tripoToYUp, type GlbMeshBuffers } from './glbEncode'

export type SolidGlbSource = GlbMeshBuffers

/**
 * Build a binary .glb ArrayBuffer from TripoSR solid mesh buffers.
 */
export async function solidMeshToGlb(
  solid: SolidGlbSource,
): Promise<ArrayBuffer> {
  return encodeGlb(tripoToYUp(solid))
}

export async function solidMeshToGlbBlob(solid: SolidGlbSource): Promise<Blob> {
  const buffer = await solidMeshToGlb(solid)
  return new Blob([buffer as BlobPart], { type: 'model/gltf-binary' })
}
