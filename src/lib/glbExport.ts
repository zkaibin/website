/**
 * Export on-device TripoSR solid mesh data to a binary GLB (glTF 2.0).
 * Vertex colours are preserved; orientation matches the in-app solid viewer
 * (180° about X so +Y is up in common viewers).
 */

import { encodeGlb, flipMeshX180, type GlbMeshBuffers } from './glbEncode'

export type SolidGlbSource = GlbMeshBuffers

/**
 * Build a binary .glb ArrayBuffer from TripoSR solid mesh buffers.
 */
export async function solidMeshToGlb(
  solid: SolidGlbSource,
): Promise<ArrayBuffer> {
  return encodeGlb(flipMeshX180(solid))
}

export async function solidMeshToGlbBlob(solid: SolidGlbSource): Promise<Blob> {
  const buffer = await solidMeshToGlb(solid)
  return new Blob([buffer as BlobPart], { type: 'model/gltf-binary' })
}
