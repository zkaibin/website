/**
 * Pure glTF 2.0 binary (.glb) detection and header inspection helpers.
 * Zero DOM / WebGL dependency so detection and metadata parsing are unit-testable
 * in Node and work reliably on iOS Safari (where .glb MIME types are often empty).
 */

export const GLB_MAGIC = 0x46546c67 // "glTF" little-endian
export const GLB_VERSION = 2
const CHUNK_JSON = 0x4e4f534a // "JSON"

export interface GlbInspection {
  byteLength: number
  generator: string
  meshCount: number
  vertexCount: number
  triangleCount: number
  materialCount: number
  textureCount: number
  hasTangents: boolean
  hasNormalMap: boolean
  hasOrmMap: boolean
  hasCamera: boolean
  hasAnimation: boolean
  animationNames: string[]
  /** True for Photo3D Space Blender .glb exports (embedded camera + Hero surface) */
  isSpaceScene: boolean
}

/** Check whether leading bytes match a valid glTF 2.0 binary (.glb) header. */
export function isGlbBytes(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 12) return false
  const view = new DataView(bytes.buffer, bytes.byteOffset, 12)
  return (
    view.getUint32(0, true) === GLB_MAGIC &&
    view.getUint32(4, true) === GLB_VERSION
  )
}

/** Match .glb filenames, including iOS/Safari suffixes like .glb.bin or .glb.dat. */
export function isGlbFileName(fileName: string): boolean {
  const clean = fileName.split('?')[0]!.split('#')[0]!.toLowerCase()
  return /\.glb(\.(bin|dat))?$/.test(clean)
}

/** Detect a .glb file via its 12-byte magic header (falling back to filename). */
export async function isGlbFile(file: File): Promise<boolean> {
  if (file.size >= 12) {
    const head = new Uint8Array(await file.slice(0, 12).arrayBuffer())
    if (isGlbBytes(head)) return true
  }
  return isGlbFileName(file.name)
}

interface GltfJsonDoc {
  asset?: { version?: string; generator?: string }
  nodes?: Array<{ name?: string; camera?: number; mesh?: number }>
  cameras?: Array<{ name?: string; type?: string }>
  animations?: Array<{ name?: string }>
  materials?: Array<{
    name?: string
    normalTexture?: { index: number }
    occlusionTexture?: { index: number }
    pbrMetallicRoughness?: {
      metallicRoughnessTexture?: { index: number }
    }
  }>
  textures?: unknown[]
  accessors?: Array<{ count?: number }>
  meshes?: Array<{
    name?: string
    primitives?: Array<{
      attributes?: Record<string, number>
      indices?: number
      mode?: number
    }>
  }>
}

/**
 * Parse and validate a glTF 2.0 binary (.glb) header & JSON chunk synchronously.
 * Throws a user-friendly Error if the file is not a valid GLB v2 container.
 */
export function inspectGlb(bytes: Uint8Array): GlbInspection {
  if (bytes.byteLength < 20) {
    throw new Error('This file is too small to be a valid .glb model.')
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const magic = view.getUint32(0, true)
  const version = view.getUint32(4, true)
  const declaredLen = view.getUint32(8, true)

  if (magic !== GLB_MAGIC) {
    throw new Error('This file is not a binary glTF (.glb) file.')
  }
  if (version !== GLB_VERSION) {
    throw new Error(`Unsupported glTF version (${version}). Only glTF 2.0 .glb files are supported.`)
  }
  if (declaredLen > bytes.byteLength) {
    throw new Error('This .glb file appears truncated or incomplete.')
  }

  const chunkLen = view.getUint32(12, true)
  const chunkType = view.getUint32(16, true)
  if (chunkType !== CHUNK_JSON || 20 + chunkLen > bytes.byteLength) {
    throw new Error('Invalid .glb structure (missing JSON chunk).')
  }

  let doc: GltfJsonDoc
  try {
    const jsonText = new TextDecoder('utf-8').decode(
      bytes.subarray(20, 20 + chunkLen),
    )
    doc = JSON.parse(jsonText) as GltfJsonDoc
  } catch {
    throw new Error('Could not parse glTF JSON metadata inside this .glb file.')
  }

  const meshes = doc.meshes ?? []
  const accessors = doc.accessors ?? []
  const materials = doc.materials ?? []
  const cameras = doc.cameras ?? []
  const animations = doc.animations ?? []
  const nodes = doc.nodes ?? []

  let vertexCount = 0
  let triangleCount = 0
  let hasTangents = false

  for (const mesh of meshes) {
    for (const prim of mesh.primitives ?? []) {
      const attrs = prim.attributes ?? {}
      if (typeof attrs.POSITION === 'number') {
        vertexCount += accessors[attrs.POSITION]?.count ?? 0
      }
      if (typeof attrs.TANGENT === 'number') {
        hasTangents = true
      }
      const mode = prim.mode ?? 4 // 4 = TRIANGLES
      if (mode === 4) {
        if (typeof prim.indices === 'number') {
          triangleCount += Math.floor((accessors[prim.indices]?.count ?? 0) / 3)
        } else if (typeof attrs.POSITION === 'number') {
          triangleCount += Math.floor((accessors[attrs.POSITION]?.count ?? 0) / 3)
        }
      }
    }
  }

  const hasNormalMap = materials.some((m) => Boolean(m.normalTexture))
  const hasOrmMap = materials.some(
    (m) =>
      Boolean(m.pbrMetallicRoughness?.metallicRoughnessTexture) ||
      Boolean(m.occlusionTexture),
  )
  const hasCamera =
    cameras.length > 0 || nodes.some((n) => typeof n.camera === 'number')
  const animationNames = animations.map((a, i) => a.name || `Animation ${i + 1}`)
  const hasAnimation = animations.length > 0

  const hasHeroSurfaceNode =
    nodes.some((n) => n.name === 'HeroSurface' || n.name === 'HeroCamera') ||
    meshes.some((m) => m.name === 'HeroSurface') ||
    materials.some((m) => m.name === 'HeroPhoto')

  const isSpaceScene = hasHeroSurfaceNode || hasCamera

  return {
    byteLength: bytes.byteLength,
    generator: doc.asset?.generator || 'glTF 2.0',
    meshCount: meshes.length,
    vertexCount,
    triangleCount,
    materialCount: materials.length,
    textureCount: (doc.textures ?? []).length,
    hasTangents,
    hasNormalMap,
    hasOrmMap,
    hasCamera,
    hasAnimation,
    animationNames,
    isSpaceScene,
  }
}
