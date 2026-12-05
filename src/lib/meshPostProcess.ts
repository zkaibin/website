/**
 * Blender-grade mesh post-processing & PBR baking for TripoSR solid meshes:
 *   1) Optional Garland–Heckbert QEM decimation (256³ MC soup → clean ~32k–44k mesh)
 *      with high-to-low geometric normal transfer via O(1) spatial voxel hash
 *   2) Multi-FOV 160² Silhouette-IoU front camera alignment
 *   3) Edge-aware photo delighting (intrinsic illumination flattening + specular clamp)
 *   4) Exact scanline front triangle Z-buffer for airtight occlusion gating
 *   5) Front-to-back color calibration + harmonic chroma extension
 *   6) True 3D hemispherical voxel-raycast + multi-scale cavity ambient occlusion
 *   7) Dynamic area-weighted multi-layer UV chart unwrapping (up to 14 charts,
 *      3-layer side depth peeling, aspect-preserving skyline packing)
 *   8) Full glTF 2.0 PBR map baking:
 *        - baseColorTexture (delighted sRGB albedo)
 *        - normalTexture (tangent-space high-to-low + photo micro-relief) + VEC4 TANGENT
 *        - ORM texture (R=Hemispherical AO, G=Spatially varying roughness, B=Metallic)
 *   9) Y-up grounding at y = 0 (bottom on Blender's floor plane, max extent 1.6)
 *
 * Pure typed-array math (no DOM dependency) so it is unit-testable in Node and
 * runs at ~0 MB WASM resident after TripoSR workers terminate.
 */

import { decimateMeshQem } from './meshDecimate'

export interface BakedTexturedMesh {
  /** Y-up grounded & normalized positions (max extent 1.6, +Z front, +Y up, minY = 0) */
  positions: Float32Array
  /** Smooth pre-seam-split vertex normals in Y-up coordinates */
  normals: Float32Array
  /** MikkTSpace-compatible glTF 2.0 vertex tangents [vertCount * 4] (tx, ty, tz, handedness ±1) */
  tangents: Float32Array
  /** Per-vertex UV coordinates [0..1] into the baked atlas */
  uvs: Float32Array
  /** sRGB fallback vertex colors (0..1) aligned with positions */
  colors: Float32Array
  /** Triangle indices referencing the seam-split vertex arrays */
  indices: Uint32Array
  /** Baked delighted sRGB RGBA baseColor texture atlas [atlasSize * atlasSize * 4] */
  atlasRgba: Uint8Array
  /** Baked linear tangent-space normal map RGBA [atlasSize * atlasSize * 4] */
  normalRgba: Uint8Array
  /** Baked linear ORM texture RGBA (R=AO, G=Roughness, B=Metallic, A=255) [atlasSize * atlasSize * 4] */
  ormRgba: Uint8Array
  /** Atlas side in pixels (default 1024) */
  atlasSize: number
  /** Silhouette IoU achieved by front camera alignment */
  alignmentIoU: number
  /** Pre-decimation triangle count (equals indices.length / 3 if decimation was skipped) */
  rawTriangleCount: number
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / Math.max(1e-6, e1 - e0)))
  return t * t * (3 - 2 * t)
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v
}

export function computeSmoothVertexNormals(
  positions: Float32Array,
  indices: Uint32Array,
): Float32Array {
  const normals = new Float32Array(positions.length)
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i]! * 3
    const b = indices[i + 1]! * 3
    const c = indices[i + 2]! * 3
    const abx = positions[b]! - positions[a]!
    const aby = positions[b + 1]! - positions[a + 1]!
    const abz = positions[b + 2]! - positions[a + 2]!
    const acx = positions[c]! - positions[a]!
    const acy = positions[c + 1]! - positions[a + 1]!
    const acz = positions[c + 2]! - positions[a + 2]!
    const nx = aby * acz - abz * acy
    const ny = abz * acx - abx * acz
    const nz = abx * acy - aby * acx
    normals[a]! += nx
    normals[a + 1]! += ny
    normals[a + 2]! += nz
    normals[b]! += nx
    normals[b + 1]! += ny
    normals[b + 2]! += nz
    normals[c]! += nx
    normals[c + 1]! += ny
    normals[c + 2]! += nz
  }
  for (let i = 0; i < normals.length; i += 3) {
    const x = normals[i]!
    const y = normals[i + 1]!
    const z = normals[i + 2]!
    const len = Math.hypot(x, y, z)
    if (len > 1e-8) {
      normals[i] = x / len
      normals[i + 1] = y / len
      normals[i + 2] = z / len
    } else {
      normals[i + 1] = 1
    }
  }
  return normals
}

/**
 * Compute glTF 2.0 / MikkTSpace-compatible orthonormal vertex tangents (VEC4: tx, ty, tz, w)
 * such that bitangent = cross(normal, tangent.xyz) * tangent.w points along +V.
 */
export function computeVertexTangents(
  positions: Float32Array,
  normals: Float32Array,
  uvs: Float32Array,
  indices: Uint32Array,
): Float32Array {
  const vertCount = Math.floor(positions.length / 3)
  const tan1 = new Float32Array(vertCount * 3)
  const tan2 = new Float32Array(vertCount * 3)

  for (let f = 0; f + 2 < indices.length; f += 3) {
    const ia = indices[f]!
    const ib = indices[f + 1]!
    const ic = indices[f + 2]!
    const a3 = ia * 3
    const b3 = ib * 3
    const c3 = ic * 3
    const x1 = positions[b3]! - positions[a3]!
    const y1 = positions[b3 + 1]! - positions[a3 + 1]!
    const z1 = positions[b3 + 2]! - positions[a3 + 2]!
    const x2 = positions[c3]! - positions[a3]!
    const y2 = positions[c3 + 1]! - positions[a3 + 1]!
    const z2 = positions[c3 + 2]! - positions[a3 + 2]!

    const s1 = uvs[ib * 2]! - uvs[ia * 2]!
    const t1 = uvs[ib * 2 + 1]! - uvs[ia * 2 + 1]!
    const s2 = uvs[ic * 2]! - uvs[ia * 2]!
    const t2 = uvs[ic * 2 + 1]! - uvs[ia * 2 + 1]!

    const denom = s1 * t2 - s2 * t1
    if (Math.abs(denom) < 1e-10) continue
    const r = 1 / denom

    const sx = (t2 * x1 - t1 * x2) * r
    const sy = (t2 * y1 - t1 * y2) * r
    const sz = (t2 * z1 - t1 * z2) * r
    const bx = (s1 * x2 - s2 * x1) * r
    const by = (s1 * y2 - s2 * y1) * r
    const bz = (s1 * z2 - s2 * z1) * r

    tan1[a3]! += sx
    tan1[a3 + 1]! += sy
    tan1[a3 + 2]! += sz
    tan1[b3]! += sx
    tan1[b3 + 1]! += sy
    tan1[b3 + 2]! += sz
    tan1[c3]! += sx
    tan1[c3 + 1]! += sy
    tan1[c3 + 2]! += sz

    tan2[a3]! += bx
    tan2[a3 + 1]! += by
    tan2[a3 + 2]! += bz
    tan2[b3]! += bx
    tan2[b3 + 1]! += by
    tan2[b3 + 2]! += bz
    tan2[c3]! += bx
    tan2[c3 + 1]! += by
    tan2[c3 + 2]! += bz
  }

  const out = new Float32Array(vertCount * 4)
  for (let i = 0; i < vertCount; i++) {
    const o3 = i * 3
    const o4 = i * 4
    const nx = normals[o3]!
    const ny = normals[o3 + 1]!
    const nz = normals[o3 + 2]!

    let tx = tan1[o3]!
    let ty = tan1[o3 + 1]!
    let tz = tan1[o3 + 2]!

    // Gram-Schmidt orthogonalize T against N
    const ndt = nx * tx + ny * ty + nz * tz
    tx -= nx * ndt
    ty -= ny * ndt
    tz -= nz * ndt
    let len = Math.hypot(tx, ty, tz)

    if (len < 1e-6) {
      // Fallback orthogonal axis when UVs are degenerate
      const ax = Math.abs(ny) < 0.9 ? 0 : 1
      const ay = Math.abs(ny) < 0.9 ? 1 : 0
      tx = ay * nz
      ty = -ax * nz
      tz = ax * ny - ay * nx
      len = Math.hypot(tx, ty, tz) || 1
      out[o4] = tx / len
      out[o4 + 1] = ty / len
      out[o4 + 2] = tz / len
      out[o4 + 3] = 1
      continue
    }

    tx /= len
    ty /= len
    tz /= len

    const cx = ny * tz - nz * ty
    const cy = nz * tx - nx * tz
    const cz = nx * ty - ny * tx
    const w = cx * tan2[o3]! + cy * tan2[o3 + 1]! + cz * tan2[o3 + 2]! < 0 ? -1 : 1

    out[o4] = tx
    out[o4 + 1] = ty
    out[o4 + 2] = tz
    out[o4 + 3] = w
  }
  return out
}

export interface FrontCameraParams {
  sc: number
  du: number
  dv: number
  camDist: number
}

/**
 * Find the optimal aspect-preserving front camera projection (focal distance + uniform
 * scale + du, dv) maximizing 2D silhouette IoU against the subject matte on a 160² grid.
 * Operates in TripoSR native coords (+X front, +Y right, +Z up).
 */
export function alignFrontCamera(
  positionsNative: Float32Array,
  projAlpha: Uint8Array,
  projSize: number,
  camDist = 1.9,
): { u: Float32Array; v: Float32Array; iou: number; params: FrontCameraParams } {
  const vertCount = positionsNative.length / 3
  const G = 160
  const targetMask = new Uint8Array(G * G)
  let aMinX = G
  let aMaxX = -1
  let aMinY = G
  let aMaxY = -1
  for (let y = 0; y < G; y++) {
    const sy = Math.min(projSize - 1, Math.floor(((y + 0.5) * projSize) / G))
    const sRow = sy * projSize
    const dRow = y * G
    for (let x = 0; x < G; x++) {
      const sx = Math.min(projSize - 1, Math.floor(((x + 0.5) * projSize) / G))
      if (projAlpha[sRow + sx]! >= 102) {
        targetMask[dRow + x] = 1
        if (x < aMinX) aMinX = x
        if (x > aMaxX) aMaxX = x
        if (y < aMinY) aMinY = y
        if (y > aMaxY) aMaxY = y
      }
    }
  }

  const focal0 = 0.5 / Math.tan((40 * Math.PI) / 360)
  if (aMaxX < aMinX || aMaxY < aMinY) {
    const u = new Float32Array(vertCount)
    const v = new Float32Array(vertCount)
    for (let i = 0; i < vertCount; i++) {
      const denom = Math.max(0.25, camDist - positionsNative[i * 3]!)
      u[i] = (positionsNative[i * 3 + 1]! / denom) * focal0 + 0.5
      v[i] = (-positionsNative[i * 3 + 2]! / denom) * focal0 + 0.5
    }
    return { u, v, iou: 0, params: { sc: focal0, du: 0.5, dv: 0.5, camDist } }
  }

  const stride = Math.max(1, Math.floor(vertCount / 14000))
  const subCount = Math.ceil(vertCount / stride)
  const uSub = new Float32Array(subCount)
  const vSub = new Float32Array(subCount)
  const meshMask = new Uint8Array(G * G)
  const dilMask = new Uint8Array(G * G)

  const aCx = ((aMinX + aMaxX) * 0.5) / (G - 1)
  const aCy = ((aMinY + aMaxY) * 0.5) / (G - 1)
  const aSpan = Math.max(aMaxX - aMinX, aMaxY - aMinY) / (G - 1)

  const evalIoU = (sc: number, du: number, dv: number): number => {
    meshMask.fill(0)
    const gScale = G - 1
    for (let i = 0; i < subCount; i++) {
      const pu = Math.round((uSub[i]! * sc + du) * gScale)
      const pv = Math.round((vSub[i]! * sc + dv) * gScale)
      if (pu >= 0 && pu < G && pv >= 0 && pv < G) {
        meshMask[pv * G + pu] = 1
      }
    }
    dilMask.set(meshMask)
    for (let y = 0; y < G; y++) {
      const row = y * G
      for (let x = 0; x < G; x++) {
        if (!meshMask[row + x]) continue
        if (x > 0) dilMask[row + x - 1] = 1
        if (x + 1 < G) dilMask[row + x + 1] = 1
        if (y > 0) dilMask[row - G + x] = 1
        if (y + 1 < G) dilMask[row + G + x] = 1
      }
    }
    let inter = 0
    let union = 0
    for (let i = 0; i < G * G; i++) {
      const a = dilMask[i]!
      const b = targetMask[i]!
      if (a & b) inter++
      if (a | b) union++
    }
    return union > 0 ? inter / union : 0
  }

  // Probe multiple camera distances (wide phone lens → standard → telephoto portrait)
  const distCandidates =
    Math.abs(camDist - 1.9) < 1e-4 ? [1.55, 1.9, 2.4, 3.1] : [camDist]

  let bestSc = focal0
  let bestDu = 0.5
  let bestDv = 0.5
  let bestDist = camDist
  let bestIou = -1

  for (const distCand of distCandidates) {
    let mU0 = Infinity
    let mU1 = -Infinity
    let mV0 = Infinity
    let mV1 = -Infinity
    for (let si = 0, i = 0; i < vertCount; i += stride, si++) {
      const denom = Math.max(0.25, distCand - positionsNative[i * 3]!)
      const ur = positionsNative[i * 3 + 1]! / denom
      const vr = -positionsNative[i * 3 + 2]! / denom
      uSub[si] = ur
      vSub[si] = vr
      if (ur < mU0) mU0 = ur
      if (ur > mU1) mU1 = ur
      if (vr < mV0) mV0 = vr
      if (vr > mV1) mV1 = vr
    }

    const mCx = (mU0 + mU1) * 0.5
    const mCy = (mV0 + mV1) * 0.5
    const mSpan = Math.max(mU1 - mU0, mV1 - mV0, 1e-6)
    const s0 = aSpan / mSpan
    const du0 = aCx - mCx * s0
    const dv0 = aCy - mCy * s0

    let candSc = s0
    let candDu = du0
    let candDv = dv0
    let candIou = evalIoU(s0, du0, dv0)

    const defIou = evalIoU(focal0, 0.5, 0.5)
    if (defIou > candIou) {
      candIou = defIou
      candSc = focal0
      candDu = 0.5
      candDv = 0.5
    }

    // Coarse search per candidate focal distance
    for (let ds = -2; ds <= 2; ds++) {
      const sc = candSc * (1 + ds * 0.035)
      for (let ddu = -1; ddu <= 1; ddu++) {
        const du = candDu + ddu * 0.014
        for (let ddv = -1; ddv <= 1; ddv++) {
          const dv = candDv + ddv * 0.014
          const iou = evalIoU(sc, du, dv)
          if (iou > candIou) {
            candIou = iou
            candSc = sc
            candDu = du
            candDv = dv
          }
        }
      }
    }

    if (candIou > bestIou) {
      bestIou = candIou
      bestSc = candSc
      bestDu = candDu
      bestDv = candDv
      bestDist = distCand
    }
  }

  // Fine refinement on winning focal distance
  for (let si = 0, i = 0; i < vertCount; i += stride, si++) {
    const denom = Math.max(0.25, bestDist - positionsNative[i * 3]!)
    uSub[si] = positionsNative[i * 3 + 1]! / denom
    vSub[si] = -positionsNative[i * 3 + 2]! / denom
  }

  const fineLevels: Array<[number, number]> = [
    [0.015, 0.006],
    [0.005, 0.002],
  ]
  for (const [stepS, stepD] of fineLevels) {
    const baseSc = bestSc
    const baseDu = bestDu
    const baseDv = bestDv
    for (let ds = -2; ds <= 2; ds++) {
      const sc = baseSc * (1 + ds * stepS)
      for (let ddu = -2; ddu <= 2; ddu++) {
        const du = baseDu + ddu * stepD
        for (let ddv = -2; ddv <= 2; ddv++) {
          const dv = baseDv + ddv * stepD
          const iou = evalIoU(sc, du, dv)
          if (iou > bestIou) {
            bestIou = iou
            bestSc = sc
            bestDu = du
            bestDv = dv
          }
        }
      }
    }
  }

  const u = new Float32Array(vertCount)
  const v = new Float32Array(vertCount)
  for (let i = 0; i < vertCount; i++) {
    const denom = Math.max(0.25, bestDist - positionsNative[i * 3]!)
    u[i] = (positionsNative[i * 3 + 1]! / denom) * bestSc + bestDu
    v[i] = (-positionsNative[i * 3 + 2]! / denom) * bestSc + bestDv
  }
  return {
    u,
    v,
    iou: bestIou,
    params: { sc: bestSc, du: bestDu, dv: bestDv, camDist: bestDist },
  }
}

/**
 * Cardinal side directions for auxiliary photo / video views (Y-up chart dirs):
 *   1 = Back (−Z), 2 = Right (+X), 3 = Left (−X)
 * Front (0) is always the Hero TripoSR photo.
 */
export type CardinalViewDir = 1 | 2 | 3

export const CARDINAL_VIEW_DIRS: readonly CardinalViewDir[] = [1, 2, 3]

/** Minimum silhouette IoU to accept an aux photo as a match for a cardinal side. */
export const AUX_VIEW_MIN_IOU = 0.16

/**
 * Remap TripoSR-native positions (+X front, +Y right, +Z up) so the chosen
 * cardinal side faces +X — letting alignFrontCamera reuse the same silhouette search.
 */
export function remapNativePositionsForCardinal(
  positionsNative: Float32Array,
  dir: CardinalViewDir,
): Float32Array {
  const out = new Float32Array(positionsNative.length)
  for (let i = 0; i < positionsNative.length; i += 3) {
    const x = positionsNative[i]!
    const y = positionsNative[i + 1]!
    const z = positionsNative[i + 2]!
    if (dir === 1) {
      // Back (−X): 180° yaw so the back faces +X; flip Y to keep photo left/right.
      out[i] = -x
      out[i + 1] = -y
      out[i + 2] = z
    } else if (dir === 2) {
      // Right (+Y): yaw so +Y faces +X.
      out[i] = y
      out[i + 1] = -x
      out[i + 2] = z
    } else {
      // Left (−Y): yaw so −Y faces +X.
      out[i] = -y
      out[i + 1] = x
      out[i + 2] = z
    }
  }
  return out
}

/** Depth along the remapped +X camera axis (same convention as front align). */
function cardinalDepthNative(
  positionsNative: Float32Array,
  dir: CardinalViewDir,
): Float32Array {
  const vertCount = Math.floor(positionsNative.length / 3)
  const depth = new Float32Array(vertCount)
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    const x = positionsNative[o]!
    const y = positionsNative[o + 1]!
    if (dir === 1) depth[i] = -x
    else if (dir === 2) depth[i] = y
    else depth[i] = -y
  }
  return depth
}

export function alignCardinalCamera(
  positionsNative: Float32Array,
  projAlpha: Uint8Array,
  projSize: number,
  dir: CardinalViewDir,
  camDist = 1.9,
): { u: Float32Array; v: Float32Array; iou: number; params: FrontCameraParams } {
  const remapped = remapNativePositionsForCardinal(positionsNative, dir)
  return alignFrontCamera(remapped, projAlpha, projSize, camDist)
}

export interface AuxViewProjection {
  projRgb: Uint8Array
  projAlpha: Uint8Array
  projSize: number
  /** Optional hint; otherwise the best IoU among back/left/right wins. */
  preferDir?: CardinalViewDir
}

export interface AssignedAuxView {
  dir: CardinalViewDir
  projRgb: Uint8Array
  projAlpha: Uint8Array
  projSize: number
  delightedRgb: Uint8Array
  u: Float32Array
  v: Float32Array
  vis: Float32Array
  iou: number
  detailMaps: {
    gradX: Float32Array
    gradY: Float32Array
    roughnessCue: Float32Array
    metallicCue: Float32Array
  }
}

/**
 * Match each auxiliary photo to at most one cardinal side via silhouette IoU,
 * then build occlusion-gated UV + visibility for texture projection.
 */
export function assignAndAlignAuxViews(
  positionsNative: Float32Array,
  indices: Uint32Array,
  auxViews: readonly AuxViewProjection[],
  options?: { camDist?: number; delightPhoto?: boolean; minIou?: number },
): AssignedAuxView[] {
  if (!auxViews.length) return []
  const camDist = options?.camDist ?? 1.9
  const delight = options?.delightPhoto !== false
  const minIou = options?.minIou ?? AUX_VIEW_MIN_IOU
  const vertCount = Math.floor(positionsNative.length / 3)
  const zRes = 512
  const eps = 0.035

  type Candidate = {
    viewIdx: number
    dir: CardinalViewDir
    iou: number
    u: Float32Array
    v: Float32Array
  }
  const candidates: Candidate[] = []

  for (let vi = 0; vi < auxViews.length; vi++) {
    const view = auxViews[vi]!
    const dirs: CardinalViewDir[] = view.preferDir
      ? [view.preferDir]
      : [...CARDINAL_VIEW_DIRS]
    for (const dir of dirs) {
      const aligned = alignCardinalCamera(
        positionsNative,
        view.projAlpha,
        view.projSize,
        dir,
        camDist,
      )
      candidates.push({
        viewIdx: vi,
        dir,
        iou: aligned.iou,
        u: aligned.u,
        v: aligned.v,
      })
    }
  }

  candidates.sort((a, b) => b.iou - a.iou)
  const usedViews = new Set<number>()
  const usedDirs = new Set<CardinalViewDir>()
  const assigned: AssignedAuxView[] = []

  for (const cand of candidates) {
    if (cand.iou < minIou) break
    if (usedViews.has(cand.viewIdx) || usedDirs.has(cand.dir)) continue
    usedViews.add(cand.viewIdx)
    usedDirs.add(cand.dir)

    const view = auxViews[cand.viewIdx]!
    const depth = cardinalDepthNative(positionsNative, cand.dir)
    const zBuf = rasterizeMaxZBuffer(cand.u, cand.v, depth, indices, null, zRes)
    const vis = new Float32Array(vertCount)
    for (let i = 0; i < vertCount; i++) {
      const iu = Math.max(0, Math.min(zRes - 1, Math.round(cand.u[i]! * (zRes - 1))))
      const iv = Math.max(0, Math.min(zRes - 1, Math.round(cand.v[i]! * (zRes - 1))))
      const depthDiff = zBuf[iv * zRes + iu]! - depth[i]!
      vis[i] = Math.max(
        0,
        Math.min(1, 1 - Math.max(0, depthDiff - eps * 0.5) / (eps * 1.5)),
      )
    }

    const delightedRgb = delight
      ? delightPhotoRgb(view.projRgb, view.projAlpha, view.projSize, 0.36)
      : view.projRgb
    const detailMaps = buildPhotoDetailMaps(view.projRgb, view.projAlpha, view.projSize)

    assigned.push({
      dir: cand.dir,
      projRgb: view.projRgb,
      projAlpha: view.projAlpha,
      projSize: view.projSize,
      delightedRgb,
      u: cand.u,
      v: cand.v,
      vis,
      iou: cand.iou,
      detailMaps,
    })
  }

  return assigned
}

/** Match aux photo mean colour to calibrated TripoSR colour in the visible region. */
function matchAuxPhotometricGain(
  photoRgb: Float32Array,
  referenceRgb: Float32Array,
  weights: Float32Array,
): [number, number, number] {
  let count = 0
  const src = [0, 0, 0]
  const dst = [0, 0, 0]
  for (let i = 0; i < weights.length; i++) {
    if (weights[i]! < 0.55) continue
    const o = i * 3
    src[0]! += photoRgb[o]!
    src[1]! += photoRgb[o + 1]!
    src[2]! += photoRgb[o + 2]!
    dst[0]! += referenceRgb[o]!
    dst[1]! += referenceRgb[o + 1]!
    dst[2]! += referenceRgb[o + 2]!
    count++
  }
  if (count < 80) return [1, 1, 1]
  const inv = 1 / count
  return [
    Math.min(1.35, Math.max(0.75, (dst[0]! * inv) / Math.max(0.04, src[0]! * inv))),
    Math.min(1.35, Math.max(0.75, (dst[1]! * inv) / Math.max(0.04, src[1]! * inv))),
    Math.min(1.35, Math.max(0.75, (dst[2]! * inv) / Math.max(0.04, src[2]! * inv))),
  ]
}

/**
 * Gentle intrinsic delighting on the edge-decontaminated projection photo so baked
 * directional cast shadows and blown specular highlights don't double-shade when
 * relit in Blender Cycles/EEVEE or the Three.js studio turntable.
 */
export function delightPhotoRgb(
  projRgb: Uint8Array,
  projAlpha: Uint8Array,
  projSize: number,
  strength = 0.36,
): Uint8Array {
  const n = projSize * projSize
  const out = new Uint8Array(projRgb)
  if (n < 16 || strength <= 1e-4) return out

  // Compute low-res (128²) foreground-masked illumination envelope via separable box blur
  const g = Math.min(128, projSize)
  const lumGrid = new Float32Array(g * g)
  const wGrid = new Float32Array(g * g)
  const lumHist = new Uint32Array(256)
  let fgCount = 0

  for (let gy = 0; gy < g; gy++) {
    const sy = Math.min(projSize - 1, Math.floor(((gy + 0.5) * projSize) / g))
    const sRow = sy * projSize
    for (let gx = 0; gx < g; gx++) {
      const sx = Math.min(projSize - 1, Math.floor(((gx + 0.5) * projSize) / g))
      const idx = sRow + sx
      if (projAlpha[idx]! < 128) continue
      const o = idx * 3
      const l =
        (0.299 * projRgb[o]! + 0.587 * projRgb[o + 1]! + 0.114 * projRgb[o + 2]!) / 255
      lumGrid[gy * g + gx] = l
      wGrid[gy * g + gx] = 1
      lumHist[Math.min(255, Math.round(l * 255))]!++
      fgCount++
    }
  }
  if (fgCount < 32) return out

  const medLum = Math.max(0.18, Math.min(0.82, percentileFromHistogram(lumHist, fgCount, 0.55)))

  // 2-pass separable normalized blur (radius ~6% of grid) for smooth lighting field
  const rad = Math.max(3, Math.round(g * 0.065))
  const tmpL = new Float32Array(g * g)
  const tmpW = new Float32Array(g * g)

  const blurPass = (srcL: Float32Array, srcW: Float32Array, dstL: Float32Array, dstW: Float32Array) => {
    // Horizontal
    for (let y = 0; y < g; y++) {
      const row = y * g
      for (let x = 0; x < g; x++) {
        let sL = 0
        let sW = 0
        const x0 = Math.max(0, x - rad)
        const x1 = Math.min(g - 1, x + rad)
        for (let k = x0; k <= x1; k++) {
          sL += srcL[row + k]!
          sW += srcW[row + k]!
        }
        tmpL[row + x] = sL
        tmpW[row + x] = sW
      }
    }
    // Vertical
    for (let y = 0; y < g; y++) {
      const y0 = Math.max(0, y - rad)
      const y1 = Math.min(g - 1, y + rad)
      for (let x = 0; x < g; x++) {
        let sL = 0
        let sW = 0
        for (let k = y0; k <= y1; k++) {
          const i = k * g + x
          sL += tmpL[i]!
          sW += tmpW[i]!
        }
        dstL[y * g + x] = sW > 1e-6 ? sL / sW : medLum
        dstW[y * g + x] = sW > 1e-6 ? 1 : 0
      }
    }
  }

  const envL = new Float32Array(g * g)
  const envW = new Float32Array(g * g)
  blurPass(lumGrid, wGrid, envL, envW)
  blurPass(envL, envW, lumGrid, wGrid)

  const scaleToGrid = (g - 1) / Math.max(1, projSize - 1)
  for (let y = 0; y < projSize; y++) {
    const gyF = y * scaleToGrid
    const gy0 = Math.floor(gyF)
    const gy1 = Math.min(g - 1, gy0 + 1)
    const ty = gyF - gy0
    const row = y * projSize
    for (let x = 0; x < projSize; x++) {
      const idx = row + x
      const gxF = x * scaleToGrid
      const gx0 = Math.floor(gxF)
      const gx1 = Math.min(g - 1, gx0 + 1)
      const tx = gxF - gx0

      const l00 = lumGrid[gy0 * g + gx0]!
      const l10 = lumGrid[gy0 * g + gx1]!
      const l01 = lumGrid[gy1 * g + gx0]!
      const l11 = lumGrid[gy1 * g + gx1]!
      const localEnv =
        (l00 * (1 - tx) + l10 * tx) * (1 - ty) + (l01 * (1 - tx) + l11 * tx) * ty

      const o = idx * 3
      const r = projRgb[o]! / 255
      const gg = projRgb[o + 1]! / 255
      const b = projRgb[o + 2]! / 255
      const lum = 0.299 * r + 0.587 * gg + 0.114 * b

      // Edge-preserving damping: avoid over-lifting genuinely dark materials (black hair/clothes)
      const materialProtect = smoothstep(0.08, 0.28, lum)
      const ratio = medLum / Math.max(0.12, localEnv)
      const gain = Math.max(0.8, Math.min(1.26, Math.pow(ratio, strength * materialProtect)))

      let nr = r * gain
      let ng = gg * gain
      let nb = b * gain

      // Soft highlight rolloff to pull blown specular hotspots toward albedo
      const maxC = Math.max(nr, ng, nb)
      if (maxC > 0.91) {
        const excess = maxC - 0.91
        const compressed = 0.91 + excess / (1 + excess * 3.5)
        const s = compressed / maxC
        nr *= s
        ng *= s
        nb *= s
      }

      out[o] = Math.round(clamp01(nr) * 255)
      out[o + 1] = Math.round(clamp01(ng) * 255)
      out[o + 2] = Math.round(clamp01(nb) * 255)
    }
  }

  return out
}

/**
 * Precompute multi-scale luminance gradient (gx, gy) and local texture roughness cue
 * on the front projection photo for tangent-space micro-normal & PBR roughness baking.
 */
function buildPhotoDetailMaps(
  projRgb: Uint8Array,
  projAlpha: Uint8Array,
  size: number,
): { gradX: Float32Array; gradY: Float32Array; roughnessCue: Float32Array; metallicCue: Float32Array } {
  const n = size * size
  const luma = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const o = i * 3
    luma[i] = (0.299 * projRgb[o]! + 0.587 * projRgb[o + 1]! + 0.114 * projRgb[o + 2]!) / 255
  }

  const gradX = new Float32Array(n)
  const gradY = new Float32Array(n)
  const roughnessCue = new Float32Array(n)
  const metallicCue = new Float32Array(n)
  roughnessCue.fill(0.58)

  const clampIdx = (v: number) => (v < 0 ? 0 : v >= size ? size - 1 : v)

  for (let y = 0; y < size; y++) {
    const ym1 = clampIdx(y - 1) * size
    const y0 = y * size
    const yp1 = clampIdx(y + 1) * size
    const ym2 = clampIdx(y - 2) * size
    const yp2 = clampIdx(y + 2) * size
    for (let x = 0; x < size; x++) {
      const idx = y0 + x
      if (projAlpha[idx]! < 64) continue
      const xm1 = clampIdx(x - 1)
      const xp1 = clampIdx(x + 1)
      const xm2 = clampIdx(x - 2)
      const xp2 = clampIdx(x + 2)

      // Fine Scharr derivative (3x3) + medium 5px central difference
      const gxFine =
        (3 * (luma[ym1 + xp1]! - luma[ym1 + xm1]!) +
          10 * (luma[y0 + xp1]! - luma[y0 + xm1]!) +
          3 * (luma[yp1 + xp1]! - luma[yp1 + xm1]!)) /
        32
      const gyFine =
        (3 * (luma[yp1 + xm1]! - luma[ym1 + xm1]!) +
          10 * (luma[yp1 + x]! - luma[ym1 + x]!) +
          3 * (luma[yp1 + xp1]! - luma[ym1 + xp1]!)) /
        32

      const gxMed = (luma[y0 + xp2]! - luma[y0 + xm2]!) * 0.25
      const gyMed = (luma[yp2 + x]! - luma[ym2 + x]!) * 0.25

      // Soft-clamp gradients via tanh so crisp albedo paint borders don't create noisy normal spikes
      const gx = Math.tanh((0.65 * gxFine + 0.35 * gxMed) * 3.8)
      const gy = Math.tanh((0.65 * gyFine + 0.35 * gyMed) * 3.8)
      gradX[idx] = gx
      gradY[idx] = gy

      // Estimate spatially varying roughness from micro-variation, saturation, and specular brightness
      const o = idx * 3
      const r = projRgb[o]! / 255
      const g = projRgb[o + 1]! / 255
      const b = projRgb[o + 2]! / 255
      const maxC = Math.max(r, g, b)
      const minC = Math.min(r, g, b)
      const sat = maxC > 1e-4 ? (maxC - minC) / maxC : 0
      const l = luma[idx]!
      const gradMag = Math.hypot(gxFine, gyFine)

      // High fine texture gradient (knitwear, fur, hair, denim) → rougher (0.68..0.85)
      // Smooth mid-dark or specular highlights → glossier (0.30..0.52)
      // Warm mid-tone skin-like hues → natural satin (0.48..0.58)
      const isWarmSkin = r > g * 1.04 && g > b * 1.02 && l > 0.24 && l < 0.85 && sat > 0.1 && sat < 0.58
      let rough = 0.56 + Math.min(0.28, gradMag * 2.2) - smoothstep(0.74, 0.96, l) * (1 - sat * 0.6) * 0.26
      if (isWarmSkin) {
        rough = rough * 0.55 + 0.52 * 0.45
      }
      roughnessCue[idx] = Math.max(0.28, Math.min(0.88, rough))

      // Conservative metallic hint: only bright, low-saturation specular glints on non-skin surfaces
      const specMetal =
        !isWarmSkin && sat < 0.14 && l > 0.72 && gradMag > 0.04
          ? smoothstep(0.72, 0.94, l) * (1 - sat / 0.14) * 0.32
          : 0
      metallicCue[idx] = specMetal
    }
  }

  return { gradX, gradY, roughnessCue, metallicCue }
}

/** Exact scanline triangle depth rasterizer (keeps maximum depth per pixel). */
function rasterizeMaxZBuffer(
  u: Float32Array,
  v: Float32Array,
  depth: Float32Array,
  indices: Uint32Array,
  faceList: Int32Array | null,
  res: number,
): Float32Array {
  const zbuf = new Float32Array(res * res)
  zbuf.fill(-1e9)
  const scale = res - 1
  const count = faceList ? faceList.length : Math.floor(indices.length / 3)

  for (let k = 0; k < count; k++) {
    const f = faceList ? faceList[k]! : k
    const ia = indices[f * 3]!
    const ib = indices[f * 3 + 1]!
    const ic = indices[f * 3 + 2]!
    const x0 = u[ia]! * scale
    const y0 = v[ia]! * scale
    const z0 = depth[ia]!
    const x1 = u[ib]! * scale
    const y1 = v[ib]! * scale
    const z1 = depth[ib]!
    const x2 = u[ic]! * scale
    const y2 = v[ic]! * scale
    const z2 = depth[ic]!

    const denom = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    if (Math.abs(denom) < 1e-6) continue
    const invDenom = 1 / denom

    const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)))
    const maxX = Math.min(res - 1, Math.ceil(Math.max(x0, x1, x2)))
    const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)))
    const maxY = Math.min(res - 1, Math.ceil(Math.max(y0, y1, y2)))

    for (let gy = minY; gy <= maxY; gy++) {
      const py = gy + 0.5
      const row = gy * res
      for (let gx = minX; gx <= maxX; gx++) {
        const px = gx + 0.5
        const w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * invDenom
        if (w0 < -1e-3) continue
        const w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * invDenom
        if (w1 < -1e-3) continue
        const w2 = 1 - w0 - w1
        if (w2 < -1e-3) continue
        const zv = w0 * z0 + w1 * z1 + w2 * z2
        if (zv > zbuf[row + gx]!) zbuf[row + gx] = zv
      }
    }
  }
  return zbuf
}

function sampleScalarBilinear(
  buf: Float32Array,
  size: number,
  u: number,
  v: number,
): number {
  const maxIdx = size - 1
  const fx = Math.max(0, Math.min(maxIdx, u * maxIdx))
  const fy = Math.max(0, Math.min(maxIdx, v * maxIdx))
  const x0 = Math.floor(fx)
  const y0 = Math.floor(fy)
  const x1 = x0 < maxIdx ? x0 + 1 : maxIdx
  const y1 = y0 < maxIdx ? y0 + 1 : maxIdx
  const tx = fx - x0
  const ty = fy - y0
  const i00 = y0 * size + x0
  const i10 = y0 * size + x1
  const i01 = y1 * size + x0
  const i11 = y1 * size + x1
  return (
    (buf[i00]! * (1 - tx) + buf[i10]! * tx) * (1 - ty) +
    (buf[i01]! * (1 - tx) + buf[i11]! * tx) * ty
  )
}

function samplePhotoBilinear(
  projRgb: Uint8Array,
  projAlpha: Uint8Array,
  size: number,
  u: number,
  v: number,
  out: Float32Array,
  outOffset: number,
): number {
  const maxIdx = size - 1
  const fx = Math.max(0, Math.min(maxIdx, u * maxIdx))
  const fy = Math.max(0, Math.min(maxIdx, v * maxIdx))
  const x0 = Math.floor(fx)
  const y0 = Math.floor(fy)
  const x1 = x0 < maxIdx ? x0 + 1 : maxIdx
  const y1 = y0 < maxIdx ? y0 + 1 : maxIdx
  const tx = fx - x0
  const ty = fy - y0
  const w00 = (1 - tx) * (1 - ty)
  const w10 = tx * (1 - ty)
  const w01 = (1 - tx) * ty
  const w11 = tx * ty

  const i00 = y0 * size + x0
  const i10 = y0 * size + x1
  const i01 = y1 * size + x0
  const i11 = y1 * size + x1
  const inv255 = 1 / 255

  out[outOffset] =
    (projRgb[i00 * 3]! * w00 +
      projRgb[i10 * 3]! * w10 +
      projRgb[i01 * 3]! * w01 +
      projRgb[i11 * 3]! * w11) *
    inv255
  out[outOffset + 1] =
    (projRgb[i00 * 3 + 1]! * w00 +
      projRgb[i10 * 3 + 1]! * w10 +
      projRgb[i01 * 3 + 1]! * w01 +
      projRgb[i11 * 3 + 1]! * w11) *
    inv255
  out[outOffset + 2] =
    (projRgb[i00 * 3 + 2]! * w00 +
      projRgb[i10 * 3 + 2]! * w10 +
      projRgb[i01 * 3 + 2]! * w01 +
      projRgb[i11 * 3 + 2]! * w11) *
    inv255

  return (
    (projAlpha[i00]! * w00 +
      projAlpha[i10]! * w10 +
      projAlpha[i01]! * w01 +
      projAlpha[i11]! * w11) *
    inv255
  )
}

const SIDE_FILL_ITERS = 240
const SIDE_LOWPASS_ITERS = 30
const SIDE_DETAIL_WEIGHT = 0.2
const SIDE_CHROMA_GAIN = 1.3

/** Uniform 1-ring relaxation of an RGB per-vertex field (Jacobi, `iters` passes). */
function adjacencyMeanRgb(
  vals: Float32Array,
  indices: Uint32Array,
  vertCount: number,
  iters: number,
): Float32Array {
  const deg = new Float32Array(vertCount)
  for (let i = 0; i < indices.length; i++) deg[indices[i]!]! += 2
  let cur = Float32Array.from(vals)
  let next = new Float32Array(vals.length)
  for (let it = 0; it < iters; it++) {
    next.fill(0)
    for (let f = 0; f + 2 < indices.length; f += 3) {
      const a = indices[f]! * 3
      const b = indices[f + 1]! * 3
      const c = indices[f + 2]! * 3
      for (let k = 0; k < 3; k++) {
        next[a + k]! += cur[b + k]! + cur[c + k]!
        next[b + k]! += cur[a + k]! + cur[c + k]!
        next[c + k]! += cur[a + k]! + cur[b + k]!
      }
    }
    for (let v = 0; v < vertCount; v++) {
      const inv = 1 / Math.max(1, deg[v]!)
      const o = v * 3
      next[o]! *= inv
      next[o + 1]! *= inv
      next[o + 2]! *= inv
    }
    const swap = cur
    cur = next
    next = swap
  }
  return cur
}

/**
 * Extend the front photo colour onto back/side vertices. Front-visible vertices
 * (knownW > 0.5) are clamped to the photo colour and the rest harmonically relax toward
 * their neighbours; only the chroma of that fill is kept, and luminance comes from the
 * low-passed TripoSR colour plus a small detail residual.
 */
export function extendFrontColors(
  baseRgb: Float32Array,
  photoRgb: Float32Array,
  knownW: Float32Array,
  indices: Uint32Array,
  vertCount: number,
): Float32Array {
  let knownCount = 0
  for (let i = 0; i < vertCount; i++) if (knownW[i]! > 0.5) knownCount++
  if (knownCount === 0 || knownCount === vertCount) return Float32Array.from(baseRgb)

  const baseLp = adjacencyMeanRgb(baseRgb, indices, vertCount, SIDE_LOWPASS_ITERS)
  const known = new Uint8Array(vertCount)
  let cur = new Float32Array(vertCount * 3)
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    known[i] = knownW[i]! > 0.5 ? 1 : 0
    const src = known[i] ? photoRgb : baseLp
    cur[o] = src[o]!
    cur[o + 1] = src[o + 1]!
    cur[o + 2] = src[o + 2]!
  }
  let next = new Float32Array(vertCount * 3)
  const deg = new Float32Array(vertCount)
  for (let i = 0; i < indices.length; i++) deg[indices[i]!]! += 2

  for (let it = 0; it < SIDE_FILL_ITERS; it++) {
    next.fill(0)
    for (let f = 0; f + 2 < indices.length; f += 3) {
      const a = indices[f]! * 3
      const b = indices[f + 1]! * 3
      const c = indices[f + 2]! * 3
      for (let k = 0; k < 3; k++) {
        next[a + k]! += cur[b + k]! + cur[c + k]!
        next[b + k]! += cur[a + k]! + cur[c + k]!
        next[c + k]! += cur[a + k]! + cur[b + k]!
      }
    }
    for (let v = 0; v < vertCount; v++) {
      const o = v * 3
      if (known[v]) {
        next[o] = photoRgb[o]!
        next[o + 1] = photoRgb[o + 1]!
        next[o + 2] = photoRgb[o + 2]!
      } else {
        const inv = 1 / Math.max(1, deg[v]!)
        next[o]! *= inv
        next[o + 1]! *= inv
        next[o + 2]! *= inv
      }
    }
    const swap = cur
    cur = next
    next = swap
  }

  const out = new Float32Array(vertCount * 3)
  for (let v = 0; v < vertCount; v++) {
    const o = v * 3
    const lumBase =
      0.299 * baseLp[o]! + 0.587 * baseLp[o + 1]! + 0.114 * baseLp[o + 2]!
    const lumDetail =
      0.299 * (baseRgb[o]! - baseLp[o]!) +
      0.587 * (baseRgb[o + 1]! - baseLp[o + 1]!) +
      0.114 * (baseRgb[o + 2]! - baseLp[o + 2]!)
    const lumFill = 0.299 * cur[o]! + 0.587 * cur[o + 1]! + 0.114 * cur[o + 2]!
    const base = lumBase + SIDE_DETAIL_WEIGHT * lumDetail
    for (let k = 0; k < 3; k++) {
      const chroma = (cur[o + k]! - lumFill) * SIDE_CHROMA_GAIN
      out[o + k] = clamp01(base + chroma)
    }
  }
  return out
}

/** Harmonic relaxation of a scalar per-vertex property (e.g. roughness) from front to sides/back. */
function extendFrontScalar(
  frontVal: Float32Array,
  knownW: Float32Array,
  indices: Uint32Array,
  vertCount: number,
  defaultVal: number,
  iters = 90,
): Float32Array {
  let knownCount = 0
  for (let i = 0; i < vertCount; i++) if (knownW[i]! > 0.5) knownCount++
  if (knownCount === 0) return new Float32Array(vertCount).fill(defaultVal)

  const known = new Uint8Array(vertCount)
  let cur = new Float32Array(vertCount)
  for (let i = 0; i < vertCount; i++) {
    known[i] = knownW[i]! > 0.5 ? 1 : 0
    cur[i] = known[i] ? frontVal[i]! : defaultVal
  }
  let next = new Float32Array(vertCount)
  const deg = new Float32Array(vertCount)
  for (let i = 0; i < indices.length; i++) deg[indices[i]!]! += 2

  for (let it = 0; it < iters; it++) {
    next.fill(0)
    for (let f = 0; f + 2 < indices.length; f += 3) {
      const a = indices[f]!
      const b = indices[f + 1]!
      const c = indices[f + 2]!
      next[a]! += cur[b]! + cur[c]!
      next[b]! += cur[a]! + cur[c]!
      next[c]! += cur[a]! + cur[b]!
    }
    for (let v = 0; v < vertCount; v++) {
      if (known[v]) next[v] = frontVal[v]!
      else next[v] = next[v]! / Math.max(1, deg[v]!)
    }
    const swap = cur
    cur = next
    next = swap
  }
  return cur
}

function percentileFromHistogram(hist: Uint32Array, total: number, p: number): number {
  const target = Math.max(0, Math.min(total - 1, Math.floor(total * p)))
  let acc = 0
  for (let b = 0; b < 256; b++) {
    acc += hist[b]!
    if (acc > target) return b / 255
  }
  return 1
}

/**
 * Calibrate TripoSR's inferred vertex colors using the front-visible reference
 * photo (5th–95th percentile gain/bias per channel + saturation ratio), so sides
 * and back match the photo's black-point, highlights, and vibrancy seamlessly.
 */
export function calibrateTripoColors(
  tripoColors: Float32Array,
  photoColors: Float32Array,
  weights: Float32Array,
): Float32Array {
  const vertCount = weights.length
  const out = new Float32Array(tripoColors)

  const srcHists = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)]
  const dstHists = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)]
  let selCount = 0
  let satSrcSum = 0
  let satDstSum = 0

  for (let i = 0; i < vertCount; i++) {
    if (weights[i]! <= 0.65) continue
    selCount++
    const o = i * 3
    const sr = clamp01(tripoColors[o]!)
    const sg = clamp01(tripoColors[o + 1]!)
    const sb = clamp01(tripoColors[o + 2]!)
    const dr = clamp01(photoColors[o]!)
    const dg = clamp01(photoColors[o + 1]!)
    const db = clamp01(photoColors[o + 2]!)

    srcHists[0]![Math.round(sr * 255)]!++
    srcHists[1]![Math.round(sg * 255)]!++
    srcHists[2]![Math.round(sb * 255)]!++
    dstHists[0]![Math.round(dr * 255)]!++
    dstHists[1]![Math.round(dg * 255)]!++
    dstHists[2]![Math.round(db * 255)]!++

    const ls = 0.299 * sr + 0.587 * sg + 0.114 * sb
    const ld = 0.299 * dr + 0.587 * dg + 0.114 * db
    satSrcSum += Math.hypot(sr - ls, sg - ls, sb - ls)
    satDstSum += Math.hypot(dr - ld, dg - ld, db - ld)
  }

  if (selCount < 200) return out

  const gains = [1, 1, 1]
  const shifts = [0, 0, 0]
  for (let c = 0; c < 3; c++) {
    const sLo = percentileFromHistogram(srcHists[c]!, selCount, 0.05)
    const sHi = percentileFromHistogram(srcHists[c]!, selCount, 0.95)
    const dLo = percentileFromHistogram(dstHists[c]!, selCount, 0.05)
    const dHi = percentileFromHistogram(dstHists[c]!, selCount, 0.95)
    const rawGain = Math.max(0.85, Math.min(1.5, (dHi - dLo) / Math.max(0.08, sHi - sLo)))
    const gain = 1 + 0.8 * (rawGain - 1)
    const shift = 0.8 * (dLo - sLo * gain)
    gains[c] = gain
    shifts[c] = shift
  }

  const satSrc = satSrcSum / selCount
  const satDst = satDstSum / selCount
  const satRatio = Math.max(0.98, Math.min(1.35, satDst / Math.max(0.03, satSrc)))
  const satBoost = 1 + 0.6 * (satRatio - 1)

  const g0 = gains[0]!
  const g1 = gains[1]!
  const g2 = gains[2]!
  const s0 = shifts[0]!
  const s1 = shifts[1]!
  const s2 = shifts[2]!

  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    let r = clamp01(tripoColors[o]! * g0 + s0)
    let g = clamp01(tripoColors[o + 1]! * g1 + s1)
    let b = clamp01(tripoColors[o + 2]! * g2 + s2)
    const luma = 0.299 * r + 0.587 * g + 0.114 * b
    r = clamp01(luma + (r - luma) * satBoost)
    g = clamp01(luma + (g - luma) * satBoost)
    b = clamp01(luma + (b - luma) * satBoost)
    out[o] = r
    out[o + 1] = g
    out[o + 2] = b
  }
  return out
}

/**
 * Multi-scale geometric crevice ambient occlusion via Laplacian concavity along
 * vertex normals. Gently darkens recesses/folds (down to 0.72) and pops convex
 * ridges slightly (up to 1.04) for immediate sculpted 3D depth.
 */
export function computeCreviceAo(
  positions: Float32Array,
  indices: Uint32Array,
  normals: Float32Array,
): Float32Array {
  const vertCount = positions.length / 3
  const ao = new Float32Array(vertCount)
  ao.fill(1)
  if (vertCount < 3 || indices.length < 3) return ao

  let edgeSum = 0
  let edgeCnt = 0
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i]! * 3
    const b = indices[i + 1]! * 3
    edgeSum += Math.hypot(
      positions[b]! - positions[a]!,
      positions[b + 1]! - positions[a + 1]!,
      positions[b + 2]! - positions[a + 2]!,
    )
    edgeCnt++
  }
  const meanEdge = Math.max(1e-6, edgeSum / Math.max(1, edgeCnt))

  const accum = new Float32Array(positions.length)
  const counts = new Uint32Array(vertCount)
  for (let i = 0; i + 2 < indices.length; i += 3) {
    counts[indices[i]!]! += 2
    counts[indices[i + 1]!]! += 2
    counts[indices[i + 2]!]! += 2
  }

  const smoothStep = (buf: Float32Array) => {
    accum.fill(0)
    for (let i = 0; i + 2 < indices.length; i += 3) {
      const a = indices[i]! * 3
      const b = indices[i + 1]! * 3
      const c = indices[i + 2]! * 3
      const ax = buf[a]!
      const ay = buf[a + 1]!
      const az = buf[a + 2]!
      const bx = buf[b]!
      const by = buf[b + 1]!
      const bz = buf[b + 2]!
      const cx = buf[c]!
      const cy = buf[c + 1]!
      const cz = buf[c + 2]!
      accum[a]! += bx + cx
      accum[a + 1]! += by + cy
      accum[a + 2]! += bz + cz
      accum[b]! += ax + cx
      accum[b + 1]! += ay + cy
      accum[b + 2]! += az + cz
      accum[c]! += ax + bx
      accum[c + 1]! += ay + by
      accum[c + 2]! += az + bz
    }
    for (let v = 0; v < vertCount; v++) {
      const c = counts[v]!
      if (c === 0) continue
      const inv = 0.5 / c
      const o = v * 3
      buf[o] = 0.5 * buf[o]! + accum[o]! * inv
      buf[o + 1] = 0.5 * buf[o + 1]! + accum[o + 1]! * inv
      buf[o + 2] = 0.5 * buf[o + 2]! + accum[o + 2]! * inv
    }
  }

  const pFine = new Float32Array(positions)
  for (let it = 0; it < 6; it++) smoothStep(pFine)
  const pBroad = new Float32Array(pFine)
  for (let it = 0; it < 16; it++) smoothStep(pBroad)

  const invFine = 1 / meanEdge
  const invBroad = 1 / (meanEdge * 2)
  for (let v = 0; v < vertCount; v++) {
    const o = v * 3
    const nx = normals[o]!
    const ny = normals[o + 1]!
    const nz = normals[o + 2]!
    const cFine =
      ((pFine[o]! - positions[o]!) * nx +
        (pFine[o + 1]! - positions[o + 1]!) * ny +
        (pFine[o + 2]! - positions[o + 2]!) * nz) *
      invFine
    const cBroad =
      ((pBroad[o]! - positions[o]!) * nx +
        (pBroad[o + 1]! - positions[o + 1]!) * ny +
        (pBroad[o + 2]! - positions[o + 2]!) * nz) *
      invBroad
    const cavity = 0.5 * cFine + 0.5 * cBroad
    const val =
      1 - Math.max(0, cavity) * 0.45 + Math.max(0, -cavity) * 0.05
    ao[v] = Math.max(0.72, Math.min(1.04, val))
  }
  return ao
}

/**
 * True 3D hemispherical voxel-raycast ambient occlusion combined with local
 * crevice cavity (Blender Cycles AO bake style, ~15–25 ms, ~262 KB RAM).
 * Returns occlusion in [0.25..1.0] for glTF `occlusionTexture`.
 */
export function computeHemisphericalAo(
  positions: Float32Array,
  indices: Uint32Array,
  normals: Float32Array,
): Float32Array {
  const vertCount = Math.floor(positions.length / 3)
  const crevice = computeCreviceAo(positions, indices, normals)
  if (vertCount < 4 || indices.length < 3) {
    const out = new Float32Array(vertCount)
    for (let i = 0; i < vertCount; i++) out[i] = clamp01(crevice[i]!)
    return out
  }

  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    const x = positions[o]!
    const y = positions[o + 1]!
    const z = positions[o + 2]!
    if (x < minX) minX = x
    if (x > maxX) maxX = x
    if (y < minY) minY = y
    if (y > maxY) maxY = y
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }

  const G = 64
  const pad = 0.05 * Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-4)
  minX -= pad
  minY -= pad
  minZ -= pad
  maxX += pad
  maxY += pad
  maxZ += pad
  const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-4)
  const invVoxel = (G - 1) / span
  const voxelSize = span / (G - 1)
  const G2 = G * G
  const grid = new Uint8Array(G * G * G)

  const markPoint = (x: number, y: number, z: number) => {
    const ix = Math.max(0, Math.min(G - 1, Math.round((x - minX) * invVoxel)))
    const iy = Math.max(0, Math.min(G - 1, Math.round((y - minY) * invVoxel)))
    const iz = Math.max(0, Math.min(G - 1, Math.round((z - minZ) * invVoxel)))
    grid[iz * G2 + iy * G + ix] = 1
  }

  // Voxelize triangles (vertices + edge midpoints + centroid)
  for (let f = 0; f + 2 < indices.length; f += 3) {
    const a = indices[f]! * 3
    const b = indices[f + 1]! * 3
    const c = indices[f + 2]! * 3
    const ax = positions[a]!
    const ay = positions[a + 1]!
    const az = positions[a + 2]!
    const bx = positions[b]!
    const by = positions[b + 1]!
    const bz = positions[b + 2]!
    const cx = positions[c]!
    const cy = positions[c + 1]!
    const cz = positions[c + 2]!
    markPoint(ax, ay, az)
    markPoint(bx, by, bz)
    markPoint(cx, cy, cz)
    markPoint(0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz))
    markPoint(0.5 * (bx + cx), 0.5 * (by + cy), 0.5 * (bz + cz))
    markPoint(0.5 * (cx + ax), 0.5 * (cy + ay), 0.5 * (cz + az))
    markPoint((ax + bx + cx) / 3, (ay + by + cy) / 3, (az + bz + cz) / 3)
  }

  // 12 cosine-weighted Fibonacci hemisphere directions in local tangent space (+Z = normal)
  const RAY_COUNT = 12
  const rayDirs = new Float32Array(RAY_COUNT * 3)
  const golden = Math.PI * (3 - Math.sqrt(5))
  for (let k = 0; k < RAY_COUNT; k++) {
    const u = (k + 0.5) / RAY_COUNT
    const r = Math.sqrt(u)
    const theta = k * golden
    rayDirs[k * 3] = r * Math.cos(theta)
    rayDirs[k * 3 + 1] = r * Math.sin(theta)
    rayDirs[k * 3 + 2] = Math.sqrt(Math.max(0.04, 1 - u))
  }

  const out = new Float32Array(vertCount)
  const steps = [2.2, 3.4, 4.8, 6.5, 8.6, 11.2, 14.5]

  for (let v = 0; v < vertCount; v++) {
    const o = v * 3
    const px = positions[o]!
    const py = positions[o + 1]!
    const pz = positions[o + 2]!
    const nx = normals[o]!
    const ny = normals[o + 1]!
    const nz = normals[o + 2]!

    // Orthonormal basis (t1, t2, n)
    const rx = Math.abs(ny) < 0.9 ? 0 : 1
    const ry = Math.abs(ny) < 0.9 ? 1 : 0
    let t1x = ry * nz
    let t1y = -rx * nz
    let t1z = rx * ny - ry * nx
    const t1Len = Math.hypot(t1x, t1y, t1z) || 1
    t1x /= t1Len
    t1y /= t1Len
    t1z /= t1Len
    const t2x = ny * t1z - nz * t1y
    const t2y = nz * t1x - nx * t1z
    const t2z = nx * t1y - ny * t1x

    let occSum = 0
    for (let k = 0; k < RAY_COUNT; k++) {
      const lx = rayDirs[k * 3]!
      const ly = rayDirs[k * 3 + 1]!
      const lz = rayDirs[k * 3 + 2]!
      const dx = t1x * lx + t2x * ly + nx * lz
      const dy = t1y * lx + t2y * ly + ny * lz
      const dz = t1z * lx + t2z * ly + nz * lz

      for (let s = 0; s < steps.length; s++) {
        const dist = steps[s]! * voxelSize
        const gx = Math.round((px + dx * dist - minX) * invVoxel)
        const gy = Math.round((py + dy * dist - minY) * invVoxel)
        const gz = Math.round((pz + dz * dist - minZ) * invVoxel)
        if (gx < 0 || gx >= G || gy < 0 || gy >= G || gz < 0 || gz >= G) break
        if (grid[gz * G2 + gy * G + gx]) {
          // Nearer occluders darken more strongly than distant ones
          occSum += 1 - s / (steps.length + 2)
          break
        }
      }
    }

    const hemiAo = Math.max(0.28, 1 - (occSum / RAY_COUNT) * 0.85)
    const fineAo = clamp01(crevice[v]!)
    out[v] = Math.max(0.25, Math.min(1, hemiAo * 0.65 + fineAo * 0.35))
  }

  // Smooth 1-ring once so voxel ray quantization never looks blocky
  const smooth = new Float32Array(vertCount)
  const deg = new Float32Array(vertCount)
  for (let f = 0; f + 2 < indices.length; f += 3) {
    const a = indices[f]!
    const b = indices[f + 1]!
    const c = indices[f + 2]!
    smooth[a]! += out[b]! + out[c]!
    smooth[b]! += out[a]! + out[c]!
    smooth[c]! += out[a]! + out[b]!
    deg[a]! += 2
    deg[b]! += 2
    deg[c]! += 2
  }
  for (let v = 0; v < vertCount; v++) {
    const d = deg[v]!
    if (d > 0) out[v] = 0.5 * out[v]! + 0.5 * (smooth[v]! / d)
  }
  return out
}

/** Spatial hash holding pre-decimation 256³ high-res normals for O(1) high-to-low normal baking. */
interface HighResNormalHash {
  minX: number
  minY: number
  minZ: number
  invCell: number
  gridRes: number
  avgNormals: Float32Array
  counts: Uint16Array
}

function buildHighResNormalHash(
  positionsYup: Float32Array,
  normalsYup: Float32Array,
  gridRes = 72,
): HighResNormalHash {
  const vertCount = Math.floor(positionsYup.length / 3)
  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    const x = positionsYup[o]!
    const y = positionsYup[o + 1]!
    const z = positionsYup[o + 2]!
    if (x < minX) minX = x
    if (x > maxX) maxX = x
    if (y < minY) minY = y
    if (y > maxY) maxY = y
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-4)
  const invCell = (gridRes - 1) / span
  const g2 = gridRes * gridRes
  const total = gridRes * g2
  const avgNormals = new Float32Array(total * 3)
  const counts = new Uint16Array(total)

  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    const ix = Math.max(0, Math.min(gridRes - 1, Math.round((positionsYup[o]! - minX) * invCell)))
    const iy = Math.max(0, Math.min(gridRes - 1, Math.round((positionsYup[o + 1]! - minY) * invCell)))
    const iz = Math.max(0, Math.min(gridRes - 1, Math.round((positionsYup[o + 2]! - minZ) * invCell)))
    const cell = iz * g2 + iy * gridRes + ix
    avgNormals[cell * 3]! += normalsYup[o]!
    avgNormals[cell * 3 + 1]! += normalsYup[o + 1]!
    avgNormals[cell * 3 + 2]! += normalsYup[o + 2]!
    if (counts[cell]! < 65535) counts[cell]!++
  }

  for (let c = 0; c < total; c++) {
    if (counts[c]! === 0) continue
    const o = c * 3
    const len = Math.hypot(avgNormals[o]!, avgNormals[o + 1]!, avgNormals[o + 2]!)
    if (len > 1e-6) {
      avgNormals[o] = avgNormals[o]! / len
      avgNormals[o + 1] = avgNormals[o + 1]! / len
      avgNormals[o + 2] = avgNormals[o + 2]! / len
    }
  }

  return { minX, minY, minZ, invCell, gridRes, avgNormals, counts }
}

function projectDirection(
  dirId: number,
  x: number,
  y: number,
  z: number,
): [number, number, number] {
  switch (dirId) {
    case 1:
      return [-x, -y, -z] // -Z Back
    case 2:
      return [-z, -y, x] // +X Right
    case 3:
      return [z, -y, -x] // -X Left
    case 4:
      return [x, z, y] // +Y Top
    default:
      return [x, -z, -y] // -Y Bottom
  }
}

/**
 * Dynamic shelf packer that packs active UV charts by their true 3D surface area
 * and bounding aspect ratio (giving Front-Hero priority texel density) with zero
 * wasted slots for empty charts.
 */
function packChartRects(
  charts: Array<{ id: number; du: number; dv: number; area3D: number; isHero: boolean }>,
  atlasSize: number,
  margin: number,
): Map<number, [number, number, number, number]> {
  const result = new Map<number, [number, number, number, number]>()
  if (charts.length === 0) return result

  // Compute desired pixel dimensions at unit scale proportional to sqrt(area3D),
  // boosting Front-Hero so the primary camera view receives crisp photo resolution.
  const desired = charts.map((c) => {
    const aspect = Math.max(0.25, Math.min(4.0, c.du / Math.max(1e-5, c.dv)))
    const weight = c.isHero ? Math.sqrt(Math.max(1e-6, c.area3D)) * 1.95 : Math.sqrt(Math.max(1e-6, c.area3D))
    const h = Math.max(0.05, weight / Math.sqrt(aspect))
    const w = h * aspect
    return { id: c.id, w, h, isHero: c.isHero }
  })

  // Sort hero first, then tallest first for tight shelf packing
  desired.sort((a, b) => {
    if (a.isHero !== b.isHero) return a.isHero ? -1 : 1
    return b.h - a.h
  })

  const pad = margin * 2

  const tryPack = (scale: number): Map<number, [number, number, number, number]> | null => {
    const placed = new Map<number, [number, number, number, number]>()
    let curX = 0
    let curY = 0
    let shelfH = 0

    for (const item of desired) {
      const rw = Math.max(pad + 6, Math.ceil(item.w * scale) + pad)
      const rh = Math.max(pad + 6, Math.ceil(item.h * scale) + pad)
      if (rw > atlasSize || rh > atlasSize) return null
      if (curX + rw > atlasSize) {
        curX = 0
        curY += shelfH
        shelfH = 0
      }
      if (curY + rh > atlasSize) return null
      placed.set(item.id, [curX, curY, rw, rh])
      curX += rw
      if (rh > shelfH) shelfH = rh
    }
    return placed
  }

  // Binary search maximum uniform scale that packs every chart cleanly inside atlasSize²
  let lo = 1
  let hi = atlasSize * 4
  let best: Map<number, [number, number, number, number]> | null = null
  for (let it = 0; it < 18; it++) {
    const mid = 0.5 * (lo + hi)
    const packed = tryPack(mid)
    if (packed) {
      best = packed
      lo = mid
    } else {
      hi = mid
    }
  }

  if (best) return best

  // Ultra-defensive grid fallback (never triggered in practice)
  const cols = Math.ceil(Math.sqrt(charts.length))
  const rows = Math.ceil(charts.length / cols)
  const cw = Math.floor(atlasSize / cols)
  const ch = Math.floor(atlasSize / rows)
  for (let i = 0; i < charts.length; i++) {
    const r = Math.floor(i / cols)
    const col = i % cols
    result.set(charts[i]!.id, [col * cw, r * ch, cw, ch])
  }
  return result
}

/** Dilate painted RGB texels `passes` pixels outward into gutters; optionally re-normalize normal maps. */
function dilateAtlasBuffer(
  buf: Uint8Array,
  mask: Uint8Array,
  atlasSize: number,
  passes: number,
  renormalizeNormal = false,
): Uint8Array {
  let cur: Uint8Array = buf
  let next: Uint8Array = new Uint8Array(buf.length)
  let curMask: Uint8Array = Uint8Array.from(mask)
  let nextMask: Uint8Array = new Uint8Array(mask.length)

  for (let pass = 0; pass < passes; pass++) {
    next.set(cur)
    nextMask.set(curMask)
    let changed = false
    for (let y = 0; y < atlasSize; y++) {
      const row = y * atlasSize
      for (let x = 0; x < atlasSize; x++) {
        const idx = row + x
        if (curMask[idx]) continue
        let r = 0
        let g = 0
        let b = 0
        let cnt = 0
        if (x > 0 && curMask[idx - 1]) {
          const o = (idx - 1) * 3
          r += cur[o]!
          g += cur[o + 1]!
          b += cur[o + 2]!
          cnt++
        }
        if (x + 1 < atlasSize && curMask[idx + 1]) {
          const o = (idx + 1) * 3
          r += cur[o]!
          g += cur[o + 1]!
          b += cur[o + 2]!
          cnt++
        }
        if (y > 0 && curMask[idx - atlasSize]) {
          const o = (idx - atlasSize) * 3
          r += cur[o]!
          g += cur[o + 1]!
          b += cur[o + 2]!
          cnt++
        }
        if (y + 1 < atlasSize && curMask[idx + atlasSize]) {
          const o = (idx + atlasSize) * 3
          r += cur[o]!
          g += cur[o + 1]!
          b += cur[o + 2]!
          cnt++
        }
        if (cnt > 0) {
          const o = idx * 3
          if (renormalizeNormal) {
            const nx = (r / cnt) / 127.5 - 1
            const ny = (g / cnt) / 127.5 - 1
            const nz = (b / cnt) / 127.5 - 1
            const len = Math.hypot(nx, ny, nz) || 1
            next[o] = Math.round(((nx / len) * 0.5 + 0.5) * 255)
            next[o + 1] = Math.round(((ny / len) * 0.5 + 0.5) * 255)
            next[o + 2] = Math.round(((nz / len) * 0.5 + 0.5) * 255)
          } else {
            next[o] = Math.round(r / cnt)
            next[o + 1] = Math.round(g / cnt)
            next[o + 2] = Math.round(b / cnt)
          }
          nextMask[idx] = 1
          changed = true
        }
      }
    }
    const sB = cur
    cur = next
    next = sB
    const sM = curMask
    curMask = nextMask
    nextMask = sM
    if (!changed) break
  }
  return cur
}

export const EAR_CHROMA_KEEP = 0.3

export type EarZone = [cx: number, cy: number, rx: number, ry: number]

/** Ear ellipses in projection UV, placed outward from the contour's widest points. */
export function earZonesFor(contourUv: Float32Array): EarZone[] {
  const count = Math.min(33, contourUv.length / 2)
  if (count < 3) return []
  let minX = Infinity
  let maxX = -Infinity
  let iMin = 0
  let iMax = 0
  for (let k = 0; k < count; k++) {
    const x = contourUv[k * 2]!
    if (x < minX) {
      minX = x
      iMin = k
    }
    if (x > maxX) {
      maxX = x
      iMax = k
    }
  }
  const fw = maxX - minX
  if (fw <= 1e-4) return []
  const left: EarZone = [
    contourUv[iMin * 2]! - 0.06 * fw,
    contourUv[iMin * 2 + 1]! - 0.1 * fw,
    0.1 * fw,
    0.17 * fw,
  ]
  const right: EarZone = [
    contourUv[iMax * 2]! + 0.06 * fw,
    contourUv[iMax * 2 + 1]! - 0.1 * fw,
    0.1 * fw,
    0.17 * fw,
  ]
  return [left, right]
}

/** Smooth ear weight (0..1) at projection UV (u, v). */
export function earWeight(u: number, v: number, zones: EarZone[]): number {
  let w = 0
  for (const [cx, cy, rx, ry] of zones) {
    const d2 = ((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2
    const wi = Math.max(0, Math.min(1, (1.3 - d2) / 0.3))
    if (wi > w) w = wi
  }
  return w
}

/**
 * Full Blender-grade post-processing + PBR texture baking:
 * optional QEM decimation, multi-FOV alignment, photo delighting, 3D hemispherical AO,
 * dynamic multi-layer UV atlas packing, tangent-space normal map + VEC4 TANGENTs,
 * spatially varying ORM map, and y = 0 grounding.
 */
export function buildTexturedMesh(params: {
  positionsNative: Float32Array
  indices: Uint32Array
  tripoColors: Float32Array
  projRgb: Uint8Array
  projAlpha: Uint8Array
  projSize: number
  atlasSize?: number
  camDist?: number
  earZones?: EarZone[]
  /** Optional target triangle budget for QEM decimation (omit to preserve raw face count) */
  targetTriangles?: number
  /** Delight front photo before baking baseColor (default true) */
  delightPhoto?: boolean
  /**
   * Extra orbit photos / video keyframes. Each is silhouette-matched to back /
   * left / right and projected onto those charts for real back-side colour.
   */
  auxViews?: readonly AuxViewProjection[]
}): BakedTexturedMesh {
  const {
    projRgb: rawProjRgb,
    projAlpha,
    projSize,
    atlasSize = 1024,
    camDist = 1.9,
    earZones = [],
    targetTriangles,
    delightPhoto = true,
    auxViews = [],
  } = params

  const rawFaceCount = Math.floor(params.indices.length / 3)

  // Compute Y-up transform bounds from the original high-res mesh so high-to-low normal
  // lookup shares the exact same normalized coordinate frame as the decimated mesh.
  const rawPos = params.positionsNative
  const rawIdx = params.indices
  const rawTripoColors = params.tripoColors

  let hiResNormalHash: HighResNormalHash | null = null
  let positionsNative = rawPos
  let indices = rawIdx
  let tripoColors = rawTripoColors

  if (targetTriangles && targetTriangles > 0 && rawFaceCount > targetTriangles) {
    const hiNormNative = computeSmoothVertexNormals(rawPos, rawIdx)
    const hiVertCount = Math.floor(rawPos.length / 3)
    const hiPosYup = new Float32Array(rawPos.length)
    const hiNormYup = new Float32Array(hiNormNative.length)
    let rMinX = Infinity
    let rMinY = Infinity
    let rMinZ = Infinity
    let rMaxX = -Infinity
    let rMaxY = -Infinity
    let rMaxZ = -Infinity
    for (let i = 0; i < hiVertCount; i++) {
      const o = i * 3
      const x = rawPos[o + 1]!
      const y = rawPos[o + 2]!
      const z = rawPos[o]!
      hiPosYup[o] = x
      hiPosYup[o + 1] = y
      hiPosYup[o + 2] = z
      hiNormYup[o] = hiNormNative[o + 1]!
      hiNormYup[o + 1] = hiNormNative[o + 2]!
      hiNormYup[o + 2] = hiNormNative[o]!
      if (x < rMinX) rMinX = x
      if (x > rMaxX) rMaxX = x
      if (y < rMinY) rMinY = y
      if (y > rMaxY) rMaxY = y
      if (z < rMinZ) rMinZ = z
      if (z > rMaxZ) rMaxZ = z
    }
    const rCx = (rMinX + rMaxX) * 0.5
    const rCz = (rMinZ + rMaxZ) * 0.5
    const rScale = 1.6 / Math.max(rMaxX - rMinX, rMaxY - rMinY, rMaxZ - rMinZ, 1e-6)
    for (let i = 0; i < hiVertCount; i++) {
      const o = i * 3
      hiPosYup[o] = (hiPosYup[o]! - rCx) * rScale
      hiPosYup[o + 1] = (hiPosYup[o + 1]! - rMinY) * rScale
      hiPosYup[o + 2] = (hiPosYup[o + 2]! - rCz) * rScale
    }
    hiResNormalHash = buildHighResNormalHash(hiPosYup, hiNormYup, 72)

    const dec = decimateMeshQem({
      positions: rawPos,
      indices: rawIdx,
      colors: rawTripoColors,
      targetTriangles,
    })
    positionsNative = dec.positions
    indices = dec.indices
    tripoColors = dec.colors ?? rawTripoColors
  }

  const vertCount = Math.floor(positionsNative.length / 3)
  const faceCount = Math.floor(indices.length / 3)
  const normalsNative = computeSmoothVertexNormals(positionsNative, indices)

  // 1) Multi-FOV Silhouette-IoU front camera alignment
  const { u: uFront, v: vFront, iou: alignmentIoU } = alignFrontCamera(
    positionsNative,
    projAlpha,
    projSize,
    camDist,
  )

  // 2) Delight front photo for cleaner albedo & build micro-detail + roughness/metallic cues
  const projRgb = delightPhoto
    ? delightPhotoRgb(rawProjRgb, projAlpha, projSize, 0.36)
    : rawProjRgb
  const detailMaps = buildPhotoDetailMaps(rawProjRgb, projAlpha, projSize)

  // 3) Exact 512² front depth buffer for occlusion gating
  const zRes = 512
  const xDepth = new Float32Array(vertCount)
  for (let i = 0; i < vertCount; i++) xDepth[i] = positionsNative[i * 3]!
  const frontZBuf = rasterizeMaxZBuffer(uFront, vFront, xDepth, indices, null, zRes)

  const frontVis = new Float32Array(vertCount)
  const photoVerts = new Float32Array(vertCount * 3)
  const roughVerts = new Float32Array(vertCount)
  const metalVerts = new Float32Array(vertCount)
  const calWeights = new Float32Array(vertCount)
  const eps = 0.035

  for (let i = 0; i < vertCount; i++) {
    const iu = Math.max(0, Math.min(zRes - 1, Math.round(uFront[i]! * (zRes - 1))))
    const iv = Math.max(0, Math.min(zRes - 1, Math.round(vFront[i]! * (zRes - 1))))
    const depthDiff = frontZBuf[iv * zRes + iu]! - xDepth[i]!
    const vis = Math.max(
      0,
      Math.min(1, 1 - Math.max(0, depthDiff - eps * 0.5) / (eps * 1.5)),
    )
    frontVis[i] = vis
    const aSample = samplePhotoBilinear(
      projRgb,
      projAlpha,
      projSize,
      uFront[i]!,
      vFront[i]!,
      photoVerts,
      i * 3,
    )
    roughVerts[i] = sampleScalarBilinear(detailMaps.roughnessCue, projSize, uFront[i]!, vFront[i]!)
    metalVerts[i] = sampleScalarBilinear(detailMaps.metallicCue, projSize, uFront[i]!, vFront[i]!)
    const nw = smoothstep(0.15, 0.5, normalsNative[i * 3]!)
    const aw = smoothstep(0.45, 0.85, aSample)
    calWeights[i] = nw * vis * aw
  }

  // 3b) Optional multi-view aux photos → real back / left / right colour (beats harmonic fill)
  const assignedAux = assignAndAlignAuxViews(positionsNative, indices, auxViews, {
    camDist,
    delightPhoto,
  })
  const auxByDir = new Map<CardinalViewDir, AssignedAuxView>()
  for (const aux of assignedAux) auxByDir.set(aux.dir, aux)

  for (const aux of assignedAux) {
    const auxPhoto = new Float32Array(vertCount * 3)
    const auxW = new Float32Array(vertCount)
    for (let i = 0; i < vertCount; i++) {
      const aSample = samplePhotoBilinear(
        aux.delightedRgb,
        aux.projAlpha,
        aux.projSize,
        aux.u[i]!,
        aux.v[i]!,
        auxPhoto,
        i * 3,
      )
      // Facing strength in TripoSR native: back looks −X, right +Y, left −Y
      const nx = normalsNative[i * 3]!
      const ny = normalsNative[i * 3 + 1]!
      const facing =
        aux.dir === 1
          ? smoothstep(0.12, 0.48, -nx)
          : aux.dir === 2
            ? smoothstep(0.12, 0.48, ny)
            : smoothstep(0.12, 0.48, -ny)
      auxW[i] =
        facing * aux.vis[i]! * smoothstep(0.4, 0.85, aSample)
    }
    // Match aux exposure to TripoSR colours in the visible region (front photo is N/A there).
    const gain = matchAuxPhotometricGain(auxPhoto, tripoColors, auxW)
    for (let i = 0; i < vertCount; i++) {
      // Front-locked vertices keep the Hero photo; aux only fills sides/back.
      if (calWeights[i]! >= 0.55) continue
      if (auxW[i]! <= calWeights[i]!) continue
      const o = i * 3
      photoVerts[o] = clamp01(auxPhoto[o]! * gain[0]!)
      photoVerts[o + 1] = clamp01(auxPhoto[o + 1]! * gain[1]!)
      photoVerts[o + 2] = clamp01(auxPhoto[o + 2]! * gain[2]!)
      calWeights[i] = auxW[i]!
      roughVerts[i] = sampleScalarBilinear(
        aux.detailMaps.roughnessCue,
        aux.projSize,
        aux.u[i]!,
        aux.v[i]!,
      )
      metalVerts[i] = sampleScalarBilinear(
        aux.detailMaps.metallicCue,
        aux.projSize,
        aux.u[i]!,
        aux.v[i]!,
      )
    }
  }

  // 4) Front-to-back color calibration + harmonic extension + true 3D hemispherical AO
  const calibrated = calibrateTripoColors(tripoColors, photoVerts, calWeights)
  const sideRgb = extendFrontColors(calibrated, photoVerts, calWeights, indices, vertCount)
  const calTripo = new Float32Array(vertCount * 3)
  for (let i = 0; i < vertCount; i++) {
    const mix = smoothstep(0.05, 0.5, calWeights[i]!)
    const o = i * 3
    for (let k = 0; k < 3; k++) {
      calTripo[o + k] = mix * calibrated[o + k]! + (1 - mix) * sideRgb[o + k]!
    }
  }
  if (earZones.length > 0) {
    for (let i = 0; i < vertCount; i++) {
      const w = earWeight(uFront[i]!, vFront[i]!, earZones)
      if (w <= 0) continue
      const o = i * 3
      const lum =
        0.299 * calTripo[o]! + 0.587 * calTripo[o + 1]! + 0.114 * calTripo[o + 2]!
      for (let k = 0; k < 3; k++) {
        const c = calTripo[o + k]!
        calTripo[o + k] = c * (1 - w) + (lum + (c - lum) * EAR_CHROMA_KEEP) * w
      }
    }
  }

  const aoVert = computeHemisphericalAo(positionsNative, indices, normalsNative)
  const sideRough = extendFrontScalar(roughVerts, calWeights, indices, vertCount, 0.62)
  const fallbackVertColors = new Float32Array(vertCount * 3)

  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    const ao = aoVert[i]!
    const vcAo = 0.72 + 0.28 * ao
    const w = calWeights[i]!
    fallbackVertColors[o] = clamp01((calTripo[o]! * (1 - w) + photoVerts[o]! * w) * vcAo)
    fallbackVertColors[o + 1] = clamp01((calTripo[o + 1]! * (1 - w) + photoVerts[o + 1]! * w) * vcAo)
    fallbackVertColors[o + 2] = clamp01((calTripo[o + 2]! * (1 - w) + photoVerts[o + 2]! * w) * vcAo)
  }

  // 5) Rotate to glTF Y-up (+X right, +Y up, +Z front), normalize max extent to 1.6,
  //    center X/Z at 0, and ground bottom cleanly at y = 0 for Blender's floor plane.
  const posYup = new Float32Array(positionsNative.length)
  const normYup = new Float32Array(normalsNative.length)
  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    const x = positionsNative[o + 1]!
    const y = positionsNative[o + 2]!
    const z = positionsNative[o]!
    posYup[o] = x
    posYup[o + 1] = y
    posYup[o + 2] = z
    normYup[o] = normalsNative[o + 1]!
    normYup[o + 1] = normalsNative[o + 2]!
    normYup[o + 2] = normalsNative[o]!
    if (x < minX) minX = x
    if (x > maxX) maxX = x
    if (y < minY) minY = y
    if (y > maxY) maxY = y
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  const cx = (minX + maxX) * 0.5
  const cz = (minZ + maxZ) * 0.5
  const normScale = 1.6 / Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6)
  for (let i = 0; i < vertCount; i++) {
    const o = i * 3
    posYup[o] = (posYup[o]! - cx) * normScale
    posYup[o + 1] = (posYup[o + 1]! - minY) * normScale
    posYup[o + 2] = (posYup[o + 2]! - cz) * normScale
  }

  // 6) Classify triangles into up to 14 charts:
  //    0: Front-Hero
  //    1..2: -Z Back (2-layer peel)
  //    3..5: +X Right (3-layer peel)
  //    6..8: -X Left (3-layer peel)
  //    9..11: +Y Top (3-layer peel)
  //    12..13: -Y Bottom (2-layer peel)
  const MAX_CHARTS = 14
  const baseDir = new Uint8Array(faceCount)
  const dirCounts = new Int32Array(6)

  for (let f = 0; f < faceCount; f++) {
    const ia = indices[f * 3]!
    const ib = indices[f * 3 + 1]!
    const ic = indices[f * 3 + 2]!
    const a = ia * 3
    const b = ib * 3
    const c = ic * 3
    const abx = posYup[b]! - posYup[a]!
    const aby = posYup[b + 1]! - posYup[a + 1]!
    const abz = posYup[b + 2]! - posYup[a + 2]!
    const acx = posYup[c]! - posYup[a]!
    const acy = posYup[c + 1]! - posYup[a + 1]!
    const acz = posYup[c + 2]! - posYup[a + 2]!
    let nx = aby * acz - abz * acy
    let ny = abz * acx - abx * acz
    let nz = abx * acy - aby * acx
    const len = Math.hypot(nx, ny, nz)
    if (len > 1e-10) {
      nx /= len
      ny /= len
      nz /= len
    }

    const visMin = Math.min(frontVis[ia]!, frontVis[ib]!, frontVis[ic]!)
    const area2Front =
      (uFront[ib]! - uFront[ia]!) * (vFront[ic]! - vFront[ia]!) -
      (vFront[ib]! - vFront[ia]!) * (uFront[ic]! - uFront[ia]!)

    let d = 1
    if (nz > 0.12 && visMin > 0.35 && area2Front < -1e-7) {
      d = 0
    } else {
      const ax = Math.abs(nx)
      const ay = Math.abs(ny)
      const az = Math.abs(nz)
      if (nz <= 0 && az >= ax && az >= ay) d = 1
      else if (ax >= ay) d = nx >= 0 ? 2 : 3
      else d = ny >= 0 ? 4 : 5
    }
    baseDir[f] = d
    dirCounts[d]!++
  }

  const chartOfFace = new Uint8Array(faceCount)
  const chartToDir = [0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5]
  const dirConfig: Array<{ dir: number; baseChart: number; layers: number }> = [
    { dir: 1, baseChart: 1, layers: 2 },
    { dir: 2, baseChart: 3, layers: 3 },
    { dir: 3, baseChart: 6, layers: 3 },
    { dir: 4, baseChart: 9, layers: 3 },
    { dir: 5, baseChart: 12, layers: 2 },
  ]

  const tmpU = new Float32Array(vertCount)
  const tmpV = new Float32Array(vertCount)
  const tmpD = new Float32Array(vertCount)

  for (const cfg of dirConfig) {
    const fCnt = dirCounts[cfg.dir]!
    if (fCnt === 0) continue
    let remaining = new Int32Array(fCnt)
    let fw = 0
    let u0 = Infinity
    let u1 = -Infinity
    let v0 = Infinity
    let v1 = -Infinity
    for (let f = 0; f < faceCount; f++) {
      if (baseDir[f] !== cfg.dir) continue
      remaining[fw++] = f
      for (let k = 0; k < 3; k++) {
        const vi = indices[f * 3 + k]!
        const o = vi * 3
        const [pu, pv, pd] = projectDirection(cfg.dir, posYup[o]!, posYup[o + 1]!, posYup[o + 2]!)
        tmpU[vi] = pu
        tmpV[vi] = pv
        tmpD[vi] = pd
        if (pu < u0) u0 = pu
        if (pu > u1) u1 = pu
        if (pv < v0) v0 = pv
        if (pv > v1) v1 = pv
      }
    }
    const invU = 1 / Math.max(1e-6, u1 - u0)
    const invV = 1 / Math.max(1e-6, v1 - v0)
    for (let k = 0; k < fCnt; k++) {
      const f = remaining[k]!
      for (let j = 0; j < 3; j++) {
        const vi = indices[f * 3 + j]!
        const o = vi * 3
        const [pu, pv, pd] = projectDirection(cfg.dir, posYup[o]!, posYup[o + 1]!, posYup[o + 2]!)
        tmpU[vi] = (pu - u0) * invU
        tmpV[vi] = (pv - v0) * invV
        tmpD[vi] = pd
      }
    }

    for (let layer = 0; layer < cfg.layers && remaining.length > 0; layer++) {
      const cId = cfg.baseChart + layer
      if (layer === cfg.layers - 1) {
        for (let k = 0; k < remaining.length; k++) chartOfFace[remaining[k]!] = cId
        break
      }
      const zb = rasterizeMaxZBuffer(tmpU, tmpV, tmpD, indices, remaining, 128)
      const nextRem: number[] = []
      for (let k = 0; k < remaining.length; k++) {
        const f = remaining[k]!
        const ia = indices[f * 3]!
        const ib = indices[f * 3 + 1]!
        const ic = indices[f * 3 + 2]!
        const cu = Math.max(0, Math.min(127, Math.round(((tmpU[ia]! + tmpU[ib]! + tmpU[ic]!) / 3) * 127)))
        const cv = Math.max(0, Math.min(127, Math.round(((tmpV[ia]! + tmpV[ib]! + tmpV[ic]!) / 3) * 127)))
        const cd = (tmpD[ia]! + tmpD[ib]! + tmpD[ic]!) / 3
        if (zb[cv * 128 + cu]! - cd > 0.045) {
          nextRem.push(f)
        } else {
          chartOfFace[f] = cId
        }
      }
      remaining = Int32Array.from(nextRem)
    }
  }

  // 7) Compute per-chart vertex sets, 3D surface areas, UV extents, and pack dynamically
  const chartFaceCounts = new Int32Array(MAX_CHARTS)
  const chartAreas = new Float64Array(MAX_CHARTS)
  for (let f = 0; f < faceCount; f++) {
    const cId = chartOfFace[f]!
    chartFaceCounts[cId]!++
    const a = indices[f * 3]! * 3
    const b = indices[f * 3 + 1]! * 3
    const c = indices[f * 3 + 2]! * 3
    const abx = posYup[b]! - posYup[a]!
    const aby = posYup[b + 1]! - posYup[a + 1]!
    const abz = posYup[b + 2]! - posYup[a + 2]!
    const acx = posYup[c]! - posYup[a]!
    const acy = posYup[c + 1]! - posYup[a + 1]!
    const acz = posYup[c + 2]! - posYup[a + 2]!
    chartAreas[cId]! += 0.5 * Math.hypot(
      aby * acz - abz * acy,
      abz * acx - abx * acz,
      abx * acy - aby * acx,
    )
  }

  const localMap = new Int32Array(vertCount)
  const chartVertLists: Int32Array[] = []
  const chartBounds: Array<{ u0: number; u1: number; v0: number; v1: number } | null> = []
  const activeChartsForPack: Array<{ id: number; du: number; dv: number; area3D: number; isHero: boolean }> = []
  let totalOutVerts = 0

  for (let cId = 0; cId < MAX_CHARTS; cId++) {
    if (chartFaceCounts[cId]! === 0) {
      chartVertLists.push(new Int32Array(0))
      chartBounds.push(null)
      continue
    }
    localMap.fill(-1)
    let uCnt = 0
    for (let f = 0; f < faceCount; f++) {
      if (chartOfFace[f] !== cId) continue
      for (let k = 0; k < 3; k++) {
        const vi = indices[f * 3 + k]!
        if (localMap[vi] === -1) localMap[vi] = uCnt++
      }
    }
    const used = new Int32Array(uCnt)
    const dId = chartToDir[cId]!
    let u0 = Infinity
    let u1 = -Infinity
    let v0 = Infinity
    let v1 = -Infinity
    for (let vi = 0; vi < vertCount; vi++) {
      const li = localMap[vi]!
      if (li < 0) continue
      used[li] = vi
      let pu: number
      let pv: number
      if (dId === 0) {
        pu = uFront[vi]!
        pv = vFront[vi]!
      } else {
        const o = vi * 3
        ;[pu, pv] = projectDirection(dId, posYup[o]!, posYup[o + 1]!, posYup[o + 2]!)
      }
      if (pu < u0) u0 = pu
      if (pu > u1) u1 = pu
      if (pv < v0) v0 = pv
      if (pv > v1) v1 = pv
    }
    chartVertLists.push(used)
    chartBounds.push({ u0, u1, v0, v1 })
    activeChartsForPack.push({
      id: cId,
      du: Math.max(1e-4, u1 - u0),
      dv: Math.max(1e-4, v1 - v0),
      area3D: chartAreas[cId]!,
      isHero: cId === 0,
    })
    totalOutVerts += uCnt
  }

  const s = atlasSize / 1024
  const margin = Math.max(4, Math.round(7 * s))
  const packedRects = packChartRects(activeChartsForPack, atlasSize, margin)

  // 8) Build seam-split geometry buffers & UVs FIRST so we can compute exact MikkTSpace tangents
  //    before rasterizing the tangent-space normal map!
  const outPos = new Float32Array(totalOutVerts * 3)
  const outNorm = new Float32Array(totalOutVerts * 3)
  const outUv = new Float32Array(totalOutVerts * 2)
  const outCol = new Float32Array(totalOutVerts * 3)
  const outIndices = new Uint32Array(indices.length)

  const chartVOffsets = new Int32Array(MAX_CHARTS)
  const chartPxU: Float32Array[] = new Array(MAX_CHARTS)
  const chartPxV: Float32Array[] = new Array(MAX_CHARTS)
  const chartUc: Float32Array[] = new Array(MAX_CHARTS)
  const chartVc: Float32Array[] = new Array(MAX_CHARTS)
  const chartDc: Float32Array[] = new Array(MAX_CHARTS)

  const invAtlas = 1 / atlasSize
  let vOffset = 0

  for (let cId = 0; cId < MAX_CHARTS; cId++) {
    const used = chartVertLists[cId]!
    const uCnt = used.length
    chartVOffsets[cId] = vOffset
    if (uCnt === 0) continue

    const rect = packedRects.get(cId)!
    const bounds = chartBounds[cId]!
    const [rx, ry, rw, rh] = rect
    const dId = chartToDir[cId]!

    localMap.fill(-1)
    const uc = new Float32Array(uCnt)
    const vc = new Float32Array(uCnt)
    const dc = new Float32Array(uCnt)
    const pxU = new Float32Array(uCnt)
    const pxV = new Float32Array(uCnt)

    const uwAvail = Math.max(1, rw - 2 * margin)
    const uhAvail = Math.max(1, rh - 2 * margin)
    const sc = Math.min(
      uwAvail / Math.max(1e-6, bounds.u1 - bounds.u0),
      uhAvail / Math.max(1e-6, bounds.v1 - bounds.v0),
    )
    const ox = rx + margin + (uwAvail - (bounds.u1 - bounds.u0) * sc) * 0.5
    const oy = ry + margin + (uhAvail - (bounds.v1 - bounds.v0) * sc) * 0.5

    for (let li = 0; li < uCnt; li++) {
      const vi = used[li]!
      localMap[vi] = li
      const o = vi * 3
      const outO = (vOffset + li) * 3
      outPos[outO] = posYup[o]!
      outPos[outO + 1] = posYup[o + 1]!
      outPos[outO + 2] = posYup[o + 2]!
      outNorm[outO] = normYup[o]!
      outNorm[outO + 1] = normYup[o + 1]!
      outNorm[outO + 2] = normYup[o + 2]!
      outCol[outO] = fallbackVertColors[o]!
      outCol[outO + 1] = fallbackVertColors[o + 1]!
      outCol[outO + 2] = fallbackVertColors[o + 2]!

      let pu: number
      let pv: number
      let pd: number
      if (dId === 0) {
        pu = uFront[vi]!
        pv = vFront[vi]!
        pd = posYup[o + 2]!
      } else {
        ;[pu, pv, pd] = projectDirection(dId, posYup[o]!, posYup[o + 1]!, posYup[o + 2]!)
      }
      uc[li] = pu
      vc[li] = pv
      dc[li] = pd
      const x = ox + (pu - bounds.u0) * sc
      const y = oy + (pv - bounds.v0) * sc
      pxU[li] = x
      pxV[li] = y
      const uo = (vOffset + li) * 2
      outUv[uo] = x * invAtlas
      outUv[uo + 1] = y * invAtlas
    }

    for (let f = 0; f < faceCount; f++) {
      if (chartOfFace[f] !== cId) continue
      outIndices[f * 3] = vOffset + localMap[indices[f * 3]!]!
      outIndices[f * 3 + 1] = vOffset + localMap[indices[f * 3 + 1]!]!
      outIndices[f * 3 + 2] = vOffset + localMap[indices[f * 3 + 2]!]!
    }

    chartPxU[cId] = pxU
    chartPxV[cId] = pxV
    chartUc[cId] = uc
    chartVc[cId] = vc
    chartDc[cId] = dc
    vOffset += uCnt
  }

  // Exact glTF 2.0 vertex tangents for normal-map encoding and export
  const outTangents = computeVertexTangents(outPos, outNorm, outUv, outIndices)

  // 9) Rasterize all 3 PBR maps simultaneously:
  //    - atlasRgb: delighted baseColor (no destructive AO baked in!)
  //    - normalRgb: tangent-space normal map (high-to-low geo + photo micro-detail)
  //    - ormRgb: R = Hemispherical AO, G = Roughness, B = Metallic
  const pixelCount = atlasSize * atlasSize
  const atlasRgb = new Uint8Array(pixelCount * 3)
  const normalRgb = new Uint8Array(pixelCount * 3)
  const ormRgb = new Uint8Array(pixelCount * 3)
  // Initialize neutral tangent-space normal (128, 128, 255) & neutral ORM (255, 148, 0)
  for (let i = 0; i < pixelCount; i++) {
    const o = i * 3
    normalRgb[o] = 128
    normalRgb[o + 1] = 128
    normalRgb[o + 2] = 255
    ormRgb[o] = 255
    ormRgb[o + 1] = 148
    ormRgb[o + 2] = 0
  }

  const atlasMask = new Uint8Array(pixelCount)
  const atlasZ = new Float32Array(pixelCount)
  atlasZ.fill(-1e9)
  const photoSampleTmp = new Float32Array(3)
  const PHOTO_RELIEF_STRENGTH = 0.24

  for (let cId = 0; cId < MAX_CHARTS; cId++) {
    const used = chartVertLists[cId]!
    if (used.length === 0) continue

    const [rx, ry, rw, rh] = packedRects.get(cId)!
    const maxRx = rx + rw - 1
    const maxRy = ry + rh - 1
    const pxU = chartPxU[cId]!
    const pxV = chartPxV[cId]!
    const uc = chartUc[cId]!
    const vc = chartVc[cId]!
    const dc = chartDc[cId]!
    const baseOff = chartVOffsets[cId]!

    for (let f = 0; f < faceCount; f++) {
      if (chartOfFace[f] !== cId) continue
      const ga = indices[f * 3]!
      const gb = indices[f * 3 + 1]!
      const gc = indices[f * 3 + 2]!
      const oa = outIndices[f * 3]!
      const ob = outIndices[f * 3 + 1]!
      const oc = outIndices[f * 3 + 2]!
      const la = oa - baseOff
      const lb = ob - baseOff
      const lc = oc - baseOff

      const x0 = pxU[la]!
      const y0 = pxV[la]!
      const d0 = dc[la]!
      const x1 = pxU[lb]!
      const y1 = pxV[lb]!
      const d1 = dc[lb]!
      const x2 = pxU[lc]!
      const y2 = pxV[lc]!
      const d2 = dc[lc]!

      const denom = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
      if (Math.abs(denom) < 1e-6) continue
      const invDenom = 1 / denom

      const minX = Math.max(rx, Math.floor(Math.min(x0, x1, x2)))
      const maxX = Math.min(maxRx, Math.ceil(Math.max(x0, x1, x2)))
      const minY = Math.max(ry, Math.floor(Math.min(y0, y1, y2)))
      const maxY = Math.min(maxRy, Math.ceil(Math.max(y0, y1, y2)))

      const tr0 = calTripo[ga * 3]!
      const tg0 = calTripo[ga * 3 + 1]!
      const tb0 = calTripo[ga * 3 + 2]!
      const tr1 = calTripo[gb * 3]!
      const tg1 = calTripo[gb * 3 + 1]!
      const tb1 = calTripo[gb * 3 + 2]!
      const tr2 = calTripo[gc * 3]!
      const tg2 = calTripo[gc * 3 + 1]!
      const tb2 = calTripo[gc * 3 + 2]!

      const px0 = posYup[ga * 3]!
      const py0 = posYup[ga * 3 + 1]!
      const pz0 = posYup[ga * 3 + 2]!
      const px1 = posYup[gb * 3]!
      const py1 = posYup[gb * 3 + 1]!
      const pz1 = posYup[gb * 3 + 2]!
      const px2 = posYup[gc * 3]!
      const py2 = posYup[gc * 3 + 1]!
      const pz2 = posYup[gc * 3 + 2]!

      const nx0 = normYup[ga * 3]!
      const ny0 = normYup[ga * 3 + 1]!
      const nz0 = normYup[ga * 3 + 2]!
      const nx1 = normYup[gb * 3]!
      const ny1 = normYup[gb * 3 + 1]!
      const nz1 = normYup[gb * 3 + 2]!
      const nx2 = normYup[gc * 3]!
      const ny2 = normYup[gc * 3 + 1]!
      const nz2 = normYup[gc * 3 + 2]!

      const tx0 = outTangents[oa * 4]!
      const ty0 = outTangents[oa * 4 + 1]!
      const tz0 = outTangents[oa * 4 + 2]!
      const tw0 = outTangents[oa * 4 + 3]!
      const tx1 = outTangents[ob * 4]!
      const ty1 = outTangents[ob * 4 + 1]!
      const tz1 = outTangents[ob * 4 + 2]!
      const tw1 = outTangents[ob * 4 + 3]!
      const tx2 = outTangents[oc * 4]!
      const ty2 = outTangents[oc * 4 + 1]!
      const tz2 = outTangents[oc * 4 + 2]!
      const tw2 = outTangents[oc * 4 + 3]!

      const vis0 = frontVis[ga]!
      const vis1 = frontVis[gb]!
      const vis2 = frontVis[gc]!
      const ao0 = aoVert[ga]!
      const ao1 = aoVert[gb]!
      const ao2 = aoVert[gc]!
      const sr0 = sideRough[ga]!
      const sr1 = sideRough[gb]!
      const sr2 = sideRough[gc]!
      const mt0 = metalVerts[ga]!
      const mt1 = metalVerts[gb]!
      const mt2 = metalVerts[gc]!

      const uf0 = uc[la]!
      const vf0 = vc[la]!
      const uf1 = uc[lb]!
      const vf1 = vc[lb]!
      const uf2 = uc[lc]!
      const vf2 = vc[lc]!

      for (let gy = minY; gy <= maxY; gy++) {
        const py = gy + 0.5
        const row = gy * atlasSize
        for (let gx = minX; gx <= maxX; gx++) {
          const px = gx + 0.5
          const w0Raw = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * invDenom
          if (w0Raw < -0.02) continue
          const w1Raw = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * invDenom
          if (w1Raw < -0.02) continue
          const w2Raw = 1 - w0Raw - w1Raw
          if (w2Raw < -0.02) continue

          let w0 = w0Raw < 0 ? 0 : w0Raw
          let w1 = w1Raw < 0 ? 0 : w1Raw
          let w2 = w2Raw < 0 ? 0 : w2Raw
          const wSum = w0 + w1 + w2
          if (wSum > 1e-6) {
            const invW = 1 / wSum
            w0 *= invW
            w1 *= invW
            w2 *= invW
          }

          const dv = w0 * d0 + w1 * d1 + w2 * d2
          const pIdx = row + gx
          if (dv <= atlasZ[pIdx]!) continue

          let r = w0 * tr0 + w1 * tr1 + w2 * tr2
          let g = w0 * tg0 + w1 * tg1 + w2 * tg2
          let b = w0 * tb0 + w1 * tb1 + w2 * tb2

          const aoP = clamp01(w0 * ao0 + w1 * ao1 + w2 * ao2)
          let roughP = Math.max(0.28, Math.min(0.88, w0 * sr0 + w1 * sr1 + w2 * sr2 + (1 - aoP) * 0.14))
          let metalP = clamp01(w0 * mt0 + w1 * mt1 + w2 * mt2) * 0.2

          // Interpolated low-poly normal & tangent frame
          let nLowX = w0 * nx0 + w1 * nx1 + w2 * nx2
          let nLowY = w0 * ny0 + w1 * ny1 + w2 * ny2
          let nLowZ = w0 * nz0 + w1 * nz1 + w2 * nz2
          const nLowLen = Math.hypot(nLowX, nLowY, nLowZ) || 1
          nLowX /= nLowLen
          nLowY /= nLowLen
          nLowZ /= nLowLen

          let tX = w0 * tx0 + w1 * tx1 + w2 * tx2
          let tY = w0 * ty0 + w1 * ty1 + w2 * ty2
          let tZ = w0 * tz0 + w1 * tz1 + w2 * tz2
          const ndt = nLowX * tX + nLowY * tY + nLowZ * tZ
          tX -= nLowX * ndt
          tY -= nLowY * ndt
          tZ -= nLowZ * ndt
          const tLen = Math.hypot(tX, tY, tZ)
          if (tLen > 1e-6) {
            tX /= tLen
            tY /= tLen
            tZ /= tLen
          } else {
            tX = 1
            tY = 0
            tZ = 0
          }
          const tW = w0 * tw0 + w1 * tw1 + w2 * tw2 < 0 ? -1 : 1
          const bX = (nLowY * tZ - nLowZ * tY) * tW
          const bY = (nLowZ * tX - nLowX * tZ) * tW
          const bZ = (nLowX * tY - nLowY * tX) * tW

          // Start target world normal from low-poly normal, then blend pre-decimation 256³ normal
          let nwX = nLowX
          let nwY = nLowY
          let nwZ = nLowZ

          if (hiResNormalHash) {
            const wx = w0 * px0 + w1 * px1 + w2 * px2
            const wy = w0 * py0 + w1 * py1 + w2 * py2
            const wz = w0 * pz0 + w1 * pz1 + w2 * pz2
            const hRes = hiResNormalHash.gridRes
            const ix = Math.max(0, Math.min(hRes - 1, Math.round((wx - hiResNormalHash.minX) * hiResNormalHash.invCell)))
            const iy = Math.max(0, Math.min(hRes - 1, Math.round((wy - hiResNormalHash.minY) * hiResNormalHash.invCell)))
            const iz = Math.max(0, Math.min(hRes - 1, Math.round((wz - hiResNormalHash.minZ) * hiResNormalHash.invCell)))
            const cell = iz * hRes * hRes + iy * hRes + ix
            if (hiResNormalHash.counts[cell]! > 0) {
              const hnX = hiResNormalHash.avgNormals[cell * 3]!
              const hnY = hiResNormalHash.avgNormals[cell * 3 + 1]!
              const hnZ = hiResNormalHash.avgNormals[cell * 3 + 2]!
              const agree = hnX * nLowX + hnY * nLowY + hnZ * nLowZ
              if (agree > 0.55) {
                const hiMix = 0.65 * smoothstep(0.55, 0.85, agree)
                nwX = nwX * (1 - hiMix) + hnX * hiMix
                nwY = nwY * (1 - hiMix) + hnY * hiMix
                nwZ = nwZ * (1 - hiMix) + hnZ * hiMix
              }
            }
          }

          if (cId === 0) {
            const puF = w0 * uf0 + w1 * uf1 + w2 * uf2
            const pvF = w0 * vf0 + w1 * vf1 + w2 * vf2
            const aP = samplePhotoBilinear(
              projRgb,
              projAlpha,
              projSize,
              puF,
              pvF,
              photoSampleTmp,
              0,
            )
            const visP = w0 * vis0 + w1 * vis1 + w2 * vis2
            const blend = smoothstep(0.15, 0.45, nLowZ) * visP * smoothstep(0.4, 0.8, aP)

            // Clean delighted albedo (no baked shadow/AO double-darkening!)
            r = r * (1 - blend) + photoSampleTmp[0]! * blend
            g = g * (1 - blend) + photoSampleTmp[1]! * blend
            b = b * (1 - blend) + photoSampleTmp[2]! * blend

            // Spatially varying front PBR roughness & metallic
            const photoRough = sampleScalarBilinear(detailMaps.roughnessCue, projSize, puF, pvF)
            const photoMetal = sampleScalarBilinear(detailMaps.metallicCue, projSize, puF, pvF)
            roughP = roughP * (1 - blend) + Math.max(0.26, Math.min(0.88, photoRough + (1 - aoP) * 0.1)) * blend
            metalP = metalP * (1 - blend) + photoMetal * blend

            // Photo micro-relief normal perturbation in front camera plane (+X right, -Y down)
            if (blend > 0.05) {
              const pgx = sampleScalarBilinear(detailMaps.gradX, projSize, puF, pvF)
              const pgy = sampleScalarBilinear(detailMaps.gradY, projSize, puF, pvF)
              const pStrength = PHOTO_RELIEF_STRENGTH * blend * smoothstep(0.25, 0.6, nLowZ)
              nwX -= pgx * pStrength
              nwY += pgy * pStrength
            }
          } else {
            const dId = chartToDir[cId]!
            const aux =
              dId === 1 || dId === 2 || dId === 3
                ? auxByDir.get(dId as CardinalViewDir)
                : undefined
            if (aux) {
              const puA = w0 * aux.u[ga]! + w1 * aux.u[gb]! + w2 * aux.u[gc]!
              const pvA = w0 * aux.v[ga]! + w1 * aux.v[gb]! + w2 * aux.v[gc]!
              const visA = w0 * aux.vis[ga]! + w1 * aux.vis[gb]! + w2 * aux.vis[gc]!
              const aP = samplePhotoBilinear(
                aux.delightedRgb,
                aux.projAlpha,
                aux.projSize,
                puA,
                pvA,
                photoSampleTmp,
                0,
              )
              const facing =
                dId === 1
                  ? smoothstep(0.15, 0.45, -nLowZ)
                  : dId === 2
                    ? smoothstep(0.15, 0.45, nLowX)
                    : smoothstep(0.15, 0.45, -nLowX)
              const blend = facing * visA * smoothstep(0.4, 0.8, aP)
              if (blend > 0.02) {
                r = r * (1 - blend) + photoSampleTmp[0]! * blend
                g = g * (1 - blend) + photoSampleTmp[1]! * blend
                b = b * (1 - blend) + photoSampleTmp[2]! * blend
                const photoRough = sampleScalarBilinear(
                  aux.detailMaps.roughnessCue,
                  aux.projSize,
                  puA,
                  pvA,
                )
                const photoMetal = sampleScalarBilinear(
                  aux.detailMaps.metallicCue,
                  aux.projSize,
                  puA,
                  pvA,
                )
                roughP =
                  roughP * (1 - blend) +
                  Math.max(0.26, Math.min(0.88, photoRough + (1 - aoP) * 0.1)) * blend
                metalP = metalP * (1 - blend) + photoMetal * blend
                if (blend > 0.05) {
                  const pgx = sampleScalarBilinear(
                    aux.detailMaps.gradX,
                    aux.projSize,
                    puA,
                    pvA,
                  )
                  const pgy = sampleScalarBilinear(
                    aux.detailMaps.gradY,
                    aux.projSize,
                    puA,
                    pvA,
                  )
                  const pStrength = PHOTO_RELIEF_STRENGTH * blend * facing
                  // Aux camera plane: +U ≈ chart right, +V ≈ chart down in Yup frame
                  if (dId === 1) {
                    nwX -= pgx * pStrength
                    nwY += pgy * pStrength
                  } else if (dId === 2) {
                    nwZ += pgx * pStrength
                    nwY += pgy * pStrength
                  } else {
                    nwZ -= pgx * pStrength
                    nwY += pgy * pStrength
                  }
                }
              }
            }
          }

          const nwLen = Math.hypot(nwX, nwY, nwZ) || 1
          nwX /= nwLen
          nwY /= nwLen
          nwZ /= nwLen

          // Encode world target normal into MikkTSpace tangent space (T, B, N)
          let tsX = nwX * tX + nwY * tY + nwZ * tZ
          let tsY = nwX * bX + nwY * bY + nwZ * bZ
          let tsZ = nwX * nLowX + nwY * nLowY + nwZ * nLowZ
          if (tsZ < 0.15) tsZ = 0.15
          const tsLen = Math.hypot(tsX, tsY, tsZ) || 1
          tsX /= tsLen
          tsY /= tsLen
          tsZ /= tsLen

          atlasZ[pIdx] = dv
          atlasMask[pIdx] = 1
          const po = pIdx * 3
          atlasRgb[po] = Math.round(clamp01(r) * 255)
          atlasRgb[po + 1] = Math.round(clamp01(g) * 255)
          atlasRgb[po + 2] = Math.round(clamp01(b) * 255)

          normalRgb[po] = Math.round((tsX * 0.5 + 0.5) * 255)
          normalRgb[po + 1] = Math.round((tsY * 0.5 + 0.5) * 255)
          normalRgb[po + 2] = Math.round((tsZ * 0.5 + 0.5) * 255)

          ormRgb[po] = Math.round(clamp01(aoP) * 255)
          ormRgb[po + 1] = Math.round(clamp01(roughP) * 255)
          ormRgb[po + 2] = Math.round(clamp01(metalP) * 255)
        }
      }
    }
  }

  // 10) Dilate all 3 PBR maps 8px outward into gutters so mipmaps never bleed seams
  const gutterPasses = Math.max(6, Math.round(8 * s))
  const finalAlbedo = dilateAtlasBuffer(atlasRgb, atlasMask, atlasSize, gutterPasses, false)
  const finalNormal = dilateAtlasBuffer(normalRgb, atlasMask, atlasSize, gutterPasses, true)
  const finalOrm = dilateAtlasBuffer(ormRgb, atlasMask, atlasSize, gutterPasses, false)

  const packRgba = (rgb: Uint8Array): Uint8Array => {
    const rgba = new Uint8Array(pixelCount * 4)
    for (let i = 0; i < pixelCount; i++) {
      rgba[i * 4] = rgb[i * 3]!
      rgba[i * 4 + 1] = rgb[i * 3 + 1]!
      rgba[i * 4 + 2] = rgb[i * 3 + 2]!
      rgba[i * 4 + 3] = 255
    }
    return rgba
  }

  return {
    positions: outPos,
    normals: outNorm,
    tangents: outTangents,
    uvs: outUv,
    colors: outCol,
    indices: outIndices,
    atlasRgba: packRgba(finalAlbedo),
    normalRgba: packRgba(finalNormal),
    ormRgba: packRgba(finalOrm),
    atlasSize,
    alignmentIoU,
    rawTriangleCount: rawFaceCount,
  }
}
