/**
 * Multi-view Depth + Camera Pose → Anisotropic Surface-Aligned 3D Gaussian Splat (.ply).
 *
 * Implements the exact Depth Anything 3 camera convention:
 * - `extrinsics[v]` is a 3×4 world-to-camera matrix `[R | t]` in OpenCV convention
 *   (+X right, +Y down, +Z forward).
 * - `intrinsics[v]` is a 3×3 pixel-space camera matrix `K`.
 * - `depths[v]` is positive scene depth `Z` in camera coordinates.
 *
 * For every confident, non-boundary pixel:
 * 1. Unprojects into world space via `c2w[v]` and aligns to camera 0 in OpenGL
 *    (+X right, +Y up, -Z forward) coordinates (`M @ w2c0`, `M = diag(1, -1, -1, 1)`).
 * 2. Computes local surface normals from neighboring 3D points so each Gaussian
 *    ellipsoid lies tangent to the reconstructed surface (anisotropic disc).
 * 3. Suppresses flying pixels across sharp depth discontinuities.
 * 4. Fuses redundant splats from overlapping views via confidence-weighted spatial
 *    voxel merging, then exports a standard INRIA binary little-endian `.ply`.
 */

const SH_C0 = 0.28209479177387814

export interface MultiViewGaussianInput {
  numViews: number
  width: number
  height: number
  /** [numViews * height * width] positive depth values */
  depths: Float32Array
  /** [numViews * height * width] per-pixel confidence values */
  confidences: Float32Array
  /** [numViews * 12] row-major 3×4 world-to-camera matrices */
  extrinsics: Float32Array
  /** [numViews * 9] row-major 3×3 camera intrinsics matrices */
  intrinsics: Float32Array
  /** [numViews * height * width * 3] sRGB uint8 colors */
  rgbFrames: Uint8Array
  /** Drop bottom fraction of confidence scores (default 0.12) */
  confDropPercentile?: number
  /** Cap total output splats (default 220_000) */
  maxSplats?: number
}

export interface SynthesizedGaussianSpace {
  plyBytes: Uint8Array
  splatCount: number
  cameraTrajectory: Array<[number, number, number]>
  sceneRadius: number
}

type Mat4 = Float64Array // 16 elements, row-major

function asHomogeneous44(ext34: Float32Array, offset: number): Mat4 {
  const m = new Float64Array(16)
  m[0] = ext34[offset + 0]
  m[1] = ext34[offset + 1]
  m[2] = ext34[offset + 2]
  m[3] = ext34[offset + 3]
  m[4] = ext34[offset + 4]
  m[5] = ext34[offset + 5]
  m[6] = ext34[offset + 6]
  m[7] = ext34[offset + 7]
  m[8] = ext34[offset + 8]
  m[9] = ext34[offset + 9]
  m[10] = ext34[offset + 10]
  m[11] = ext34[offset + 11]
  m[15] = 1
  return m
}

function mulMat4(a: Mat4, b: Mat4): Mat4 {
  const out = new Float64Array(16)
  for (let r = 0; r < 4; r++) {
    const r4 = r * 4
    for (let c = 0; c < 4; c++) {
      out[r4 + c] =
        a[r4] * b[c] +
        a[r4 + 1] * b[4 + c] +
        a[r4 + 2] * b[8 + c] +
        a[r4 + 3] * b[12 + c]
    }
  }
  return out
}

/** Exact inverse of an affine 4×4 matrix (`[A | t; 0 0 0 1]`). */
export function invertAffine44(m: Mat4): Mat4 {
  const a00 = m[0], a01 = m[1], a02 = m[2], tx = m[3]
  const a10 = m[4], a11 = m[5], a12 = m[6], ty = m[7]
  const a20 = m[8], a21 = m[9], a22 = m[10], tz = m[11]

  const c00 = a11 * a22 - a12 * a21
  const c01 = -(a10 * a22 - a12 * a20)
  const c02 = a10 * a21 - a11 * a20
  const det = a00 * c00 + a01 * c01 + a02 * c02

  const inv = new Float64Array(16)
  inv[15] = 1

  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) {
    // Fallback to rigid transpose inverse
    inv[0] = a00; inv[1] = a10; inv[2] = a20
    inv[4] = a01; inv[5] = a11; inv[6] = a21
    inv[8] = a02; inv[9] = a12; inv[10] = a22
  } else {
    const invDet = 1 / det
    inv[0] = c00 * invDet
    inv[1] = -(a01 * a22 - a02 * a21) * invDet
    inv[2] = (a01 * a12 - a02 * a11) * invDet
    inv[4] = c01 * invDet
    inv[5] = (a00 * a22 - a02 * a20) * invDet
    inv[6] = -(a00 * a12 - a02 * a10) * invDet
    inv[8] = c02 * invDet
    inv[9] = -(a00 * a21 - a01 * a20) * invDet
    inv[10] = (a00 * a11 - a01 * a10) * invDet
  }

  inv[3] = -(inv[0] * tx + inv[1] * ty + inv[2] * tz)
  inv[7] = -(inv[4] * tx + inv[5] * ty + inv[6] * tz)
  inv[11] = -(inv[8] * tx + inv[9] * ty + inv[10] * tz)
  return inv
}

/**
 * Convert an orthonormal 3×3 rotation matrix with columns `(t1, t2, n)`
 * into a unit quaternion `(w, x, y, z)` in INRIA 3DGS convention (`rot_0..3`).
 */
export function basisToQuaternion(
  t1x: number, t1y: number, t1z: number,
  t2x: number, t2y: number, t2z: number,
  nx: number, ny: number, nz: number,
): [number, number, number, number] {
  const m00 = t1x, m01 = t2x, m02 = nx
  const m10 = t1y, m11 = t2y, m12 = ny
  const m20 = t1z, m21 = t2z, m22 = nz

  const trace = m00 + m11 + m22
  let w: number, x: number, y: number, z: number
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0)
    w = 0.25 / s
    x = (m21 - m12) * s
    y = (m02 - m20) * s
    z = (m10 - m01) * s
  } else if (m00 > m11 && m00 > m22) {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + m00 - m11 - m22))
    w = (m21 - m12) / s
    x = 0.25 * s
    y = (m01 + m10) / s
    z = (m02 + m20) / s
  } else if (m11 > m22) {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + m11 - m00 - m22))
    w = (m02 - m20) / s
    x = (m01 + m10) / s
    y = 0.25 * s
    z = (m12 + m21) / s
  } else {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + m22 - m00 - m11))
    w = (m10 - m01) / s
    x = (m02 + m20) / s
    y = (m12 + m21) / s
    z = 0.25 * s
  }

  const norm = Math.hypot(w, x, y, z) || 1
  return [w / norm, x / norm, y / norm, z / norm]
}

function percentileSorted(sorted: Float32Array, p: number): number {
  if (sorted.length === 0) return 0
  const idx = Math.min(
    sorted.length - 1,
    Math.max(0, Math.floor(p * (sorted.length - 1))),
  )
  return sorted[idx]
}

/**
 * Build a navigable, surface-aligned anisotropic 3D Gaussian Splat `.ply`
 * from multi-view DA3 predictions (`predicted_depth`, `confidence`,
 * `extrinsics`, `intrinsics`) and the corresponding RGB keyframes.
 */
export function depthViewsToGaussianPly(
  input: MultiViewGaussianInput,
): SynthesizedGaussianSpace {
  const {
    numViews,
    width,
    height,
    depths,
    confidences,
    extrinsics,
    intrinsics,
    rgbFrames,
  } = input
  const confDropPercentile = input.confDropPercentile ?? 0.12
  const maxSplats = Math.max(2_000, input.maxSplats ?? 220_000)

  const pixelsPerView = width * height
  const totalPixels = numViews * pixelsPerView
  if (numViews <= 0 || pixelsPerView <= 0) {
    throw new Error('No depth views to synthesize.')
  }

  // 1. Compute global confidence threshold & depth outlier ceiling on a stride sample.
  const sampleStride = Math.max(1, Math.floor(totalPixels / 16_384))
  const confSamples: number[] = []
  const depthSamples: number[] = []
  for (let i = 0; i < totalPixels; i += sampleStride) {
    const d = depths[i]
    const c = confidences[i]
    if (Number.isFinite(d) && d > 1e-4 && Number.isFinite(c)) {
      confSamples.push(c)
      depthSamples.push(d)
    }
  }
  if (depthSamples.length === 0) {
    throw new Error('Depth model returned no finite depth values.')
  }
  const confArr = Float32Array.from(confSamples).sort()
  const depthArr = Float32Array.from(depthSamples).sort()
  const confThreshold = percentileSorted(confArr, confDropPercentile)
  const medianDepth = Math.max(1e-3, percentileSorted(depthArr, 0.5))
  const maxDepth = Math.max(
    medianDepth * 4.5,
    percentileSorted(depthArr, 0.985) * 1.35,
  )
  const minDepth = Math.max(1e-3, percentileSorted(depthArr, 0.005) * 0.5)

  // 2. Camera-0 OpenGL alignment transform: A_no_center = M @ w2c0
  const w2c0 = asHomogeneous44(extrinsics, 0)
  const cvToGl = new Float64Array(16)
  cvToGl[0] = 1
  cvToGl[5] = -1
  cvToGl[10] = -1
  cvToGl[15] = 1
  const alignNoCenter = mulMat4(cvToGl, w2c0)

  // Precompute per-view cam-to-aligned-world transforms (`T_v = alignNoCenter @ c2w[v]`)
  // and camera centers in aligned OpenGL world space.
  const viewTransforms: Mat4[] = []
  const rawCamCenters: Array<[number, number, number]> = []
  const viewInvK: Array<{
    invFx: number
    invFy: number
    cx: number
    cy: number
    focal: number
  }> = []

  for (let v = 0; v < numViews; v++) {
    const w2c = asHomogeneous44(extrinsics, v * 12)
    const c2w = invertAffine44(w2c)
    const camToAligned = mulMat4(alignNoCenter, c2w)
    viewTransforms.push(camToAligned)
    rawCamCenters.push([camToAligned[3], camToAligned[7], camToAligned[11]])

    const kOff = v * 9
    const fxRaw = intrinsics[kOff + 0]
    const fyRaw = intrinsics[kOff + 4]
    const cxRaw = intrinsics[kOff + 2]
    const cyRaw = intrinsics[kOff + 5]
    const fx =
      Number.isFinite(fxRaw) && Math.abs(fxRaw) > 1 ? fxRaw : width * 0.9
    const fy =
      Number.isFinite(fyRaw) && Math.abs(fyRaw) > 1 ? fyRaw : height * 0.9
    const cx = Number.isFinite(cxRaw) && cxRaw > 0 ? cxRaw : width * 0.5
    const cy = Number.isFinite(cyRaw) && cyRaw > 0 ? cyRaw : height * 0.5
    viewInvK.push({
      invFx: 1 / fx,
      invFy: 1 / fy,
      cx,
      cy,
      focal: 0.5 * (Math.abs(fx) + Math.abs(fy)),
    })
  }

  // 3. Estimate median base pixel footprint for spatial voxel fusion.
  const avgFocal =
    viewInvK.reduce((acc, k) => acc + k.focal, 0) / Math.max(1, numViews)
  const medianPixelWorld = medianDepth / Math.max(30, avgFocal)
  // Voxel size slightly under pixel footprint fuses duplicate multi-view surfaces
  // while preserving single-view crispness.
  const voxelSize = Math.max(1e-4, medianPixelWorld * 0.85)
  const invVoxel = 1 / voxelSize

  // Spatial voxel hash map storing confidence-weighted fused splat attributes.
  // Flat typed arrays avoid creating hundreds of thousands of JS objects!
  const initialCap = Math.min(totalPixels, Math.round(maxSplats * 1.45))
  const vPos = new Float32Array(initialCap * 3)
  const vCol = new Float32Array(initialCap * 3)
  const vNorm = new Float32Array(initialCap * 3)
  const vScale = new Float32Array(initialCap * 2) // [sTangent1, sTangent2]
  const vOpacity = new Float32Array(initialCap)
  const vWeight = new Float32Array(initialCap)
  const voxelIndex = new Map<string, number>()
  let fusedCount = 0

  // Subsample stride if total pixels greatly exceed budget
  const pixelStep = totalPixels > maxSplats * 2.4 ? 2 : 1
  const viewPts = new Float32Array(pixelsPerView * 3)
  const viewValid = new Uint8Array(pixelsPerView)

  for (let v = 0; v < numViews; v++) {
    const T = viewTransforms[v]
    const camX = rawCamCenters[v][0]
    const camY = rawCamCenters[v][1]
    const camZ = rawCamCenters[v][2]
    const { invFx, invFy, cx, cy, focal } = viewInvK[v]
    const dBase = v * pixelsPerView
    const rgbBase = dBase * 3

    // Unproject all pixels of view v into aligned OpenGL world space
    for (let y = 0; y < height; y++) {
      const rayY = (y - cy) * invFy
      const rowOff = y * width
      for (let x = 0; x < width; x++) {
        const idx = rowOff + x
        const d = depths[dBase + idx]
        const c = confidences[dBase + idx]
        if (
          !Number.isFinite(d) ||
          d < minDepth ||
          d > maxDepth ||
          !Number.isFinite(c) ||
          c < confThreshold
        ) {
          viewValid[idx] = 0
          continue
        }
        const xc = (x - cx) * invFx * d
        const yc = rayY * d
        const zc = d
        const wx = T[0] * xc + T[1] * yc + T[2] * zc + T[3]
        const wy = T[4] * xc + T[5] * yc + T[6] * zc + T[7]
        const wz = T[8] * xc + T[9] * yc + T[10] * zc + T[11]
        viewPts[idx * 3] = wx
        viewPts[idx * 3 + 1] = wy
        viewPts[idx * 3 + 2] = wz
        viewValid[idx] = 1
      }
    }

    // Compute surface normals, prune depth cliffs, and fuse into voxel grid
    const footprintFactor = pixelStep === 1 ? 0.92 : 1.55
    for (let y = 0; y < height; y += pixelStep) {
      const rowOff = y * width
      for (let x = 0; x < width; x += pixelStep) {
        const idx = rowOff + x
        if (!viewValid[idx]) continue

        const d = depths[dBase + idx]
        // Depth discontinuity check (flying pixel suppression)
        let maxRelJump = 0
        if (x > 0 && viewValid[idx - 1]) {
          maxRelJump = Math.max(
            maxRelJump,
            Math.abs(depths[dBase + idx - 1] - d) / d,
          )
        }
        if (x + 1 < width && viewValid[idx + 1]) {
          maxRelJump = Math.max(
            maxRelJump,
            Math.abs(depths[dBase + idx + 1] - d) / d,
          )
        }
        if (y > 0 && viewValid[idx - width]) {
          maxRelJump = Math.max(
            maxRelJump,
            Math.abs(depths[dBase + idx - width] - d) / d,
          )
        }
        if (y + 1 < height && viewValid[idx + width]) {
          maxRelJump = Math.max(
            maxRelJump,
            Math.abs(depths[dBase + idx + width] - d) / d,
          )
        }
        // Drop harsh occlusion cliff flying pixels
        if (maxRelJump > 0.16) continue

        const wx = viewPts[idx * 3]
        const wy = viewPts[idx * 3 + 1]
        const wz = viewPts[idx * 3 + 2]

        // Estimate local tangent vectors (du, dv) from valid neighbors
        const leftOk =
          x > 0 &&
          viewValid[idx - 1] &&
          Math.abs(depths[dBase + idx - 1] - d) / d < 0.08
        const rightOk =
          x + 1 < width &&
          viewValid[idx + 1] &&
          Math.abs(depths[dBase + idx + 1] - d) / d < 0.08
        const upOk =
          y > 0 &&
          viewValid[idx - width] &&
          Math.abs(depths[dBase + idx - width] - d) / d < 0.08
        const downOk =
          y + 1 < height &&
          viewValid[idx + width] &&
          Math.abs(depths[dBase + idx + width] - d) / d < 0.08

        let dux = 0, duy = 0, duz = 0
        let dvx = 0, dvy = 0, dvz = 0
        if (leftOk && rightOk) {
          dux = (viewPts[(idx + 1) * 3] - viewPts[(idx - 1) * 3]) * 0.5
          duy = (viewPts[(idx + 1) * 3 + 1] - viewPts[(idx - 1) * 3 + 1]) * 0.5
          duz = (viewPts[(idx + 1) * 3 + 2] - viewPts[(idx - 1) * 3 + 2]) * 0.5
        } else if (rightOk) {
          dux = viewPts[(idx + 1) * 3] - wx
          duy = viewPts[(idx + 1) * 3 + 1] - wy
          duz = viewPts[(idx + 1) * 3 + 2] - wz
        } else if (leftOk) {
          dux = wx - viewPts[(idx - 1) * 3]
          duy = wy - viewPts[(idx - 1) * 3 + 1]
          duz = wz - viewPts[(idx - 1) * 3 + 2]
        }

        if (upOk && downOk) {
          dvx = (viewPts[(idx + width) * 3] - viewPts[(idx - width) * 3]) * 0.5
          dvy =
            (viewPts[(idx + width) * 3 + 1] - viewPts[(idx - width) * 3 + 1]) *
            0.5
          dvz =
            (viewPts[(idx + width) * 3 + 2] - viewPts[(idx - width) * 3 + 2]) *
            0.5
        } else if (downOk) {
          dvx = viewPts[(idx + width) * 3] - wx
          dvy = viewPts[(idx + width) * 3 + 1] - wy
          dvz = viewPts[(idx + width) * 3 + 2] - wz
        } else if (upOk) {
          dvx = wx - viewPts[(idx - width) * 3]
          dvy = wy - viewPts[(idx - width) * 3 + 1]
          dvz = wz - viewPts[(idx - width) * 3 + 2]
        }

        // Surface normal = normalize(du × dv), oriented toward camera
        let nx = duy * dvz - duz * dvy
        let ny = duz * dvx - dux * dvz
        let nz = dux * dvy - duy * dvx
        const nLen = Math.hypot(nx, ny, nz)
        const toCamX = camX - wx
        const toCamY = camY - wy
        const toCamZ = camZ - wz
        if (nLen > 1e-8) {
          nx /= nLen
          ny /= nLen
          nz /= nLen
          if (nx * toCamX + ny * toCamY + nz * toCamZ < 0) {
            nx = -nx
            ny = -ny
            nz = -nz
          }
        } else {
          const tcLen = Math.hypot(toCamX, toCamY, toCamZ) || 1
          nx = toCamX / tcLen
          ny = toCamY / tcLen
          nz = toCamZ / tcLen
        }

        // Tangent radii match projected pixel footprint, gently widened on oblique angles
        const baseRadius = (d / Math.max(30, focal)) * footprintFactor
        const duLen = Math.hypot(dux, duy, duz)
        const dvLen = Math.hypot(dvx, dvy, dvz)
        const s1 =
          duLen > 1e-6
            ? Math.max(baseRadius * 0.65, Math.min(baseRadius * 2.1, duLen * 0.88))
            : baseRadius
        const s2 =
          dvLen > 1e-6
            ? Math.max(baseRadius * 0.65, Math.min(baseRadius * 2.1, dvLen * 0.88))
            : baseRadius

        // Soften opacity slightly near moderate depth transitions
        const edgeFade = maxRelJump > 0.08 ? 0.72 : 0.94
        const weight = Math.max(0.05, confidences[dBase + idx])
        const r = rgbFrames[rgbBase + idx * 3] / 255
        const g = rgbFrames[rgbBase + idx * 3 + 1] / 255
        const b = rgbFrames[rgbBase + idx * 3 + 2] / 255

        const vx = Math.round(wx * invVoxel)
        const vy = Math.round(wy * invVoxel)
        const vz = Math.round(wz * invVoxel)
        const key = `${vx},${vy},${vz}`
        const existing = voxelIndex.get(key)

        if (existing !== undefined) {
          const wOld = vWeight[existing]
          const wNew = wOld + weight
          const a = wOld / wNew
          const wB = weight / wNew
          vPos[existing * 3] = vPos[existing * 3] * a + wx * wB
          vPos[existing * 3 + 1] = vPos[existing * 3 + 1] * a + wy * wB
          vPos[existing * 3 + 2] = vPos[existing * 3 + 2] * a + wz * wB
          vCol[existing * 3] = vCol[existing * 3] * a + r * wB
          vCol[existing * 3 + 1] = vCol[existing * 3 + 1] * a + g * wB
          vCol[existing * 3 + 2] = vCol[existing * 3 + 2] * a + b * wB
          vNorm[existing * 3] = vNorm[existing * 3] * a + nx * wB
          vNorm[existing * 3 + 1] = vNorm[existing * 3 + 1] * a + ny * wB
          vNorm[existing * 3 + 2] = vNorm[existing * 3 + 2] * a + nz * wB
          vScale[existing * 2] = Math.min(vScale[existing * 2], s1) * 0.6 + s1 * 0.4
          vScale[existing * 2 + 1] =
            Math.min(vScale[existing * 2 + 1], s2) * 0.6 + s2 * 0.4
          vOpacity[existing] = Math.max(vOpacity[existing], edgeFade)
          vWeight[existing] = wNew
        } else if (fusedCount < initialCap) {
          const slot = fusedCount++
          voxelIndex.set(key, slot)
          vPos[slot * 3] = wx
          vPos[slot * 3 + 1] = wy
          vPos[slot * 3 + 2] = wz
          vCol[slot * 3] = r
          vCol[slot * 3 + 1] = g
          vCol[slot * 3 + 2] = b
          vNorm[slot * 3] = nx
          vNorm[slot * 3 + 1] = ny
          vNorm[slot * 3 + 2] = nz
          vScale[slot * 2] = s1
          vScale[slot * 2 + 1] = s2
          vOpacity[slot] = edgeFade
          vWeight[slot] = weight
        }
      }
    }
  }

  voxelIndex.clear()

  if (fusedCount === 0) {
    throw new Error(
      'No valid 3D Gaussian splats survived confidence filtering. Try a clip with more texture or better lighting.',
    )
  }

  // 4. Center the reconstructed scene on its median coordinate and compute radius.
  const statSamples = Math.min(fusedCount, 4096)
  const sxArr = new Float32Array(statSamples)
  const syArr = new Float32Array(statSamples)
  const szArr = new Float32Array(statSamples)
  for (let i = 0; i < statSamples; i++) {
    const src = Math.min(fusedCount - 1, Math.floor((i / statSamples) * fusedCount))
    sxArr[i] = vPos[src * 3]
    syArr[i] = vPos[src * 3 + 1]
    szArr[i] = vPos[src * 3 + 2]
  }
  sxArr.sort()
  syArr.sort()
  szArr.sort()

  const medX = percentileSorted(sxArr, 0.5)
  const medY = percentileSorted(syArr, 0.5)
  const medZ = percentileSorted(szArr, 0.5)
  const extentX = Math.max(1e-3, percentileSorted(sxArr, 0.95) - percentileSorted(sxArr, 0.05))
  const extentY = Math.max(1e-3, percentileSorted(syArr, 0.95) - percentileSorted(syArr, 0.05))
  const extentZ = Math.max(1e-3, percentileSorted(szArr, 0.95) - percentileSorted(szArr, 0.05))
  const sceneRadius = Math.max(0.25, Math.hypot(extentX, extentY, extentZ) * 0.5)

  const cameraTrajectory: Array<[number, number, number]> = rawCamCenters.map(
    ([cx, cy, cz]) => [cx - medX, cy - medY, cz - medZ],
  )

  // 5. Subsample cleanly if fusedCount > maxSplats and encode standard INRIA 3DGS .ply
  const stride = fusedCount > maxSplats ? fusedCount / maxSplats : 1
  const outCount = stride > 1 ? maxSplats : fusedCount

  const headerText = [
    'ply',
    'format binary_little_endian 1.0',
    'comment coordinate_system opengl_y_up',
    `element vertex ${outCount}`,
    'property float x',
    'property float y',
    'property float z',
    'property float f_dc_0',
    'property float f_dc_1',
    'property float f_dc_2',
    'property float opacity',
    'property float scale_0',
    'property float scale_1',
    'property float scale_2',
    'property float rot_0',
    'property float rot_1',
    'property float rot_2',
    'property float rot_3',
    'end_header',
    '',
  ].join('\n')

  const headerBytes = new TextEncoder().encode(headerText)
  const bytesPerSplat = 14 * 4
  const plyBytes = new Uint8Array(
    headerBytes.byteLength + outCount * bytesPerSplat,
  )
  plyBytes.set(headerBytes, 0)

  const outView = new DataView(
    plyBytes.buffer,
    plyBytes.byteOffset + headerBytes.byteLength,
    outCount * bytesPerSplat,
  )

  const scaleMin = Math.max(1e-4, sceneRadius * 0.0008)
  const scaleMax = Math.max(0.02, sceneRadius * 0.06)

  for (let i = 0; i < outCount; i++) {
    const src =
      stride > 1 ? Math.min(fusedCount - 1, Math.floor(i * stride)) : i
    const x = vPos[src * 3] - medX
    const y = vPos[src * 3 + 1] - medY
    const z = vPos[src * 3 + 2] - medZ

    const r = vCol[src * 3]
    const g = vCol[src * 3 + 1]
    const b = vCol[src * 3 + 2]

    // Orthonormal tangent basis (t1, t2, n) for surface-aligned anisotropic disc
    let nx = vNorm[src * 3]
    let ny = vNorm[src * 3 + 1]
    let nz = vNorm[src * 3 + 2]
    const nLen = Math.hypot(nx, ny, nz)
    if (nLen > 1e-6) {
      nx /= nLen
      ny /= nLen
      nz /= nLen
    } else {
      nx = 0
      ny = 0
      nz = 1
    }

    // Reference axis least aligned with normal
    const refX = Math.abs(ny) < 0.9 ? 0 : 1
    const refY = Math.abs(ny) < 0.9 ? 1 : 0
    const refZ = 0
    let t1x = refY * nz - refZ * ny
    let t1y = refZ * nx - refX * nz
    let t1z = refX * ny - refY * nx
    const t1Len = Math.hypot(t1x, t1y, t1z) || 1
    t1x /= t1Len
    t1y /= t1Len
    t1z /= t1Len

    const t2x = ny * t1z - nz * t1y
    const t2y = nz * t1x - nx * t1z
    const t2z = nx * t1y - ny * t1x

    const [qw, qx, qy, qz] = basisToQuaternion(
      t1x, t1y, t1z,
      t2x, t2y, t2z,
      nx, ny, nz,
    )

    const s1 = Math.max(scaleMin, Math.min(scaleMax, vScale[src * 2]))
    const s2 = Math.max(scaleMin, Math.min(scaleMax, vScale[src * 2 + 1]))
    // Flattened surface-normal thickness (anisotropic disc splat)
    const sN = Math.max(scaleMin * 0.35, Math.min(s1, s2) * 0.24)

    const op = Math.max(0.1, Math.min(0.98, vOpacity[src]))
    const logitOp = Math.log(op / (1 - op))

    const off = i * bytesPerSplat
    outView.setFloat32(off + 0, x, true)
    outView.setFloat32(off + 4, y, true)
    outView.setFloat32(off + 8, z, true)
    outView.setFloat32(off + 12, (r - 0.5) / SH_C0, true)
    outView.setFloat32(off + 16, (g - 0.5) / SH_C0, true)
    outView.setFloat32(off + 20, (b - 0.5) / SH_C0, true)
    outView.setFloat32(off + 24, logitOp, true)
    outView.setFloat32(off + 28, Math.log(s1), true)
    outView.setFloat32(off + 32, Math.log(s2), true)
    outView.setFloat32(off + 36, Math.log(sN), true)
    outView.setFloat32(off + 40, qw, true)
    outView.setFloat32(off + 44, qx, true)
    outView.setFloat32(off + 48, qy, true)
    outView.setFloat32(off + 52, qz, true)
  }

  return {
    plyBytes,
    splatCount: outCount,
    cameraTrajectory,
    sceneRadius,
  }
}

/**
 * Parse the `element vertex <N>` count from a binary or ASCII PLY header.
 */
export function parsePlyVertexCount(bytes: Uint8Array): number | undefined {
  const headerSlice = bytes.subarray(0, Math.min(bytes.length, 4096))
  const text = new TextDecoder('ascii', { fatal: false }).decode(headerSlice)
  if (!text.startsWith('ply')) return undefined
  const match = text.match(/element\s+vertex\s+(\d+)/)
  if (!match) return undefined
  const count = Number(match[1])
  return Number.isFinite(count) && count > 0 ? count : undefined
}

/**
 * Check whether a PLY header explicitly declares OpenGL +Y-up coordinates
 * (e.g. files exported by Photo3D Space) so we don't flip them upside down.
 */
export function isPlyOpenGlYUp(bytes: Uint8Array): boolean {
  const headerSlice = bytes.subarray(0, Math.min(bytes.length, 4096))
  const text = new TextDecoder('ascii', { fatal: false }).decode(headerSlice)
  return /comment\s+coordinate_system\s+opengl_y_up/i.test(text)
}
