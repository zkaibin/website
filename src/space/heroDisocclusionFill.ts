/**
 * Clean Multi-Layer Disocclusion / Background Fill Synthesis for Hero 3D Space.
 *
 * When a foreground person, pillar, railing, or hanging sign occludes a deeper
 * background surface, tearing the Hero mesh along the silhouette cliff prevents
 * ugly rubber-band stretching — but leaves dark voids behind the subject when
 * orbiting or walking (especially on single photos and narrow-baseline Live
 * Photos where secondary frames do not observe all occluded background).
 *
 * This module synthesizes a clean, strictly background-only 2DGS surfel layer
 * directly behind every Hero occlusion cliff:
 * 1. Identifies oriented foreground-rim (`FG_RIM`) vs background-rim (`BG_RIM`)
 *    cliffs and expands an occluded fill region strictly underneath foreground
 *    occluders (stopping automatically at ground-contact regions such as feet
 *    planted on the floor, and at the opposite side of the occluder).
 * 2. Seeds colors from verified background pixels stepped 2px back from the
 *    cliff so foreground edge anti-aliasing / optical halo never bleeds into
 *    the background.
 * 3. Continues background geometry in physically linear inverse-depth space
 *    (`1 / Z` is exact for flat floors, ceilings, and walls) via shorter-span
 *    directional boundary interpolation + masked Laplace smoothing.
 * 4. Synthesizes structure-preserving background colors via inverse-depth-
 *    weighted directional blending + iso-depth anisotropic diffusion + mirrored
 *    clean-background high-frequency texture transfer (preserving wood planks,
 *    railing lines, ceiling panels, and foliage).
 */

import type { NormalizedIntrinsics } from './heroSurface'

export interface SynthesizedBackgroundLayer {
  /** Number of synthesized background 2DGS surfels */
  count: number
  /** [count * 3] uncentered aligned OpenGL positions (Hero cam at origin, -Z forward) */
  positions: Float32Array
  /** [count * 3] normalized sRGB colors [0..1] */
  colors: Float32Array
  /** [count * 3] unit surface normals facing toward Hero camera */
  normals: Float32Array
  /** [count * 3] unit tangents along the local +u direction (aligns scale_0 with the surface) */
  tangents: Float32Array
  /** [count * 2] tangent-plane radii (s1, s2) in world units */
  scales: Float32Array
  /** [count] opacity values in (0, 1] */
  opacities: Float32Array
  /** Diagnostic mask (width * height): 0 = none, 1 = bg collar, 2 = occluded fill */
  mask: Uint8Array
  /** Diagnostic filled depth map (width * height) */
  bgDepth: Float32Array
}

export interface HeroBackgroundSynthesisParams {
  /** Refined, edge-sharpened positive Hero depth (width * height) */
  heroDepth: Float32Array
  /** Hero photo RGBA sampled at exact depth resolution (width * height * 4) */
  heroRgba: Uint8ClampedArray
  width: number
  height: number
  heroIntrinsicsNorm: NormalizedIntrinsics
  /** Depth ratio defining an occlusion cliff (default 1.15) */
  tearRatio?: number
  /** Maximum inward fill radius in depth-grid pixels (default 56) */
  maxFillRadius?: number
  /**
   * Optional neural colours for occluded interior pixels (RGB interleaved, width * height * 3).
   * Only pixels in the occluded fill mask use these; geometry stays procedural.
   */
  neuralFill?: Uint8Array
}

const DIR4_X = [-1, 1, 0, 0] as const
const DIR4_Y = [0, 0, -1, 1] as const
const DIR8_X = [-1, 1, 0, 0, -1, 1, -1, 1] as const
const DIR8_Y = [0, 0, -1, 1, -1, -1, 1, 1] as const

/**
 * Synthesize clean, strictly background-only 2DGS surfels behind every
 * foreground occlusion cliff in the Hero view.
 */
export function synthesizeHeroBackgroundLayer(
  params: HeroBackgroundSynthesisParams,
): SynthesizedBackgroundLayer {
  const { heroDepth, heroRgba, width, height, heroIntrinsicsNorm } = params
  const neuralFill = params.neuralFill
  const tearRatio = params.tearRatio ?? 1.15
  const maxFillRadius = Math.max(8, Math.min(80, params.maxFillRadius ?? 56))
  const n = width * height

  const mask = new Uint8Array(n) // 0=none, 1=bg collar, 2=occluded interior fill
  const bgDepth = new Float32Array(n)

  if (n <= 0 || width < 4 || height < 4) {
    return {
      count: 0,
      positions: new Float32Array(0),
      colors: new Float32Array(0),
      normals: new Float32Array(0),
      tangents: new Float32Array(0),
      scales: new Float32Array(0),
      opacities: new Float32Array(0),
      mask,
      bgDepth,
    }
  }

  // 1. Detect oriented occlusion cliffs: FG_RIM (nearer) vs BG_RIM (farther)
  const fgRim = new Uint8Array(n)
  const bgRim = new Uint8Array(n)
  const targetBgDepth = new Float32Array(n)
  const localRadiusLimit = new Uint8Array(n)

  // BFS queue (max size = n)
  const queue = new Int32Array(n)
  const dist = new Uint16Array(n)
  dist.fill(0xffff)
  let qHead = 0
  let qTail = 0

  for (let y = 0; y < height; y++) {
    const row = y * width
    for (let x = 0; x < width; x++) {
      const idx = row + x
      const d = heroDepth[idx]!
      if (!Number.isFinite(d) || d <= 1e-4) continue

      let maxNeighborD = 0
      for (let k = 0; k < 8; k++) {
        const nx = x + DIR8_X[k]!
        const ny = y + DIR8_Y[k]!
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue
        const nIdx = ny * width + nx
        const dn = heroDepth[nIdx]!
        if (!Number.isFinite(dn) || dn <= 1e-4) continue
        if (dn / d > tearRatio) {
          fgRim[idx] = 1
          bgRim[nIdx] = 1
          if (dn > maxNeighborD) maxNeighborD = dn
        }
      }

      if (fgRim[idx] && maxNeighborD > d) {
        const jumpFrac = Math.max(0, Math.min(1, 1 - d / maxNeighborD))
        const rad = Math.max(
          10,
          Math.min(maxFillRadius, Math.round(12 + (maxFillRadius - 12) * jumpFrac)),
        )
        mask[idx] = 2
        dist[idx] = 0
        targetBgDepth[idx] = maxNeighborD
        localRadiusLimit[idx] = rad
        queue[qTail++] = idx
      }
    }
  }

  if (qTail === 0) {
    return {
      count: 0,
      positions: new Float32Array(0),
      colors: new Float32Array(0),
      normals: new Float32Array(0),
      tangents: new Float32Array(0),
      scales: new Float32Array(0),
      opacities: new Float32Array(0),
      mask,
      bgDepth,
    }
  }

  // 2. Multi-source BFS strictly inside foreground occluders (stops at opposite
  //    background rim or ground-contact zones where heroDepth approaches bgDepth)
  while (qHead < qTail) {
    const cur = queue[qHead++]!
    const curDist = dist[cur]!
    const curLimit = localRadiusLimit[cur]!
    if (curDist >= curLimit) continue

    const curBg = targetBgDepth[cur]!
    const cx = cur % width
    const cy = (cur - cx) / width
    const nextDist = curDist + 1

    for (let k = 0; k < 4; k++) {
      const nx = cx + DIR4_X[k]!
      const ny = cy + DIR4_Y[k]!
      if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue
      const nIdx = ny * width + nx
      if (dist[nIdx] !== 0xffff) continue

      const nd = heroDepth[nIdx]!
      if (!Number.isFinite(nd) || nd <= 1e-4) continue

      // Only expand underneath pixels that are genuinely in front of the background
      if (nd * 1.07 < curBg) {
        mask[nIdx] = 2
        dist[nIdx] = nextDist
        targetBgDepth[nIdx] = curBg
        localRadiusLimit[nIdx] = curLimit
        queue[qTail++] = nIdx
      }
    }
  }

  // 3. Mark a 3-pixel background overlap collar outside BG_RIM so synthesized
  //    surfels tuck cleanly behind the untouched Hero background with zero hairline seams
  let collarFrontier = new Uint8Array(n)
  for (let i = 0; i < n; i++) {
    if (bgRim[i] && mask[i] === 0) {
      collarFrontier[i] = 1
      mask[i] = 1
    }
  }
  for (let ring = 0; ring < 2; ring++) {
    const nextFrontier = new Uint8Array(n)
    for (let y = 0; y < height; y++) {
      const row = y * width
      for (let x = 0; x < width; x++) {
        const idx = row + x
        if (!collarFrontier[idx]) continue
        const d0 = heroDepth[idx]!
        for (let k = 0; k < 8; k++) {
          const nx = x + DIR8_X[k]!
          const ny = y + DIR8_Y[k]!
          if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue
          const nIdx = ny * width + nx
          if (mask[nIdx] !== 0) continue
          const dn = heroDepth[nIdx]!
          if (dn > 1e-4 && Math.max(d0, dn) / Math.min(d0, dn) < tearRatio) {
            mask[nIdx] = 1
            nextFrontier[nIdx] = 1
          }
        }
      }
    }
    collarFrontier = nextFrontier
  }

  // 4. Build strict color-purity mask: exclude 2px cliff-hugging pixels
  //    from donating RGB colors so foreground optical halo never bleeds into background.
  const avoidColorSeed = new Uint8Array(n)
  for (let y = 0; y < height; y++) {
    const row = y * width
    for (let x = 0; x < width; x++) {
      const idx = row + x
      if (mask[idx] === 2 || fgRim[idx]) {
        avoidColorSeed[idx] = 1
        for (let dy = -2; dy <= 2; dy++) {
          const ny = y + dy
          if (ny < 0 || ny >= height) continue
          const nRow = ny * width
          for (let dx = -2; dx <= 2; dx++) {
            const nx = x + dx
            if (nx >= 0 && nx < width) {
              avoidColorSeed[nRow + nx] = 1
            }
          }
        }
      }
    }
  }

  // Precompute valid inverse-depth & normalized RGB arrays from Hero photo
  const heroInvZ = new Float32Array(n)
  const colR = new Float32Array(n)
  const colG = new Float32Array(n)
  const colB = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const d = heroDepth[i]!
    heroInvZ[i] = Number.isFinite(d) && d > 1e-4 ? 1 / d : 0
    colR[i] = heroRgba[i * 4]! / 255
    colG[i] = heroRgba[i * 4 + 1]! / 255
    colB[i] = heroRgba[i * 4 + 2]! / 255
  }

  // Compute a fast 5×5 box-smoothed Hero RGB for clean high-frequency texture extraction
  const smoothR = new Float32Array(n)
  const smoothG = new Float32Array(n)
  const smoothB = new Float32Array(n)
  for (let y = 0; y < height; y++) {
    const row = y * width
    for (let x = 0; x < width; x++) {
      const idx = row + x
      if (avoidColorSeed[idx]) continue
      let sr = 0
      let sg = 0
      let sb = 0
      let cnt = 0
      const baseInv = heroInvZ[idx]!
      for (let dy = -2; dy <= 2; dy++) {
        const ny = y + dy
        if (ny < 0 || ny >= height) continue
        const nRow = ny * width
        for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx
          if (nx < 0 || nx >= width) continue
          const nIdx = nRow + nx
          if (avoidColorSeed[nIdx]) continue
          // Only average same-depth clean background pixels
          const nInv = heroInvZ[nIdx]!
          if (Math.abs(nInv - baseInv) > baseInv * 0.14) continue
          sr += colR[nIdx]!
          sg += colG[nIdx]!
          sb += colB[nIdx]!
          cnt++
        }
      }
      if (cnt > 0) {
        smoothR[idx] = sr / cnt
        smoothG[idx] = sg / cnt
        smoothB[idx] = sb / cnt
      } else {
        smoothR[idx] = colR[idx]!
        smoothG[idx] = colG[idx]!
        smoothB[idx] = colB[idx]!
      }
    }
  }

  // 5. Directional scanline boundary lookup (left/right & top/bottom) for every
  //    occluded interior pixel (mask === 2).
  //    For each direction, step out of mask===2 and skip 1–2px of cliff halo to
  //    land on a clean verified background seed with depth > heroDepth[occluder].
  const bgInvZ = new Float32Array(n)
  const fillR = new Float32Array(n)
  const fillG = new Float32Array(n)
  const fillB = new Float32Array(n)
  const hasInit = new Uint8Array(n)
  // Record nearest clean background seed coordinates for mirrored texture transfer
  const nearSeedX = new Int16Array(n).fill(-1)
  const nearSeedY = new Int16Array(n).fill(-1)

  for (let i = 0; i < n; i++) {
    if (mask[i] !== 2) {
      bgInvZ[i] = heroInvZ[i]!
      fillR[i] = colR[i]!
      fillG[i] = colG[i]!
      fillB[i] = colB[i]!
      hasInit[i] = 1
    }
  }

  const maxScan = maxFillRadius * 2 + 8

  const findCleanSeed = (
    sx: number,
    sy: number,
    dx: number,
    dy: number,
    minValidDepth: number,
  ): { x: number; y: number; dist: number; invZ: number } | null => {
    let x = sx + dx
    let y = sy + dy
    let steps = 1
    let fallback: { x: number; y: number; dist: number; invZ: number } | null = null

    while (steps <= maxScan && x >= 0 && x < width && y >= 0 && y < height) {
      const idx = y * width + x
      if (mask[idx] !== 2) {
        const d = heroDepth[idx]!
        if (Number.isFinite(d) && d > minValidDepth) {
          if (!avoidColorSeed[idx]) {
            return { x, y, dist: steps, invZ: 1 / d }
          }
          if (!fallback) {
            fallback = { x, y, dist: steps, invZ: 1 / d }
          }
          // Step up to 3 extra pixels into the clean background to clear the 2px cliff halo
          let px = x + dx
          let py = y + dy
          for (let extra = 1; extra <= 3; extra++) {
            if (px < 0 || px >= width || py < 0 || py >= height) break
            const pIdx = py * width + px
            const pd = heroDepth[pIdx]!
            if (
              mask[pIdx] !== 2 &&
              !avoidColorSeed[pIdx] &&
              Number.isFinite(pd) &&
              pd > minValidDepth &&
              Math.max(pd, d) / Math.min(pd, d) < tearRatio
            ) {
              return { x: px, y: py, dist: steps + extra, invZ: 1 / pd }
            }
            px += dx
            py += dy
          }
          return fallback
        }
        // Hit another foreground pixel at equal or nearer depth — stop scanning this ray
        return fallback
      }
      x += dx
      y += dy
      steps++
    }
    return fallback
  }

  for (let y = 0; y < height; y++) {
    const row = y * width
    for (let x = 0; x < width; x++) {
      const idx = row + x
      if (mask[idx] !== 2) continue

      const occluderD = heroDepth[idx]!
      const minBgD = occluderD * 1.03

      const sL = findCleanSeed(x, y, -1, 0, minBgD)
      const sR = findCleanSeed(x, y, 1, 0, minBgD)
      const sT = findCleanSeed(x, y, 0, -1, minBgD)
      const sB = findCleanSeed(x, y, 0, 1, minBgD)

      // Compute horizontal and vertical inverse-depth estimates
      let hInv = 0
      let hWeight = 0
      if (sL && sR) {
        const span = sL.dist + sR.dist
        // Linear interpolation in 1/Z (exact on planar floor/ceiling/wall!)
        const t = sL.dist / Math.max(1, span)
        const linInv = sL.invZ * (1 - t) + sR.invZ * t
        // If one side is much closer than the other (e.g. railing vs deep hallway),
        // bias gently toward the farther side (smaller invZ) so near clutter doesn't jut out
        const minSideInv = Math.min(sL.invZ, sR.invZ)
        const ratio = Math.max(sL.invZ, sR.invZ) / Math.max(1e-6, minSideInv)
        hInv = ratio > 1.35 ? linInv * 0.55 + minSideInv * 0.45 : linInv
        hWeight = 2.0 / Math.max(2, span)
      } else if (sL) {
        hInv = sL.invZ
        hWeight = 0.7 / Math.max(2, sL.dist)
      } else if (sR) {
        hInv = sR.invZ
        hWeight = 0.7 / Math.max(2, sR.dist)
      }

      let vInv = 0
      let vWeight = 0
      if (sT && sB) {
        const span = sT.dist + sB.dist
        const t = sT.dist / Math.max(1, span)
        const linInv = sT.invZ * (1 - t) + sB.invZ * t
        const minSideInv = Math.min(sT.invZ, sB.invZ)
        const ratio = Math.max(sT.invZ, sB.invZ) / Math.max(1e-6, minSideInv)
        vInv = ratio > 1.35 ? linInv * 0.55 + minSideInv * 0.45 : linInv
        vWeight = 2.0 / Math.max(2, span)
      } else if (sT) {
        vInv = sT.invZ
        vWeight = 0.7 / Math.max(2, sT.dist)
      } else if (sB) {
        vInv = sB.invZ
        vWeight = 0.7 / Math.max(2, sB.dist)
      }

      const wSum = hWeight + vWeight
      if (wSum <= 0) continue

      // Prefer shorter spanning axis strongly (horizontal across tall people/pillars,
      // vertical across wide horizontal signs)
      const hPref = hWeight * hWeight
      const vPref = vWeight * vWeight
      const invEst = (hInv * hPref + vInv * vPref) / Math.max(1e-12, hPref + vPref)
      const maxAllowedInv = 1 / (occluderD * 1.04)
      const finalInv = Math.min(maxAllowedInv, Math.max(1e-5, invEst))
      bgInvZ[idx] = finalInv

      // Blend clean background colors weighted by distance AND inverse-depth similarity
      const sigmaInv = Math.max(1e-4, finalInv * 0.22)
      const inv2Sig2 = 1 / (2 * sigmaInv * sigmaInv)
      let cW = 0
      let rAcc = 0
      let gAcc = 0
      let bAcc = 0
      let bestSeedW = -1
      let bestSeed: { x: number; y: number } | null = null

      const seeds: Array<{ seed: { x: number; y: number; dist: number; invZ: number } | null; axisBoost: number }> = [
        { seed: sL, axisBoost: hWeight >= vWeight ? 1.6 : 0.75 },
        { seed: sR, axisBoost: hWeight >= vWeight ? 1.6 : 0.75 },
        { seed: sT, axisBoost: vWeight > hWeight ? 1.6 : 0.75 },
        { seed: sB, axisBoost: vWeight > hWeight ? 1.6 : 0.75 },
      ]

      for (const item of seeds) {
        const s = item.seed
        if (!s) continue
        const sIdx = s.y * width + s.x
        const dInv = s.invZ - finalInv
        const wDepth = Math.exp(-(dInv * dInv) * inv2Sig2)
        const w = (item.axisBoost * wDepth) / Math.max(1.5, s.dist)
        cW += w
        rAcc += w * colR[sIdx]!
        gAcc += w * colG[sIdx]!
        bAcc += w * colB[sIdx]!
        if (w > bestSeedW) {
          bestSeedW = w
          bestSeed = s
        }
      }

      if (cW > 1e-8) {
        fillR[idx] = rAcc / cW
        fillG[idx] = gAcc / cW
        fillB[idx] = bAcc / cW
        hasInit[idx] = 1
        if (bestSeed) {
          nearSeedX[idx] = bestSeed.x
          nearSeedY[idx] = bestSeed.y
        }
      }
    }
  }

  // 6. Onion-peel BFS fallback for any remaining uninitialized interior pixels
  //    (e.g. deep corners near image borders where straight rays didn't hit a seed)
  const fallbackQueue: number[] = []
  for (let i = 0; i < n; i++) {
    if (mask[i] === 2 && !hasInit[i]) {
      fallbackQueue.push(i)
    }
  }
  for (let pass = 0; pass < 40 && fallbackQueue.length > 0; pass++) {
    let progressed = false
    for (let qi = fallbackQueue.length - 1; qi >= 0; qi--) {
      const idx = fallbackQueue[qi]!
      const x = idx % width
      const y = (idx - x) / width
      let wSum = 0
      let invAcc = 0
      let rAcc = 0
      let gAcc = 0
      let bAcc = 0
      for (let k = 0; k < 8; k++) {
        const nx = x + DIR8_X[k]!
        const ny = y + DIR8_Y[k]!
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue
        const nIdx = ny * width + nx
        if (!hasInit[nIdx]) continue
        if (mask[nIdx] !== 2 && avoidColorSeed[nIdx]) continue
        const nInv = bgInvZ[nIdx]!
        const occluderD = heroDepth[idx]!
        if (nInv <= 1e-6 || 1 / nInv < occluderD * 1.02) continue
        const w = k < 4 ? 1.0 : 0.7
        wSum += w
        invAcc += w * nInv
        rAcc += w * fillR[nIdx]!
        gAcc += w * fillG[nIdx]!
        bAcc += w * fillB[nIdx]!
      }
      if (wSum > 0) {
        const maxInv = 1 / (heroDepth[idx]! * 1.04)
        bgInvZ[idx] = Math.min(maxInv, invAcc / wSum)
        fillR[idx] = rAcc / wSum
        fillG[idx] = gAcc / wSum
        fillB[idx] = bAcc / wSum
        hasInit[idx] = 1
        fallbackQueue.splice(qi, 1)
        progressed = true
      }
    }
    if (!progressed) break
  }

  // Final safety fallback using targetBgDepth for any corner pixel still uninitialized
  for (const idx of fallbackQueue) {
    const fallbackD = Math.max(heroDepth[idx]! * 1.08, targetBgDepth[idx]!)
    bgInvZ[idx] = 1 / fallbackD
    fillR[idx] = 0.28
    fillG[idx] = 0.26
    fillB[idx] = 0.24
    hasInit[idx] = 1
  }

  // 7. Masked Laplace smoothing of bgInvZ (8 passes) + iso-depth anisotropic
  //    color smoothing (4 passes) strictly inside occluded pixels (mask === 2)
  const tmpInv = new Float32Array(bgInvZ)
  for (let iter = 0; iter < 8; iter++) {
    for (let y = 1; y < height - 1; y++) {
      const row = y * width
      for (let x = 1; x < width - 1; x++) {
        const idx = row + x
        if (mask[idx] !== 2) continue
        const maxAllowedInv = 1 / (heroDepth[idx]! * 1.035)
        let sum = 0
        let cnt = 0
        for (let k = 0; k < 4; k++) {
          const nIdx = idx + DIR4_Y[k]! * width + DIR4_X[k]!
          if (mask[nIdx] === 2 || (!avoidColorSeed[nIdx] && heroInvZ[nIdx]! <= maxAllowedInv)) {
            sum += bgInvZ[nIdx]!
            cnt++
          }
        }
        if (cnt > 0) {
          tmpInv[idx] = Math.min(maxAllowedInv, sum / cnt)
        }
      }
    }
    bgInvZ.set(tmpInv)
  }

  const tmpR = new Float32Array(fillR)
  const tmpG = new Float32Array(fillG)
  const tmpB = new Float32Array(fillB)
  for (let iter = 0; iter < 4; iter++) {
    for (let y = 1; y < height - 1; y++) {
      const row = y * width
      for (let x = 1; x < width - 1; x++) {
        const idx = row + x
        if (mask[idx] !== 2) continue
        const cInv = bgInvZ[idx]!
        const sig = Math.max(1e-4, cInv * 0.12)
        const inv2S = 1 / (2 * sig * sig)
        let wSum = 0.5
        let rS = fillR[idx]! * 0.5
        let gS = fillG[idx]! * 0.5
        let bS = fillB[idx]! * 0.5
        for (let k = 0; k < 4; k++) {
          const nIdx = idx + DIR4_Y[k]! * width + DIR4_X[k]!
          if (mask[nIdx] !== 2 && avoidColorSeed[nIdx]) continue
          const dInv = bgInvZ[nIdx]! - cInv
          const w = Math.exp(-(dInv * dInv) * inv2S)
          wSum += w
          rS += w * fillR[nIdx]!
          gS += w * fillG[nIdx]!
          bS += w * fillB[nIdx]!
        }
        tmpR[idx] = rS / wSum
        tmpG[idx] = gS / wSum
        tmpB[idx] = bS / wSum
      }
    }
    fillR.set(tmpR)
    fillG.set(tmpG)
    fillB.set(tmpB)
  }

  // 8. Mirrored clean-background high-frequency texture transfer (keeps wooden
  //    plank lines, foliage grain, and architectural texture natural, not blurry)
  for (let y = 0; y < height; y++) {
    const row = y * width
    for (let x = 0; x < width; x++) {
      const idx = row + x
      if (mask[idx] !== 2) continue
      const sx = nearSeedX[idx]!
      const sy = nearSeedY[idx]!
      if (sx < 0 || sy < 0) continue

      const mx = sx + (sx - x)
      const my = sy + (sy - y)
      if (mx < 0 || mx >= width || my < 0 || my >= height) continue
      const mIdx = my * width + mx
      if (avoidColorSeed[mIdx]) continue

      const cInv = bgInvZ[idx]!
      const mInv = heroInvZ[mIdx]!
      if (Math.abs(mInv - cInv) > cInv * 0.25) continue

      const dPx = Math.hypot(x - sx, y - sy)
      const strength = 0.62 * Math.exp(-dPx / 26)
      fillR[idx] = Math.max(0, Math.min(1, fillR[idx]! + strength * (colR[mIdx]! - smoothR[mIdx]!)))
      fillG[idx] = Math.max(0, Math.min(1, fillG[idx]! + strength * (colG[mIdx]! - smoothG[mIdx]!)))
      fillB[idx] = Math.max(0, Math.min(1, fillB[idx]! + strength * (colB[mIdx]! - smoothB[mIdx]!)))
    }
  }

  // Also decontaminate 1px BG_RIM collar colors from nearby clean background
  // so no foreground optical halo peeks through the 1-triangle cliff seam
  for (let y = 0; y < height; y++) {
    const row = y * width
    for (let x = 0; x < width; x++) {
      const idx = row + x
      if (mask[idx] !== 1) continue
      const d = heroDepth[idx]!
      // Gently recess collar behind Hero background mesh (0.8%) to prevent z-fighting
      bgDepth[idx] = d * 1.008
      if (!avoidColorSeed[idx]) {
        fillR[idx] = colR[idx]!
        fillG[idx] = colG[idx]!
        fillB[idx] = colB[idx]!
      } else {
        // Sample nearest clean same-depth background neighbor within 2px
        let rS = 0
        let gS = 0
        let bS = 0
        let cnt = 0
        for (let dy = -2; dy <= 2; dy++) {
          const ny = y + dy
          if (ny < 0 || ny >= height) continue
          for (let dx = -2; dx <= 2; dx++) {
            const nx = x + dx
            if (nx < 0 || nx >= width) continue
            const nIdx = ny * width + nx
            if (avoidColorSeed[nIdx]) continue
            const nd = heroDepth[nIdx]!
            if (nd > 1e-4 && Math.max(d, nd) / Math.min(d, nd) < tearRatio) {
              rS += colR[nIdx]!
              gS += colG[nIdx]!
              bS += colB[nIdx]!
              cnt++
            }
          }
        }
        if (cnt > 0) {
          fillR[idx] = rS / cnt
          fillG[idx] = gS / cnt
          fillB[idx] = bS / cnt
        } else {
          fillR[idx] = colR[idx]!
          fillG[idx] = colG[idx]!
          fillB[idx] = colB[idx]!
        }
      }
    }
  }

  // Finalize bgDepth for mask === 2
  let totalCount = 0
  for (let i = 0; i < n; i++) {
    if (mask[i] === 2) {
      const inv = bgInvZ[i]!
      bgDepth[i] = inv > 1e-6 ? 1 / inv : heroDepth[i]! * 1.08
      totalCount++
    } else if (mask[i] === 1) {
      totalCount++
    }
  }

  // 9. Unproject synthesized background pixels into surface-aligned 2DGS surfels
  //    using the exact same normalized Hero intrinsics as HeroSurface
  const positions = new Float32Array(totalCount * 3)
  const colors = new Float32Array(totalCount * 3)
  const normals = new Float32Array(totalCount * 3)
  const tangents = new Float32Array(totalCount * 3)
  const scales = new Float32Array(totalCount * 2)
  const opacities = new Float32Array(totalCount)

  const invFx = 1 / Math.max(1e-4, heroIntrinsicsNorm.fxNorm)
  const invFy = 1 / Math.max(1e-4, heroIntrinsicsNorm.fyNorm)
  const cxN = heroIntrinsicsNorm.cxNorm
  const cyN = heroIntrinsicsNorm.cyNorm
  const focalPx =
    0.5 * (heroIntrinsicsNorm.fxNorm * width + heroIntrinsicsNorm.fyNorm * height)
  const duStep = width <= 1 ? 0 : 1 / (width - 1)
  const dvStep = height <= 1 ? 0 : 1 / (height - 1)

  let out = 0
  for (let y = 0; y < height; y++) {
    const v = height <= 1 ? 0.5 : y / (height - 1)
    const rayY = (v - cyN) * invFy
    const row = y * width
    for (let x = 0; x < width; x++) {
      const idx = row + x
      const m = mask[idx]!
      if (m === 0) continue

      const d = bgDepth[idx]!
      if (!Number.isFinite(d) || d <= 1e-4) continue

      const u = width <= 1 ? 0.5 : x / (width - 1)
      const rayX = (u - cxN) * invFx
      const wx = rayX * d
      const wy = -rayY * d
      const wz = -d

      // Estimate local background plane tangent vectors from smooth bgDepth / heroDepth
      const sampleBg = (nx: number, ny: number): number => {
        const nIdx = ny * width + nx
        const nd = mask[nIdx] !== 0 ? bgDepth[nIdx]! : heroDepth[nIdx]!
        if (!Number.isFinite(nd) || nd <= 1e-4) return d
        return Math.max(nd, d) / Math.min(nd, d) < 1.15 ? nd : d
      }

      const dR = x + 1 < width ? sampleBg(x + 1, y) : d
      const dD = y + 1 < height ? sampleBg(x, y + 1) : d

      const dux = (u + duStep - cxN) * invFx * dR - wx
      const duy = -rayY * dR - wy
      const duz = -dR - wz

      const dvx = rayX * dD - wx
      const dvy = -(v + dvStep - cyN) * invFy * dD - wy
      const dvz = -dD - wz

      let nx = duy * dvz - duz * dvy
      let ny = duz * dvx - dux * dvz
      let nz = dux * dvy - duy * dvx
      const nLen = Math.hypot(nx, ny, nz)
      if (nLen > 1e-8) {
        nx /= nLen
        ny /= nLen
        nz /= nLen
        // Orient normal toward Hero camera at origin (0, 0, 0)
        if (nx * -wx + ny * -wy + nz * -wz < 0) {
          nx = -nx
          ny = -ny
          nz = -nz
        }
      } else {
        const len = Math.hypot(wx, wy, wz) || 1
        nx = -wx / len
        ny = -wy / len
        nz = -wz / len
      }

      const baseRadius = (d / Math.max(30, focalPx)) * 1.04
      const duLen = Math.hypot(dux, duy, duz)
      const dvLen = Math.hypot(dvx, dvy, dvz)
      const s1 =
        duLen > 1e-6
          ? Math.max(baseRadius * 0.86, Math.min(baseRadius * 2.6, duLen * 1.08))
          : baseRadius
      const s2 =
        dvLen > 1e-6
          ? Math.max(baseRadius * 0.86, Math.min(baseRadius * 2.6, dvLen * 1.08))
          : baseRadius

      positions[out * 3] = wx
      positions[out * 3 + 1] = wy
      positions[out * 3 + 2] = wz
      if (m === 2 && neuralFill && neuralFill.length >= (idx + 1) * 3) {
        colors[out * 3] = neuralFill[idx * 3]! / 255
        colors[out * 3 + 1] = neuralFill[idx * 3 + 1]! / 255
        colors[out * 3 + 2] = neuralFill[idx * 3 + 2]! / 255
      } else {
        colors[out * 3] = fillR[idx]!
        colors[out * 3 + 1] = fillG[idx]!
        colors[out * 3 + 2] = fillB[idx]!
      }
      normals[out * 3] = nx
      normals[out * 3 + 1] = ny
      normals[out * 3 + 2] = nz
      const duLenT = Math.hypot(dux, duy, duz) || 1
      tangents[out * 3] = dux / duLenT
      tangents[out * 3 + 1] = duy / duLenT
      tangents[out * 3 + 2] = duz / duLenT
      scales[out * 2] = s1
      scales[out * 2 + 1] = s2
      opacities[out] = 0.98
      out++
    }
  }

  return {
    count: out,
    positions: out === totalCount ? positions : positions.subarray(0, out * 3),
    colors: out === totalCount ? colors : colors.subarray(0, out * 3),
    normals: out === totalCount ? normals : normals.subarray(0, out * 3),
    tangents: out === totalCount ? tangents : tangents.subarray(0, out * 3),
    scales: out === totalCount ? scales : scales.subarray(0, out * 2),
    opacities: out === totalCount ? opacities : opacities.subarray(0, out),
    mask,
    bgDepth,
  }
}
