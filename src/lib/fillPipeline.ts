/**
 * Client-only occlusion fill.
 * G0→G1→G2 for non-person; Hybrid H1 for person-preferred path.
 * Unload order: depth → matte → LaMa → meshes.
 * iOS: smaller content tiles (256) streamed sequentially into fixed 512² LaMa;
 * never hold BiRefNet + LaMa; skip generative mid to keep peak under ~1.1 GB.
 */

import type { DeviceProfile } from './device'
import { disposeDepth } from './depth'
import {
  canUseBiRefNet,
  disposeMatte,
  estimateSubjectMatte,
  type MatteKind,
} from './matte'
import {
  evaluatePersonGate,
  type PersonGateMode,
  type PersonGateResult,
} from './personGate'
import {
  buildMatteOcclusionMasks,
  buildOcclusionMasks,
  clusterMidLayer,
  dilateBinary,
  erodeBinary,
  expandForSideFill,
  featherInpaintSeams,
  heuristicInpaint,
  inpaintDepthBackground,
  maskPreviewCanvas,
  resizeMaskNearest,
} from './occlusion'
import {
  disposeInpaint,
  inpaintCanvas,
  inpaintContentTileSize,
  pickInpaintTier,
  pickStrongestInpaintTier,
  settleMemory,
  yieldToBrowser,
  type InpaintProgress,
  type InpaintTier,
} from './inpaint'

export interface FillProgress {
  stage:
    | 'edges'
    | 'matte'
    | 'mask'
    | 'download'
    | 'load'
    | 'infer'
    | 'layers'
    | 'done'
  progress: number
  label: string
}

export interface MidLayerResult {
  texture: HTMLCanvasElement
  depth: Float32Array
  depthWidth: number
  depthHeight: number
  /** Soft drop on mid mesh where FG covers (reveal BG) */
  drop: Float32Array
  dropWidth: number
  dropHeight: number
  worldScale: number
  coverage: number
}

export interface LayeredFillResult {
  /** Original-resolution FG texture (unchanged photo) */
  foregroundTexture: HTMLCanvasElement
  /** Expanded + inpainted BG texture */
  backgroundTexture: HTMLCanvasElement
  /** Softened / BG depth at padded depth-map resolution (not full texture res) */
  backgroundDepth: Float32Array
  depthWidth: number
  depthHeight: number
  /** Fill mask at expanded work resolution (for debug) */
  fillMask: Float32Array
  fillMaskWidth: number
  fillMaskHeight: number
  /** FG drop mask at depth resolution (holes in FG mesh) */
  foregroundDrop: Float32Array
  /** Soft subject alpha at depth resolution (FG alphaMap) */
  softAlpha: Float32Array
  padFraction: number
  /** World-width scale vs unpadded (1 + 2*padFraction roughly) */
  backgroundWorldScale: number
  maskPreview: HTMLCanvasElement
  modelId: string
  modelLabel: string
  approxMb: number
  device: string
  /** true if LaMa ran; false if heuristic-only */
  generative: boolean
  matteId: string
  matteLabel: string
  matteApproxMb: number
  /** G2 mid layer when clustering found a meaningful plane */
  midLayer: MidLayerResult | null
  higherQuality: boolean
  /** H1 person-aware path active */
  personPath: boolean
  personGate: PersonGateResult
  /** Work image forced to fit one content window (desktop H1) */
  oneTile: boolean
  /** Content edge per sequential tile (iOS micro-tiles often 256) */
  tileContent: number
  /** Tiles scheduled / run during LaMa */
  tileCount: number
  fillPath: 'h1-person' | 'g0-g2'
}

function mapInpaintProgress(p: InpaintProgress): FillProgress {
  return {
    stage:
      p.stage === 'download'
        ? 'download'
        : p.stage === 'load'
          ? 'load'
          : p.stage === 'infer'
            ? 'infer'
            : 'done',
    progress: p.progress,
    label: p.label,
  }
}

/** Shrink canvas so longest edge ≤ maxEdge (returns same canvas if already small). */
function downscaleCanvas(
  source: HTMLCanvasElement,
  maxEdge: number,
): HTMLCanvasElement {
  const long = Math.max(source.width, source.height)
  if (long <= maxEdge) return source
  const scale = maxEdge / long
  const w = Math.max(1, Math.round(source.width * scale))
  const h = Math.max(1, Math.round(source.height * scale))
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  const ctx = c.getContext('2d')
  if (!ctx) throw new Error('2D canvas unavailable for fill downscale.')
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(source, 0, 0, w, h)
  return c
}

function freeCanvas(c: HTMLCanvasElement | null | undefined): void {
  if (!c) return
  try {
    c.width = 0
    c.height = 0
  } catch {
    /* ignore */
  }
}

function expandDepthMap(
  depth: Float32Array,
  depthWidth: number,
  depthHeight: number,
  padFraction: number,
  padValue = 0.12,
): { depth: Float32Array; width: number; height: number } {
  const depthPad = Math.round(Math.min(depthWidth, depthHeight) * padFraction)
  const edw = depthWidth + depthPad * 2
  const edh = depthHeight + depthPad * 2
  const expandedDepth = new Float32Array(edw * edh)
  for (let y = 0; y < edh; y++) {
    for (let x = 0; x < edw; x++) {
      const inOrig =
        x >= depthPad &&
        x < depthPad + depthWidth &&
        y >= depthPad &&
        y < depthPad + depthHeight
      if (!inOrig) {
        expandedDepth[y * edw + x] = padValue
      } else {
        const dx = x - depthPad
        const dy = y - depthPad
        expandedDepth[y * edw + x] = depth[dy * depthWidth + dx]
      }
    }
  }
  return { depth: expandedDepth, width: edw, height: edh }
}

/**
 * Run layered occlusion fill.
 * Person gate → H1 (BiRefNet + clean hole + one-tile strong fill);
 * else G0–G2 (U²-Net-p + body invent + mid-layer).
 * Cancel via AbortSignal → throw AbortError; caller keeps MVP mesh.
 */
export async function runOcclusionFill(options: {
  textureSource: HTMLCanvasElement
  depth: Float32Array
  depthWidth: number
  depthHeight: number
  profile: DeviceProfile
  /** Prefer larger side invent (default depends on device) */
  padFraction?: number
  /** Skip LaMa and only do heuristic (F0) */
  heuristicOnly?: boolean
  /**
   * Opt-in sequential multi-tile / larger work edge on phone
   * ("Higher quality (slower)"). Desktop already multi-tiles.
   * On H1 person path, iPhone still forces one-tile.
   */
  higherQuality?: boolean
  /**
   * Person gate: auto (default), force portrait path, or off (always G0–G2).
   */
  personGateMode?: PersonGateMode
  signal?: AbortSignal
  onProgress?: (p: FillProgress) => void
}): Promise<LayeredFillResult> {
  const {
    textureSource,
    depth,
    depthWidth,
    depthHeight,
    profile,
    heuristicOnly = false,
    higherQuality = false,
    personGateMode = 'auto',
    signal,
    onProgress,
  } = options

  const personGate = evaluatePersonGate(
    depth,
    depthWidth,
    depthHeight,
    textureSource,
    personGateMode,
  )
  const personPath = personGate.isPerson

  const padFraction =
    options.padFraction ??
    (personPath
      ? profile.isIOS
        ? 0.06
        : profile.isMobile
          ? 0.1
          : 0.18
      : profile.isIOS
        ? higherQuality
          ? 0.1
          : 0.07
        : profile.isMobile
          ? 0.14
          : 0.24)

  const throwIfAborted = () => {
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
  }

  onProgress?.({
    stage: 'edges',
    progress: 3,
    label: personPath
      ? `Person path (H1) — ${personGate.reason}…`
      : 'Detecting edges / layers…',
  })
  await yieldToBrowser(profile.isIOS ? 24 : 16)
  throwIfAborted()

  // Free depth ORT/transformers weights before matte / LaMa.
  if (!heuristicOnly) {
    try {
      await disposeDepth()
    } catch {
      /* ignore */
    }
    await settleMemory(profile, profile.isIOS ? 120 : 0)
  }

  const dilate = Math.max(
    profile.isIOS ? 8 : 10,
    Math.round(
      Math.min(depthWidth, depthHeight) *
        (personPath
          ? profile.isIOS
            ? 0.055
            : 0.07
          : profile.isIOS
            ? 0.048
            : profile.isMobile
              ? 0.06
              : 0.075),
    ),
  )

  // ——— Matte: BiRefNet Lite on person path; U²-Net-p otherwise (G0) ———
  let matteId = 'depth-flood'
  let matteLabel = 'Depth flood silhouette'
  let matteApproxMb = 0
  let masks = buildOcclusionMasks(depth, depthWidth, depthHeight, {
    edgeThreshold: profile.isIOS ? 0.09 : 0.08,
    dilateRadius: dilate,
    smoothRadius: profile.isIOS ? 2 : 1,
  })

  if (!heuristicOnly) {
    const wantBiRef =
      personPath && canUseBiRefNet(profile)
    const matteKinds: MatteKind[] = wantBiRef
      ? ['birefnet-lite', 'u2netp']
      : ['u2netp']

    onProgress?.({
      stage: 'matte',
      progress: 8,
      label: wantBiRef
        ? 'Estimating person matte (BiRefNet Lite)…'
        : 'Estimating soft subject matte (U²-Net-p)…',
    })

    const matteEdge = wantBiRef
      ? 640
      : profile.isIOS
        ? 320
        : profile.isMobile
          ? 448
          : 512
    const matteSource = downscaleCanvas(textureSource, matteEdge)

    let matteOk = false
    try {
      for (const kind of matteKinds) {
        try {
          const matte = await estimateSubjectMatte(
            matteSource,
            depthWidth,
            depthHeight,
            profile,
            {
              kind,
              signal,
              onProgress: (p) => {
                onProgress?.({
                  stage: 'matte',
                  progress: 8 + Math.round(p.progress * 0.12),
                  label: p.label,
                })
              },
            },
          )
          throwIfAborted()
          masks = buildMatteOcclusionMasks(
            depth,
            depthWidth,
            depthHeight,
            matte.alpha,
            {
              dilateRadius: dilate,
              cleanHole: personPath,
            },
          )
          matteId = matte.modelId
          matteLabel = matte.label
          matteApproxMb = matte.approxMb
          matteOk = true
          break
        } catch (err) {
          if (err instanceof DOMException && err.name === 'AbortError') throw err
          console.warn(`Matte ${kind} failed; trying next…`, err)
          try {
            await disposeMatte()
          } catch {
            /* ignore */
          }
          await yieldToBrowser(profile.isIOS ? 64 : 24)
        }
      }
      if (!matteOk) {
        onProgress?.({
          stage: 'matte',
          progress: 18,
          label: 'Matte unavailable — using depth silhouette…',
        })
      }
    } finally {
      if (matteSource !== textureSource) freeCanvas(matteSource)
      try {
        await disposeMatte()
      } catch {
        /* ignore */
      }
      await settleMemory(profile, profile.isIOS ? 140 : 16)
    }
  }

  throwIfAborted()

  // Desktop H1: force one content window for strongest sequential fill.
  // iOS: never force a single full-frame 512 — stream smaller content tiles.
  const contentTile = inpaintContentTileSize(profile)
  const tileFitEdge = Math.floor(contentTile / (1 + 2 * padFraction))
  const forceOneTile = personPath && !profile.isIOS

  onProgress?.({
    stage: 'mask',
    progress: 22,
    label: personPath
      ? profile.isIOS
        ? `Preparing clean-hole fill (sequential ${contentTile}px tiles)…`
        : forceOneTile
          ? 'Preparing clean-hole fill (one-tile)…'
          : 'Preparing clean-hole fill…'
      : higherQuality
        ? 'Preparing fuller fill mask (higher quality)…'
        : 'Preparing fuller fill mask (side expand)…',
  })
  await yieldToBrowser(profile.isIOS ? 24 : 16)
  throwIfAborted()

  let workEdge: number
  if (profile.isIOS) {
    // Default stays compact; HQ raises work edge and streams more micro-tiles.
    workEdge = higherQuality
      ? Math.min(profile.fillMaxEdgeHQ ?? 560, 560)
      : Math.min(profile.fillMaxEdge, 384)
  } else if (forceOneTile) {
    workEdge = Math.min(profile.fillMaxEdge, tileFitEdge)
  } else if (higherQuality && profile.isMobile) {
    workEdge = Math.min(profile.fillMaxEdgeHQ ?? 896, profile.fillMaxEdge + 128)
  } else {
    workEdge = profile.fillMaxEdge
  }

  if (forceOneTile) {
    workEdge = Math.min(workEdge, tileFitEdge)
  }

  const workSource = downscaleCanvas(textureSource, workEdge)
  const expanded = expandForSideFill(
    workSource,
    masks.fill,
    masks.width,
    masks.height,
    padFraction,
  )
  if (workSource !== textureSource && workSource !== expanded.canvas) {
    freeCanvas(workSource)
  }

  // Desktop H1: shrink to one content window if pad pushed over.
  let work = expanded.canvas
  let workMask = expanded.mask
  let oneTile = forceOneTile

  if (forceOneTile && Math.max(work.width, work.height) > contentTile) {
    const shrink = contentTile / Math.max(work.width, work.height)
    const nw = Math.max(1, Math.round(work.width * shrink))
    const nh = Math.max(1, Math.round(work.height * shrink))
    const shrunk = document.createElement('canvas')
    shrunk.width = nw
    shrunk.height = nh
    const sctx = shrunk.getContext('2d')
    if (!sctx) throw new Error('2D canvas unavailable for one-tile shrink.')
    sctx.imageSmoothingEnabled = true
    sctx.imageSmoothingQuality = 'high'
    sctx.drawImage(work, 0, 0, nw, nh)
    workMask = resizeMaskNearest(workMask, work.width, work.height, nw, nh)
    if (work !== textureSource) freeCanvas(work)
    work = shrunk
    oneTile = true
  } else if (!profile.isIOS) {
    oneTile = Math.max(work.width, work.height) <= contentTile || forceOneTile
  } else {
    oneTile = Math.max(work.width, work.height) <= contentTile
  }

  heuristicInpaint(
    work,
    workMask,
    profile.isIOS
      ? personPath
        ? 32
        : higherQuality
          ? 36
          : 28
      : profile.isMobile
        ? 32
        : 44,
  )
  throwIfAborted()
  await yieldToBrowser(profile.isIOS ? 32 : 0)

  let bgTexture = work
  let modelId = 'heuristic-push-pull'
  let modelLabel = 'Heuristic edge fill'
  let approxMb = 0
  let device = 'cpu'
  let generative = false
  let tileCount = 0
  let tileContent = contentTile

  if (!heuristicOnly) {
    const tier: InpaintTier = personPath
      ? pickStrongestInpaintTier(profile, {
          forceOneTile: oneTile || forceOneTile,
          personPath: true,
        })
      : pickInpaintTier(profile)
    try {
      const result = await inpaintCanvas(work, workMask, profile, tier, {
        signal,
        onProgress: (p) => {
          const mapped: FillProgress = mapInpaintProgress(p)
          if (mapped.stage === 'infer') {
            mapped.progress = 40 + Math.round((p.progress / 100) * 40)
          } else if (mapped.stage === 'download' || mapped.stage === 'load') {
            mapped.progress = 24 + Math.round((p.progress / 100) * 14)
          }
          onProgress?.(mapped)
        },
      })
      bgTexture = result.canvas
      featherInpaintSeams(
        bgTexture,
        workMask,
        profile.isIOS ? 2 : profile.isMobile ? 2 : 3,
      )
      modelId = result.modelId
      modelLabel = result.label
      approxMb = result.approxMb
      device = result.device
      generative = true
      tileCount = result.tileCount
      tileContent = result.tileContent
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') throw err
      console.warn('LaMa inpaint failed; keeping heuristic fill.', err)
      onProgress?.({
        stage: 'infer',
        progress: 82,
        label: 'Local model failed — using soft fill…',
      })
      try {
        await disposeInpaint()
      } catch {
        /* ignore */
      }
      await settleMemory(profile, profile.isIOS ? 80 : 0)
      featherInpaintSeams(bgTexture, workMask, 2)
    }
  } else {
    featherInpaintSeams(bgTexture, workMask, 2)
  }

  throwIfAborted()

  // ——— G2 mid-layer (reuse LaMa session if still resident) ———
  // iOS: skip generative mid — second LaMa pass + extra canvases blow the
  // ~1.1 GB peak. Desktop keeps mid on the environment branch.
  let midLayer: MidLayerResult | null = null
  const midCluster = clusterMidLayer(
    depth,
    depthWidth,
    depthHeight,
    masks.foreground,
  )

  if (midCluster.midCoverage > 0 && !heuristicOnly && !profile.isIOS) {
    onProgress?.({
      stage: 'layers',
      progress: 84,
      label: 'Building mid-layer (furniture / second plane)…',
    })
    await yieldToBrowser(profile.isIOS ? 32 : 0)
    throwIfAborted()

    try {
      const midSource = downscaleCanvas(textureSource, workEdge)
      const midExpanded = expandForSideFill(
        midSource,
        midCluster.midFill,
        midCluster.width,
        midCluster.height,
        padFraction,
      )
      if (midSource !== textureSource && midSource !== midExpanded.canvas) {
        freeCanvas(midSource)
      }

      let midWork = midExpanded.canvas
      let midMask = midExpanded.mask
      if (forceOneTile && Math.max(midWork.width, midWork.height) > contentTile) {
        const shrink = contentTile / Math.max(midWork.width, midWork.height)
        const nw = Math.max(1, Math.round(midWork.width * shrink))
        const nh = Math.max(1, Math.round(midWork.height * shrink))
        const shrunk = document.createElement('canvas')
        shrunk.width = nw
        shrunk.height = nh
        const sctx = shrunk.getContext('2d')
        if (sctx) {
          sctx.imageSmoothingEnabled = true
          sctx.imageSmoothingQuality = 'high'
          sctx.drawImage(midWork, 0, 0, nw, nh)
          midMask = resizeMaskNearest(
            midMask,
            midWork.width,
            midWork.height,
            nw,
            nh,
          )
          if (midWork !== textureSource) freeCanvas(midWork)
          midWork = shrunk
        }
      }

      heuristicInpaint(midWork, midMask, profile.isIOS ? 20 : 28)

      let midTexture = midWork
      if (generative) {
        try {
          const midResult = await inpaintCanvas(
            midWork,
            midMask,
            profile,
            personPath
              ? pickStrongestInpaintTier(profile, {
                  forceOneTile: true,
                  personPath: true,
                })
              : pickInpaintTier(profile),
            {
              signal,
              onProgress: (p) => {
                if (p.stage === 'infer') {
                  onProgress?.({
                    stage: 'infer',
                    progress: 84 + Math.round((p.progress / 100) * 8),
                    label: `Imagining mid-layer… ${p.label.replace(/^Imagining hidden areas…\s*/, '')}`,
                  })
                }
              },
            },
          )
          midTexture = midResult.canvas
          featherInpaintSeams(midTexture, midMask, 2)
        } catch (err) {
          if (err instanceof DOMException && err.name === 'AbortError') throw err
          console.warn('Mid-layer LaMa failed; using heuristic mid.', err)
          featherInpaintSeams(midTexture, midMask, 2)
        }
      } else {
        featherInpaintSeams(midTexture, midMask, 2)
      }

      const midDepthFilled = midCluster.midDepth
      const midExpandedDepth = expandDepthMap(
        midDepthFilled,
        depthWidth,
        depthHeight,
        padFraction,
        0.28,
      )

      const midDrop = resizeMaskNearest(
        masks.foreground,
        masks.width,
        masks.height,
        depthWidth,
        depthHeight,
      )

      midLayer = {
        texture: midTexture,
        depth: midExpandedDepth.depth,
        depthWidth: midExpandedDepth.width,
        depthHeight: midExpandedDepth.height,
        drop: midDrop,
        dropWidth: depthWidth,
        dropHeight: depthHeight,
        worldScale:
          midExpanded.origWidth > 0
            ? midTexture.width / midExpanded.origWidth
            : 1 + 2 * padFraction,
        coverage: midCluster.midCoverage,
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') throw err
      console.warn('Mid-layer skipped.', err)
      midLayer = null
    }
  }

  // Dispose LaMa after last tile / mid pass — free weights before mesh build.
  try {
    await disposeInpaint()
  } catch {
    /* ignore */
  }
  await settleMemory(profile, profile.isIOS ? 120 : 0)

  throwIfAborted()
  onProgress?.({
    stage: 'layers',
    progress: 94,
    label: midLayer
      ? personPath
        ? 'Building H1 person layers…'
        : 'Building three-layer scene…'
      : personPath
        ? 'Building H1 person scene…'
        : 'Building layered scene…',
  })
  await yieldToBrowser(profile.isIOS ? 32 : 0)

  const bgDepth = inpaintDepthBackground(
    depth,
    depthWidth,
    depthHeight,
    masks.fill,
  )
  const expandedDepth = expandDepthMap(
    bgDepth,
    depthWidth,
    depthHeight,
    padFraction,
    0.12,
  )

  // Soft silhouette drop band (matte fringe + morph ring).
  const sil = masks.silhouette
  const closeR = Math.max(
    1,
    Math.round(Math.min(masks.width, masks.height) * 0.006),
  )
  const smoothSil = erodeBinary(
    dilateBinary(sil, masks.width, masks.height, closeR + 1),
    masks.width,
    masks.height,
    closeR,
  )
  const foregroundDrop = resizeMaskNearest(
    smoothSil,
    masks.width,
    masks.height,
    depthWidth,
    depthHeight,
  )
  const softAlpha = resizeMaskNearest(
    masks.softAlpha,
    masks.width,
    masks.height,
    depthWidth,
    depthHeight,
  )

  const ew = bgTexture.width
  const eh = bgTexture.height

  let maskPreview: HTMLCanvasElement
  if (profile.isIOS) {
    maskPreview = document.createElement('canvas')
    maskPreview.width = 1
    maskPreview.height = 1
  } else {
    maskPreview = maskPreviewCanvas(bgTexture, workMask, ew, eh)
  }

  const backgroundWorldScale =
    expanded.origWidth > 0 ? ew / expanded.origWidth : 1 + 2 * padFraction

  onProgress?.({
    stage: 'done',
    progress: 100,
    label: personPath
      ? midLayer
        ? 'Ready — H1 person fill + mid-layer'
        : 'Ready — H1 person occlusion fill'
      : midLayer
        ? 'Ready — fuller fill + mid-layer'
        : 'Ready — fuller occlusion fill',
  })

  return {
    foregroundTexture: textureSource,
    backgroundTexture: bgTexture,
    backgroundDepth: expandedDepth.depth,
    depthWidth: expandedDepth.width,
    depthHeight: expandedDepth.height,
    fillMask: workMask,
    fillMaskWidth: ew,
    fillMaskHeight: eh,
    foregroundDrop,
    softAlpha,
    padFraction,
    backgroundWorldScale,
    maskPreview,
    modelId,
    modelLabel,
    approxMb,
    device,
    generative,
    matteId,
    matteLabel,
    matteApproxMb,
    midLayer,
    higherQuality,
    personPath,
    personGate,
    oneTile: Boolean(oneTile || forceOneTile),
    tileContent,
    tileCount,
    fillPath: personPath ? 'h1-person' : 'g0-g2',
  }
}
