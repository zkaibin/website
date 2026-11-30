/**
 * Client-only occlusion / side-content fill pipeline (F0 → F1 → F2).
 * iOS/Safari: downscale work canvas, reuse buffers, drop depth model before LaMa.
 */

import type { DeviceProfile } from './device'
import { disposeDepth } from './depth'
import {
  buildOcclusionMasks,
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
  pickInpaintTier,
  yieldToBrowser,
  type InpaintProgress,
} from './inpaint'

export interface FillProgress {
  stage:
    | 'edges'
    | 'mask'
    | 'download'
    | 'load'
    | 'infer'
    | 'layers'
    | 'done'
  progress: number
  label: string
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

/**
 * Run layered occlusion fill. Cancel via AbortSignal → throw AbortError;
 * caller keeps MVP mesh.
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
  signal?: AbortSignal
  onProgress?: (p: FillProgress) => void
}): Promise<LayeredFillResult> {
  const {
    textureSource,
    depth,
    depthWidth,
    depthHeight,
    profile,
    // Slightly tighter pad on iOS keeps a single 512 tile while allowing a
    // higher work resolution (see device.fillMaxEdge).
    padFraction = profile.isIOS
      ? 0.07
      : profile.isMobile
        ? 0.12
        : 0.22,
    heuristicOnly = false,
    signal,
    onProgress,
  } = options

  const throwIfAborted = () => {
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
  }

  onProgress?.({
    stage: 'edges',
    progress: 4,
    label: 'Detecting edges / layers…',
  })
  await yieldToBrowser(profile.isIOS ? 24 : 16)
  throwIfAborted()

  // Free depth ORT/transformers weights before allocating LaMa — biggest win on iPhone.
  if (!heuristicOnly) {
    try {
      await disposeDepth()
    } catch {
      /* ignore */
    }
    await yieldToBrowser(profile.isIOS ? 48 : 0)
  }

  const dilate = Math.max(
    profile.isIOS ? 8 : 10,
    Math.round(
      Math.min(depthWidth, depthHeight) *
        (profile.isIOS ? 0.042 : profile.isMobile ? 0.055 : 0.07),
    ),
  )
  // Smooth depth before edges: kills panel/window noise that punched
  // sawtooth holes through the car body on iPhone small-depth runs.
  const masks = buildOcclusionMasks(depth, depthWidth, depthHeight, {
    edgeThreshold: profile.isIOS ? 0.09 : 0.08,
    dilateRadius: dilate,
    smoothRadius: profile.isIOS ? 2 : 1,
  })

  onProgress?.({
    stage: 'mask',
    progress: 12,
    label: 'Preparing fill mask (side expand)…',
  })
  await yieldToBrowser(profile.isIOS ? 24 : 16)
  throwIfAborted()

  // Cap work edge so expanded canvas (with pad) prefers a single 512 LaMa tile on iOS.
  const tileFitEdge = Math.floor(512 / (1 + 2 * padFraction))
  const workEdge = profile.isIOS
    ? Math.min(profile.fillMaxEdge, tileFitEdge)
    : profile.fillMaxEdge
  const workSource = downscaleCanvas(textureSource, workEdge)
  const expanded = expandForSideFill(
    workSource,
    masks.fill,
    masks.width,
    masks.height,
    padFraction,
  )
  // Drop the intermediate downscale if it isn't the original texture.
  if (workSource !== textureSource && workSource !== expanded.canvas) {
    freeCanvas(workSource)
  }

  // Seed FG regions in place on expanded canvas (no second full-res clone).
  // Extra heuristic passes on iOS improve the LaMa seed at low res (CPU-cheap).
  const work = expanded.canvas
  heuristicInpaint(
    work,
    expanded.mask,
    profile.isIOS ? 28 : profile.isMobile ? 28 : 40,
  )
  throwIfAborted()
  await yieldToBrowser(profile.isIOS ? 32 : 0)

  let bgTexture = work
  let modelId = 'heuristic-push-pull'
  let modelLabel = 'Heuristic edge fill'
  let approxMb = 0
  let device = 'cpu'
  let generative = false

  if (!heuristicOnly) {
    const tier = pickInpaintTier(profile)
    try {
      const result = await inpaintCanvas(
        work,
        expanded.mask,
        profile,
        tier,
        {
          signal,
          onProgress: (p) => onProgress?.(mapInpaintProgress(p)),
        },
      )
      bgTexture = result.canvas
      // Soften hard mask edges — int4 @ ~450px otherwise looks blocky at seams.
      featherInpaintSeams(
        bgTexture,
        expanded.mask,
        profile.isIOS ? 2 : profile.isMobile ? 2 : 3,
      )
      modelId = result.modelId
      modelLabel = result.label
      approxMb = result.approxMb
      device = result.device
      generative = true
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') throw err
      console.warn('LaMa inpaint failed; keeping heuristic fill.', err)
      onProgress?.({
        stage: 'infer',
        progress: 88,
        label: 'Local model failed — using soft fill…',
      })
      try {
        await disposeInpaint()
      } catch {
        /* ignore */
      }
      featherInpaintSeams(bgTexture, expanded.mask, 2)
    }
  } else {
    featherInpaintSeams(bgTexture, expanded.mask, 2)
  }

  throwIfAborted()
  onProgress?.({
    stage: 'layers',
    progress: 94,
    label: 'Building layered scene…',
  })
  await yieldToBrowser(profile.isIOS ? 32 : 0)

  const bgDepth = inpaintDepthBackground(
    depth,
    depthWidth,
    depthHeight,
    masks.fill,
  )

  // Expand depth at depth-map resolution (not texture pixels) — same pad
  // fraction as the BG texture so UVs stay aligned without a multi-MB buffer.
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
        expandedDepth[y * edw + x] = 0.12
      } else {
        const dx = x - depthPad
        const dy = y - depthPad
        expandedDepth[y * edw + x] = bgDepth[dy * depthWidth + dx]
      }
    }
  }

  // FG mesh keeps the subject solid. Drop only a smooth silhouette band
  // (not every internal depth edge — those caused vertical seams on the car).
  const sil = masks.silhouette
  // Morph-close the band so coarse meshes tear as smooth curves, not sawteeth.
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

  const ew = bgTexture.width
  const eh = bgTexture.height

  // Skip full-res mask preview on iOS — another full canvas + ImageData spike.
  let maskPreview: HTMLCanvasElement
  if (profile.isIOS) {
    maskPreview = document.createElement('canvas')
    maskPreview.width = 1
    maskPreview.height = 1
  } else {
    maskPreview = maskPreviewCanvas(
      bgTexture,
      expanded.mask,
      ew,
      eh,
    )
  }

  const backgroundWorldScale =
    expanded.origWidth > 0 ? ew / expanded.origWidth : 1 + 2 * padFraction

  onProgress?.({
    stage: 'done',
    progress: 100,
    label: 'Ready — enhanced',
  })

  return {
    foregroundTexture: textureSource,
    backgroundTexture: bgTexture,
    backgroundDepth: expandedDepth,
    depthWidth: edw,
    depthHeight: edh,
    fillMask: expanded.mask,
    fillMaskWidth: ew,
    fillMaskHeight: eh,
    foregroundDrop,
    padFraction,
    backgroundWorldScale,
    maskPreview,
    modelId,
    modelLabel,
    approxMb,
    device,
    generative,
  }
}
