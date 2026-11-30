/**
 * Client-only occlusion / side-content fill pipeline (F0 → F1 → F2).
 */

import type { DeviceProfile } from './device'
import {
  buildOcclusionMasks,
  dilateBinary,
  expandForSideFill,
  heuristicInpaint,
  inpaintDepthBackground,
  maskPreviewCanvas,
  resizeMaskNearest,
} from './occlusion'
import {
  inpaintCanvas,
  pickInpaintTier,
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
  /** Softened / BG depth at original depth map resolution */
  backgroundDepth: Float32Array
  depthWidth: number
  depthHeight: number
  /** Fill mask at expanded resolution (for debug) */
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
  /** Prefer larger side invent (default 0.2) */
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
    padFraction = profile.isMobile ? 0.14 : 0.22,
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
  await new Promise((r) => setTimeout(r, 16))
  throwIfAborted()

  const dilate = Math.max(
    10,
    Math.round(Math.min(depthWidth, depthHeight) * (profile.isMobile ? 0.05 : 0.07)),
  )
  const masks = buildOcclusionMasks(depth, depthWidth, depthHeight, {
    edgeThreshold: 0.08,
    dilateRadius: dilate,
  })

  onProgress?.({
    stage: 'mask',
    progress: 12,
    label: 'Preparing fill mask (side expand)…',
  })
  await new Promise((r) => setTimeout(r, 16))
  throwIfAborted()

  const expanded = expandForSideFill(
    textureSource,
    masks.fill,
    masks.width,
    masks.height,
    padFraction,
  )

  // Seed FG regions with edge-bleed before ML so holes aren't raw subject pixels
  const seed = document.createElement('canvas')
  seed.width = expanded.canvas.width
  seed.height = expanded.canvas.height
  const sctx = seed.getContext('2d')
  if (!sctx) throw new Error('2D canvas unavailable.')
  sctx.drawImage(expanded.canvas, 0, 0)
  heuristicInpaint(seed, expanded.mask, profile.isMobile ? 28 : 40)
  throwIfAborted()

  let bgTexture = seed
  let modelId = 'heuristic-push-pull'
  let modelLabel = 'Heuristic edge fill'
  let approxMb = 0
  let device = 'cpu'
  let generative = false

  if (!heuristicOnly) {
    const tier = pickInpaintTier(profile)
    try {
      const result = await inpaintCanvas(
        seed,
        expanded.mask,
        profile,
        tier,
        {
          signal,
          onProgress: (p) => onProgress?.(mapInpaintProgress(p)),
        },
      )
      bgTexture = result.canvas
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
    }
  }

  throwIfAborted()
  onProgress?.({
    stage: 'layers',
    progress: 94,
    label: 'Building layered scene…',
  })

  const bgDepth = inpaintDepthBackground(
    depth,
    depthWidth,
    depthHeight,
    masks.fill,
  )

  // Expand depth map conceptually: BG mesh uses expanded UVs over softened depth.
  // For simplicity we keep depth at original resolution and sample it across the
  // padded UV space (edges clamp) — side pads sit at far depth.
  const padPx = expanded.offsetX
  const ew = expanded.canvas.width
  const eh = expanded.canvas.height
  const expandedDepth = new Float32Array(ew * eh)
  for (let y = 0; y < eh; y++) {
    for (let x = 0; x < ew; x++) {
      const inOrig =
        x >= padPx &&
        x < padPx + expanded.origWidth &&
        y >= padPx &&
        y < padPx + expanded.origHeight
      if (!inOrig) {
        expandedDepth[y * ew + x] = 0.12
      } else {
        const u = (x - padPx) / Math.max(1, expanded.origWidth - 1)
        const v = (y - padPx) / Math.max(1, expanded.origHeight - 1)
        const dx = Math.min(
          depthWidth - 1,
          Math.max(0, Math.round(u * (depthWidth - 1))),
        )
        const dy = Math.min(
          depthHeight - 1,
          Math.max(0, Math.round(v * (depthHeight - 1))),
        )
        expandedDepth[y * ew + x] = bgDepth[dy * depthWidth + dx]
      }
    }
  }

  // FG mesh must keep the subject at the default view. Only open a thin band
  // along depth discontinuities so orbit reveals the inpainted background —
  // never drop the whole dilated fill region (that punched holes in the subject).
  const edgeBinary = new Float32Array(masks.edge.length)
  for (let i = 0; i < masks.edge.length; i++) {
    edgeBinary[i] = masks.edge[i] > 0.2 ? 1 : 0
  }
  const edgeBand = dilateBinary(
    edgeBinary,
    masks.width,
    masks.height,
    Math.max(2, Math.round(Math.min(masks.width, masks.height) * 0.012)),
  )
  const foregroundDrop = resizeMaskNearest(
    edgeBand,
    masks.width,
    masks.height,
    depthWidth,
    depthHeight,
  )

  const maskPreview = maskPreviewCanvas(
    bgTexture,
    expanded.mask,
    ew,
    eh,
  )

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
    depthWidth: ew,
    depthHeight: eh,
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
