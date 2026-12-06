/**
 * On-device in-browser Video / Live Photo → Hero-Anchored Hybrid 3D Space pipeline.
 *
 * Strictly serialized isolated-worker execution (never >1 ML model or >1 decoded
 * secondary video frame resident simultaneously — safe within iPhone Safari's
 * ~1.0–1.2 GB tab memory ceiling):
 *
 * 1. Worker 1 (`da3Space.worker.ts`): `onnx-community/depth-anything-v3-small`
 *    (~105 MB, Apache-2.0) with `rewriteAttentionQChunks` Q-chunked attention
 *    runs multi-view pose, intrinsics, depth, and confidence at 336–448px, then
 *    terminates immediately so WebKit reclaims 100% of WASM linear memory.
 * 2. Worker 2 (`depth.worker.ts`, on by default): `depth-anything-v2-base-ONNX`
 *    (q8, ~140 MB, serialized ≤336px tiles → 518px on iOS) refines the Hero
 *    photo's silhouette depth, then terminates immediately.
 * 3. Main thread (0 ML workers resident): aligns DA2 disparity to DA3 View-0
 *    metric depth in inverse-depth space, snaps edges via 5×5 joint bilateral
 *    filtering, builds the full-res unlit Hero Depth Surface payload, and streams
 *    secondary video frames one-by-one through a Hero Z-buffer visibility &
 *    dynamic-ghost gate to emit crisp high-res 2DGS disocclusion surfels.
 *
 * 100% private — nothing leaves the browser.
 */

import { summarizeDeviceProfile, type DeviceProfile } from '../lib/device'
import { estimateDepth } from '../lib/depth'
import { releaseCanvas, settleMemory, yieldToBrowser } from '../lib/memory'
import { runIsolatedWorker } from '../lib/workerRunner'
import { sampleGridBilinear, snapToPatchMultiple } from '../lib/depthTiling'
import {
  beginRunBreadcrumb,
  finishRunBreadcrumb,
  updateStageBreadcrumb,
} from '../lib/diagnostics'
import {
  selectViewsWithHeroAndParallax,
  type ExtractedKeyframe,
} from './videoIngest'
import {
  buildAlignedSceneGeometry,
  orderSecondaryViewIndicesByYaw,
  permuteMultiViewDa3Buffers,
  recommendedNavModeForBaseline,
  shouldEnableWideCoverage,
  StreamingDisocclusionAccumulator,
} from './depthViewsToGaussianPly'
import {
  alignDa2ToDa3Depth,
  buildHeroTearMask,
  jointBilateralRefineDepth,
  snapDepthTransitionPixels,
} from './heroDepthRefine'
import { synthesizeHeroBackgroundLayer } from './heroDisocclusionFill'
import { decodeHeroAuxDisparity } from './heicDepthDecode'
import { inpaintHeroHoles } from './heroInpaint'
import { countHoles, MIGAN_APPROX_MB } from '../lib/inpaintPrep'
import type { HeroSurfacePayload } from './heroSurface'
import { computeSafeAttentionChunks } from '../lib/onnxAttentionChunker'
import type {
  Da3SpaceProgress,
  Da3SpaceWorkerRequest,
  Da3SpaceWorkerResult,
} from '../workers/da3Space.worker'

export type LocalSplatProgress = Da3SpaceProgress

export interface LocalSplatResult {
  /** Hybrid disocclusion / wide-angle 2DGS `.ply` bytes for live Spark rendering */
  fileBytes: Uint8Array
  fileName: string
  byteLength: number
  splatCount: number
  providerId: string
  providerLabel: string
  device: string
  frameCount: number
  inferenceWidth: number
  inferenceHeight: number
  heroWidth: number
  heroHeight: number
  heroDepthRefined: boolean
  attentionChunks: number
  durationSec: number
  cameraTrajectory: Array<[number, number, number]>
  heroFovY: number
  heroPosition: [number, number, number]
  heroLookTarget: [number, number, number]
  medianDepth: number
  baselineRatio: number
  /** Horizontal camera arc around the Hero look target (degrees) */
  angularSpanDeg: number
  recommendedNavMode: 'orbit' | 'walk'
  isOpenCvCoords: boolean
  /** True when Apple HEIC auxiliary depth was used instead of DA2 */
  heroAuxDepthApplied: boolean
  /** True when occluded background colours came from MI-GAN */
  neuralFillApplied: boolean
  /** True when side-angle multi-view backup surfaces were fused for orbit coverage */
  wideCoverageApplied: boolean
  /** Full-resolution Hero Depth Surface rendered alongside Spark 2DGS */
  heroSurface: HeroSurfacePayload
  /** Lazily synthesizes a standalone pure-2DGS `.ply` (Hero + disocclusion) for export */
  buildExportPly: () => Uint8Array
}

export interface LocalSplatBudget {
  maxViews: number
  width: number
  height: number
  maxSplats: number
  secondaryLongEdge: number
  heroGridLongEdge: number
  heroTextureMaxEdge: number
  attentionChunks: number
}

const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const
const IMAGENET_STD = [0.229, 0.224, 0.225] as const

/**
 * Pick safe multi-view inference dimensions (multiples of 14 for ViT patch
 * size), Q-chunked attention count, and view count so cross-frame ViT
 * attention fits comfortably inside iPhone Safari (~1 GB cap) while achieving
 * 2.25×–2.8× higher pixel resolution than unchunked attention.
 */
export function planLocalSplatBudget(params: {
  availableViews: number
  aspectRatio: number
  isIOS: boolean
  isMobile: boolean
  preferFallback: boolean
  highDetail: boolean
  /** False for multi-still photo bursts (enables wider view / splat budget) */
  isVideoClip?: boolean
}): LocalSplatBudget {
  const aspect =
    Number.isFinite(params.aspectRatio) && params.aspectRatio > 0.2
      ? Math.max(0.45, Math.min(2.2, params.aspectRatio))
      : 4 / 3

  let maxViews: number
  let maxLongEdge: number
  let maxTokens: number
  let maxSplats: number
  let secondaryLongEdge: number
  let heroGridLongEdge: number
  let heroTextureMaxEdge: number

  // Multi-photo bursts benefit from a slightly higher view / splat budget so
  // every distinct angle around a space can contribute side-view surfaces.
  const photoBurstBoost =
    params.isVideoClip === false && params.availableViews >= 4 ? 1 : 0

  if (params.isIOS) {
    maxViews = params.highDetail ? 7 + photoBurstBoost : 6 + photoBurstBoost
    maxLongEdge = params.highDetail ? 364 : 336
    maxTokens = params.highDetail ? 3_600 : 2_800
    maxSplats = params.highDetail ? 200_000 : 160_000
    secondaryLongEdge = params.highDetail ? 768 : 672
    heroGridLongEdge = params.highDetail ? 448 : 384
    heroTextureMaxEdge = params.highDetail ? 2048 : 1536
  } else if (params.isMobile) {
    maxViews = params.highDetail ? 8 + photoBurstBoost : 6 + photoBurstBoost
    maxLongEdge = params.highDetail ? 378 : 336
    maxTokens = params.highDetail ? 4_200 : 3_000
    maxSplats = params.highDetail ? 220_000 : 180_000
    secondaryLongEdge = params.highDetail ? 784 : 672
    heroGridLongEdge = params.highDetail ? 448 : 384
    heroTextureMaxEdge = params.highDetail ? 2048 : 1536
  } else {
    maxViews = params.highDetail
      ? 10 + photoBurstBoost
      : params.preferFallback
        ? 6 + photoBurstBoost
        : 8 + photoBurstBoost
    maxLongEdge = params.highDetail ? 448 : params.preferFallback ? 364 : 392
    maxTokens = params.highDetail ? 7_500 : params.preferFallback ? 3_800 : 5_000
    maxSplats = params.highDetail
      ? 320_000 + photoBurstBoost * 40_000
      : 240_000 + photoBurstBoost * 40_000
    secondaryLongEdge = params.highDetail
      ? 960 + photoBurstBoost * 64
      : 784 + photoBurstBoost * 64
    heroGridLongEdge = 518
    heroTextureMaxEdge = params.highDetail ? 3072 : 2048
  }

  const views = Math.max(1, Math.min(params.availableViews, maxViews))

  let longEdge = maxLongEdge
  let width = 336
  let height = 252

  for (let attempt = 0; attempt < 16; attempt++) {
    if (aspect >= 1) {
      width = snapToPatchMultiple(longEdge, 14)
      height = snapToPatchMultiple(longEdge / aspect, 14)
    } else {
      height = snapToPatchMultiple(longEdge, 14)
      width = snapToPatchMultiple(longEdge * aspect, 14)
    }
    width = Math.max(112, width)
    height = Math.max(112, height)
    const tokens = views * (width / 14) * (height / 14)
    if (tokens <= maxTokens || longEdge <= 140) break
    longEdge = Math.max(140, longEdge - 14)
  }

  const attentionChunks = computeSafeAttentionChunks(width, height)

  return {
    maxViews: views,
    width,
    height,
    maxSplats,
    secondaryLongEdge,
    heroGridLongEdge,
    heroTextureMaxEdge,
    attentionChunks,
  }
}

/**
 * Evenly pick `count` indices spanning `[0, total - 1]` (always including
 * first and last views when `count >= 2` to preserve full camera baseline).
 */
export function selectUniformIndices(total: number, count: number): number[] {
  if (total <= 0 || count <= 0) return []
  const n = Math.min(total, Math.floor(count))
  if (n === total) return Array.from({ length: total }, (_, i) => i)
  if (n === 1) return [Math.floor(total / 2)]

  const out: number[] = []
  for (let i = 0; i < n; i++) {
    out.push(Math.round((i * (total - 1)) / (n - 1)))
  }
  return out
}

function fitToMaxEdge(
  srcW: number,
  srcH: number,
  maxEdge: number,
): { width: number; height: number } {
  const scale = Math.min(1, maxEdge / Math.max(srcW, srcH, 1))
  return {
    width: Math.max(2, Math.round(srcW * scale)),
    height: Math.max(2, Math.round(srcH * scale)),
  }
}

/**
 * Build a dedicated full-resolution Hero photo canvas for View 0 (either cloned
 * from an already-decoded lossless Live Photo still canvas, or decoded from the
 * chosen Hero keyframe blob).
 */
async function buildOwnedHeroCanvas(
  heroFrame: ExtractedKeyframe,
  externalHeroCanvas: HTMLCanvasElement | null | undefined,
  maxEdge: number,
  signal?: AbortSignal,
): Promise<HTMLCanvasElement> {
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  const canvas = document.createElement('canvas')
  if (
    externalHeroCanvas &&
    heroFrame.isHero &&
    externalHeroCanvas.width > 0 &&
    externalHeroCanvas.height > 0
  ) {
    const { width, height } = fitToMaxEdge(
      externalHeroCanvas.width,
      externalHeroCanvas.height,
      maxEdge,
    )
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) {
      releaseCanvas(canvas)
      throw new Error('2D canvas unavailable for Hero photo.')
    }
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(externalHeroCanvas, 0, 0, width, height)
    return canvas
  }

  const bitmap = await createImageBitmap(heroFrame.blob)
  try {
    const { width, height } = fitToMaxEdge(bitmap.width, bitmap.height, maxEdge)
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) {
      releaseCanvas(canvas)
      throw new Error('2D canvas unavailable for Hero keyframe.')
    }
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(bitmap, 0, 0, width, height)
    return canvas
  } finally {
    bitmap.close()
  }
}

async function prepareMultiViewTensor(
  keyframes: readonly ExtractedKeyframe[],
  heroCanvas: HTMLCanvasElement,
  width: number,
  height: number,
  signal?: AbortSignal,
): Promise<Float32Array> {
  const numViews = keyframes.length
  const hw = width * height
  const pixelValues = new Float32Array(numViews * 3 * hw)

  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) {
    releaseCanvas(canvas)
    throw new Error('2D canvas unavailable for on-device 3DGS preprocessing.')
  }

  try {
    for (let v = 0; v < numViews; v++) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      ctx.imageSmoothingEnabled = true
      ctx.imageSmoothingQuality = 'high'
      if (v === 0) {
        ctx.drawImage(heroCanvas, 0, 0, width, height)
      } else {
        const bitmap = await createImageBitmap(keyframes[v]!.blob)
        try {
          ctx.drawImage(bitmap, 0, 0, width, height)
        } finally {
          bitmap.close()
        }
      }
      const rgba = ctx.getImageData(0, 0, width, height).data
      const tensorViewOff = v * 3 * hw

      for (let i = 0; i < hw; i++) {
        const rU8 = rgba[i * 4]!
        const gU8 = rgba[i * 4 + 1]!
        const bU8 = rgba[i * 4 + 2]!
        pixelValues[tensorViewOff + i] =
          (rU8 / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
        pixelValues[tensorViewOff + hw + i] =
          (gU8 / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1]
        pixelValues[tensorViewOff + 2 * hw + i] =
          (bU8 / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2]
      }
    }
  } finally {
    releaseCanvas(canvas)
  }

  return pixelValues
}

function extractCanvasRgbaExact(
  source: HTMLCanvasElement,
  width: number,
  height: number,
): Uint8ClampedArray {
  const c = document.createElement('canvas')
  c.width = width
  c.height = height
  try {
    const ctx = c.getContext('2d', { willReadFrequently: true })
    if (!ctx) return new Uint8ClampedArray(width * height * 4)
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(source, 0, 0, width, height)
    return ctx.getImageData(0, 0, width, height).data
  } finally {
    releaseCanvas(c)
  }
}

function extractCanvasRgba(
  source: HTMLCanvasElement,
  maxEdge: number,
): { rgba: Uint8ClampedArray; width: number; height: number } {
  const { width, height } = fitToMaxEdge(source.width, source.height, maxEdge)
  const c = document.createElement('canvas')
  c.width = width
  c.height = height
  try {
    const ctx = c.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw new Error('2D canvas unavailable for export synthesis.')
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(source, 0, 0, width, height)
    const img = ctx.getImageData(0, 0, width, height)
    return { rgba: img.data, width, height }
  } finally {
    releaseCanvas(c)
  }
}

export function localSpaceModelApproxMb(): number {
  return 105 + MIGAN_APPROX_MB
}

/**
 * Build a navigable Hero-Anchored Hybrid 3D Space 100% locally in the browser
 * from extracted video / Live Photo / photo-burst keyframes.
 */
export async function generateLocalSplat(
  keyframes: readonly ExtractedKeyframe[],
  profile: DeviceProfile,
  options?: {
    highDetail?: boolean
    baseName?: string
    /** True when extracted from a video / Live Photo MOV clip */
    isVideoClip?: boolean
    /** Optional full-resolution lossless Hero still canvas (from HEIC/JPEG + MOV pair) */
    heroCanvas?: HTMLCanvasElement | null
    /** Refine Hero silhouette depth with 518px DA2 Base q8 (default true) */
    refineHeroDepth?: boolean
    /** Source HEIC still; its Apple depth auxiliary replaces DA2 when decodable */
    heroHeicFile?: File | null
    /** Fill occluded background colours with MI-GAN when available (default true) */
    neuralInpaint?: boolean
    signal?: AbortSignal
    onProgress?: (p: LocalSplatProgress) => void
  },
): Promise<LocalSplatResult> {
  if (keyframes.length === 0) {
    throw new Error('No keyframes available to reconstruct.')
  }

  const t0 = performance.now()
  const signal = options?.signal
  const onProgress = options?.onProgress
  const refineHeroDepth = options?.refineHeroDepth !== false
  const isVideoClip = Boolean(options?.isVideoClip)

  const first = keyframes[0]!
  const aspectRatio =
    first.width > 0 && first.height > 0 ? first.width / first.height : 4 / 3

  const budget = planLocalSplatBudget({
    availableViews: keyframes.length,
    aspectRatio,
    isIOS: profile.isIOS,
    isMobile: profile.isMobile,
    preferFallback: profile.preferFallback,
    highDetail: Boolean(options?.highDetail),
    isVideoClip,
  })

  const chosenIndices = selectViewsWithHeroAndParallax(
    keyframes,
    budget.maxViews,
    { isVideoClip },
  )
  let selectedFrames = chosenIndices.map((idx) => keyframes[idx]!)
  const heroFrame = selectedFrames[0]!
  const isPhotoBurst = !isVideoClip && selectedFrames.length >= 4

  beginRunBreadcrumb({
    kind: 'space',
    stage: 'da3-space:preprocess',
    detail: `${selectedFrames.length} views @ ${budget.width}×${budget.height} (Q-chunks=${budget.attentionChunks})`,
    deviceSummary: summarizeDeviceProfile(profile),
    ep: profile.forceWasmML ? 'wasm' : 'webgpu|wasm',
  })

  let ownedHeroCanvas: HTMLCanvasElement | null = null

  try {
    onProgress?.({
      stage: 'download',
      progress: 2,
      label: `Preparing Hero photo & ${selectedFrames.length} views (${budget.width}×${budget.height})…`,
    })

    const maxHeroEdge = Math.min(
      profile.maxTextureEdge,
      budget.heroTextureMaxEdge,
    )
    ownedHeroCanvas = await buildOwnedHeroCanvas(
      heroFrame,
      options?.heroCanvas,
      maxHeroEdge,
      signal,
    )
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

    const pixelValues = await prepareMultiViewTensor(
      selectedFrames,
      ownedHeroCanvas,
      budget.width,
      budget.height,
      signal,
    )
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

    // ——— Stage 1: Ephemeral isolated DA3 Small worker (Q-chunked attention) ———
    const workerReq: Da3SpaceWorkerRequest = {
      pixelValues,
      numViews: selectedFrames.length,
      height: budget.height,
      width: budget.width,
      attentionChunks: budget.attentionChunks,
      profile,
    }

    const inference = await runIsolatedWorker<
      Da3SpaceWorkerRequest,
      Da3SpaceProgress,
      Da3SpaceWorkerResult
    >({
      workerKind: 'da3-space',
      createWorker: () =>
        new Worker(new URL('../workers/da3Space.worker.ts', import.meta.url), {
          type: 'module',
        }),
      request: workerReq,
      transfer: [pixelValues.buffer],
      signal,
      onProgress: (p) => {
        // Map DA3 worker progress [0..100] into overall [4..58]
        const mapped = Math.min(58, Math.max(4, Math.round(4 + p.progress * 0.54)))
        onProgress?.({ ...p, progress: mapped })
      },
    })

    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

    // Wait for WebKit to unmap 100% of DA3 worker WASM heap before Worker 2 / synthesis
    await settleMemory(profile.isIOS || profile.isMobile, profile.isIOS ? 120 : 16)

    // ——— Pose-aware secondary reordering (photo bursts have arbitrary file order) ———
    // Walk secondary views around the scene by yaw so fusion + auto-tour fill a
    // continuous orbit instead of jumping between unordered stills.
    let da3Depths = inference.depths
    let da3Confs = inference.confidences
    let da3Extrinsics = inference.extrinsics
    let da3Intrinsics = inference.intrinsics
    if (selectedFrames.length > 2) {
      const prelimGeo = buildAlignedSceneGeometry({
        numViews: selectedFrames.length,
        da3Width: budget.width,
        da3Height: budget.height,
        depths: da3Depths,
        confidences: da3Confs,
        extrinsics: da3Extrinsics,
        intrinsics: da3Intrinsics,
        confDropPercentile: 0.12,
      })
      const yawOrder = orderSecondaryViewIndicesByYaw(
        prelimGeo.cameraTrajectory,
        prelimGeo.heroLookTarget,
      )
      if (!yawOrder.every((v, i) => v === i)) {
        const permuted = permuteMultiViewDa3Buffers({
          order: yawOrder,
          pixelsPerView: budget.width * budget.height,
          depths: da3Depths,
          confidences: da3Confs,
          extrinsics: da3Extrinsics,
          intrinsics: da3Intrinsics,
        })
        da3Depths = permuted.depths
        da3Confs = permuted.confidences
        da3Extrinsics = permuted.extrinsics
        da3Intrinsics = permuted.intrinsics
        selectedFrames = yawOrder.map((i) => selectedFrames[i]!)
      }
    }

    // ——— Stage 2: Ephemeral isolated DA2 Base q8 518px Hero depth refinement ———
    const da3PixelsPerView = budget.width * budget.height
    const da3HeroDepth = da3Depths.subarray(0, da3PixelsPerView)
    const da3HeroConf = da3Confs.subarray(0, da3PixelsPerView)

    let refinedDepth: Float32Array
    let refinedWidth: number
    let refinedHeight: number
    let heroDepthRefined = false
    let heroAuxApplied = false
    let neuralFillApplied = false

    if (refineHeroDepth) {
      updateStageBreadcrumb(
        'da3-space:hero-depth',
        'Refining Hero silhouette depth (DA2 Base 518px)',
        { ep: profile.forceWasmML ? 'wasm' : 'webgpu|wasm' },
      )
      onProgress?.({
        stage: 'hero-depth',
        progress: 60,
        label: 'Refining Hero photo depth edges (518px on-device)…',
      })

      try {
        const heroDepthProfile: DeviceProfile =
          !profile.isMobile && profile.inferenceLongEdge < 518
            ? { ...profile, inferenceLongEdge: 518, depthTileEdge: 518 }
            : profile
        const auxTarget = fitToMaxEdge(
          ownedHeroCanvas.width,
          ownedHeroCanvas.height,
          heroDepthProfile.inferenceLongEdge,
        )
        const heicAux = options?.heroHeicFile
          ? await decodeHeroAuxDisparity(
              options.heroHeicFile,
              auxTarget.width,
              auxTarget.height,
            )
          : null
        heroAuxApplied = Boolean(heicAux)
        const da2Res: { depth: Float32Array; width: number; height: number } = heicAux
          ? { depth: heicAux.disparity, width: heicAux.width, height: heicAux.height }
          : await estimateDepth(
          ownedHeroCanvas,
          heroDepthProfile,
          'quality',
          (dp) => {
            if (signal?.aborted) return
            const pct = 60 + Math.round((dp.progress / 100) * 20)
            onProgress?.({
              stage: 'hero-depth',
              progress: Math.min(80, pct),
              label:
                dp.stage === 'download'
                  ? `Loading Hero depth refiner… ${dp.label}`
                  : `Refining Hero depth (518px)… ${dp.label}`,
            })
          },
          signal,
        )
        if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

        updateStageBreadcrumb(
          'da3-space:hero-align',
          `Aligning ${da2Res.width}×${da2Res.height} DA2 depth to DA3 metric frame`,
        )
        const aligned = alignDa2ToDa3Depth({
          da2Disparity: da2Res.depth,
          da2Width: da2Res.width,
          da2Height: da2Res.height,
          da3Depth: da3HeroDepth,
          da3Confidence: da3HeroConf,
          da3Width: budget.width,
          da3Height: budget.height,
          residualWeight: selectedFrames.length === 1 ? 0.3 : 0.6,
        })
        refinedDepth = aligned.depth
        refinedWidth = aligned.width
        refinedHeight = aligned.height
        heroDepthRefined = aligned.usedDa2
      } catch (err) {
        if (
          signal?.aborted ||
          (err instanceof DOMException && err.name === 'AbortError')
        ) {
          throw err
        }
        // Graceful fallback: upsample DA3 View-0 depth cleanly if DA2 couldn't run
        console.warn('Hero DA2 depth refinement fallback to DA3 View-0:', err)
        const up = fitToMaxEdge(budget.width * 2, budget.height * 2, 512)
        refinedWidth = up.width
        refinedHeight = up.height
        refinedDepth = new Float32Array(refinedWidth * refinedHeight)
        for (let y = 0; y < refinedHeight; y++) {
          const v = refinedHeight <= 1 ? 0.5 : y / (refinedHeight - 1)
          for (let x = 0; x < refinedWidth; x++) {
            const u = refinedWidth <= 1 ? 0.5 : x / (refinedWidth - 1)
            refinedDepth[y * refinedWidth + x] = sampleGridBilinear(
              da3HeroDepth,
              budget.width,
              budget.height,
              u,
              v,
            )
          }
        }
      }
    } else {
      const up = fitToMaxEdge(budget.width * 2, budget.height * 2, 512)
      refinedWidth = up.width
      refinedHeight = up.height
      refinedDepth = new Float32Array(refinedWidth * refinedHeight)
      for (let y = 0; y < refinedHeight; y++) {
        const v = refinedHeight <= 1 ? 0.5 : y / (refinedHeight - 1)
        for (let x = 0; x < refinedWidth; x++) {
          const u = refinedWidth <= 1 ? 0.5 : x / (refinedWidth - 1)
          refinedDepth[y * refinedWidth + x] = sampleGridBilinear(
            da3HeroDepth,
            budget.width,
            budget.height,
            u,
            v,
          )
        }
      }
    }

    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

    // ——— Stage 3: RGB trilateral edge snap + silhouette cliff sharpening ———
    updateStageBreadcrumb(
      'da3-space:bilateral',
      `Edge-snapping Hero depth (${refinedWidth}×${refinedHeight})`,
    )
    onProgress?.({
      stage: 'synthesize',
      progress: 82,
      label: 'Snapping depth boundaries cleanly to Hero photo edges…',
    })

    const HERO_TEAR_RATIO = 1.1
    const guideRgba = extractCanvasRgbaExact(
      ownedHeroCanvas,
      refinedWidth,
      refinedHeight,
    )
    refinedDepth = jointBilateralRefineDepth({
      depth: refinedDepth,
      width: refinedWidth,
      height: refinedHeight,
      guideRgba,
      sigmaSpatial: 1.5,
      sigmaRange: 0.08,
      sigmaRelInvDepth: 0.14,
    })
    refinedDepth = snapDepthTransitionPixels({
      depth: refinedDepth,
      guideRgba,
      width: refinedWidth,
      height: refinedHeight,
      minJumpRatio: 1.18,
      passes: 3,
    })
    const heroTearMask = buildHeroTearMask(
      refinedDepth,
      refinedWidth,
      refinedHeight,
      HERO_TEAR_RATIO,
    )

    // ——— Stage 4: Stream high-res secondary frames through Hero visibility gate ———
    updateStageBreadcrumb(
      'da3-space:synthesize',
      `Streaming ${Math.max(0, selectedFrames.length - 1)} secondary frames through Hero Z-buffer gate`,
      { ep: inference.device },
    )
    onProgress?.({
      stage: 'synthesize',
      progress: 86,
      label: 'Building full-res Hero surface & disocclusion 2DGS splats…',
    })

    const sceneGeo = buildAlignedSceneGeometry({
      numViews: selectedFrames.length,
      da3Width: budget.width,
      da3Height: budget.height,
      depths: da3Depths,
      confidences: da3Confs,
      extrinsics: da3Extrinsics,
      intrinsics: da3Intrinsics,
      heroDepth: refinedDepth,
      heroDepthWidth: refinedWidth,
      heroDepthHeight: refinedHeight,
      confDropPercentile: 0.12,
    })

    const wideCoverageMode = shouldEnableWideCoverage({
      baselineRatio: sceneGeo.baselineRatio,
      angularSpanDeg: sceneGeo.angularSpanDeg,
      numViews: selectedFrames.length,
      isPhotoBurst,
    })

    const accumulator = new StreamingDisocclusionAccumulator({
      geometry: sceneGeo,
      heroDepth: refinedDepth,
      heroTearMask,
      heroWidth: refinedWidth,
      heroHeight: refinedHeight,
      maxSplats: budget.maxSplats,
      use2DGS: true,
      heroRgba: guideRgba,
      wideCoverageMode,
      rejectColorInconsistentGhosts: wideCoverageMode || isPhotoBurst,
    })

    const maxSharp = Math.max(
      1e-3,
      ...selectedFrames.map((f) => f.sharpness || 1),
    )

    if (selectedFrames.length > 1) {
      const streamCanvas = document.createElement('canvas')
      try {
        for (let v = 1; v < selectedFrames.length; v++) {
          if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
          const frame = selectedFrames[v]!
          const bitmap = await createImageBitmap(frame.blob)
          let frameRgba: Uint8ClampedArray
          let frameW: number
          let frameH: number
          try {
            const fit = fitToMaxEdge(
              bitmap.width,
              bitmap.height,
              budget.secondaryLongEdge,
            )
            frameW = fit.width
            frameH = fit.height
            if (streamCanvas.width !== frameW || streamCanvas.height !== frameH) {
              streamCanvas.width = frameW
              streamCanvas.height = frameH
            }
            const sCtx = streamCanvas.getContext('2d', {
              willReadFrequently: true,
            })
            if (!sCtx) throw new Error('2D canvas unavailable for secondary view.')
            sCtx.imageSmoothingEnabled = true
            sCtx.imageSmoothingQuality = 'high'
            sCtx.drawImage(bitmap, 0, 0, frameW, frameH)
            frameRgba = sCtx.getImageData(0, 0, frameW, frameH).data
          } finally {
            bitmap.close()
          }

          const dOff = v * da3PixelsPerView
          const sharpnessWeight = 0.5 + 1.5 * ((frame.sharpness || 1) / maxSharp)

          accumulator.ingestSecondaryFrame({
            viewIndex: v,
            frameRgba,
            frameWidth: frameW,
            frameHeight: frameH,
            da3Depth: da3Depths.subarray(dOff, dOff + da3PixelsPerView),
            da3Conf: da3Confs.subarray(dOff, dOff + da3PixelsPerView),
            da3Width: budget.width,
            da3Height: budget.height,
            sharpnessWeight,
          })

          const pct =
            86 + Math.round((v / Math.max(1, selectedFrames.length - 1)) * 10)
          onProgress?.({
            stage: 'synthesize',
            progress: Math.min(96, pct),
            label: `Fusing disocclusion view ${v}/${selectedFrames.length - 1}…`,
          })
          if (profile.isIOS || profile.isMobile) {
            await yieldToBrowser(8)
          }
        }
      } finally {
        releaseCanvas(streamCanvas)
      }
    }

    // ——— Stage 5: Synthesize clean background disocclusion surfels behind Hero cliffs ———
    onProgress?.({
      stage: 'synthesize',
      progress: 96,
      label: 'Synthesizing clean background fill behind foreground silhouettes…',
    })
    const bgInput = {
      heroDepth: refinedDepth,
      heroRgba: guideRgba,
      width: refinedWidth,
      height: refinedHeight,
      heroIntrinsicsNorm: sceneGeo.heroIntrinsicsNorm,
      tearRatio: HERO_TEAR_RATIO,
      maxFillRadius: profile.isIOS ? 50 : 64,
    }
    const proceduralLayer = synthesizeHeroBackgroundLayer(bgInput)
    let neuralFill: Uint8Array | undefined
    if (options?.neuralInpaint !== false && proceduralLayer.count > 0) {
      const holeMask = new Uint8Array(refinedWidth * refinedHeight)
      for (let i = 0; i < holeMask.length; i++) {
        if (proceduralLayer.mask[i] === 2) holeMask[i] = 1
      }
      if (countHoles(holeMask) > 0) {
        try {
          neuralFill =
            (await inpaintHeroHoles({
              rgba: guideRgba,
              width: refinedWidth,
              height: refinedHeight,
              holeMask,
              signal,
              onProgress: (p) => {
                if (signal?.aborted) return
                onProgress?.({
                  stage: 'synthesize',
                  progress: 96,
                  label: `Neural fill behind subject (MI-GAN)… ${p.label}`,
                })
              },
            })) ?? undefined
        } catch (err) {
          if (
            signal?.aborted ||
            (err instanceof DOMException && err.name === 'AbortError')
          ) {
            throw err
          }
          console.warn('MI-GAN fill unavailable; using procedural background fill.', err)
          neuralFill = undefined
        }
      }
    }
    neuralFillApplied = Boolean(neuralFill)
    const bgLayer = neuralFill
      ? synthesizeHeroBackgroundLayer({ ...bgInput, neuralFill })
      : proceduralLayer
    accumulator.ingestSynthesizedBackgroundSurfels(bgLayer)

    const hybrid = accumulator.finalizeHybridPly()
    const recommendedNavMode = recommendedNavModeForBaseline(
      sceneGeo.baselineRatio,
      sceneGeo.angularSpanDeg,
    )

    const heroCanvasForSurface = ownedHeroCanvas
    const heroSurface: HeroSurfacePayload = {
      depth: refinedDepth,
      depthWidth: refinedWidth,
      depthHeight: refinedHeight,
      textureCanvas: heroCanvasForSurface,
      intrinsicsNorm: sceneGeo.heroIntrinsicsNorm,
      medOffset: sceneGeo.medOffset,
      heroCamPos: sceneGeo.heroPosition,
      medianDepth: sceneGeo.medianDepth,
      gridLongEdge: budget.heroGridLongEdge,
      tearRatio: HERO_TEAR_RATIO,
      allowGrazingDiscard:
        wideCoverageMode || accumulator.stats.wideAngleBackup > 500,
    }

    const exportMaxEdge = profile.isIOS ? 640 : 1024
    const exportMaxSplats = profile.isIOS ? 320_000 : 1_200_000
    const buildExportPly = () => {
      const { rgba, width, height } = extractCanvasRgba(
        heroCanvasForSurface,
        exportMaxEdge,
      )
      return accumulator.buildPure2DgsExportPly({
        heroRgba: rgba,
        heroRgbWidth: width,
        heroRgbHeight: height,
        maxExportSplats: exportMaxSplats,
      }).plyBytes
    }

    const safeBase =
      (options?.baseName || 'space')
        .replace(/[^a-zA-Z0-9_-]+/g, '-')
        .slice(0, 48) || 'space'
    const fileName = `${safeBase}-local-3dgs.ply`
    const durationSec = (performance.now() - t0) / 1000

    finishRunBreadcrumb(
      'completed',
      `Hero ${heroCanvasForSurface.width}×${heroCanvasForSurface.height} + ${hybrid.splatCount.toLocaleString()} 2DGS (${durationSec.toFixed(1)}s, ${inference.device})`,
    )
    onProgress?.({
      stage: 'done',
      progress: 100,
      label: `Hero 3D space ready (${heroCanvasForSurface.width}×${heroCanvasForSurface.height} photo + ${hybrid.splatCount.toLocaleString()} splats in ${durationSec.toFixed(1)}s).`,
    })

    // Ownership of ownedHeroCanvas passes to caller inside heroSurface
    ownedHeroCanvas = null

    return {
      fileBytes: hybrid.plyBytes,
      fileName,
      byteLength: hybrid.plyBytes.byteLength,
      splatCount: hybrid.splatCount,
      providerId: inference.modelId,
      providerLabel: `Hybrid Hero + DA3 Small${
        heroAuxApplied
          ? ' & Apple HEIC depth'
          : heroDepthRefined
            ? ' & DA2 Base'
            : ''
      }${neuralFillApplied ? ' + MI-GAN fill' : ''}${
        wideCoverageMode ? ' + wide-orbit coverage' : ''
      } (${inference.device})`,
      heroAuxDepthApplied: heroAuxApplied,
      neuralFillApplied,
      wideCoverageApplied: wideCoverageMode,
      device: inference.device,
      frameCount: selectedFrames.length,
      inferenceWidth: budget.width,
      inferenceHeight: budget.height,
      heroWidth: heroCanvasForSurface.width,
      heroHeight: heroCanvasForSurface.height,
      heroDepthRefined,
      attentionChunks: inference.attentionChunks,
      durationSec,
      cameraTrajectory: sceneGeo.cameraTrajectory,
      heroFovY: sceneGeo.heroFovY,
      heroPosition: sceneGeo.heroPosition,
      heroLookTarget: sceneGeo.heroLookTarget,
      medianDepth: sceneGeo.medianDepth,
      baselineRatio: sceneGeo.baselineRatio,
      angularSpanDeg: sceneGeo.angularSpanDeg,
      recommendedNavMode,
      isOpenCvCoords: false,
      heroSurface,
      buildExportPly,
    }
  } catch (err) {
    releaseCanvas(ownedHeroCanvas)
    if (
      signal?.aborted ||
      (err instanceof DOMException && err.name === 'AbortError')
    ) {
      finishRunBreadcrumb('cancelled', 'On-device 3DGS cancelled')
      throw err
    }
    finishRunBreadcrumb(
      'error',
      err instanceof Error ? err.message : 'On-device 3DGS failed',
    )
    throw err
  }
}
