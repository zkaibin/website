import { useCallback, useEffect, useRef, useState } from 'react'
import ProcessOverlay from '../components/ProcessOverlay'
import { downloadBlob } from '../lib/capture'
import { buildSpaceSceneGlb, canvasToJpegBytes } from './spaceGlbExport'
import type { DeviceProfile } from '../lib/device'
import { releaseCanvas } from '../lib/memory'
import SpaceUpload, { type FrameBudgetPreset } from './SpaceUpload'
import SpaceViewer, {
  type NavMode,
  type SpaceSceneSource,
  type SpaceViewerHandle,
  type SpaceViewerStats,
} from './SpaceViewer'
import {
  classifyUploadBatch,
  disposeKeyframes,
  extractHeroStillKeyframe,
  extractImageKeyframes,
  extractVideoKeyframes,
  selectHeroKeyframeIndex,
  stripExtension,
  type ExtractedKeyframe,
  type IngestProgress,
  type UploadedBatchSummary,
} from './videoIngest'
import {
  type DetectedHeroCamera,
  isPlyOpenGlYUp,
  parsePlyCameraMeta,
  parsePlyVertexCount,
  recommendedNavModeForBaseline,
} from './depthViewsToGaussianPly'
import {
  generateLocalSplat,
  localSpaceModelApproxMb,
  type LocalSplatProgress,
} from './localSplat'

type SpacePhase =
  | 'landing'
  | 'extracting'
  | 'review'
  | 'reconstructing-local'
  | 'explore'
  | 'error'

interface SpaceAppProps {
  profile: DeviceProfile | null
  onSwitchToPhoto: () => void
  onOpenGlb: (file: File) => void
}

interface SpaceMeta {
  title: string
  fileName: string
  providerLabel: string
  byteLength?: number
  splatCount?: number
  frameCount?: number
  heroDims?: string
  durationSec?: number
  canDownloadOriginal: boolean
  originalBlob?: Blob
}

export default function SpaceApp({
  profile,
  onSwitchToPhoto,
  onOpenGlb,
}: SpaceAppProps) {
  const [phase, setPhase] = useState<SpacePhase>('landing')
  const [frameBudget, setFrameBudget] = useState<FrameBudgetPreset>(16)
  const [highDetail, setHighDetail] = useState(false)
  const [progress, setProgress] = useState<
    IngestProgress | LocalSplatProgress
  >({
    stage: 'inspect',
    progress: 0,
    label: 'Preparing…',
  })
  const [batchInfo, setBatchInfo] = useState<UploadedBatchSummary | null>(null)
  const [sourceBaseName, setSourceBaseName] = useState('space')
  const [clipDurationSec, setClipDurationSec] = useState<number | null>(null)
  const [keyframes, setKeyframes] = useState<ExtractedKeyframe[]>([])
  const [sceneSource, setSceneSource] = useState<SpaceSceneSource | null>(null)
  const [sceneMeta, setSceneMeta] = useState<SpaceMeta | null>(null)
  const [navMode, setNavMode] = useState<NavMode>('walk')
  const [flipUp, setFlipUp] = useState(false)
  const [autoTour, setAutoTour] = useState(false)
  const [speedScale, setSpeedScale] = useState(1)
  const [exportingSpz, setExportingSpz] = useState(false)
  const [exportingGlb, setExportingGlb] = useState(false)
  const [savingPng, setSavingPng] = useState(false)
  const [statusToast, setStatusToast] = useState<string | null>(null)
  const [reconError, setReconError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const heroHeicFileRef = useRef<File | null>(null)
  const viewerRef = useRef<SpaceViewerHandle>(null)
  const keyframesRef = useRef<ExtractedKeyframe[]>([])
  const heroStillCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const sceneSourceRef = useRef<SpaceSceneSource | null>(null)

  useEffect(() => {
    keyframesRef.current = keyframes
  }, [keyframes])

  useEffect(() => {
    sceneSourceRef.current = sceneSource
  }, [sceneSource])

  const releaseSceneSourceCanvas = useCallback((src: SpaceSceneSource | null) => {
    if (src && src.kind === 'file' && src.heroSurface) {
      releaseCanvas(src.heroSurface.textureCanvas)
    }
  }, [])

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
      disposeKeyframes(keyframesRef.current)
      releaseCanvas(heroStillCanvasRef.current)
      heroStillCanvasRef.current = null
      releaseSceneSourceCanvas(sceneSourceRef.current)
    }
  }, [releaseSceneSourceCanvas])

  useEffect(() => {
    if (!statusToast) return
    const id = window.setTimeout(() => setStatusToast(null), 4400)
    return () => window.clearTimeout(id)
  }, [statusToast])

  const clearKeyframes = useCallback(() => {
    releaseCanvas(heroStillCanvasRef.current)
    heroStillCanvasRef.current = null
    setKeyframes((prev) => {
      disposeKeyframes(prev)
      return []
    })
  }, [])

  const resetToLanding = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    clearKeyframes()
    setBatchInfo(null)
    setClipDurationSec(null)
    setSceneSource((prev) => {
      releaseSceneSourceCanvas(prev)
      return null
    })
    setSceneMeta(null)
    setAutoTour(false)
    setReconError(null)
    setError(null)
    setPhase('landing')
  }, [clearKeyframes, releaseSceneSourceCanvas])

  const openSampleSpace = useCallback(() => {
    clearKeyframes()
    setError(null)
    setFlipUp(false)
    setNavMode('walk')
    setAutoTour(false)
    setSpeedScale(1)
    setSceneSource((prev) => {
      releaseSceneSourceCanvas(prev)
      return {
        kind: 'sample',
        title: 'Courtyard Gallery (Sample 3DGS)',
      }
    })
    setSceneMeta({
      title: 'Courtyard Gallery (Sample 3DGS)',
      fileName: 'photo3d-sample-space.spz',
      providerLabel: 'On-device procedural 3DGS (Spark)',
      canDownloadOriginal: false,
    })
    setPhase('explore')
    setStatusToast(
      'Walk with WASD / thumbstick · drag to look · double-click to teleport.',
    )
  }, [clearKeyframes, releaseSceneSourceCanvas])

  const handleFiles = useCallback(
    async (files: File[]) => {
      abortRef.current?.abort()
      const ac = new AbortController()
      abortRef.current = ac

      clearKeyframes()
      setError(null)
      setReconError(null)
      setStatusToast(null)
      setPhase('extracting')
      setProgress({
        stage: 'inspect',
        progress: 2,
        label: 'Inspecting files…',
      })

      try {
        const batch = await classifyUploadBatch(files)
        if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError')
        setBatchInfo(batch)
        heroHeicFileRef.current = batch.heicFile ?? null

        if (batch.kind === 'unsupported') {
          setError(batch.notice || 'Unsupported file type.')
          setPhase('error')
          return
        }

        // Direct open for saved Blender / Photo3D .glb files
        if (batch.kind === 'glb' && batch.glbFile) {
          setPhase('landing')
          onOpenGlb(batch.glbFile)
          return
        }

        // Direct open for existing 3D Gaussian Splat files (.ply / .spz / .sog / .splat / .rad)
        if (batch.kind === 'splat' && batch.splatFile && batch.splatFormat) {
          setProgress({
            stage: 'extract',
            progress: 45,
            label: `Reading ${batch.splatFile.name}…`,
          })
          const buf = await batch.splatFile.arrayBuffer()
          if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError')
          const bytes = new Uint8Array(buf)
          const splatCount =
            batch.splatFormat === 'ply' ? parsePlyVertexCount(bytes) : undefined
          const camMeta =
            batch.splatFormat === 'ply' ? parsePlyCameraMeta(bytes) : undefined
          // Standard COLMAP / 3DGS .ply files use OpenCV (+Y down), unless the
          // PLY explicitly marks OpenGL +Y-up (such as Photo3D Space exports).
          const defaultFlip =
            batch.splatFormat === 'ply' && !isPlyOpenGlYUp(bytes)
          const initialNavMode: NavMode =
            camMeta && typeof camMeta.baselineRatio === 'number'
              ? recommendedNavModeForBaseline(camMeta.baselineRatio)
              : 'walk'
          setFlipUp(defaultFlip)
          setNavMode(initialNavMode)
          setAutoTour(false)
          setSpeedScale(1)
          setSceneSource((prev) => {
            releaseSceneSourceCanvas(prev)
            return {
              kind: 'file',
              title: batch.splatFile!.name,
              fileName: batch.splatFile!.name,
              fileBytes: bytes,
              format: batch.splatFormat!,
              defaultFlipUp: defaultFlip,
              heroFovY: camMeta?.heroFovY,
              heroPosition: camMeta?.heroPosition,
              heroLookTarget: camMeta?.heroLookTarget,
              baselineRatio: camMeta?.baselineRatio,
              heroAspect: camMeta?.heroAspect,
              crispSplats: Boolean(camMeta),
            }
          })
          setSceneMeta({
            title: batch.splatFile.name,
            fileName: batch.splatFile.name,
            providerLabel: `Local .${batch.splatFormat} file (never uploaded)`,
            byteLength: bytes.byteLength,
            splatCount,
            canDownloadOriginal: true,
            originalBlob: batch.splatFile,
          })
          setPhase('explore')
          setStatusToast(
            camMeta
              ? `Saved 3DGS space loaded (${initialNavMode === 'orbit' ? 'Orbit' : 'Walk'} mode).`
              : '3DGS space loaded locally — use Flip up if the horizon is inverted.',
          )
          return
        }

        // Video or Live Photo (.heic/.jpg + .mov) → preserve full-res Hero still & extract sharp keyframes
        if (
          (batch.kind === 'video' || batch.kind === 'live-photo') &&
          batch.videoFile
        ) {
          setSourceBaseName(
            stripExtension((batch.stillFile ?? batch.videoFile).name) || 'space',
          )

          let heroStill: {
            keyframe: ExtractedKeyframe
            heroCanvas: HTMLCanvasElement
          } | null = null
          if (batch.kind === 'live-photo' && batch.stillFile) {
            setProgress({
              stage: 'inspect',
              progress: 4,
              label: `Decoding full-res Hero photo (${batch.stillFile.name})…`,
            })
            const heroMaxEdge = Math.min(
              profile?.maxTextureEdge ?? 2048,
              profile?.isIOS ? (highDetail ? 2048 : 1536) : highDetail ? 3072 : 2048,
            )
            heroStill = await extractHeroStillKeyframe(batch.stillFile, {
              maxEdge: heroMaxEdge,
              signal: ac.signal,
            })
            if (ac.signal.aborted) {
              if (heroStill) {
                releaseCanvas(heroStill.heroCanvas)
                disposeKeyframes([heroStill.keyframe])
              }
              throw new DOMException('Aborted', 'AbortError')
            }
            if (!heroStill) {
              setBatchInfo((prev) =>
                prev
                  ? {
                      ...prev,
                      notice: `${prev.notice ?? ''} (Browser cannot decode ${batch.stillFile?.name} directly — using sharpest central .MOV frame as Hero instead.)`.trim(),
                    }
                  : prev,
              )
            }
          }

          const { keyframes: frames, durationSec } =
            await extractVideoKeyframes(batch.videoFile, {
              targetFrames: frameBudget,
              maxEdge: highDetail ? 1440 : 1280,
              jpegQuality: 0.92,
              isIOS: Boolean(profile?.isIOS),
              signal: ac.signal,
              onProgress: (p) => {
                if (!ac.signal.aborted) setProgress(p)
              },
            })
          if (ac.signal.aborted) {
            disposeKeyframes(frames)
            if (heroStill) {
              releaseCanvas(heroStill.heroCanvas)
              disposeKeyframes([heroStill.keyframe])
            }
            throw new DOMException('Aborted', 'AbortError')
          }

          if (heroStill) {
            heroStillCanvasRef.current = heroStill.heroCanvas
            const combined: ExtractedKeyframe[] = [
              { ...heroStill.keyframe, index: 0, timestampSec: durationSec * 0.5 },
              ...frames.map((f, i) => ({ ...f, index: i + 1 })),
            ]
            setClipDurationSec(durationSec)
            setKeyframes(combined)
          } else {
            setClipDurationSec(durationSec)
            setKeyframes(frames)
          }
          setPhase('review')
          return
        }

        // Multi-view photo burst (or single image / Live Photo still / HEIC)
        if (batch.kind === 'photos' && batch.photoFiles.length > 0) {
          setSourceBaseName(stripExtension(batch.photoFiles[0].name) || 'space')
          if (batch.photoFiles.length === 1) {
            setProgress({
              stage: 'inspect',
              progress: 12,
              label: `Decoding full-res Hero photo (${batch.photoFiles[0].name})…`,
            })
            const heroMaxEdge = Math.min(
              profile?.maxTextureEdge ?? 2048,
              profile?.isIOS
                ? highDetail
                  ? 2048
                  : 1536
                : highDetail
                  ? 3072
                  : 2048,
            )
            const heroStill = await extractHeroStillKeyframe(batch.photoFiles[0], {
              maxEdge: heroMaxEdge,
              signal: ac.signal,
            })
            if (ac.signal.aborted) {
              if (heroStill) {
                releaseCanvas(heroStill.heroCanvas)
                disposeKeyframes([heroStill.keyframe])
              }
              throw new DOMException('Aborted', 'AbortError')
            }
            if (heroStill) {
              heroStillCanvasRef.current = heroStill.heroCanvas
              setClipDurationSec(null)
              setKeyframes([heroStill.keyframe])
              setPhase('review')
              return
            }
          }
          const frames = await extractImageKeyframes(batch.photoFiles, {
            maxFrames: frameBudget,
            maxEdge: highDetail ? 1440 : 1280,
            jpegQuality: 0.92,
            signal: ac.signal,
            onProgress: (p) => {
              if (!ac.signal.aborted) setProgress(p)
            },
          })
          if (ac.signal.aborted) {
            disposeKeyframes(frames)
            throw new DOMException('Aborted', 'AbortError')
          }
          setClipDurationSec(null)
          setKeyframes(frames)
          setPhase('review')
        }
      } catch (err) {
        if (
          ac.signal.aborted ||
          (err instanceof DOMException && err.name === 'AbortError')
        ) {
          setPhase('landing')
          return
        }
        console.error(err)
        setError(
          err instanceof Error
            ? err.message
            : 'Could not prepare this video or Live Photo.',
        )
        setPhase('error')
      } finally {
        if (abortRef.current === ac) abortRef.current = null
      }
    },
    [clearKeyframes, frameBudget, highDetail, onOpenGlb, profile, releaseSceneSourceCanvas],
  )

  const removeKeyframe = (idx: number) => {
    setKeyframes((prev) => {
      if (prev.length <= 1) return prev
      const target = prev[idx]
      if (target) {
        URL.revokeObjectURL(target.previewUrl)
        if (target.isHero) {
          releaseCanvas(heroStillCanvasRef.current)
          heroStillCanvasRef.current = null
        }
      }
      return prev.filter((_, i) => i !== idx)
    })
  }

  const runLocalReconstruction = useCallback(async () => {
    if (keyframes.length === 0 || !profile) return
    abortRef.current?.abort()
    const ac = new AbortController()
    abortRef.current = ac

    setPhase('reconstructing-local')
    setProgress({
      stage: 'download',
      progress: 2,
      label: `Preparing Hero-anchored on-device 3D Space (~${localSpaceModelApproxMb()} MB first visit)…`,
    })
    setStatusToast(null)
    setReconError(null)

    try {
      const result = await generateLocalSplat(keyframes, profile, {
        highDetail,
        baseName: sourceBaseName,
        isVideoClip: clipDurationSec !== null,
        heroCanvas: heroStillCanvasRef.current,
        refineHeroDepth: true,
        heroHeicFile: heroHeicFileRef.current,
        signal: ac.signal,
        onProgress: (p) => {
          if (!ac.signal.aborted) setProgress(p)
        },
      })
      if (ac.signal.aborted) {
        releaseCanvas(result.heroSurface.textureCanvas)
        throw new DOMException('Aborted', 'AbortError')
      }

      setFlipUp(result.isOpenCvCoords)
      setNavMode(result.recommendedNavMode)
      setAutoTour(false)
      setSpeedScale(1)
      setSceneSource((prev) => {
        releaseSceneSourceCanvas(prev)
        return {
          kind: 'file',
          title: `${sourceBaseName} (Hero 3D Space)`,
          fileName: result.fileName,
          fileBytes: result.fileBytes,
          format: 'ply',
          defaultFlipUp: result.isOpenCvCoords,
          cameraTrajectory: result.cameraTrajectory,
          heroFovY: result.heroFovY,
          heroPosition: result.heroPosition,
          heroLookTarget: result.heroLookTarget,
          baselineRatio: result.baselineRatio,
          heroSurface: result.heroSurface,
          buildExportPly: result.buildExportPly,
        }
      })
      setSceneMeta({
        title: `${sourceBaseName} (Hero 3D Space)`,
        fileName: result.fileName,
        providerLabel: result.providerLabel,
        byteLength: result.byteLength,
        splatCount: result.splatCount,
        frameCount: result.frameCount,
        heroDims: `${result.heroWidth}×${result.heroHeight}`,
        durationSec: result.durationSec,
        canDownloadOriginal: true,
      })
      setPhase('explore')
      const modeHint =
        result.recommendedNavMode === 'orbit'
          ? 'Orbit/Parallax mode active (tap Mode: Orbit to Walk)'
          : 'Walk mode active'
      setStatusToast(
        `Hero ${result.heroWidth}×${result.heroHeight} + ${result.splatCount.toLocaleString()} disocclusion splats ready in ${result.durationSec.toFixed(1)}s · ${modeHint}.`,
      )
    } catch (err) {
      if (
        ac.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        setPhase('review')
        setStatusToast('On-device 3DGS cancelled — keyframes kept.')
        return
      }
      console.error(err)
      const msg =
        err instanceof Error
          ? err.message
          : 'On-device 3DGS reconstruction failed.'
      setPhase('review')
      setReconError(msg)
    } finally {
      if (abortRef.current === ac) abortRef.current = null
    }
  }, [
    keyframes,
    profile,
    highDetail,
    sourceBaseName,
    clipDurationSec,
    releaseSceneSourceCanvas,
  ])

  const handleViewerLoaded = useCallback((stats: SpaceViewerStats) => {
    setSceneMeta((prev) =>
      prev
        ? {
            ...prev,
            splatCount: stats.splatCount || prev.splatCount,
          }
        : prev,
    )
  }, [])

  const handleCameraDetected = useCallback((camera: DetectedHeroCamera) => {
    setNavMode(recommendedNavModeForBaseline(camera.baselineRatio))
    setStatusToast('Saved 3DGS space loaded with its original Hero viewpoint.')
  }, [])

  const handleViewerError = useCallback((message: string) => {
    setError(message)
    setPhase('error')
  }, [])

  const onSavePng = async () => {
    if (!viewerRef.current || savingPng) return
    setSavingPng(true)
    try {
      const base = stripExtension(sceneMeta?.fileName || 'space')
      await viewerRef.current.saveView(`${base}-view.png`)
    } finally {
      setSavingPng(false)
    }
  }

  const onDownloadOriginal = async () => {
    if (!sceneMeta) return
    if (sceneSource?.kind === 'file' && sceneSource.buildExportPly) {
      setStatusToast('Synthesizing full pure-2DGS .ply for export…')
      const plyBytes = sceneSource.buildExportPly()
      const blob = new Blob([plyBytes.buffer as ArrayBuffer], {
        type: 'application/octet-stream',
      })
      await downloadBlob(blob, sceneMeta.fileName)
      setStatusToast(
        `Downloaded ${sceneMeta.fileName} (${(blob.size / (1024 * 1024)).toFixed(1)} MB).`,
      )
      return
    }
    if (!sceneMeta.originalBlob) return
    await downloadBlob(sceneMeta.originalBlob, sceneMeta.fileName)
    setStatusToast(`Downloaded ${sceneMeta.fileName}.`)
  }

  const onDownloadBlenderGlb = async () => {
    if (sceneSource?.kind !== 'file' || !sceneSource.heroSurface || exportingGlb) {
      return
    }
    setExportingGlb(true)
    try {
      const hero = sceneSource.heroSurface
      const textureBytes = await canvasToJpegBytes(hero.textureCanvas, 0.92)
      const glb = buildSpaceSceneGlb(hero, {
        textureBytes,
        mimeType: 'image/jpeg',
        heroFovY: sceneSource.heroFovY,
        cameraPath: sceneSource.cameraTrajectory,
      })
      const base = stripExtension(sceneMeta?.fileName || 'space')
      await downloadBlob(
        new Blob([glb], { type: 'model/gltf-binary' }),
        `${base}-blender.glb`,
      )
      setStatusToast(
        `Blender .glb downloaded (${(glb.byteLength / (1024 * 1024)).toFixed(1)} MB) with Hero camera & path.`,
      )
    } catch (err) {
      console.error(err)
      setStatusToast(
        err instanceof Error ? err.message : 'Blender .glb export failed.',
      )
    } finally {
      setExportingGlb(false)
    }
  }

  const onDownloadSpz = async () => {
    if (!viewerRef.current || exportingSpz) return
    setExportingSpz(true)
    try {
      const blob = await viewerRef.current.exportSpzBlob()
      const base = stripExtension(sceneMeta?.fileName || 'space')
      await downloadBlob(blob, `${base}.spz`)
      setStatusToast(
        `Compressed .spz downloaded (${(blob.size / (1024 * 1024)).toFixed(2)} MB).`,
      )
    } catch (err) {
      console.error(err)
      setStatusToast(
        err instanceof Error ? err.message : 'SPZ compression failed.',
      )
    } finally {
      setExportingSpz(false)
    }
  }

  const totalKeyframesKb = Math.round(
    keyframes.reduce((acc, f) => acc + f.blob.size, 0) / 1024,
  )
  const heroReviewIdx =
    keyframes.length > 0
      ? selectHeroKeyframeIndex(keyframes, {
          isVideoClip: clipDurationSec !== null,
        })
      : -1

  return (
    <div className="space-app">
      {(phase === 'landing' || phase === 'review' || phase === 'error') && (
        <nav className="mode-switch" aria-label="Feature mode">
          <button
            type="button"
            className="mode-switch-btn"
            onClick={onSwitchToPhoto}
          >
            Photo → 3D Model
          </button>
          <button
            type="button"
            className="mode-switch-btn is-active"
            aria-current="page"
          >
            Video / Live Photo → 3D Space
            <span className="mode-badge">3DGS</span>
          </button>
        </nav>
      )}
      {phase === 'landing' && (
        <SpaceUpload
          disabled={!profile}
          frameBudget={frameBudget}
          highDetail={highDetail}
          onFrameBudgetChange={setFrameBudget}
          onHighDetailChange={setHighDetail}
          onFiles={(fs) => void handleFiles(fs)}
          onOpenSample={openSampleSpace}
        />
      )}

      {(phase === 'extracting' || phase === 'reconstructing-local') && (
        <ProcessOverlay
          label={progress.label}
          progress={progress.progress}
          title={
            phase === 'reconstructing-local'
              ? 'Building on-device 3DGS space'
              : 'Extracting sharp keyframes'
          }
          privacyNote={
            phase === 'reconstructing-local'
              ? `100% private in-browser Depth Anything 3 Small (~${localSpaceModelApproxMb()} MB first run, cached locally) in an isolated Web Worker — nothing is uploaded.`
              : 'Keyframe blur scoring and resizing run locally in your browser — nothing is uploaded.'
          }
          onCancel={() => abortRef.current?.abort()}
        />
      )}

      {phase === 'review' && (
        <section className="space-review" aria-label="Review extracted keyframes">
          <div className="space-review-panel">
            <div className="space-review-head">
              <div>
                <p className="process-brand">Photo3D Space · 3DGS</p>
                <h2>
                  {keyframes.length} keyframe
                  {keyframes.length === 1 ? '' : 's'} ready
                </h2>
                <p className="space-review-sub">
                  {clipDurationSec !== null
                    ? `Sampled sharpest frames across ${clipDurationSec.toFixed(1)}s clip`
                    : 'Prepared multi-view images'}
                  {' · '}
                  {(totalKeyframesKb / 1024).toFixed(2)} MB
                  {batchInfo?.heicInfo?.hasDepthAux
                    ? ' · Apple HEIC depth metadata detected'
                    : ''}
                </p>
              </div>
              <div className="space-review-actions">
                <button
                  type="button"
                  className="btn ghost"
                  onClick={resetToLanding}
                >
                  Choose another
                </button>
                <button
                  type="button"
                  className="btn primary"
                  disabled={!profile}
                  onClick={() => void runLocalReconstruction()}
                >
                  On-device 3DGS (private)
                </button>
              </div>
            </div>

            {batchInfo?.notice && (
              <div className="space-notice">{batchInfo.notice}</div>
            )}

            {reconError && (
              <div className="space-notice is-warn" role="alert">
                <strong>On-device 3D Space error:</strong> {reconError}{' '}
                <button
                  type="button"
                  className="space-thumb-remove"
                  onClick={() => setReconError(null)}
                  aria-label="Dismiss error"
                >
                  ×
                </button>
              </div>
            )}

            {statusToast && (
              <div className="space-notice is-warn" role="status">
                {statusToast}
              </div>
            )}

            <div className="space-thumb-grid">
              {keyframes.map((frame, i) => (
                <figure
                  key={frame.fileName}
                  className={`space-thumb ${i === heroReviewIdx ? 'is-hero' : ''}`}
                >
                  <img
                    src={frame.previewUrl}
                    alt={i === heroReviewIdx ? `Hero frame ${i + 1}` : `Keyframe ${i + 1}`}
                    loading="lazy"
                  />
                  <figcaption>
                    <span>
                      {i === heroReviewIdx && (
                        <span className="space-hero-badge">Hero</span>
                      )}
                      #{i + 1}
                      {frame.isHero
                        ? ' · Full-res still'
                        : clipDurationSec !== null
                          ? ` · ${frame.timestampSec.toFixed(1)}s`
                          : ''}
                    </span>
                    {keyframes.length > 1 && (
                      <button
                        type="button"
                        className="space-thumb-remove"
                        onClick={() => removeKeyframe(i)}
                        title="Remove this frame"
                        aria-label={`Remove frame ${i + 1}`}
                      >
                        ×
                      </button>
                    )}
                  </figcaption>
                </figure>
              ))}
            </div>

            <p className="space-review-privacy">
              <strong>On-device Hero 3D Space</strong> anchors the primary view
              with the full-resolution Hero photo + 518px Depth Anything V2 Base
              edges and fuses multi-view Depth Anything 3 Small (~
              {localSpaceModelApproxMb()} MB, cached locally) 2DGS splats for
              disoccluded background — 100% in your browser with no uploads.
            </p>
          </div>
        </section>
      )}

      {phase === 'error' && (
        <section className="error-screen">
          <div className="error-panel">
            <p className="process-brand">Photo3D Space</p>
            <h2>Couldn’t open this space</h2>
            <p>{error}</p>
            <button
              type="button"
              className="btn primary"
              onClick={resetToLanding}
            >
              Try again
            </button>
          </div>
        </section>
      )}

      {phase === 'explore' && sceneSource && (
        <section className="explore space-explore">
          <SpaceViewer
            ref={viewerRef}
            source={sceneSource}
            navMode={navMode}
            flipUp={flipUp}
            autoTour={autoTour}
            speedScale={speedScale}
            isMobile={Boolean(profile?.isMobile)}
            onLoaded={handleViewerLoaded}
            onError={handleViewerError}
            onAutoTourStop={() => setAutoTour(false)}
            onTeleportNotice={(m) => setStatusToast(m)}
            onCameraDetected={handleCameraDetected}
          />

          <header className="explore-bar">
            <div className="explore-brand">
              <span className="explore-logo">Photo3D Space</span>
              <span className="explore-hint">
                {navMode === 'walk'
                  ? 'WASD / Arrows to walk · Q/E height · drag to look · double-click to teleport'
                  : 'Drag to orbit · scroll to zoom · right-drag to pan'}
              </span>
            </div>

            <div className="explore-actions">
              <button
                type="button"
                className={`btn ghost ${navMode === 'walk' ? 'is-active' : ''}`}
                onClick={() =>
                  setNavMode((m) => (m === 'walk' ? 'orbit' : 'walk'))
                }
              >
                {navMode === 'walk' ? 'Mode: Walk' : 'Mode: Orbit'}
              </button>
              <button
                type="button"
                className={`btn ghost ${autoTour ? 'is-active' : ''}`}
                onClick={() => setAutoTour((v) => !v)}
              >
                {autoTour ? 'Stop tour' : 'Auto tour'}
              </button>
              <button
                type="button"
                className={`btn ghost ${flipUp ? 'is-active' : ''}`}
                onClick={() => setFlipUp((v) => !v)}
                title="Toggle OpenCV / OpenGL vertical orientation"
              >
                {flipUp ? 'Flip up: On' : 'Flip up'}
              </button>
              <button
                type="button"
                className="btn ghost"
                onClick={() => viewerRef.current?.resetCamera()}
              >
                Reset view
              </button>
              {sceneMeta?.canDownloadOriginal &&
                sceneMeta.fileName.toLowerCase().endsWith('.ply') && (
                  <button
                    type="button"
                    className="btn ghost"
                    onClick={() => void onDownloadOriginal()}
                  >
                    Download PLY
                  </button>
                )}
              {sceneSource?.kind === 'file' && sceneSource.heroSurface && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => void onDownloadBlenderGlb()}
                  disabled={exportingGlb}
                  title="Textured Hero mesh + camera with captured path for Blender"
                >
                  {exportingGlb ? 'Exporting…' : 'Blender .glb'}
                </button>
              )}
              <button
                type="button"
                className="btn ghost"
                onClick={() => void onDownloadSpz()}
                disabled={exportingSpz}
                title="Export compressed Niantic .spz Gaussian Splat"
              >
                {exportingSpz ? 'Compressing…' : 'Download SPZ'}
              </button>
              <button
                type="button"
                className="btn ghost"
                onClick={resetToLanding}
              >
                New space
              </button>
              <button
                type="button"
                className="btn ghost"
                onClick={onSwitchToPhoto}
              >
                Photo 3D
              </button>
              <button
                type="button"
                className="btn primary"
                onClick={() => void onSavePng()}
                disabled={savingPng}
              >
                {savingPng ? 'Saving…' : 'Save view'}
              </button>
            </div>
          </header>

          {statusToast && (
            <div className="status-toast" role="status">
              {statusToast}
            </div>
          )}

          <footer className="explore-footer space-explore-footer">
            {navMode === 'walk' && (
              <label className="space-speed-control">
                <span>Walk speed</span>
                <input
                  type="range"
                  min={0.25}
                  max={3}
                  step={0.25}
                  value={speedScale}
                  onChange={(e) => setSpeedScale(Number(e.target.value))}
                />
                <span>{speedScale.toFixed(2)}×</span>
              </label>
            )}
            {sceneMeta && (
              <p className="attribution">
                3DGS: {sceneMeta.providerLabel}
                {sceneMeta.heroDims ? ` · Hero ${sceneMeta.heroDims}` : ''}
                {sceneMeta.splatCount
                  ? ` · ${sceneMeta.splatCount.toLocaleString()} splats`
                  : ''}
                {sceneMeta.byteLength
                  ? ` · ${(sceneMeta.byteLength / (1024 * 1024)).toFixed(1)} MB`
                  : ''}
                {sceneMeta.frameCount
                  ? ` · ${sceneMeta.frameCount} views`
                  : ''}
                {' · '}Spark 2.4 WebGL2 2DGS (MIT)
              </p>
            )}
          </footer>
        </section>
      )}
    </div>
  )
}
