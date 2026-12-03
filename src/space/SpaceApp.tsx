import { useCallback, useEffect, useRef, useState } from 'react'
import ProcessOverlay from '../components/ProcessOverlay'
import { downloadBlob } from '../lib/capture'
import type { DeviceProfile } from '../lib/device'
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
  extractImageKeyframes,
  extractVideoKeyframes,
  stripExtension,
  type ExtractedKeyframe,
  type IngestProgress,
  type UploadedBatchSummary,
} from './videoIngest'
import {
  generateCloudSplat,
  isPlyOpenGlYUp,
  parsePlyVertexCount,
  type CloudSplatProgress,
} from './cloudSplat'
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
  | 'reconstructing-cloud'
  | 'explore'
  | 'error'

interface SpaceAppProps {
  profile: DeviceProfile | null
  onSwitchToPhoto: () => void
}

interface SpaceMeta {
  title: string
  fileName: string
  providerLabel: string
  byteLength?: number
  splatCount?: number
  frameCount?: number
  durationSec?: number
  canDownloadOriginal: boolean
  originalBlob?: Blob
}

export default function SpaceApp({ profile, onSwitchToPhoto }: SpaceAppProps) {
  const [phase, setPhase] = useState<SpacePhase>('landing')
  const [frameBudget, setFrameBudget] = useState<FrameBudgetPreset>(16)
  const [highDetail, setHighDetail] = useState(false)
  const [progress, setProgress] = useState<
    IngestProgress | LocalSplatProgress | CloudSplatProgress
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
  const [savingPng, setSavingPng] = useState(false)
  const [statusToast, setStatusToast] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const viewerRef = useRef<SpaceViewerHandle>(null)
  const keyframesRef = useRef<ExtractedKeyframe[]>([])

  useEffect(() => {
    keyframesRef.current = keyframes
  }, [keyframes])

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
      disposeKeyframes(keyframesRef.current)
    }
  }, [])

  useEffect(() => {
    if (!statusToast) return
    const id = window.setTimeout(() => setStatusToast(null), 4400)
    return () => window.clearTimeout(id)
  }, [statusToast])

  const clearKeyframes = useCallback(() => {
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
    setSceneSource(null)
    setSceneMeta(null)
    setAutoTour(false)
    setError(null)
    setPhase('landing')
  }, [clearKeyframes])

  const openSampleSpace = useCallback(() => {
    clearKeyframes()
    setError(null)
    setFlipUp(false)
    setNavMode('walk')
    setAutoTour(false)
    setSpeedScale(1)
    setSceneSource({
      kind: 'sample',
      title: 'Courtyard Gallery (Sample 3DGS)',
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
  }, [clearKeyframes])

  const handleFiles = useCallback(
    async (files: File[]) => {
      abortRef.current?.abort()
      const ac = new AbortController()
      abortRef.current = ac

      clearKeyframes()
      setError(null)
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

        if (batch.kind === 'unsupported') {
          setError(batch.notice || 'Unsupported file type.')
          setPhase('error')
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
          // Standard COLMAP / 3DGS .ply files use OpenCV (+Y down), unless the
          // PLY explicitly marks OpenGL +Y-up (such as Photo3D Space exports).
          const defaultFlip =
            batch.splatFormat === 'ply' && !isPlyOpenGlYUp(bytes)
          setFlipUp(defaultFlip)
          setNavMode('walk')
          setAutoTour(false)
          setSpeedScale(1)
          setSceneSource({
            kind: 'file',
            title: batch.splatFile.name,
            fileName: batch.splatFile.name,
            fileBytes: bytes,
            format: batch.splatFormat,
            defaultFlipUp: defaultFlip,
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
            '3DGS space loaded locally — use Flip up if the horizon is inverted.',
          )
          return
        }

        // Video or Live Photo (.mov) → extract sharp keyframes in browser
        if (
          (batch.kind === 'video' || batch.kind === 'live-photo') &&
          batch.videoFile
        ) {
          setSourceBaseName(stripExtension(batch.videoFile.name) || 'space')
          const { keyframes: frames, durationSec } =
            await extractVideoKeyframes(batch.videoFile, {
              targetFrames: frameBudget,
              maxEdge: highDetail ? 960 : 768,
              isIOS: Boolean(profile?.isIOS),
              signal: ac.signal,
              onProgress: (p) => {
                if (!ac.signal.aborted) setProgress(p)
              },
            })
          if (ac.signal.aborted) {
            disposeKeyframes(frames)
            throw new DOMException('Aborted', 'AbortError')
          }
          setClipDurationSec(durationSec)
          setKeyframes(frames)
          setPhase('review')
          return
        }

        // Multi-view photo burst (or single image / HEIC)
        if (batch.kind === 'photos' && batch.photoFiles.length > 0) {
          setSourceBaseName(stripExtension(batch.photoFiles[0].name) || 'space')
          const frames = await extractImageKeyframes(batch.photoFiles, {
            maxFrames: frameBudget,
            maxEdge: highDetail ? 960 : 768,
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
    [clearKeyframes, frameBudget, highDetail, profile],
  )

  const removeKeyframe = (idx: number) => {
    setKeyframes((prev) => {
      if (prev.length <= 1) return prev
      const target = prev[idx]
      if (target) URL.revokeObjectURL(target.previewUrl)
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
      label: `Preparing on-device 3DGS (~${localSpaceModelApproxMb()} MB first visit)…`,
    })
    setStatusToast(null)

    try {
      const result = await generateLocalSplat(keyframes, profile, {
        highDetail,
        baseName: sourceBaseName,
        signal: ac.signal,
        onProgress: (p) => {
          if (!ac.signal.aborted) setProgress(p)
        },
      })
      if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError')

      setFlipUp(result.isOpenCvCoords)
      setNavMode('walk')
      setAutoTour(false)
      setSpeedScale(1)
      setSceneSource({
        kind: 'file',
        title: `${sourceBaseName} (On-device 3DGS)`,
        fileName: result.fileName,
        fileBytes: result.fileBytes,
        format: 'ply',
        defaultFlipUp: result.isOpenCvCoords,
        cameraTrajectory: result.cameraTrajectory,
      })
      setSceneMeta({
        title: `${sourceBaseName} (On-device 3DGS)`,
        fileName: result.fileName,
        providerLabel: result.providerLabel,
        byteLength: result.byteLength,
        splatCount: result.splatCount,
        frameCount: result.frameCount,
        durationSec: result.durationSec,
        canDownloadOriginal: true,
        originalBlob: result.blob,
      })
      setPhase('explore')
      setStatusToast(
        `On-device 3DGS space ready (${result.splatCount.toLocaleString()} splats in ${result.durationSec.toFixed(1)}s · stayed in browser).`,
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
      setStatusToast(msg)
    } finally {
      if (abortRef.current === ac) abortRef.current = null
    }
  }, [keyframes, profile, highDetail, sourceBaseName])

  const runCloudReconstruction = useCallback(async () => {
    if (keyframes.length === 0) return
    abortRef.current?.abort()
    const ac = new AbortController()
    abortRef.current = ac

    setPhase('reconstructing-cloud')
    setProgress({
      stage: 'upload',
      progress: 2,
      label: 'Preparing keyframes for Depth Anything 3 (Cloud)…',
    })
    setStatusToast(null)

    try {
      const result = await generateCloudSplat(keyframes, {
        highDetail,
        baseName: sourceBaseName,
        isMobile: Boolean(profile?.isMobile),
        signal: ac.signal,
        onProgress: (p) => {
          if (!ac.signal.aborted) setProgress(p)
        },
      })
      if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError')

      setFlipUp(result.isOpenCvCoords)
      setNavMode('walk')
      setAutoTour(false)
      setSpeedScale(1)
      setSceneSource({
        kind: 'file',
        title: `${sourceBaseName} (3DGS)`,
        fileName: result.fileName,
        fileBytes: result.fileBytes,
        format: 'ply',
        defaultFlipUp: result.isOpenCvCoords,
        cameraTrajectory: result.cameraTrajectory,
      })
      setSceneMeta({
        title: `${sourceBaseName} (3DGS)`,
        fileName: result.fileName,
        providerLabel: result.providerLabel,
        byteLength: result.byteLength,
        splatCount: result.splatCount,
        frameCount: result.frameCount,
        durationSec: result.durationSec,
        canDownloadOriginal: true,
        originalBlob: result.blob,
      })
      setPhase('explore')
      setStatusToast(
        `3D Gaussian Splat space ready (${result.splatCount?.toLocaleString() ?? '?'} splats in ${result.durationSec.toFixed(0)}s).`,
      )
    } catch (err) {
      if (
        ac.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        setPhase('review')
        setStatusToast('Cloud 3DGS reconstruction cancelled — keyframes kept.')
        return
      }
      console.error(err)
      const msg =
        err instanceof Error
          ? err.message
          : 'Cloud 3DGS reconstruction failed.'
      setPhase('review')
      setStatusToast(msg)
    } finally {
      if (abortRef.current === ac) abortRef.current = null
    }
  }, [keyframes, profile, highDetail, sourceBaseName])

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
    if (!sceneMeta?.originalBlob) return
    await downloadBlob(sceneMeta.originalBlob, sceneMeta.fileName)
    setStatusToast(`Downloaded ${sceneMeta.fileName}.`)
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

  const totalUploadKb = Math.round(
    keyframes.reduce((acc, f) => acc + f.blob.size, 0) / 1024,
  )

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

      {(phase === 'extracting' ||
        phase === 'reconstructing-local' ||
        phase === 'reconstructing-cloud') && (
        <ProcessOverlay
          label={progress.label}
          progress={progress.progress}
          title={
            phase === 'reconstructing-local'
              ? 'Building on-device 3DGS space'
              : phase === 'reconstructing-cloud'
                ? 'Building cloud 3DGS space'
                : 'Extracting sharp keyframes'
          }
          privacyNote={
            phase === 'reconstructing-local'
              ? `100% private in-browser Depth Anything 3 Small (~${localSpaceModelApproxMb()} MB first run, cached locally) in an isolated Web Worker. No cloud upload or IP quota.`
              : phase === 'reconstructing-cloud'
                ? 'Uploads extracted keyframes to the public Depth Anything 3 Hugging Face Space (ZeroGPU, free, Apache-2.0, daily IP quota applies). Not private.'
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
                  {(totalUploadKb / 1024).toFixed(2)} MB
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
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => void runCloudReconstruction()}
                >
                  Cloud 3DGS (HF Space)
                </button>
              </div>
            </div>

            {batchInfo?.notice && (
              <div className="space-notice">{batchInfo.notice}</div>
            )}

            {statusToast && (
              <div className="space-notice is-warn" role="status">
                {statusToast}
              </div>
            )}

            <div className="space-thumb-grid">
              {keyframes.map((frame, i) => (
                <figure key={frame.fileName} className="space-thumb">
                  <img
                    src={frame.previewUrl}
                    alt={`Keyframe ${i + 1}`}
                    loading="lazy"
                  />
                  <figcaption>
                    <span>
                      #{i + 1}
                      {clipDurationSec !== null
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
              <strong>On-device 3DGS</strong> runs Depth Anything 3 Small (~
              {localSpaceModelApproxMb()} MB, cached locally, Apache-2.0) in an
              isolated Web Worker directly in your browser — completely private
              with no IP quota limits. <strong>Cloud 3DGS</strong> is optional
              and uploads frames to the public{' '}
              <a
                href="https://huggingface.co/spaces/depth-anything/depth-anything-3"
                target="_blank"
                rel="noreferrer"
              >
                Depth Anything 3
              </a>{' '}
              Hugging Face Space (subject to ZeroGPU daily IP limits).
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
                {sceneMeta.splatCount
                  ? ` · ${sceneMeta.splatCount.toLocaleString()} splats`
                  : ''}
                {sceneMeta.byteLength
                  ? ` · ${(sceneMeta.byteLength / (1024 * 1024)).toFixed(1)} MB`
                  : ''}
                {sceneMeta.frameCount
                  ? ` · ${sceneMeta.frameCount} views`
                  : ''}
                {' · '}Spark 2.4 WebGL2 Gaussian Splatting (MIT)
              </p>
            )}
          </footer>
        </section>
      )}
    </div>
  )
}
