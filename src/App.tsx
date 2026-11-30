import { useCallback, useEffect, useRef, useState } from 'react'
import UploadHero from './components/UploadHero'
import ProcessOverlay from './components/ProcessOverlay'
import DepthViewer, {
  type DepthViewerHandle,
  type ViewerMeshData,
} from './components/DepthViewer'
import { detectDevice, tierForProfile, type DeviceProfile } from './lib/device'
import {
  disposeIngested,
  ingestFile,
  bitmapToCanvas,
  type IngestedImage,
} from './lib/ingest'
import type { DepthProgress } from './lib/depth'
import type { FillProgress } from './lib/fillPipeline'

type AppPhase = 'landing' | 'processing' | 'explore' | 'filling' | 'error'

const FILL_PREF_KEY = 'photo3d-auto-fill'

export default function App() {
  const [phase, setPhase] = useState<AppPhase>('landing')
  const [profile, setProfile] = useState<DeviceProfile | null>(null)
  const [progress, setProgress] = useState<DepthProgress | FillProgress>({
    stage: 'download',
    progress: 0,
    label: 'Preparing…',
  })
  const [mesh, setMesh] = useState<ViewerMeshData | null>(null)
  const [meta, setMeta] = useState<{
    model: string
    device: string
    dtype: string
    fileName: string
  } | null>(null)
  const [fillMeta, setFillMeta] = useState<{
    modelId: string
    modelLabel: string
    approxMb: number
    device: string
    generative: boolean
  } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [useLayers, setUseLayers] = useState(true)
  const [showMask, setShowMask] = useState(false)
  const [fillToast, setFillToast] = useState<string | null>(null)
  const [autoFill, setAutoFill] = useState(() => {
    try {
      return localStorage.getItem(FILL_PREF_KEY) === '1'
    } catch {
      return false
    }
  })

  const imageRef = useRef<IngestedImage | null>(null)
  const cancelRef = useRef(false)
  const fillAbortRef = useRef<AbortController | null>(null)
  const viewerRef = useRef<DepthViewerHandle>(null)
  const baseMeshRef = useRef<ViewerMeshData | null>(null)

  useEffect(() => {
    void detectDevice().then(setProfile)
  }, [])

  useEffect(() => {
    if (!fillToast) return
    const t = window.setTimeout(() => setFillToast(null), 4200)
    return () => window.clearTimeout(t)
  }, [fillToast])

  const resetToLanding = useCallback(() => {
    cancelRef.current = true
    fillAbortRef.current?.abort()
    fillAbortRef.current = null
    disposeIngested(imageRef.current)
    imageRef.current = null
    baseMeshRef.current = null
    setMesh(null)
    setMeta(null)
    setFillMeta(null)
    setError(null)
    setUseLayers(true)
    setShowMask(false)
    setPhase('landing')
  }, [])

  const applyFillResult = useCallback(
    (
      base: ViewerMeshData,
      fill: Awaited<
        ReturnType<typeof import('./lib/fillPipeline').runOcclusionFill>
      >,
    ) => {
      const next: ViewerMeshData = {
        ...base,
        fgDepth: base.depth,
        fgDepthWidth: base.depthWidth,
        fgDepthHeight: base.depthHeight,
        layers: {
          backgroundTexture: fill.backgroundTexture,
          backgroundDepth: fill.backgroundDepth,
          depthWidth: fill.depthWidth,
          depthHeight: fill.depthHeight,
          foregroundDrop: fill.foregroundDrop,
          dropWidth: base.depthWidth,
          dropHeight: base.depthHeight,
          backgroundWorldScale: fill.backgroundWorldScale,
          modelLabel: fill.modelLabel,
          modelId: fill.modelId,
          approxMb: fill.approxMb,
          device: fill.device,
          generative: fill.generative,
        },
      }
      // Attach mask preview on texture for debug toggle via layers flag in UI
      ;(next as ViewerMeshData & { maskPreview?: HTMLCanvasElement }).maskPreview =
        fill.maskPreview
      setMesh(next)
      setFillMeta({
        modelId: fill.modelId,
        modelLabel: fill.modelLabel,
        approxMb: fill.approxMb,
        device: fill.device,
        generative: fill.generative,
      })
      setUseLayers(true)
    },
    [],
  )

  const runFill = useCallback(
    async (base?: ViewerMeshData) => {
      if (!profile) return
      const source = base ?? baseMeshRef.current ?? mesh
      if (!source) return

      fillAbortRef.current?.abort()
      const ac = new AbortController()
      fillAbortRef.current = ac
      cancelRef.current = false

      setPhase('filling')
      setProgress({
        stage: 'edges',
        progress: 2,
        label: 'Fill stays on-device — detecting layers…',
      })
      setFillToast(null)

      try {
        const { runOcclusionFill } = await import('./lib/fillPipeline')
        const fill = await runOcclusionFill({
          textureSource: source.textureSource,
          depth: source.fgDepth ?? source.depth,
          depthWidth: source.fgDepthWidth ?? source.depthWidth,
          depthHeight: source.fgDepthHeight ?? source.depthHeight,
          profile,
          signal: ac.signal,
          onProgress: (p) => {
            if (!ac.signal.aborted) setProgress(p)
          },
        })
        if (ac.signal.aborted) return
        applyFillResult(source, fill)
        setPhase('explore')
        setFillToast(
          fill.generative
            ? 'Occlusion fill ready — drag farther to see side content.'
            : 'Soft fill ready (heuristic). Local model unavailable.',
        )
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          setPhase('explore')
          setFillToast('Fill cancelled — original mesh kept.')
          return
        }
        console.error(err)
        setPhase('explore')
        setFillToast(
          err instanceof Error
            ? `Fill failed: ${err.message}`
            : 'Fill failed — original mesh kept.',
        )
      } finally {
        if (fillAbortRef.current === ac) fillAbortRef.current = null
      }
    },
    [profile, mesh, applyFillResult],
  )

  const runPipeline = useCallback(
    async (file: File) => {
      if (!profile) return
      cancelRef.current = false
      setError(null)
      setFillMeta(null)
      setPhase('processing')
      setProgress({
        stage: 'download',
        progress: 1,
        label: 'Reading photo…',
      })

      disposeIngested(imageRef.current)
      imageRef.current = null
      baseMeshRef.current = null
      setMesh(null)

      try {
        const ingested = await ingestFile(file, profile.maxTextureEdge)
        if (cancelRef.current) {
          disposeIngested(ingested)
          return
        }
        imageRef.current = ingested

        const { estimateDepth, modelApproxMb, modelLabel } = await import(
          './lib/depth'
        )

        const preferred = tierForProfile(profile)
        setProgress({
          stage: 'download',
          progress: 4,
          label: `Loading ${modelLabel(preferred)} (~${modelApproxMb(preferred)} MB on first visit)…`,
        })

        const depth = await estimateDepth(
          ingested.bitmap,
          profile,
          preferred,
          (p) => {
            if (!cancelRef.current) setProgress(p)
          },
        )

        if (cancelRef.current) return

        setProgress({
          stage: 'infer',
          progress: 92,
          label: 'Sculpting depth mesh…',
        })

        const textureSource = bitmapToCanvas(ingested.bitmap)
        const nextMesh: ViewerMeshData = {
          depth: depth.depth,
          depthWidth: depth.width,
          depthHeight: depth.height,
          textureSource,
          meshGrid: profile.meshGrid,
        }

        await new Promise((r) => setTimeout(r, 30))
        if (cancelRef.current) return

        baseMeshRef.current = nextMesh
        setMesh(nextMesh)
        setMeta({
          model: depth.modelId,
          device: depth.device,
          dtype: depth.dtype,
          fileName: ingested.fileName,
        })
        setPhase('explore')

        if (autoFill) {
          // Fire fill after explore paints
          void runFill(nextMesh)
        }
      } catch (err) {
        if (cancelRef.current) return
        console.error(err)
        setError(
          err instanceof Error
            ? err.message
            : 'Something went wrong while estimating depth.',
        )
        setPhase('error')
      }
    },
    [profile, autoFill, runFill],
  )

  const onSave = async () => {
    if (!viewerRef.current || saving) return
    setSaving(true)
    try {
      const base = meta?.fileName?.replace(/\.[^.]+$/, '') || 'photo'
      await viewerRef.current.saveView(`${base}-photo3d.png`)
    } finally {
      setSaving(false)
    }
  }

  const cancelFill = () => {
    fillAbortRef.current?.abort()
  }

  const cancelProcessing = () => {
    cancelRef.current = true
    resetToLanding()
  }

  const toggleAutoFill = () => {
    setAutoFill((v) => {
      const next = !v
      try {
        localStorage.setItem(FILL_PREF_KEY, next ? '1' : '0')
      } catch {
        /* ignore */
      }
      return next
    })
  }

  const hasLayers = Boolean(mesh?.layers)
  const maskPreview = (
    mesh as (ViewerMeshData & { maskPreview?: HTMLCanvasElement }) | null
  )?.maskPreview

  return (
    <div className="app">
      {phase === 'landing' && (
        <UploadHero disabled={!profile} onFile={(f) => void runPipeline(f)} />
      )}

      {(phase === 'processing' || phase === 'filling') && (
        <ProcessOverlay
          label={progress.label}
          progress={progress.progress}
          title={
            phase === 'filling' ? 'Filling occlusions' : 'Building your space'
          }
          privacyNote={
            phase === 'filling'
              ? 'On-device only — your photo is never uploaded.'
              : undefined
          }
          onCancel={phase === 'filling' ? cancelFill : cancelProcessing}
        />
      )}

      {phase === 'error' && (
        <section className="error-screen">
          <div className="error-panel">
            <p className="process-brand">Photo3D</p>
            <h2>Couldn’t build this view</h2>
            <p>{error}</p>
            <button type="button" className="btn primary" onClick={resetToLanding}>
              Try another photo
            </button>
          </div>
        </section>
      )}

      {phase === 'explore' && mesh && (
        <section className="explore">
          <DepthViewer
            ref={viewerRef}
            mesh={mesh}
            useLayers={useLayers && hasLayers}
            enhancedOrbit={useLayers && hasLayers}
          />

          {showMask && maskPreview && (
            <div className="mask-debug" aria-hidden>
              <img src={maskPreview.toDataURL('image/jpeg', 0.7)} alt="" />
            </div>
          )}

          <header className="explore-bar">
            <div className="explore-brand">
              <span className="explore-logo">Photo3D</span>
              <span className="explore-hint">
                Drag to orbit · scroll to dolly · fill invents side/behind content
                on-device
              </span>
            </div>
            <div className="explore-actions">
              {!hasLayers && (
                <button
                  type="button"
                  className="btn primary"
                  onClick={() => void runFill()}
                >
                  Fill occlusions
                </button>
              )}
              {hasLayers && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => setUseLayers((v) => !v)}
                >
                  {useLayers ? 'Use original mesh' : 'Use filled layers'}
                </button>
              )}
              {hasLayers && maskPreview && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => setShowMask((v) => !v)}
                >
                  {showMask ? 'Hide fill mask' : 'Show fill mask'}
                </button>
              )}
              <button
                type="button"
                className="btn ghost"
                onClick={() => viewerRef.current?.resetCamera()}
              >
                Reset view
              </button>
              <button
                type="button"
                className="btn ghost"
                onClick={resetToLanding}
              >
                New photo
              </button>
              <button
                type="button"
                className="btn primary"
                onClick={() => void onSave()}
                disabled={saving}
              >
                {saving ? 'Saving…' : 'Save view'}
              </button>
            </div>
          </header>

          {fillToast && (
            <div className="fill-toast" role="status">
              {fillToast}
            </div>
          )}

          <footer className="explore-footer">
            <p>
              {hasLayers && useLayers
                ? 'Layered fill: foreground mesh tears at depth edges; background + side pad are inpainted on-device. Photos never leave this browser.'
                : 'Parallax 3D from one photo — not a full scene rebuild. Use Fill occlusions to invent behind/side content on-device.'}
            </p>
            {meta && (
              <p className="attribution">
                Depth: {meta.model.split('/').pop()} · {meta.dtype} · {meta.device}{' '}
                · Depth Anything V2 (Apache-2.0) via Transformers.js / ONNX
              </p>
            )}
            {fillMeta && (
              <p className="attribution">
                Fill: {fillMeta.modelLabel}
                {fillMeta.approxMb > 0 ? ` (~${fillMeta.approxMb} MB)` : ''} ·{' '}
                {fillMeta.device}
                {fillMeta.generative ? ' · LaMa (Apache-2.0)' : ''} · on-device
              </p>
            )}
            <p className="attribution fill-pref">
              <label>
                <input
                  type="checkbox"
                  checked={autoFill}
                  onChange={toggleAutoFill}
                />{' '}
                Auto-fill after depth (remembers preference)
              </label>
            </p>
          </footer>
        </section>
      )}
    </div>
  )
}
