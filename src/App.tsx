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

type AppPhase = 'landing' | 'processing' | 'explore' | 'error'

export default function App() {
  const [phase, setPhase] = useState<AppPhase>('landing')
  const [profile, setProfile] = useState<DeviceProfile | null>(null)
  const [progress, setProgress] = useState<DepthProgress>({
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
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  const imageRef = useRef<IngestedImage | null>(null)
  const cancelRef = useRef(false)
  const viewerRef = useRef<DepthViewerHandle>(null)

  useEffect(() => {
    void detectDevice().then(setProfile)
  }, [])

  const resetToLanding = useCallback(() => {
    cancelRef.current = true
    disposeIngested(imageRef.current)
    imageRef.current = null
    setMesh(null)
    setMeta(null)
    setError(null)
    setPhase('landing')
  }, [])

  const runPipeline = useCallback(
    async (file: File) => {
      if (!profile) return
      cancelRef.current = false
      setError(null)
      setPhase('processing')
      setProgress({
        stage: 'download',
        progress: 1,
        label: 'Reading photo…',
      })

      disposeIngested(imageRef.current)
      imageRef.current = null
      setMesh(null)

      try {
        const ingested = await ingestFile(file, profile.maxTextureEdge)
        if (cancelRef.current) {
          disposeIngested(ingested)
          return
        }
        imageRef.current = ingested

        // Lazy-load ML stack so the landing page stays light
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

        setMesh(nextMesh)
        setMeta({
          model: depth.modelId,
          device: depth.device,
          dtype: depth.dtype,
          fileName: ingested.fileName,
        })
        setPhase('explore')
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
    [profile],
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

  return (
    <div className="app">
      {phase === 'landing' && (
        <UploadHero disabled={!profile} onFile={(f) => void runPipeline(f)} />
      )}

      {phase === 'processing' && (
        <ProcessOverlay
          label={progress.label}
          progress={progress.progress}
          onCancel={resetToLanding}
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
          <DepthViewer ref={viewerRef} mesh={mesh} />

          <header className="explore-bar">
            <div className="explore-brand">
              <span className="explore-logo">Photo3D</span>
              <span className="explore-hint">
                Drag to orbit · scroll to dolly · soft clamps keep the view plausible
              </span>
            </div>
            <div className="explore-actions">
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

          <footer className="explore-footer">
            <p>
              Parallax 3D from one photo — not a full scene rebuild. Occlusions
              may stretch. Processing stays on-device.
            </p>
            {meta && (
              <p className="attribution">
                Depth: {meta.model.split('/').pop()} · {meta.dtype} · {meta.device}{' '}
                · Depth Anything V2 (Apache-2.0) via Transformers.js / ONNX
              </p>
            )}
          </footer>
        </section>
      )}
    </div>
  )
}
