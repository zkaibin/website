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
import {
  canRunTripoSR,
  generateTripoMesh,
  tripoModelApproxMb,
  type TripoProgress,
} from './lib/tripoSR'
import { generateCloudGlb, type CloudGlbProgress } from './lib/cloudGlb'
import {
  generateLocalGlb,
  normalizeLocalApiBase,
  probeLocalApi,
  type LocalGlbProgress,
} from './lib/localGlb'
import { solidMeshToGlbBlob } from './lib/glbExport'
import { downloadBlob } from './lib/capture'
import { canUseBiRefNet } from './lib/matte'
import { releaseCanvas, settleMemory } from './lib/memory'

type AppPhase =
  | 'landing'
  | 'processing'
  | 'explore'
  | 'meshing'
  | 'clouding'
  | 'localing'
  | 'error'

const LOCAL_API_PREF_KEY = 'photo3d-local-api-url'

export default function App() {
  const [phase, setPhase] = useState<AppPhase>('landing')
  const [profile, setProfile] = useState<DeviceProfile | null>(null)
  const [progress, setProgress] = useState<
    DepthProgress | TripoProgress | CloudGlbProgress | LocalGlbProgress
  >({
    stage: 'download',
    progress: 0,
    label: 'Preparing…',
  })
  const [mesh, setMesh] = useState<ViewerMeshData | null>(null)
  const [useSolid, setUseSolid] = useState(true)
  const [solidMeta, setSolidMeta] = useState<{
    modelId: string
    modelLabel: string
    approxMb: number
    device: string
    matteLabel: string
    resolution: number
    vertexCount: number
    triangleCount: number
    chunkCount: number
  } | null>(null)
  const [useGlb, setUseGlb] = useState(true)
  const [cloudMeta, setCloudMeta] = useState<{
    providerId: string
    providerLabel: string
    byteLength: number
    faceCount?: number
    vertexCount?: number
    objectUrl: string
  } | null>(null)
  const [meta, setMeta] = useState<{
    model: string
    device: string
    dtype: string
    fileName: string
    tiled: boolean
    chunkCount: number
  } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [exportingGlb, setExportingGlb] = useState(false)
  const [statusToast, setStatusToast] = useState<string | null>(null)
  const [localApiUrl, setLocalApiUrl] = useState(() => {
    try {
      return localStorage.getItem(LOCAL_API_PREF_KEY) || ''
    } catch {
      return ''
    }
  })
  const [localApiOk, setLocalApiOk] = useState(false)

  const imageRef = useRef<IngestedImage | null>(null)
  const cancelRef = useRef(false)
  const meshAbortRef = useRef<AbortController | null>(null)
  const cloudAbortRef = useRef<AbortController | null>(null)
  const localAbortRef = useRef<AbortController | null>(null)
  const viewerRef = useRef<DepthViewerHandle>(null)

  useEffect(() => {
    void detectDevice().then(setProfile)
  }, [])

  useEffect(() => {
    if (!statusToast) return
    const t = window.setTimeout(() => setStatusToast(null), 4200)
    return () => window.clearTimeout(t)
  }, [statusToast])

  useEffect(() => {
    const base = normalizeLocalApiBase(localApiUrl)
    const ac = new AbortController()
    const t = window.setTimeout(() => {
      if (!base) {
        setLocalApiOk(false)
        return
      }
      void probeLocalApi(base, ac.signal).then((r) => {
        if (!ac.signal.aborted) setLocalApiOk(r.ok)
      })
    }, 300)
    return () => {
      ac.abort()
      window.clearTimeout(t)
    }
  }, [localApiUrl])

  /** Dev-only: `?demoSolid=1` injects a tiny solid so Download GLB can be exercised. */
  useEffect(() => {
    if (!import.meta.env.DEV) return
    if (!new URLSearchParams(window.location.search).has('demoSolid')) return

    const positions = new Float32Array([
      0, 0.55, 0, -0.5, -0.35, 0.5, 0.5, -0.35, 0.5, 0, -0.35, -0.55,
    ])
    const colors = new Float32Array([
      0.95, 0.45, 0.35, 0.35, 0.7, 0.95, 0.45, 0.9, 0.4, 0.9, 0.85, 0.35,
    ])
    const indices = new Uint32Array([0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2])
    const c = document.createElement('canvas')
    c.width = 64
    c.height = 64
    const ctx = c.getContext('2d')
    if (ctx) {
      ctx.fillStyle = '#1a2230'
      ctx.fillRect(0, 0, 64, 64)
    }
    const depth = new Float32Array(8 * 8).fill(0.5)
    const id = window.setTimeout(() => {
      setMesh({
        depth,
        depthWidth: 8,
        depthHeight: 8,
        textureSource: c,
        meshGrid: 32,
        solid: {
          positions,
          colors,
          indices,
          resolution: 8,
          modelLabel: 'Demo solid (dev)',
          modelId: 'demo/solid',
          approxMb: 0,
          device: 'cpu',
          matteLabel: 'none',
          vertexCount: 4,
          triangleCount: 4,
          chunkCount: 1,
        },
      })
      setSolidMeta({
        modelId: 'demo/solid',
        modelLabel: 'Demo solid (dev)',
        approxMb: 0,
        device: 'cpu',
        matteLabel: 'none',
        resolution: 8,
        vertexCount: 4,
        triangleCount: 4,
        chunkCount: 1,
      })
      setMeta({
        model: 'demo',
        device: 'cpu',
        dtype: 'fp32',
        fileName: 'demo-solid.png',
        tiled: false,
        chunkCount: 1,
      })
      setUseSolid(true)
      setPhase('explore')
      setStatusToast('Dev fixture solid loaded — try Download GLB.')
    }, 0)
    return () => window.clearTimeout(id)
  }, [])

  const resetToLanding = useCallback(() => {
    cancelRef.current = true
    meshAbortRef.current?.abort()
    meshAbortRef.current = null
    cloudAbortRef.current?.abort()
    cloudAbortRef.current = null
    localAbortRef.current?.abort()
    localAbortRef.current = null
    disposeIngested(imageRef.current)
    imageRef.current = null
    setMesh((prev) => {
      releaseCanvas(prev?.textureSource)
      return null
    })
    setMeta(null)
    setSolidMeta(null)
    setCloudMeta((prev) => {
      if (prev?.objectUrl) URL.revokeObjectURL(prev.objectUrl)
      return null
    })
    setError(null)
    setUseSolid(true)
    setUseGlb(true)
    setPhase('landing')
  }, [])

  const runSolidMesh = useCallback(async () => {
    if (!profile || !mesh) return
    if (!canRunTripoSR(profile)) {
      setStatusToast(
        'This device reports less than 2 GB RAM. Try Cloud GLB or Local server 3D.',
      )
      return
    }

    meshAbortRef.current?.abort()
    const ac = new AbortController()
    meshAbortRef.current = ac
    setPhase('meshing')
    setProgress({
      stage: 'matte',
      progress: 1,
      label: `Preparing chunked on-device 3D (~${tripoModelApproxMb()} MB on first visit)…`,
    })
    setStatusToast(null)

    try {
      // Wait for React to unmount DepthViewer and release its WebGL context
      // before allocating ONNX Runtime WASM/WebGPU buffers.
      await settleMemory(
        profile.isIOS || profile.isMobile,
        profile.isIOS ? 180 : 32,
      )
      if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError')

      const matteKind = canUseBiRefNet(profile) ? 'birefnet-lite' : 'u2netp'

      const solid = await generateTripoMesh(mesh.textureSource, profile, {
        signal: ac.signal,
        matteKind,
        onProgress: (p) => {
          if (!ac.signal.aborted) setProgress(p)
        },
      })

      if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError')

      setMesh((prev) =>
        prev
          ? {
              ...prev,
              solid: {
                positions: solid.positions,
                colors: solid.colors,
                indices: solid.indices,
                resolution: solid.resolution,
                modelLabel: solid.label,
                modelId: solid.modelId,
                approxMb: solid.approxMb,
                device: solid.device,
                matteLabel: solid.matteLabel,
                vertexCount: solid.vertexCount,
                triangleCount: solid.triangleCount,
                chunkCount: solid.chunkCount,
              },
            }
          : prev,
      )
      setSolidMeta({
        modelId: solid.modelId,
        modelLabel: solid.label,
        approxMb: solid.approxMb,
        device: solid.device,
        matteLabel: solid.matteLabel,
        resolution: solid.resolution,
        vertexCount: solid.vertexCount,
        triangleCount: solid.triangleCount,
        chunkCount: solid.chunkCount,
      })
      setUseSolid(true)
      setPhase('explore')
      setStatusToast(
        `3D model ready — drag for full 360° (${solid.triangleCount.toLocaleString()} tris).`,
      )
    } catch (err) {
      if (
        ac.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        setPhase('explore')
        setStatusToast('3D mesh cancelled — parallax view kept.')
        return
      }
      console.error(err)
      setPhase('explore')
      const detail =
        err instanceof Error
          ? err.message
          : '3D mesh failed — parallax view kept (not a 360° model).'
      setStatusToast(
        /parallax|Local server|Cloud GLB|refresh/i.test(detail)
          ? detail
          : `${detail} — still showing parallax view (not a full 360° model).`,
      )
    } finally {
      if (meshAbortRef.current === ac) meshAbortRef.current = null
    }
  }, [profile, mesh])

  const runCloudGlb = useCallback(async () => {
    if (!mesh) return
    cloudAbortRef.current?.abort()
    const ac = new AbortController()
    cloudAbortRef.current = ac
    setPhase('clouding')
    setProgress({
      stage: 'upload',
      progress: 1,
      label: 'Preparing cloud GLB (Hunyuan3D-2 on Hugging Face)…',
    })
    setStatusToast(null)

    try {
      const result = await generateCloudGlb(mesh.textureSource, {
        signal: ac.signal,
        onProgress: (prog) => {
          if (!ac.signal.aborted) setProgress(prog)
        },
      })
      if (ac.signal.aborted) {
        URL.revokeObjectURL(result.objectUrl)
        throw new DOMException('Aborted', 'AbortError')
      }

      setCloudMeta((prev) => {
        if (prev?.objectUrl) URL.revokeObjectURL(prev.objectUrl)
        return {
          providerId: result.providerId,
          providerLabel: result.providerLabel,
          byteLength: result.byteLength,
          faceCount: result.faceCount,
          vertexCount: result.vertexCount,
          objectUrl: result.objectUrl,
        }
      })
      setMesh((prev) =>
        prev
          ? {
              ...prev,
              glb: {
                objectUrl: result.objectUrl,
                providerLabel: result.providerLabel,
                providerId: result.providerId,
                byteLength: result.byteLength,
                faceCount: result.faceCount,
                vertexCount: result.vertexCount,
              },
            }
          : prev,
      )
      setUseGlb(true)
      setPhase('explore')
      const faces = result.faceCount
        ? ` · ${result.faceCount.toLocaleString()} faces`
        : ''
      setStatusToast(
        `Cloud GLB ready — drag for full 360°${faces}. Photo was uploaded to Hugging Face.`,
      )
    } catch (err) {
      if (
        ac.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        setPhase('explore')
        setStatusToast('Cloud GLB cancelled — local view kept.')
        return
      }
      console.error(err)
      setPhase('explore')
      setStatusToast(
        err instanceof Error
          ? err.message
          : 'Cloud GLB failed — local view kept.',
      )
    } finally {
      if (cloudAbortRef.current === ac) cloudAbortRef.current = null
    }
  }, [mesh])

  const runLocalGlb = useCallback(async () => {
    if (!mesh) return
    const base = normalizeLocalApiBase(localApiUrl)
    if (!base) {
      setStatusToast(
        'Set Local API URL below (Mac Mini LAN IP, e.g. http://192.168.1.20:8787).',
      )
      return
    }

    localAbortRef.current?.abort()
    const ac = new AbortController()
    localAbortRef.current = ac
    setPhase('localing')
    setProgress({
      stage: 'probe',
      progress: 1,
      label: 'Connecting to local TripoSR API…',
    })
    setStatusToast(null)

    try {
      const result = await generateLocalGlb(mesh.textureSource, base, {
        signal: ac.signal,
        resolution: 256,
        onProgress: (prog) => {
          if (!ac.signal.aborted) setProgress(prog)
        },
      })
      if (ac.signal.aborted) {
        URL.revokeObjectURL(result.objectUrl)
        throw new DOMException('Aborted', 'AbortError')
      }

      setCloudMeta((prev) => {
        if (prev?.objectUrl) URL.revokeObjectURL(prev.objectUrl)
        return {
          providerId: result.providerId,
          providerLabel: result.providerLabel,
          byteLength: result.byteLength,
          objectUrl: result.objectUrl,
        }
      })
      setMesh((prev) =>
        prev
          ? {
              ...prev,
              glb: {
                objectUrl: result.objectUrl,
                providerLabel: result.providerLabel,
                providerId: result.providerId,
                byteLength: result.byteLength,
              },
            }
          : prev,
      )
      setUseGlb(true)
      setPhase('explore')
      const secs =
        result.seconds !== undefined ? ` · ${result.seconds.toFixed(0)}s` : ''
      setStatusToast(
        `Local TripoSR GLB ready${secs} — same ONNX model as desktop. Photo stayed on your LAN.`,
      )
    } catch (err) {
      if (
        ac.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        setPhase('explore')
        setStatusToast('Local 3D cancelled — view kept.')
        return
      }
      console.error(err)
      setPhase('explore')
      setStatusToast(
        err instanceof Error ? err.message : 'Local 3D failed — view kept.',
      )
    } finally {
      if (localAbortRef.current === ac) localAbortRef.current = null
    }
  }, [mesh, localApiUrl])

  const runPipeline = useCallback(
    async (file: File) => {
      if (!profile) return
      cancelRef.current = false
      setError(null)
      setSolidMeta(null)
      setPhase('processing')
      setProgress({
        stage: 'download',
        progress: 1,
        label: 'Reading photo…',
      })

      disposeIngested(imageRef.current)
      imageRef.current = null
      setMesh((prev) => {
        releaseCanvas(prev?.textureSource)
        return null
      })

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
          progress: 96,
          label: 'Building 3D depth preview…',
        })

        const textureSource = bitmapToCanvas(ingested.bitmap)
        const fileName = ingested.fileName
        // Drop ImageBitmap immediately — textureSource owns pixels.
        disposeIngested(ingested)
        imageRef.current = null

        const nextMesh: ViewerMeshData = {
          depth: depth.depth,
          depthWidth: depth.width,
          depthHeight: depth.height,
          textureSource,
          meshGrid: profile.meshGrid,
        }

        await settleMemory(profile.isIOS || profile.isMobile, 24)
        if (cancelRef.current) {
          releaseCanvas(textureSource)
          return
        }

        setMesh(nextMesh)
        setMeta({
          model: depth.modelId,
          device: depth.device,
          dtype: depth.dtype,
          fileName,
          tiled: depth.tiled,
          chunkCount: depth.chunkCount,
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

  const glbFileName = () =>
    `${(meta?.fileName || 'photo').replace(/\.[^.]+$/, '')}-photo3d.glb`

  const onDownloadSolidGlb = async () => {
    if (!mesh?.solid || exportingGlb) return
    setExportingGlb(true)
    try {
      const blob = await solidMeshToGlbBlob(mesh.solid)
      await downloadBlob(blob, glbFileName())
      setStatusToast('GLB downloaded from on-device mesh.')
    } catch (err) {
      console.error(err)
      setStatusToast(
        err instanceof Error ? err.message : 'GLB export failed.',
      )
    } finally {
      setExportingGlb(false)
    }
  }

  const cancelMeshing = () => {
    meshAbortRef.current?.abort()
  }

  const cancelClouding = () => {
    cloudAbortRef.current?.abort()
  }

  const cancelLocaling = () => {
    localAbortRef.current?.abort()
  }

  const cancelProcessing = () => {
    cancelRef.current = true
    resetToLanding()
  }

  const onLocalApiUrlChange = (value: string) => {
    setLocalApiUrl(value)
    try {
      localStorage.setItem(LOCAL_API_PREF_KEY, value)
    } catch {
      /* ignore */
    }
  }

  const hasSolid = Boolean(mesh?.solid)
  const hasGlb = Boolean(mesh?.glb)
  const showGlb = hasGlb && useGlb
  const showSolid = !showGlb && hasSolid && useSolid
  const canMesh = Boolean(profile && canRunTripoSR(profile))
  const showLocalApi = Boolean(normalizeLocalApiBase(localApiUrl))

  return (
    <div className="app">
      {phase === 'landing' && (
        <UploadHero disabled={!profile} onFile={(f) => void runPipeline(f)} />
      )}

      {(phase === 'processing' ||
        phase === 'meshing' ||
        phase === 'clouding' ||
        phase === 'localing') && (
        <ProcessOverlay
          label={progress.label}
          progress={progress.progress}
          title={
            phase === 'meshing'
              ? 'Building 3D model'
              : phase === 'clouding'
                ? 'Cloud GLB conversion'
                : phase === 'localing'
                  ? 'Local TripoSR (LAN)'
                  : 'Building your space'
          }
          privacyNote={
            phase === 'clouding'
              ? 'Uploads your photo to the public Hunyuan3D-2 Hugging Face Space (free, no API key). Not private. Cancel keeps the local view.'
              : phase === 'localing'
                ? 'Same TripoSR ONNX as desktop — runs on your local API (LAN). Photo does not go to Hugging Face.'
                : phase === 'meshing'
                  ? profile?.isIOS
                    ? 'Serialized chunked on-device 3D (256³ desktop quality) — runs step by step to keep memory low. Cancel keeps the parallax view.'
                    : 'On-device TripoSR (256³ chunked) — first run ~485 MB, stays in your browser. Cancel keeps the parallax view.'
                  : profile?.useTiledDepth
                    ? 'Chunked on-device depth estimation — stays in your browser.'
                    : 'On-device depth estimation — your photo is never uploaded.'
          }
          onCancel={
            phase === 'meshing'
              ? cancelMeshing
              : phase === 'clouding'
                ? cancelClouding
                : phase === 'localing'
                  ? cancelLocaling
                  : cancelProcessing
          }
        />
      )}

      {phase === 'error' && (
        <section className="error-screen">
          <div className="error-panel">
            <p className="process-brand">Photo3D</p>
            <h2>Couldn’t build this view</h2>
            <p>{error}</p>
            <button
              type="button"
              className="btn primary"
              onClick={resetToLanding}
            >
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
            useSolid={showSolid}
            useGlb={showGlb}
          />

          <header className="explore-bar">
            <div className="explore-brand">
              <span className="explore-logo">Photo3D</span>
              <span className="explore-hint">
                {showGlb
                  ? cloudMeta?.providerId === 'photo3d-local-api'
                    ? 'Drag for full 360° · local TripoSR (same model as desktop)'
                    : 'Drag for full 360° · cloud GLB from Hunyuan3D-2'
                  : showSolid
                    ? 'Drag for full 360° · scroll to dolly · generative mesh stays on-device'
                    : 'Drag to orbit · use On-device 3D or Cloud GLB for full 360°'}
              </span>
            </div>
            <div className="explore-actions">
              {!hasGlb && showLocalApi && (
                <button
                  type="button"
                  className="btn primary"
                  onClick={() => void runLocalGlb()}
                  title={
                    localApiOk
                      ? 'Same TripoSR ONNX as desktop, on your LAN server'
                      : 'API URL set — will probe on click'
                  }
                >
                  Local server 3D
                </button>
              )}
              {!hasGlb && (
                <button
                  type="button"
                  className={showLocalApi ? 'btn ghost' : 'btn primary'}
                  onClick={() => void runCloudGlb()}
                >
                  Cloud GLB (free)
                </button>
              )}
              {hasGlb && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => setUseGlb((v) => !v)}
                >
                  {useGlb ? 'Hide GLB' : 'Use GLB'}
                </button>
              )}
              {hasGlb && cloudMeta && (
                <a
                  className="btn ghost"
                  href={cloudMeta.objectUrl}
                  download={glbFileName()}
                >
                  Download GLB
                </a>
              )}
              {hasSolid && !hasGlb && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => void onDownloadSolidGlb()}
                  disabled={exportingGlb}
                >
                  {exportingGlb ? 'Exporting GLB…' : 'Download GLB'}
                </button>
              )}
              {canMesh && !hasSolid && !showGlb && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => void runSolidMesh()}
                >
                  On-device 3D
                </button>
              )}
              {hasSolid && !showGlb && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => setUseSolid((v) => !v)}
                >
                  {useSolid ? 'Use parallax view' : 'Use on-device 3D'}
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

          {statusToast && (
            <div className="status-toast" role="status">
              {statusToast}
            </div>
          )}

          <footer className="explore-footer">
            <p>
              {showGlb
                ? cloudMeta?.providerId === 'photo3d-local-api'
                  ? 'Local TripoSR ONNX (same model as desktop) via your LAN API. Photo stayed on your network.'
                  : 'Cloud GLB via Hunyuan3D-2 on Hugging Face — photo was uploaded to a public Space. Free, no API key; HF queues/GPU limits apply. Not measured photogrammetry.'
                : showSolid
                  ? 'Generative 360° solid mesh (TripoSR 256³) built on-device. Download GLB for Quick Look / Blender. Not measured photogrammetry.'
                  : 'Parallax depth preview built on-device. Choose On-device 3D (private, 256³ chunked) or Cloud GLB (free HF Space) for full 360° viewing.'}
            </p>
            <label className="local-api-pref">
              <span>Local API URL</span>
              <input
                type="url"
                inputMode="url"
                placeholder="http://192.168.x.x:8787"
                value={localApiUrl}
                onChange={(e) => onLocalApiUrlChange(e.target.value)}
                aria-label="Local Photo3D API base URL"
              />
              <span
                className="local-api-status"
                data-ok={localApiOk ? '1' : '0'}
              >
                {normalizeLocalApiBase(localApiUrl)
                  ? localApiOk
                    ? 'reachable'
                    : 'not reachable'
                  : 'optional'}
              </span>
            </label>
            {meta && (
              <p className="attribution">
                Depth: {meta.model.split('/').pop()} · {meta.dtype} ·{' '}
                {meta.device}
                {meta.tiled ? ` · ${meta.chunkCount} chunks` : ''} · Depth
                Anything V2 (Apache-2.0) via Transformers.js / ONNX
              </p>
            )}
            {solidMeta && (
              <p className="attribution">
                3D: {solidMeta.modelLabel} (~{solidMeta.approxMb} MB) ·{' '}
                {solidMeta.device} · res {solidMeta.resolution}³ ·{' '}
                {solidMeta.chunkCount} slabs ·{' '}
                {solidMeta.vertexCount.toLocaleString()} verts ·{' '}
                {solidMeta.triangleCount.toLocaleString()} tris · matte{' '}
                {solidMeta.matteLabel} · TripoSR (MIT) via ONNX Runtime Web
              </p>
            )}
            {cloudMeta && (
              <p className="attribution">
                {cloudMeta.providerId === 'photo3d-local-api'
                  ? 'Local'
                  : 'Cloud'}{' '}
                GLB: {cloudMeta.providerLabel} ·{' '}
                {(cloudMeta.byteLength / (1024 * 1024)).toFixed(1)} MB
                {cloudMeta.vertexCount
                  ? ` · ${cloudMeta.vertexCount.toLocaleString()} verts`
                  : ''}
                {cloudMeta.faceCount
                  ? ` · ${cloudMeta.faceCount.toLocaleString()} faces`
                  : ''}
                {cloudMeta.providerId === 'photo3d-local-api'
                  ? ' · same TripoSR ONNX as desktop · LAN only'
                  : ' · photo uploaded to HF Space · Hunyuan community license'}
              </p>
            )}
          </footer>
        </section>
      )}
    </div>
  )
}
