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
import {
  canRunTripoSR,
  generateTripoMesh,
  tripoIosExperimentalHint,
  tripoModelApproxMb,
  type TripoProgress,
} from './lib/tripoSR'
import {
  generateCloudGlb,
  type CloudGlbProgress,
} from './lib/cloudGlb'
import {
  generateLocalGlb,
  normalizeLocalApiBase,
  probeLocalApi,
  type LocalGlbProgress,
} from './lib/localGlb'
import { solidMeshToGlbBlob } from './lib/glbExport'
import { downloadBlob } from './lib/capture'
import { evaluatePersonGate } from './lib/personGate'
import { canUseBiRefNet } from './lib/matte'

type AppPhase =
  | 'landing'
  | 'processing'
  | 'explore'
  | 'filling'
  | 'meshing'
  | 'clouding'
  | 'localing'
  | 'error'

const FILL_PREF_KEY = 'photo3d-auto-fill'
const HQ_FILL_PREF_KEY = 'photo3d-hq-fill'
const PORTRAIT_FILL_PREF_KEY = 'photo3d-portrait-fill'
const LOCAL_API_PREF_KEY = 'photo3d-local-api-url'

export default function App() {
  const [phase, setPhase] = useState<AppPhase>('landing')
  const [profile, setProfile] = useState<DeviceProfile | null>(null)
  const [progress, setProgress] = useState<
    | DepthProgress
    | FillProgress
    | TripoProgress
    | CloudGlbProgress
    | LocalGlbProgress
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
  } | null>(null)
  const [fillMeta, setFillMeta] = useState<{
    modelId: string
    modelLabel: string
    approxMb: number
    device: string
    generative: boolean
    matteId: string
    matteLabel: string
    matteApproxMb: number
    hasMid: boolean
    higherQuality: boolean
    personPath: boolean
    oneTile: boolean
    tileContent: number
    tileCount: number
    fillPath: string
    personGateReason: string
  } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [exportingGlb, setExportingGlb] = useState(false)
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
  const [higherQuality, setHigherQuality] = useState(() => {
    try {
      return localStorage.getItem(HQ_FILL_PREF_KEY) === '1'
    } catch {
      return false
    }
  })
  /** Manual portrait override: auto | force | off */
  const [portraitFill, setPortraitFill] = useState<'auto' | 'force' | 'off'>(
    () => {
      try {
        const v = localStorage.getItem(PORTRAIT_FILL_PREF_KEY)
        if (v === 'force' || v === 'off' || v === 'auto') return v
      } catch {
        /* ignore */
      }
      return 'auto'
    },
  )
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
  const fillAbortRef = useRef<AbortController | null>(null)
  const meshAbortRef = useRef<AbortController | null>(null)
  const cloudAbortRef = useRef<AbortController | null>(null)
  const localAbortRef = useRef<AbortController | null>(null)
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
      })
      setMeta({
        model: 'demo',
        device: 'cpu',
        dtype: 'fp32',
        fileName: 'demo-solid.png',
      })
      setUseSolid(true)
      setPhase('explore')
      setFillToast('Dev fixture solid loaded — try Download GLB.')
    }, 0)
    return () => window.clearTimeout(id)
  }, [])

  const resetToLanding = useCallback(() => {
    cancelRef.current = true
    fillAbortRef.current?.abort()
    fillAbortRef.current = null
    meshAbortRef.current?.abort()
    meshAbortRef.current = null
    cloudAbortRef.current?.abort()
    cloudAbortRef.current = null
    localAbortRef.current?.abort()
    localAbortRef.current = null
    disposeIngested(imageRef.current)
    imageRef.current = null
    baseMeshRef.current = null
    setMesh(null)
    setMeta(null)
    setFillMeta(null)
    setSolidMeta(null)
    setCloudMeta((prev) => {
      if (prev?.objectUrl) URL.revokeObjectURL(prev.objectUrl)
      return null
    })
    setError(null)
    setUseLayers(true)
    setUseSolid(true)
    setUseGlb(true)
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
          softAlpha: fill.softAlpha,
          softAlphaWidth: base.depthWidth,
          softAlphaHeight: base.depthHeight,
          mid: fill.midLayer
            ? {
                texture: fill.midLayer.texture,
                depth: fill.midLayer.depth,
                depthWidth: fill.midLayer.depthWidth,
                depthHeight: fill.midLayer.depthHeight,
                drop: fill.midLayer.drop,
                dropWidth: fill.midLayer.dropWidth,
                dropHeight: fill.midLayer.dropHeight,
                worldScale: fill.midLayer.worldScale,
                coverage: fill.midLayer.coverage,
              }
            : undefined,
          modelLabel: fill.modelLabel,
          modelId: fill.modelId,
          approxMb: fill.approxMb,
          device: fill.device,
          generative: fill.generative,
          matteLabel: fill.matteLabel,
          matteId: fill.matteId,
        },
      }
      ;(next as ViewerMeshData & { maskPreview?: HTMLCanvasElement }).maskPreview =
        fill.maskPreview
      setMesh(next)
      setFillMeta({
        modelId: fill.modelId,
        modelLabel: fill.modelLabel,
        approxMb: fill.approxMb,
        device: fill.device,
        generative: fill.generative,
        matteId: fill.matteId,
        matteLabel: fill.matteLabel,
        matteApproxMb: fill.matteApproxMb,
        hasMid: Boolean(fill.midLayer),
        higherQuality: fill.higherQuality,
        personPath: fill.personPath,
        oneTile: fill.oneTile,
        tileContent: fill.tileContent,
        tileCount: fill.tileCount,
        fillPath: fill.fillPath,
        personGateReason: fill.personGate.reason,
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
        label: higherQuality
          ? 'Higher-quality fill (on-device, may take several minutes)…'
          : 'Fill stays on-device — detecting layers…',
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
          higherQuality,
          personGateMode: portraitFill,
          signal: ac.signal,
          onProgress: (p) => {
            if (!ac.signal.aborted) setProgress(p)
          },
        })
        if (ac.signal.aborted) return
        applyFillResult(source, fill)
        setPhase('explore')
        const midNote = fill.midLayer ? ' Mid-layer enabled.' : ''
        const pathNote = fill.personPath
          ? ' Person path (H1).'
          : ''
        setFillToast(
          fill.generative
            ? `Occlusion fill ready — orbit to reveal behind/side content.${pathNote}${midNote}`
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
    [profile, mesh, applyFillResult, higherQuality, portraitFill],
  )

  const runSolidMesh = useCallback(async () => {
    if (!profile || !mesh) return
    const iosExperimental = profile.isIOS
    if (!canRunTripoSR(profile, { allowIosExperimental: iosExperimental })) {
      setFillToast(tripoIosExperimentalHint())
      return
    }
    if (iosExperimental) {
      const ok = window.confirm(
        `${tripoIosExperimentalHint()}\n\nTry in-tab anyway? (Often reloads the page.) Prefer Local server 3D if your Mac Mini API is running.`,
      )
      if (!ok) return
    }

    meshAbortRef.current?.abort()
    const ac = new AbortController()
    meshAbortRef.current = ac
    setPhase('meshing')
    setProgress({
      stage: 'download',
      progress: 1,
      label: `Preparing TripoSR (~${tripoModelApproxMb()} MB on first visit)…`,
    })
    setFillToast(null)

    try {
      const gate = evaluatePersonGate(
        mesh.depth,
        mesh.depthWidth,
        mesh.depthHeight,
        mesh.textureSource,
        portraitFill,
      )
      const matteKind =
        gate.isPerson && canUseBiRefNet(profile) ? 'birefnet-lite' : 'u2netp'

      const solid = await generateTripoMesh(mesh.textureSource, profile, {
        signal: ac.signal,
        higherQuality,
        matteKind,
        allowIosExperimental: iosExperimental,
        onProgress: (p) => {
          if (!ac.signal.aborted) setProgress(p)
        },
      })

      if (ac.signal.aborted) return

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
      })
      setUseSolid(true)
      setPhase('explore')
      setFillToast(
        `3D model ready — drag for full 360° (${solid.triangleCount.toLocaleString()} tris).`,
      )
    } catch (err) {
      if (ac.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
        setPhase('explore')
        setFillToast('3D mesh cancelled — parallax view kept.')
        return
      }
      console.error(err)
      setPhase('explore')
      const detail =
        err instanceof Error
          ? err.message
          : '3D mesh failed — parallax / fill view kept (not a 360° model).'
      setFillToast(
        /parallax|Local server|Cloud GLB|refresh/i.test(detail)
          ? detail
          : `${detail} — still showing parallax/fill (not a full 360° model).`,
      )
    } finally {
      if (meshAbortRef.current === ac) meshAbortRef.current = null
    }
  }, [profile, mesh, higherQuality, portraitFill])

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
    setFillToast(null)

    try {
      const result = await generateCloudGlb(mesh.textureSource, {
        signal: ac.signal,
        higherQuality,
        onProgress: (prog) => {
          if (!ac.signal.aborted) setProgress(prog)
        },
      })
      if (ac.signal.aborted) {
        URL.revokeObjectURL(result.objectUrl)
        return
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
      setFillToast(
        `Cloud GLB ready — drag for full 360°${faces}. Photo was uploaded to Hugging Face.`,
      )
    } catch (err) {
      if (
        ac.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        setPhase('explore')
        setFillToast('Cloud GLB cancelled — local view kept.')
        return
      }
      console.error(err)
      setPhase('explore')
      setFillToast(
        err instanceof Error
          ? err.message
          : 'Cloud GLB failed — local view kept.',
      )
    } finally {
      if (cloudAbortRef.current === ac) cloudAbortRef.current = null
    }
  }, [mesh, higherQuality])

  const runLocalGlb = useCallback(async () => {
    if (!mesh) return
    const base = normalizeLocalApiBase(localApiUrl)
    if (!base) {
      setFillToast(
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
    setFillToast(null)

    try {
      const result = await generateLocalGlb(mesh.textureSource, base, {
        signal: ac.signal,
        resolution: higherQuality ? 128 : profile?.isMobile ? 72 : 96,
        onProgress: (prog) => {
          if (!ac.signal.aborted) setProgress(prog)
        },
      })
      if (ac.signal.aborted) {
        URL.revokeObjectURL(result.objectUrl)
        return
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
      setFillToast(
        `Local TripoSR GLB ready${secs} — same ONNX model as desktop. Photo stayed on your LAN.`,
      )
    } catch (err) {
      if (
        ac.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        setPhase('explore')
        setFillToast('Local 3D cancelled — view kept.')
        return
      }
      console.error(err)
      setPhase('explore')
      setFillToast(
        err instanceof Error ? err.message : 'Local 3D failed — view kept.',
      )
    } finally {
      if (localAbortRef.current === ac) localAbortRef.current = null
    }
  }, [mesh, localApiUrl, higherQuality, profile])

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
        const fileName = ingested.fileName
        // Drop ImageBitmap ASAP — textureSource owns pixels; keeps fill peak lower.
        disposeIngested(ingested)
        imageRef.current = null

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
          fileName,
        })
        setPhase('explore')

        if (autoFill) {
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

  const glbFileName = () =>
    `${(meta?.fileName || 'photo').replace(/\.[^.]+$/, '')}-photo3d.glb`

  const onDownloadSolidGlb = async () => {
    if (!mesh?.solid || exportingGlb) return
    setExportingGlb(true)
    try {
      const blob = await solidMeshToGlbBlob(mesh.solid)
      await downloadBlob(blob, glbFileName())
      setFillToast('GLB downloaded from on-device mesh.')
    } catch (err) {
      console.error(err)
      setFillToast(
        err instanceof Error ? err.message : 'GLB export failed.',
      )
    } finally {
      setExportingGlb(false)
    }
  }

  const cancelFill = () => {
    fillAbortRef.current?.abort()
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

  const toggleHigherQuality = () => {
    setHigherQuality((v) => {
      const next = !v
      try {
        localStorage.setItem(HQ_FILL_PREF_KEY, next ? '1' : '0')
      } catch {
        /* ignore */
      }
      return next
    })
  }

  const cyclePortraitFill = () => {
    setPortraitFill((v) => {
      const next = v === 'auto' ? 'force' : v === 'force' ? 'off' : 'auto'
      try {
        localStorage.setItem(PORTRAIT_FILL_PREF_KEY, next)
      } catch {
        /* ignore */
      }
      return next
    })
  }

  const hasLayers = Boolean(mesh?.layers)
  const hasSolid = Boolean(mesh?.solid)
  const hasGlb = Boolean(mesh?.glb)
  const showGlb = hasGlb && useGlb
  const showSolid = !showGlb && hasSolid && useSolid
  const canMesh = Boolean(
    profile &&
      canRunTripoSR(profile, { allowIosExperimental: profile.isIOS }),
  )
  const showLocalApi = Boolean(normalizeLocalApiBase(localApiUrl))
  const maskPreview = (
    mesh as (ViewerMeshData & { maskPreview?: HTMLCanvasElement }) | null
  )?.maskPreview

  return (
    <div className="app">
      {phase === 'landing' && (
        <UploadHero disabled={!profile} onFile={(f) => void runPipeline(f)} />
      )}

      {(phase === 'processing' ||
        phase === 'filling' ||
        phase === 'meshing' ||
        phase === 'clouding' ||
        phase === 'localing') && (
        <ProcessOverlay
          label={progress.label}
          progress={progress.progress}
          title={
            phase === 'filling'
              ? 'Filling occlusions'
              : phase === 'meshing'
                ? 'Building 3D model'
                : phase === 'clouding'
                  ? 'Cloud GLB conversion'
                  : phase === 'localing'
                    ? 'Local TripoSR (Mac Mini)'
                    : 'Building your space'
          }
          privacyNote={
            phase === 'clouding'
              ? 'Uploads your photo to the public Hunyuan3D-2 Hugging Face Space (free, no API key). Not private. Cancel keeps the local view.'
              : phase === 'localing'
                ? 'Same TripoSR ONNX as desktop — runs on your local API (LAN). Photo does not go to Hugging Face.'
                : phase === 'meshing'
                  ? profile?.isIOS
                    ? 'Experimental iPhone path — same ~485 MB TripoSR encoder; Safari often kills the tab while loading. Prefer Local server 3D.'
                    : 'On-device TripoSR — first run ~485 MB, then tiled densify (slow on mobile). Cancel keeps the parallax view.'
                  : phase === 'filling'
                    ? higherQuality
                      ? 'On-device only — higher quality may take several minutes. Cancel keeps the original mesh.'
                      : 'On-device only — your photo is never uploaded.'
                    : undefined
          }
          onCancel={
            phase === 'filling'
              ? cancelFill
              : phase === 'meshing'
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
            useSolid={showSolid}
            useGlb={showGlb}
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
                {showGlb
                  ? cloudMeta?.providerId === 'photo3d-local-api'
                    ? 'Drag for full 360° · local TripoSR (same model as desktop)'
                    : 'Drag for full 360° · cloud GLB from Hunyuan3D-2'
                  : showSolid
                    ? 'Drag for full 360° · scroll to dolly · generative mesh stays on-device'
                    : 'Drag to orbit · Local server / Cloud GLB / on-device 3D for full 360°'}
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
                      ? 'Same TripoSR ONNX as desktop, on your Mac Mini'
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
                  {profile?.isIOS ? 'On-device 3D (risky)' : 'On-device 3D'}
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
              {!hasLayers && !showSolid && !showGlb && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => void runFill()}
                >
                  Fill occlusions
                </button>
              )}
              {hasLayers && !showSolid && !showGlb && (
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
              {showGlb
                ? cloudMeta?.providerId === 'photo3d-local-api'
                  ? 'Local TripoSR ONNX (same model as desktop) via your Mac Mini / LAN API. Photo stayed on your network.'
                  : 'Cloud GLB via Hunyuan3D-2 on Hugging Face — photo was uploaded to a public Space. Free, no API key; HF queues/GPU limits apply. Not measured photogrammetry.'
                : showSolid
                ? 'Generative solid mesh (TripoSR) from one photo — invented unseen sides, full 360° orbit, all on-device. Download GLB for Quick Look / Blender. Not measured photogrammetry.'
                : hasLayers && useLayers
                  ? fillMeta?.personPath
                    ? fillMeta.hasMid
                      ? 'H1 person fill: stronger matte, clean hole, sequential invent, optional mid plane — all on-device.'
                      : 'H1 person fill: clean hole + sequential micro-tile invent across the silhouette. Photos never leave this browser.'
                    : fillMeta?.hasMid
                      ? 'Three-layer fill: soft matte FG, optional mid plane, and fuller body invent on the background — all on-device.'
                      : 'Fuller occlusion fill: soft subject matte + invented background across most of the silhouette. Photos never leave this browser.'
                  : profile?.isIOS
                    ? 'Parallax preview on iPhone. For desktop-quality TripoSR, set Local API URL (Mac Mini) below — Safari cannot hold the ~485 MB encoder reliably.'
                    : 'Parallax 3D from one photo. Use Local server 3D (same TripoSR), Cloud GLB, or on-device 3D — or Fill occlusions locally.'}
            </p>
            <label className="fill-pref local-api-pref">
              <span>Local API URL</span>
              <input
                type="url"
                inputMode="url"
                placeholder="http://192.168.x.x:8787"
                value={localApiUrl}
                onChange={(e) => onLocalApiUrlChange(e.target.value)}
                aria-label="Local Photo3D API base URL"
              />
              <span className="local-api-status" data-ok={localApiOk ? '1' : '0'}>
                {normalizeLocalApiBase(localApiUrl)
                  ? localApiOk
                    ? 'reachable'
                    : 'not reachable'
                  : 'optional'}
              </span>
            </label>
            {meta && (
              <p className="attribution">
                Depth: {meta.model.split('/').pop()} · {meta.dtype} · {meta.device}{' '}
                · Depth Anything V2 (Apache-2.0) via Transformers.js / ONNX
              </p>
            )}
            {solidMeta && (
              <p className="attribution">
                3D: {solidMeta.modelLabel} (~{solidMeta.approxMb} MB) ·{' '}
                {solidMeta.device} · res {solidMeta.resolution}³ ·{' '}
                {solidMeta.vertexCount.toLocaleString()} verts ·{' '}
                {solidMeta.triangleCount.toLocaleString()} tris · matte{' '}
                {solidMeta.matteLabel} · TripoSR (MIT) via ONNX Runtime Web
              </p>
            )}
            {cloudMeta && (
              <p className="attribution">
                {cloudMeta.providerId === 'photo3d-local-api' ? 'Local' : 'Cloud'}{' '}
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
            {fillMeta && (
              <p className="attribution">
                Matte: {fillMeta.matteLabel}
                {fillMeta.matteApproxMb > 0
                  ? ` (~${fillMeta.matteApproxMb} MB)`
                  : ''}{' '}
                · Fill: {fillMeta.modelLabel}
                {fillMeta.approxMb > 0 ? ` (~${fillMeta.approxMb} MB)` : ''} ·{' '}
                {fillMeta.device}
                {fillMeta.generative ? ' · LaMa (Apache-2.0)' : ''}
                {fillMeta.personPath ? ' · person-gate' : ''}
                {fillMeta.oneTile
                  ? ' · one-tile'
                  : fillMeta.tileCount > 1
                    ? ` · seq-tiles ${fillMeta.tileContent}px×${fillMeta.tileCount}`
                    : fillMeta.tileContent > 0
                      ? ` · tile ${fillMeta.tileContent}px`
                      : ''}
                {fillMeta.hasMid ? ' · mid-layer' : ''}
                {fillMeta.higherQuality ? ' · higher quality' : ''} ·{' '}
                {fillMeta.fillPath} · on-device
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
            <p className="attribution fill-pref">
              <label>
                <input
                  type="checkbox"
                  checked={higherQuality}
                  onChange={toggleHigherQuality}
                />{' '}
                Higher quality fill (slower; more sequential micro-tiles on phone)
              </label>
            </p>
            <p className="attribution fill-pref">
              <button
                type="button"
                className="btn ghost"
                onClick={cyclePortraitFill}
              >
                Portrait fill:{' '}
                {portraitFill === 'auto'
                  ? 'auto'
                  : portraitFill === 'force'
                    ? 'force on'
                    : 'off'}
              </button>
              <span>
                {' '}
                (auto gate → BiRefNet H1; force/off override)
              </span>
            </p>
          </footer>
        </section>
      )}
    </div>
  )
}
