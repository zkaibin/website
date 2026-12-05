import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react'
import UploadHero from './components/UploadHero'
import ProcessOverlay from './components/ProcessOverlay'
import DebugOverlay from './components/DebugOverlay'
import ModeSwitch, { type AppMode } from './components/ModeSwitch'
import DepthViewer, {
  type DepthViewerHandle,
  type ViewerMeshData,
} from './components/DepthViewer'
import {
  DEFAULT_STUDIO_LOOKDEV,
  type StudioLightPreset,
  type StudioLookDev,
  type StudioShadingMode,
} from './components/studioLookDev'
import {
  detectDevice,
  summarizeDeviceProfile,
  tierForProfile,
  type DeviceProfile,
} from './lib/device'
import {
  disposeIngested,
  type IngestedImage,
} from './lib/ingest'
import type { DepthProgress } from './lib/depth'
import {
  canRunTripoSR,
  generateTripoMesh,
  tripoModelApproxMb,
  type TripoProgress,
} from './lib/tripoSR'
import { solidMeshToGlbBlob } from './lib/glbExport'
import { inspectGlb, isGlbFile } from './lib/glbLoad'
import {
  disposePhoto3dViewSet,
  ingestPhoto3dViews,
  type Photo3dViewSet,
} from './lib/multiViewIngest'
import { downloadBlob } from './lib/capture'
import { preferredMatteKind } from './lib/matte'
import { releaseCanvas, settleMemory } from './lib/memory'
import {
  beginRunBreadcrumb,
  clearCrashBreadcrumb,
  finishRunBreadcrumb,
  formatCrashReport,
  isDebugOverlayEnabled,
  readInterruptedCrashBreadcrumb,
  updateStageBreadcrumb,
  type StageBreadcrumb,
} from './lib/diagnostics'

const SpaceApp = lazy(() => import('./space/SpaceApp'))
const PaperToolsApp = lazy(() => import('./paper/PaperToolsApp'))

function readInitialMode(): AppMode {
  if (typeof window === 'undefined') return 'photo'
  const m = new URLSearchParams(window.location.search).get('mode')
  if (m === 'space') return 'space'
  if (m === 'paper' || m === 'tools') return 'paper'
  return 'photo'
}

type AppPhase =
  | 'landing'
  | 'processing'
  | 'explore'
  | 'meshing'
  | 'error'

export default function App() {
  const [appMode, setAppMode] = useState<AppMode>(readInitialMode)
  const [phase, setPhase] = useState<AppPhase>('landing')
  const [profile, setProfile] = useState<DeviceProfile | null>(null)
  const [progress, setProgress] = useState<DepthProgress | TripoProgress>({
    stage: 'download',
    progress: 0,
    label: 'Preparing…',
  })
  const [mesh, setMesh] = useState<ViewerMeshData | null>(null)
  const [useSolid, setUseSolid] = useState(true)
  const [lookDev, setLookDev] = useState<StudioLookDev>(DEFAULT_STUDIO_LOOKDEV)
  const [showStudioPanel, setShowStudioPanel] = useState(false)
  const [playGlbAnim, setPlayGlbAnim] = useState(false)
  const [glbReturnMode, setGlbReturnMode] = useState<AppMode>('photo')
  const [solidMeta, setSolidMeta] = useState<{
    modelId: string
    modelLabel: string
    approxMb: number
    device: string
    matteLabel: string
    resolution: number
    vertexCount: number
    triangleCount: number
    rawTriangleCount?: number
    hasPbrMaps?: boolean
    chunkCount: number
  } | null>(null)
  const [meta, setMeta] = useState<{
    model: string
    device: string
    dtype: string
    fileName: string
    tiled: boolean
    chunkCount: number
  } | null>(null)
  const [fileName, setFileName] = useState('photo.jpg')
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [exportingGlb, setExportingGlb] = useState(false)
  const [statusToast, setStatusToast] = useState<string | null>(null)
  const [crashBanner, setCrashBanner] = useState<StageBreadcrumb | null>(() =>
    readInterruptedCrashBreadcrumb(),
  )
  const [copiedCrash, setCopiedCrash] = useState(false)
  const [showDebug] = useState(() => isDebugOverlayEnabled())

  const imageRef = useRef<IngestedImage | null>(null)
  /** Aux orbit canvases kept for multi-view back/side texture bake */
  const auxViewsRef = useRef<HTMLCanvasElement[]>([])
  const depthLoadedRef = useRef(false)
  const cancelRef = useRef(false)
  const depthAbortRef = useRef<AbortController | null>(null)
  const meshAbortRef = useRef<AbortController | null>(null)
  const viewerRef = useRef<DepthViewerHandle>(null)

  const clearAuxViews = useCallback(() => {
    for (const c of auxViewsRef.current) releaseCanvas(c)
    auxViewsRef.current = []
  }, [])

  useEffect(() => {
    void detectDevice().then(setProfile)
  }, [])

  useEffect(() => {
    if (!statusToast) return
    const t = window.setTimeout(() => setStatusToast(null), 4200)
    return () => window.clearTimeout(t)
  }, [statusToast])

  /** Dev-only: `?demoSolid=1` injects a baked PBR solid so Studio look-dev & Download GLB can be exercised. */
  useEffect(() => {
    if (!import.meta.env.DEV) return
    if (!new URLSearchParams(window.location.search).has('demoSolid')) return

    let cancelled = false
    void (async () => {
      const [{ marchingCubesBox }, { buildTexturedMesh }] = await Promise.all([
        import('./lib/marchingCubes'),
        import('./lib/meshPostProcess'),
      ])
      if (cancelled) return

      const n = 34
      const vol = new Float32Array(n * n * n)
      const slice = n * n
      for (let z = 0; z < n; z++) {
        const wz = -0.87 + (z / (n - 1)) * 1.74
        for (let y = 0; y < n; y++) {
          const wy = -0.87 + (y / (n - 1)) * 1.74
          for (let x = 0; x < n; x++) {
            const wx = -0.87 + (x / (n - 1)) * 1.74
            const body = 80 * (0.62 - Math.hypot(wx, wy, wz + 0.14))
            const head = 80 * (0.48 - Math.hypot(wx - 0.04, wy, wz - 0.34))
            vol[z * slice + y * n + x] = Math.max(body, head)
          }
        }
      }
      const mc = marchingCubesBox(vol, n, n, n, 20, -0.87, -0.87, -0.87, 1.74 / (n - 1))
      const rawVerts = mc.positions.length / 3
      const tripoColors = new Float32Array(rawVerts * 3)
      for (let i = 0; i < rawVerts; i++) {
        const z = mc.positions[i * 3 + 2]!
        const isHead = z > 0.1
        tripoColors[i * 3] = isHead ? 0.82 : 0.34
        tripoColors[i * 3 + 1] = isHead ? 0.62 : 0.56
        tripoColors[i * 3 + 2] = isHead ? 0.52 : 0.78
      }
      const projSize = 256
      const projRgb = new Uint8Array(projSize * projSize * 3)
      const projAlpha = new Uint8Array(projSize * projSize)
      const focal = 0.5 / Math.tan((40 * Math.PI) / 360)
      for (let i = 0; i < rawVerts; i++) {
        const x = mc.positions[i * 3]!
        const y = mc.positions[i * 3 + 1]!
        const z = mc.positions[i * 3 + 2]!
        const u = 0.5 + (y / (1.9 - x)) * focal
        const v = 0.5 + (-z / (1.9 - x)) * focal
        const px = Math.max(0, Math.min(projSize - 1, Math.round(u * (projSize - 1))))
        const py = Math.max(0, Math.min(projSize - 1, Math.round(v * (projSize - 1))))
        const isHead = z > 0.1
        for (let dy = -3; dy <= 3; dy++) {
          for (let dx = -3; dx <= 3; dx++) {
            const nx = px + dx
            const ny = py + dy
            if (nx < 0 || ny < 0 || nx >= projSize || ny >= projSize) continue
            const idx = ny * projSize + nx
            const weave = (nx + ny) % 4 < 2 ? 1.0 : 0.9
            projAlpha[idx] = 255
            projRgb[idx * 3] = Math.round((isHead ? 228 : 88) * weave)
            projRgb[idx * 3 + 1] = Math.round((isHead ? 172 : 168) * weave)
            projRgb[idx * 3 + 2] = Math.round((isHead ? 142 : 216) * weave)
          }
        }
      }

      const baked = buildTexturedMesh({
        positionsNative: mc.positions,
        indices: mc.indices,
        tripoColors,
        projRgb,
        projAlpha,
        projSize,
        atlasSize: 512,
        targetTriangles: 1400,
      })
      if (cancelled) return

      const c = document.createElement('canvas')
      c.width = 64
      c.height = 64
      const ctx = c.getContext('2d')
      if (ctx) {
        ctx.fillStyle = '#1a2230'
        ctx.fillRect(0, 0, 64, 64)
      }
      const depth = new Float32Array(8 * 8).fill(0.5)

      setFileName('demo-solid.png')
      setMesh({
        depth,
        depthWidth: 8,
        depthHeight: 8,
        textureSource: c,
        meshGrid: 32,
        solid: {
          positions: baked.positions,
          normals: baked.normals,
          tangents: baked.tangents,
          uvs: baked.uvs,
          colors: baked.colors,
          indices: baked.indices,
          atlasRgba: baked.atlasRgba,
          normalRgba: baked.normalRgba,
          ormRgba: baked.ormRgba,
          atlasSize: baked.atlasSize,
          alreadyYUp: true,
          resolution: 34,
          modelLabel: 'Demo PBR solid (dev)',
          modelId: 'demo/solid',
          approxMb: 0,
          device: 'cpu',
          matteLabel: 'synthetic',
          vertexCount: baked.positions.length / 3,
          triangleCount: baked.indices.length / 3,
          rawTriangleCount: baked.rawTriangleCount,
          chunkCount: 1,
        },
      })
      setSolidMeta({
        modelId: 'demo/solid',
        modelLabel: 'Demo PBR solid (dev)',
        approxMb: 0,
        device: 'cpu',
        matteLabel: 'synthetic',
        resolution: 34,
        vertexCount: baked.positions.length / 3,
        triangleCount: baked.indices.length / 3,
        rawTriangleCount: baked.rawTriangleCount,
        hasPbrMaps: true,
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
      setStatusToast('Dev PBR fixture loaded — try Studio look-dev & Download GLB.')
    })()

    return () => {
      cancelled = true
    }
  }, [])

  const resetToLanding = useCallback(() => {
    cancelRef.current = true
    depthAbortRef.current?.abort()
    depthAbortRef.current = null
    meshAbortRef.current?.abort()
    meshAbortRef.current = null
    finishRunBreadcrumb('cancelled', 'Reset to landing')
    disposeIngested(imageRef.current)
    imageRef.current = null
    clearAuxViews()
    setMesh((prev) => {
      releaseCanvas(prev?.textureSource)
      return null
    })
    setMeta(null)
    setSolidMeta(null)
    setError(null)
    setUseSolid(true)
    setShowStudioPanel(false)
    setPlayGlbAnim(false)
    setPhase('landing')
    if (glbReturnMode === 'space') {
      setGlbReturnMode('photo')
      setAppMode('space')
      try {
        const url = new URL(window.location.href)
        url.searchParams.set('mode', 'space')
        window.history.replaceState(null, '', url.toString())
      } catch {
        /* ignore */
      }
    }
  }, [clearAuxViews, glbReturnMode])

  const runDepthOnTexture = useCallback(
    async (
      source: HTMLCanvasElement,
      sourceName: string,
      activeProfile: DeviceProfile,
    ) => {
      depthAbortRef.current?.abort()
      const ac = new AbortController()
      depthAbortRef.current = ac
      cancelRef.current = false

      beginRunBreadcrumb({
        kind: 'depth',
        stage: 'depth:start',
        detail: activeProfile.useTiledDepth
          ? 'Tiled isolated-worker depth'
          : 'Single-pass depth',
        deviceSummary: summarizeDeviceProfile(activeProfile),
        ep: activeProfile.forceWasmML ? 'wasm' : 'webgpu|wasm',
      })

      setPhase('processing')
      setProgress({
        stage: 'download',
        progress: 2,
        label: 'Loading depth estimation module…',
      })

      try {
        const { estimateDepth, modelApproxMb, modelLabel } = await import(
          './lib/depth'
        )
        depthLoadedRef.current = true

        const preferred = tierForProfile(activeProfile)
        setProgress({
          stage: 'download',
          progress: 4,
          label: `Loading ${modelLabel(preferred)} (~${modelApproxMb(preferred)} MB on first visit)…`,
        })

        const depth = await estimateDepth(
          source,
          activeProfile,
          preferred,
          (p) => {
            if (!ac.signal.aborted && !cancelRef.current) setProgress(p)
          },
          ac.signal,
        )

        if (ac.signal.aborted || cancelRef.current) {
          throw new DOMException('Aborted', 'AbortError')
        }

        updateStageBreadcrumb('depth:mount-viewer', 'Mounting parallax WebGL viewer')
        setMesh((prev) =>
          prev
            ? {
                ...prev,
                depth: depth.depth,
                depthWidth: depth.width,
                depthHeight: depth.height,
                meshGrid: activeProfile.meshGrid,
              }
            : {
                depth: depth.depth,
                depthWidth: depth.width,
                depthHeight: depth.height,
                textureSource: source,
                meshGrid: activeProfile.meshGrid,
              },
        )
        setMeta({
          model: depth.modelId,
          device: depth.device,
          dtype: depth.dtype,
          fileName: sourceName,
          tiled: depth.tiled,
          chunkCount: depth.chunkCount,
        })
        finishRunBreadcrumb(
          'completed',
          `${depth.width}×${depth.height} (${depth.chunkCount} chunk${depth.chunkCount === 1 ? '' : 's'})`,
        )
        setPhase('explore')
      } catch (err) {
        if (
          ac.signal.aborted ||
          cancelRef.current ||
          (err instanceof DOMException && err.name === 'AbortError')
        ) {
          finishRunBreadcrumb('cancelled', 'Depth cancelled')
          if (mesh) {
            setPhase('explore')
            setStatusToast('Depth parallax cancelled — photo preview kept.')
          } else {
            setPhase('landing')
          }
          return
        }
        console.error(err)
        const msg =
          err instanceof Error
            ? err.message
            : 'Something went wrong while estimating depth.'
        finishRunBreadcrumb('error', msg)
        if (mesh) {
          setPhase('explore')
          setStatusToast(`Depth parallax failed: ${msg}`)
        } else {
          setError(msg)
          setPhase('error')
        }
      } finally {
        if (depthAbortRef.current === ac) depthAbortRef.current = null
      }
    },
    [mesh],
  )

  const runSolidMesh = useCallback(async () => {
    if (!profile || !mesh || !mesh.textureSource) return
    if (!canRunTripoSR(profile)) {
      setStatusToast(
        'This device reports less than 2 GB RAM, which is not enough for on-device 3D mesh generation. Try Depth parallax instead.',
      )
      return
    }

    meshAbortRef.current?.abort()
    const ac = new AbortController()
    meshAbortRef.current = ac

    beginRunBreadcrumb({
      kind: 'tripo',
      stage: 'tripo:webgl-release',
      detail: 'Unmounting viewer & releasing WebGL context',
      deviceSummary: summarizeDeviceProfile(profile),
      ep: profile.forceWasmML ? 'wasm' : 'webgpu|wasm',
    })

    setPhase('meshing')
    setProgress({
      stage: 'matte',
      progress: 1,
      label: `Preparing chunked on-device 3D (~${tripoModelApproxMb()} MB on first visit)…`,
    })
    setStatusToast(null)

    try {
      await settleMemory(
        profile.isIOS || profile.isMobile,
        profile.isIOS ? 180 : 32,
      )
      if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError')

      const matteKind = preferredMatteKind(profile)

      const solid = await generateTripoMesh(mesh.textureSource, profile, {
        signal: ac.signal,
        matteKind,
        auxSources: auxViewsRef.current,
        onBeforeStart: async () => {
          if (depthLoadedRef.current) {
            const { disposeDepth } = await import('./lib/depth')
            await disposeDepth()
          }
        },
        onProgress: (p) => {
          if (!ac.signal.aborted) setProgress(p)
        },
      })

      if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError')

      updateStageBreadcrumb(
        'tripo:viewer-mount',
        `Mounting 3D mesh (${solid.triangleCount.toLocaleString()} tris)`,
      )

      setMesh((prev) =>
        prev
          ? {
              ...prev,
              solid: {
                positions: solid.positions,
                normals: solid.normals,
                tangents: solid.tangents,
                uvs: solid.uvs,
                colors: solid.colors,
                indices: solid.indices,
                atlasRgba: solid.atlasRgba,
                normalRgba: solid.normalRgba,
                ormRgba: solid.ormRgba,
                atlasSize: solid.atlasSize,
                alreadyYUp: solid.alreadyYUp,
                resolution: solid.resolution,
                modelLabel: solid.label,
                modelId: solid.modelId,
                approxMb: solid.approxMb,
                device: solid.device,
                matteLabel: solid.matteLabel,
                vertexCount: solid.vertexCount,
                triangleCount: solid.triangleCount,
                rawTriangleCount: solid.rawTriangleCount,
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
        rawTriangleCount: solid.rawTriangleCount,
        hasPbrMaps: Boolean(solid.normalRgba && solid.ormRgba),
        chunkCount: solid.chunkCount,
      })
      setUseSolid(true)
      finishRunBreadcrumb(
        'completed',
        `${solid.vertexCount.toLocaleString()} verts · ${solid.triangleCount.toLocaleString()} tris`,
      )
      setPhase('explore')
      setStatusToast(
        `3D model ready — drag for full 360° (${solid.triangleCount.toLocaleString()} tris).`,
      )
    } catch (err) {
      if (
        ac.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        finishRunBreadcrumb('cancelled', 'On-device 3D cancelled')
        setPhase('explore')
        setStatusToast('3D mesh cancelled — view kept.')
        return
      }
      console.error(err)
      const detail =
        err instanceof Error
          ? err.message
          : '3D mesh failed — view kept (not a 360° model).'
      finishRunBreadcrumb('error', detail)
      setPhase('explore')
      setStatusToast(
        /parallax|refresh/i.test(detail)
          ? detail
          : `${detail} — still showing preview (not a full 360° model).`,
      )
    } finally {
      if (meshAbortRef.current === ac) meshAbortRef.current = null
    }
  }, [profile, mesh])

  const openGlbFile = useCallback(async (file: File, fromMode: AppMode = 'photo') => {
    cancelRef.current = false
    setError(null)
    setSolidMeta(null)
    setMeta(null)
    setCrashBanner(null)
    setPlayGlbAnim(false)
    setShowStudioPanel(false)
    setLookDev(DEFAULT_STUDIO_LOOKDEV)
    setGlbReturnMode(fromMode)
    setAppMode('photo')
    try {
      const url = new URL(window.location.href)
      url.searchParams.delete('mode')
      window.history.replaceState(null, '', url.toString())
    } catch {
      /* ignore */
    }

    setPhase('processing')
    setProgress({
      stage: 'download',
      progress: 15,
      label: `Loading ${file.name || 'model.glb'}…`,
    })

    disposeIngested(imageRef.current)
    imageRef.current = null
    clearAuxViews()
    setMesh((prev) => {
      releaseCanvas(prev?.textureSource)
      return null
    })

    try {
      const buf = await file.arrayBuffer()
      if (cancelRef.current) return
      const bytes = new Uint8Array(buf)
      const inspection = inspectGlb(bytes)
      const name = file.name || 'model.glb'
      setFileName(name)
      setMesh({
        depth: null,
        depthWidth: 0,
        depthHeight: 0,
        textureSource: null,
        meshGrid: 0,
        glb: {
          bytes,
          fileName: name,
          inspection,
        },
      })
      setUseSolid(true)
      setPhase('explore')
      const kindLabel = inspection.isSpaceScene
        ? '3D Space .glb loaded — drag to orbit'
        : '3D model .glb loaded — drag for full 360°'
      setStatusToast(
        `${kindLabel} (${inspection.triangleCount.toLocaleString()} tris).`,
      )
    } catch (err) {
      if (cancelRef.current) return
      console.error(err)
      setError(
        err instanceof Error ? err.message : 'Could not open this .glb file.',
      )
      setPhase('error')
    }
  }, [clearAuxViews])

  const runPipeline = useCallback(
    async (files: File[]) => {
      if (!profile || files.length === 0) return
      if (files.length === 1 && (await isGlbFile(files[0]!))) {
        await openGlbFile(files[0]!, 'photo')
        return
      }
      cancelRef.current = false
      setGlbReturnMode('photo')
      setPlayGlbAnim(false)
      setError(null)
      setSolidMeta(null)
      setMeta(null)
      setCrashBanner(null)
      clearCrashBreadcrumb()
      setPhase('processing')
      setProgress({
        stage: 'download',
        progress: 1,
        label:
          files.length > 1 || files.some((f) => f.type.startsWith('video/'))
            ? 'Reading multi-view upload…'
            : 'Reading photo…',
      })

      disposeIngested(imageRef.current)
      imageRef.current = null
      clearAuxViews()
      setMesh((prev) => {
        releaseCanvas(prev?.textureSource)
        return null
      })

      let views: Photo3dViewSet | null = null
      try {
        views = await ingestPhoto3dViews(files, {
          maxEdge: profile.maxTextureEdge,
          isIOS: profile.isIOS,
          onProgress: (p) => {
            if (!cancelRef.current) {
              setProgress({
                stage: 'download',
                progress: Math.max(1, Math.min(40, p.progress * 0.4)),
                label: p.label,
              })
            }
          },
        })
        if (cancelRef.current) {
          disposePhoto3dViewSet(views)
          return
        }

        const textureSource = views.heroCanvas
        const name = views.heroFileName
        const viewNotice = views.notice
        // Transfer ownership: Hero → mesh.textureSource, aux → auxViewsRef.
        auxViewsRef.current = views.auxCanvases
        views = null

        setFileName(name)
        if (auxViewsRef.current.length > 0) {
          setStatusToast(
            viewNotice ??
              `Using ${1 + auxViewsRef.current.length} views — extras refine back/side .glb colour.`,
          )
        }

        // iPhone/iOS lazy depth: skip loading the 140 MB depth model until explicitly
        // requested so On-device 3D launches with 0 MB of depth WASM & WebGL.
        if (profile.lazyDepth) {
          setMesh({
            depth: null,
            depthWidth: 0,
            depthHeight: 0,
            textureSource,
            meshGrid: profile.meshGrid,
          })
          setPhase('explore')
          return
        }

        // Desktop: keep instant parallax depth preview via lazily imported isolated worker.
        await runDepthOnTexture(textureSource, name, profile)
      } catch (err) {
        if (cancelRef.current) return
        disposePhoto3dViewSet(views)
        clearAuxViews()
        console.error(err)
        setError(
          err instanceof Error
            ? err.message
            : 'Something went wrong while reading this upload.',
        )
        setPhase('error')
      }
    },
    [clearAuxViews, openGlbFile, profile, runDepthOnTexture],
  )

  const onSave = async () => {
    if (!viewerRef.current || saving) return
    setSaving(true)
    try {
      const base = (meta?.fileName || fileName).replace(/\.[^.]+$/, '') || 'photo'
      await viewerRef.current.saveView(`${base}-photo3d.png`)
    } finally {
      setSaving(false)
    }
  }

  const glbFileName = () =>
    `${(meta?.fileName || fileName || 'photo').replace(/\.[^.]+$/, '')}-photo3d.glb`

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

  const cancelProcessing = () => {
    cancelRef.current = true
    depthAbortRef.current?.abort()
    if (!mesh) resetToLanding()
  }

  const onCopyCrashReport = async () => {
    if (!crashBanner) return
    try {
      await navigator.clipboard.writeText(formatCrashReport(crashBanner))
      setCopiedCrash(true)
      window.setTimeout(() => setCopiedCrash(false), 2000)
    } catch {
      /* ignore */
    }
  }

  const onDismissCrashBanner = () => {
    clearCrashBreadcrumb()
    setCrashBanner(null)
  }

  const switchMode = useCallback((next: AppMode) => {
    setAppMode(next)
    try {
      const url = new URL(window.location.href)
      if (next === 'photo') url.searchParams.delete('mode')
      else url.searchParams.set('mode', next)
      window.history.replaceState(null, '', url.toString())
    } catch {
      /* ignore */
    }
  }, [])

  const hasGlb = Boolean(mesh?.glb)
  const hasDepth = Boolean(mesh?.depth)
  const hasSolid = Boolean(mesh?.solid)
  const showSolid = (hasSolid && useSolid) || hasGlb
  const isGlbSpaceScene = Boolean(mesh?.glb?.inspection.isSpaceScene)
  const hasGlbAnimation = Boolean(mesh?.glb?.inspection.hasAnimation)
  const canMesh = Boolean(profile && canRunTripoSR(profile) && mesh?.textureSource)

  if (appMode === 'space') {
    return (
      <div className="app">
        {showDebug && <DebugOverlay profile={profile} phase="space" />}
        <Suspense
          fallback={
            <ProcessOverlay
              title="Loading 3D Space"
              label="Initializing Gaussian Splatting viewer…"
              progress={35}
              onCancel={() => switchMode('photo')}
            />
          }
        >
          <SpaceApp
            profile={profile}
            onSwitchMode={switchMode}
            onOpenGlb={(f) => void openGlbFile(f, 'space')}
          />
        </Suspense>
      </div>
    )
  }

  if (appMode === 'paper') {
    return (
      <div className="app">
        {showDebug && <DebugOverlay profile={profile} phase="paper" />}
        <Suspense
          fallback={
            <ProcessOverlay
              title="Loading Paper Tools"
              label="Initializing worksheet cleaner & PDF studio…"
              progress={45}
              onCancel={() => switchMode('photo')}
            />
          }
        >
          <PaperToolsApp
            profile={profile}
            onSwitchMode={switchMode}
          />
        </Suspense>
      </div>
    )
  }

  return (
    <div className="app">
      {showDebug && <DebugOverlay profile={profile} phase={phase} />}

      {phase === 'landing' && (
        <>
          <ModeSwitch activeMode="photo" onSelectMode={switchMode} />
          {crashBanner && (
            <div className="crash-banner" role="alert">
              <div className="crash-banner-text">
                <strong>Last run crashed at: {crashBanner.stage}</strong>
                <span>
                  {crashBanner.detail
                    ? ` — ${crashBanner.detail}`
                    : ''}
                  {crashBanner.activeWorker !== 'none'
                    ? ` (worker: ${crashBanner.activeWorker})`
                    : ''}
                </span>
              </div>
              <div className="crash-banner-actions">
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => void onCopyCrashReport()}
                >
                  {copiedCrash ? 'Copied' : 'Copy report'}
                </button>
                <button
                  type="button"
                  className="btn ghost"
                  onClick={onDismissCrashBanner}
                >
                  Dismiss
                </button>
              </div>
            </div>
          )}
          <UploadHero disabled={!profile} onFiles={(f) => void runPipeline(f)} />
        </>
      )}

      {(phase === 'processing' || phase === 'meshing') && (
        <ProcessOverlay
          label={progress.label}
          progress={progress.progress}
          title={
            phase === 'meshing' ? 'Building 3D model' : 'Building depth preview'
          }
          privacyNote={
            phase === 'meshing'
              ? profile?.isIOS
                ? 'Isolated per-stage workers (256³ desktop quality) — each model frees its WASM heap before the next stage. Cancel keeps your photo.'
                : 'On-device TripoSR (256³ chunked in isolated workers) — first run ~462 MB, stays in your browser. Cancel keeps the preview.'
              : profile?.useTiledDepth
                ? 'Chunked on-device depth in an isolated worker — freed immediately when done.'
                : 'On-device depth estimation — your photo is never uploaded.'
          }
          onCancel={phase === 'meshing' ? cancelMeshing : cancelProcessing}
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
            lookDev={lookDev}
            playAnimation={playGlbAnim}
            onAnimationStop={() => setPlayGlbAnim(false)}
            onError={(msg) => {
              setError(msg)
              setPhase('error')
            }}
          />

          <header className="explore-bar">
            <div className="explore-brand">
              <span className="explore-logo">Photo3D</span>
              <span className="explore-hint">
                {hasGlb
                  ? isGlbSpaceScene
                    ? 'Drag to orbit 3D Space .glb · scroll to zoom · right-drag to pan'
                    : 'Drag for full 360° · scroll to dolly · saved .glb on Studio turntable'
                  : showSolid
                    ? 'Drag for full 360° · scroll to dolly · PBR turntable grounded on y=0'
                    : hasDepth
                      ? 'Drag to orbit · use On-device 3D for full 360°'
                      : 'Photo ready (0 MB ML loaded) · pick On-device 3D or Depth parallax'}
              </span>
            </div>
            <div className="explore-actions">
              {canMesh && !hasSolid && !hasGlb && (
                <button
                  type="button"
                  className="btn primary"
                  onClick={() => void runSolidMesh()}
                >
                  On-device 3D
                </button>
              )}
              {hasGlbAnimation && (
                <button
                  type="button"
                  className={`btn ghost ${playGlbAnim ? 'is-active' : ''}`}
                  onClick={() => setPlayGlbAnim((v) => !v)}
                >
                  {playGlbAnim ? 'Pause path' : 'Play camera path'}
                </button>
              )}
              {showSolid && (
                <button
                  type="button"
                  className={`btn ghost ${showStudioPanel ? 'is-active' : ''}`}
                  onClick={() => setShowStudioPanel((v) => !v)}
                >
                  Studio
                </button>
              )}
              {hasSolid && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => void onDownloadSolidGlb()}
                  disabled={exportingGlb}
                >
                  {exportingGlb ? 'Exporting GLB…' : 'Download GLB'}
                </button>
              )}
              {hasSolid && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => setUseSolid((v) => !v)}
                >
                  {useSolid
                    ? hasDepth
                      ? 'Use parallax view'
                      : 'Use photo preview'
                    : 'Use on-device 3D'}
                </button>
              )}
              {!hasDepth && !showSolid && !hasGlb && profile && mesh.textureSource && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() =>
                    mesh.textureSource &&
                    void runDepthOnTexture(mesh.textureSource, fileName, profile)
                  }
                >
                  Depth parallax
                </button>
              )}
              {(hasDepth || showSolid) && (
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => viewerRef.current?.resetCamera()}
                >
                  Reset view
                </button>
              )}
              <button
                type="button"
                className="btn ghost"
                onClick={resetToLanding}
              >
                {hasGlb
                  ? glbReturnMode === 'space'
                    ? 'Back to 3D Space'
                    : 'New file'
                  : 'New photo'}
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

          {showSolid && showStudioPanel && (
            <aside className="studio-panel" aria-label="Studio look-dev controls">
              <div className="studio-row">
                <span className="studio-label">Shading</span>
                <div className="studio-pills">
                  {(
                    [
                      ['pbr', 'PBR'],
                      ['clay', 'Clay'],
                      ['normal', 'Normal'],
                      ['wireframe', 'Wire'],
                    ] as Array<[StudioShadingMode, string]>
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      className={`btn ghost studio-pill ${lookDev.shading === id ? 'is-active' : ''}`}
                      onClick={() =>
                        setLookDev((prev) => ({ ...prev, shading: id }))
                      }
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="studio-row">
                <span className="studio-label">Lighting</span>
                <div className="studio-pills">
                  {(
                    [
                      ['studio', 'Studio'],
                      ['dramatic', 'Dramatic'],
                      ['daylight', 'Daylight'],
                    ] as Array<[StudioLightPreset, string]>
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      className={`btn ghost studio-pill ${lookDev.lightPreset === id ? 'is-active' : ''}`}
                      onClick={() =>
                        setLookDev((prev) => ({ ...prev, lightPreset: id }))
                      }
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <label className="studio-slider">
                <span>Light angle</span>
                <input
                  type="range"
                  min={0}
                  max={360}
                  step={5}
                  value={lookDev.lightAngleDeg}
                  onChange={(e) =>
                    setLookDev((prev) => ({
                      ...prev,
                      lightAngleDeg: Number(e.target.value),
                    }))
                  }
                />
                <span className="studio-val">{lookDev.lightAngleDeg}°</span>
              </label>

              <label className="studio-slider">
                <span>Exposure</span>
                <input
                  type="range"
                  min={0.7}
                  max={1.45}
                  step={0.05}
                  value={lookDev.exposure}
                  onChange={(e) =>
                    setLookDev((prev) => ({
                      ...prev,
                      exposure: Number(e.target.value),
                    }))
                  }
                />
                <span className="studio-val">{lookDev.exposure.toFixed(2)}</span>
              </label>

              {!isGlbSpaceScene && (
                <label className="studio-toggle">
                  <input
                    type="checkbox"
                    checked={lookDev.showShadows}
                    onChange={(e) =>
                      setLookDev((prev) => ({
                        ...prev,
                        showShadows: e.target.checked,
                      }))
                    }
                  />
                  <span>Studio floor shadows</span>
                </label>
              )}
            </aside>
          )}

          {statusToast && (
            <div className="status-toast" role="status">
              {statusToast}
            </div>
          )}

          <footer className="explore-footer">
            <p>
              {hasGlb
                ? isGlbSpaceScene
                  ? 'Local 3D Space .glb scene loaded in-browser (never uploaded). Use Studio to inspect Clay, Normal, or Wireframe.'
                  : 'Local .glb model loaded in-browser (never uploaded). Use Studio to adjust PBR lighting, Clay, Normal, or Wireframe.'
                : showSolid
                  ? 'Blender-ready PBR solid mesh (QEM topology, tangent-space normal + ORM maps, grounded y=0). Download GLB for Blender / Quick Look.'
                  : hasDepth
                    ? 'Parallax depth preview built on-device. Choose On-device 3D (private, 256³ isolated workers) for full 360° viewing.'
                    : 'Depth model is deferred on iOS to save ~400 MB WASM heap. Tap On-device 3D or Depth parallax.'}
            </p>
            {mesh.glb && (
              <p className="attribution">
                GLB: {mesh.glb.fileName} ·{' '}
                {(mesh.glb.inspection.byteLength / (1024 * 1024)).toFixed(2)} MB ·{' '}
                {mesh.glb.inspection.vertexCount.toLocaleString()} verts ·{' '}
                {mesh.glb.inspection.triangleCount.toLocaleString()} tris
                {mesh.glb.inspection.hasNormalMap || mesh.glb.inspection.hasOrmMap
                  ? ' · PBR normal+ORM'
                  : ''}
                {mesh.glb.inspection.hasCamera ? ' · Hero camera' : ''}
                {mesh.glb.inspection.hasAnimation ? ' · camera path' : ''} ·{' '}
                {mesh.glb.inspection.generator}
              </p>
            )}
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
                {solidMeta.vertexCount.toLocaleString()} verts ·{' '}
                {solidMeta.triangleCount.toLocaleString()} tris
                {solidMeta.rawTriangleCount &&
                solidMeta.rawTriangleCount > solidMeta.triangleCount
                  ? ` (QEM from ${Math.round(solidMeta.rawTriangleCount / 1000)}k)`
                  : ''}
                {solidMeta.hasPbrMaps ? ' · PBR normal+ORM' : ''} · matte{' '}
                {solidMeta.matteLabel}
              </p>
            )}
          </footer>
        </section>
      )}
    </div>
  )
}
