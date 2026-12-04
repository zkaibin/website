import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import {
  PackedSplats,
  SparkRenderer,
  SplatFileType,
  SplatMesh,
  writeSpz,
} from '@sparkjsdev/spark'
import { downloadCanvasPng } from '../lib/capture'
import type { SplatFormatKind } from './videoIngest'
import { populateSampleSplatSpace } from './sampleSpace'
import {
  readDetectedHeroCamera,
  type DetectedHeroCamera,
} from './depthViewsToGaussianPly'
import {
  buildHeroSurfaceGeometry,
  createHeroPhotoTexture,
  createHeroSurfaceMaterial,
  type HeroSurfacePayload,
} from './heroSurface'

export type NavMode = 'walk' | 'orbit'

export type SpaceSceneSource =
  | {
      kind: 'sample'
      title: string
    }
  | {
      kind: 'file'
      title: string
      fileName: string
      fileBytes: Uint8Array
      format: SplatFormatKind
      /** Reconstructed scenes (COLMAP / AnySplat) use OpenCV +Y down */
      defaultFlipUp: boolean
      /** Optional reconstructed camera trajectory from input video frames */
      cameraTrajectory?: Array<[number, number, number]>
      /** Optional exact Hero camera vertical FOV in degrees from K[0] */
      heroFovY?: number
      /** Optional exact Hero camera world position */
      heroPosition?: [number, number, number]
      /** Optional exact Hero optical-axis look target */
      heroLookTarget?: [number, number, number]
      /** Normalized camera baseline span relative to median depth */
      baselineRatio?: number
      /** Optional full-resolution unlit Hero Depth Surface (Hybrid mode) */
      heroSurface?: HeroSurfacePayload
      /** Hero photo width / height for framing when no heroSurface is present (saved .ply/.spz) */
      heroAspect?: number
      /** Render 2DGS splats crisply (no blur) because the file was exported from Hybrid Hero mode */
      crispSplats?: boolean
      /** Optional lazy pure-2DGS PLY builder for complete standalone exports */
      buildExportPly?: () => Uint8Array
    }

export interface SpaceViewerStats {
  splatCount: number
  sceneRadius: number
}

export interface SpaceViewerHandle {
  resetCamera: () => void
  saveView: (fileName?: string) => Promise<void>
  exportSpzBlob: () => Promise<Blob>
}

interface Props {
  source: SpaceSceneSource
  navMode: NavMode
  flipUp: boolean
  autoTour: boolean
  speedScale: number
  isMobile: boolean
  onLoaded?: (stats: SpaceViewerStats) => void
  onError?: (message: string) => void
  onAutoTourStop?: () => void
  onTeleportNotice?: (message: string) => void
  onCameraDetected?: (camera: DetectedHeroCamera) => void
}

function toSparkFileType(kind: SplatFormatKind): SplatFileType | undefined {
  switch (kind) {
    case 'ply':
      return SplatFileType.PLY
    case 'spz':
      return SplatFileType.SPZ
    case 'sog':
      return SplatFileType.PCSOGSZIP
    case 'splat':
      return SplatFileType.SPLAT
    case 'ksplat':
      return SplatFileType.KSPLAT
    case 'rad':
      return SplatFileType.RAD
    default:
      return undefined
  }
}

interface ViewerRuntime {
  renderer: THREE.WebGLRenderer
  scene: THREE.Scene
  camera: THREE.PerspectiveCamera
  splatMesh: SplatMesh
  heroMesh: THREE.Mesh | null
  heroMaterial: THREE.ShaderMaterial | null
  heroBaseCamPos: THREE.Vector3 | null
  orbit: OrbitControls
  spawnPos: THREE.Vector3
  spawnTarget: THREE.Vector3
  spawnYaw: number
  spawnPitch: number
  yaw: number
  pitch: number
  baseSpeed: number
  sceneRadius: number
  teleportTarget: THREE.Vector3 | null
  trajectoryPoints: THREE.Vector3[]
  detectedCamera: DetectedHeroCamera | null
  reframe: (flipped: boolean) => void
  resetCamera: () => void
}

const SpaceViewer = forwardRef<SpaceViewerHandle, Props>(function SpaceViewer(
  {
    source,
    navMode,
    flipUp,
    autoTour,
    speedScale,
    isMobile,
    onLoaded,
    onError,
    onAutoTourStop,
    onTeleportNotice,
    onCameraDetected,
  },
  ref,
) {
  const mountRef = useRef<HTMLDivElement>(null)
  const runtimeRef = useRef<ViewerRuntime | null>(null)
  const keysRef = useRef<Set<string>>(new Set())
  const joyRef = useRef<{ x: number; y: number; up: number }>({
    x: 0,
    y: 0,
    up: 0,
  })
  const navModeRef = useRef<NavMode>(navMode)
  const autoTourRef = useRef(autoTour)
  const speedScaleRef = useRef(speedScale)
  const onAutoTourStopRef = useRef(onAutoTourStop)
  const onTeleportNoticeRef = useRef(onTeleportNotice)
  const onCameraDetectedRef = useRef(onCameraDetected)

  const [joyKnob, setJoyKnob] = useState<{ x: number; y: number }>({
    x: 0,
    y: 0,
  })
  const [gyroEnabled, setGyroEnabled] = useState(false)
  const gyroOriginRef = useRef<{
    alpha: number
    beta: number
    yaw: number
    pitch: number
  } | null>(null)
  const joyPointerIdRef = useRef<number | null>(null)
  const joyCenterRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 })

  useEffect(() => {
    navModeRef.current = navMode
    const rt = runtimeRef.current
    if (!rt) return
    rt.orbit.enabled = navMode === 'orbit'
    if (navMode === 'orbit') {
      const lookDir = new THREE.Vector3(0, 0, -1).applyQuaternion(
        rt.camera.quaternion,
      )
      rt.orbit.target
        .copy(rt.camera.position)
        .addScaledVector(lookDir, Math.max(1.2, rt.sceneRadius * 0.45))
      rt.orbit.update()
    } else {
      const euler = new THREE.Euler().setFromQuaternion(
        rt.camera.quaternion,
        'YXZ',
      )
      rt.yaw = euler.y
      rt.pitch = Math.max(-1.42, Math.min(1.42, euler.x))
    }
  }, [navMode])

  useEffect(() => {
    autoTourRef.current = autoTour
  }, [autoTour])

  useEffect(() => {
    speedScaleRef.current = speedScale
  }, [speedScale])

  useEffect(() => {
    onAutoTourStopRef.current = onAutoTourStop
  }, [onAutoTourStop])

  useEffect(() => {
    onTeleportNoticeRef.current = onTeleportNotice
  }, [onTeleportNotice])

  useEffect(() => {
    onCameraDetectedRef.current = onCameraDetected
  }, [onCameraDetected])

  // Apply OpenCV ↔ OpenGL up-axis flip live and re-frame so camera never ends up in void.
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return
    const flipQuat = flipUp
      ? new THREE.Quaternion(1, 0, 0, 0)
      : new THREE.Quaternion()
    rt.splatMesh.quaternion.copy(flipQuat)
    if (rt.heroMesh) {
      rt.heroMesh.quaternion.copy(flipQuat)
    }
    if (rt.heroMaterial && rt.heroBaseCamPos) {
      const flippedHeroPos = rt.heroBaseCamPos.clone().applyQuaternion(flipQuat)
      ;(rt.heroMaterial.uniforms.uHeroCamPos.value as THREE.Vector3).copy(
        flippedHeroPos,
      )
    }
    if (rt.splatMesh.isInitialized) {
      rt.reframe(flipUp)
    }
  }, [flipUp])

  // Optional mobile gyroscope look
  useEffect(() => {
    if (!gyroEnabled) {
      gyroOriginRef.current = null
      return
    }
    const onOrient = (e: DeviceOrientationEvent) => {
      const rt = runtimeRef.current
      if (!rt || navModeRef.current !== 'walk') return
      if (e.alpha === null || e.beta === null) return
      if (!gyroOriginRef.current) {
        gyroOriginRef.current = {
          alpha: e.alpha,
          beta: e.beta,
          yaw: rt.yaw,
          pitch: rt.pitch,
        }
        return
      }
      const dAlpha = ((e.alpha - gyroOriginRef.current.alpha) * Math.PI) / 180
      const dBeta = ((e.beta - gyroOriginRef.current.beta) * Math.PI) / 180
      rt.yaw = gyroOriginRef.current.yaw + dAlpha * 0.7
      rt.pitch = Math.max(
        -1.35,
        Math.min(1.35, gyroOriginRef.current.pitch + dBeta * 0.6),
      )
    }
    window.addEventListener('deviceorientation', onOrient)
    return () => window.removeEventListener('deviceorientation', onOrient)
  }, [gyroEnabled])

  const toggleGyro = useCallback(async () => {
    if (gyroEnabled) {
      setGyroEnabled(false)
      return
    }
    const DevOrient = window.DeviceOrientationEvent as unknown as
      | { requestPermission?: () => Promise<'granted' | 'denied'> }
      | undefined
    if (DevOrient && typeof DevOrient.requestPermission === 'function') {
      try {
        const perm = await DevOrient.requestPermission()
        if (perm !== 'granted') return
      } catch {
        return
      }
    }
    setGyroEnabled(true)
  }, [gyroEnabled])

  useImperativeHandle(ref, () => ({
    resetCamera() {
      runtimeRef.current?.resetCamera()
    },
    async saveView(fileName = 'photo3d-space.png') {
      const rt = runtimeRef.current
      if (!rt) return
      rt.renderer.render(rt.scene, rt.camera)
      await downloadCanvasPng(rt.renderer.domElement, fileName)
    },
    async exportSpzBlob() {
      const rt = runtimeRef.current
      if (source.kind === 'file' && source.buildExportPly) {
        const exportPlyBytes = source.buildExportPly()
        const packed = new PackedSplats({
          fileBytes: exportPlyBytes,
          fileType: SplatFileType.PLY,
        })
        try {
          await packed.initialized
          const { fileBytes } = await writeSpz(packed, { version: 3 })
          return new Blob([fileBytes.buffer as ArrayBuffer], {
            type: 'application/octet-stream',
          })
        } finally {
          packed.dispose()
        }
      }
      if (!rt?.splatMesh.packedSplats) {
        throw new Error('Gaussian splat scene is still loading.')
      }
      const { fileBytes } = await writeSpz(rt.splatMesh.packedSplats, {
        version: 3,
      })
      return new Blob([fileBytes.buffer as ArrayBuffer], {
        type: 'application/octet-stream',
      })
    },
  }))

  useEffect(() => {
    const mount = mountRef.current
    if (!mount) return

    let disposed = false
    const width = mount.clientWidth || window.innerWidth
    const height = mount.clientHeight || window.innerHeight

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x05080c)

    let baseHeroFov =
      source.kind === 'file' &&
      typeof source.heroFovY === 'number' &&
      Number.isFinite(source.heroFovY)
        ? source.heroFovY
        : 62
    let heroPhotoAspect: number | null =
      source.kind === 'file' && source.heroSurface
        ? source.heroSurface.depthWidth /
          Math.max(1, source.heroSurface.depthHeight)
        : source.kind === 'file' &&
            typeof source.heroAspect === 'number' &&
            source.heroAspect > 0
          ? source.heroAspect
          : null
    const computeFittedFov = (viewW: number, viewH: number): number => {
      if (!heroPhotoAspect || viewW <= 0 || viewH <= 0) return baseHeroFov
      const viewAspect = viewW / viewH
      if (viewAspect >= heroPhotoAspect) return baseHeroFov
      // On narrow portrait viewports (e.g. iPhone viewing a landscape Live Photo),
      // widen vertical FOV gently so the full Hero photo fits horizontally.
      const halfRad = (baseHeroFov * Math.PI) / 360
      const fitRad = 2 * Math.atan(Math.tan(halfRad) * (heroPhotoAspect / viewAspect))
      return Math.min(84, (fitRad * 180) / Math.PI)
    }

    const camera = new THREE.PerspectiveCamera(
      computeFittedFov(width, height),
      width / height,
      0.03,
      250,
    )
    camera.position.set(0, 1.5, 4.2)

    // Spark recommends antialias: false for Gaussian Splatting speed & VRAM.
    const renderer = new THREE.WebGLRenderer({
      antialias: false,
      preserveDrawingBuffer: true,
      powerPreference: isMobile ? 'default' : 'high-performance',
      alpha: false,
    })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(width, height, false)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    mount.appendChild(renderer.domElement)
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    renderer.domElement.style.display = 'block'
    renderer.domElement.style.touchAction = 'none'
    renderer.domElement.setAttribute(
      'aria-label',
      'Photo3D 3D Gaussian Splat virtual space viewer',
    )

    const isHybridHero = Boolean(
      source.kind === 'file' && (source.heroSurface || source.crispSplats),
    )
    const spark = new SparkRenderer({
      renderer,
      enable2DGS: true,
      blurAmount: isHybridHero ? 0.0 : 0.3,
      maxStdDev: isMobile ? Math.sqrt(6) : Math.sqrt(8),
      lodSplatScale: isMobile ? (isHybridHero ? 0.85 : 0.65) : 1.0,
    })
    scene.add(spark)

    let heroMesh: THREE.Mesh | null = null
    let heroGeometry: THREE.BufferGeometry | null = null
    let heroMaterial: THREE.ShaderMaterial | null = null
    let heroTexture: THREE.Texture | null = null
    let heroBaseCamPos: THREE.Vector3 | null = null

    if (source.kind === 'file' && source.heroSurface) {
      const hs = source.heroSurface
      heroGeometry = buildHeroSurfaceGeometry({
        depth: hs.depth,
        depthWidth: hs.depthWidth,
        depthHeight: hs.depthHeight,
        intrinsicsNorm: hs.intrinsicsNorm,
        medOffset: hs.medOffset,
        heroCamPos: hs.heroCamPos,
        medianDepth: hs.medianDepth,
        gridLongEdge: hs.gridLongEdge,
        tearRatio: hs.tearRatio,
      })
      heroTexture = createHeroPhotoTexture(hs.textureCanvas, isMobile)
      heroBaseCamPos = new THREE.Vector3(
        hs.heroCamPos[0],
        hs.heroCamPos[1],
        hs.heroCamPos[2],
      )
      const initialHeroPos = flipUp
        ? heroBaseCamPos.clone().applyQuaternion(new THREE.Quaternion(1, 0, 0, 0))
        : heroBaseCamPos.clone()
      heroMaterial = createHeroSurfaceMaterial({
        texture: heroTexture,
        heroCamPos: [initialHeroPos.x, initialHeroPos.y, initialHeroPos.z],
        medianDepth: hs.medianDepth,
        allowGrazingDiscard: hs.allowGrazingDiscard,
      })
      heroMesh = new THREE.Mesh(heroGeometry, heroMaterial)
      if (flipUp) {
        heroMesh.quaternion.set(1, 0, 0, 0)
      }
      scene.add(heroMesh)
    }

    let splatMesh: SplatMesh
    if (source.kind === 'sample') {
      splatMesh = new SplatMesh({
        raycastable: true,
        constructSplats: (packed) => {
          populateSampleSplatSpace(packed)
        },
      })
    } else {
      // Pass a fresh copy so Spark's worker transfer never neuters React state bytes.
      const bytesCopy = new Uint8Array(source.fileBytes.byteLength)
      bytesCopy.set(source.fileBytes)
      splatMesh = new SplatMesh({
        fileBytes: bytesCopy,
        fileType: toSparkFileType(source.format),
        fileName: source.fileName,
        raycastable: true,
      })
    }

    if (flipUp) {
      splatMesh.quaternion.set(1, 0, 0, 0)
    }
    scene.add(splatMesh)

    const orbit = new OrbitControls(camera, renderer.domElement)
    orbit.enableDamping = true
    orbit.dampingFactor = 0.08
    orbit.enablePan = true
    orbit.screenSpacePanning = true
    orbit.enabled = navModeRef.current === 'orbit'

    const runtime: ViewerRuntime = {
      renderer,
      scene,
      camera,
      splatMesh,
      heroMesh,
      heroMaterial,
      heroBaseCamPos,
      orbit,
      spawnPos: new THREE.Vector3(0, 1.55, 4.35),
      spawnTarget: new THREE.Vector3(0, 1.4, 0),
      spawnYaw: 0,
      spawnPitch: -0.03,
      yaw: 0,
      pitch: -0.03,
      baseSpeed: 2.8,
      sceneRadius: 4.5,
      teleportTarget: null,
      trajectoryPoints: [],
      detectedCamera: null,
      reframe(flipped: boolean) {
        if (source.kind === 'sample') {
          this.sceneRadius = 6.2
          this.baseSpeed = 3.1
          this.trajectoryPoints = []
          if (flipped) {
            this.spawnPos.set(0, -1.55, -4.35)
            this.spawnTarget.set(0, -1.45, 0)
          } else {
            this.spawnPos.set(0, 1.55, 4.35)
            this.spawnTarget.set(0, 1.45, 0)
          }
        } else {
          this.splatMesh.updateMatrixWorld(true)
          const worldBox = new THREE.Box3()
          const splatBox = this.splatMesh.getBoundingBox(true)
          if (!splatBox.isEmpty()) {
            worldBox.union(splatBox.clone().applyMatrix4(this.splatMesh.matrixWorld))
          }
          if (this.heroMesh) {
            this.heroMesh.updateMatrixWorld(true)
            const hb = this.heroMesh.geometry.boundingBox
            if (hb && !hb.isEmpty()) {
              worldBox.union(hb.clone().applyMatrix4(this.heroMesh.matrixWorld))
            }
          }
          const size = worldBox.getSize(new THREE.Vector3())
          const center = worldBox.getCenter(new THREE.Vector3())
          const rawRadius = size.length() * 0.5
          const validBox =
            Number.isFinite(rawRadius) && rawRadius > 0.05 && rawRadius < 500
          const radius = validBox ? Math.min(rawRadius, 40) : 4.0

          this.sceneRadius = radius
          this.baseSpeed = Math.max(0.4, Math.min(6.0, radius * 0.35))

          const flipQuat = flipped
            ? new THREE.Quaternion(1, 0, 0, 0)
            : new THREE.Quaternion()
          const traj = (source.cameraTrajectory ?? []).map(([x, y, z]) =>
            new THREE.Vector3(x, y, z).applyQuaternion(flipQuat),
          )
          this.trajectoryPoints = traj

          const heroPos =
            this.detectedCamera?.heroPosition ??
            (source.kind === 'file' ? source.heroPosition : undefined)
          const heroTarget =
            this.detectedCamera?.heroLookTarget ??
            (source.kind === 'file' ? source.heroLookTarget : undefined)
          if (heroPos && heroTarget) {
            // Exact Hero camera pose & optical axis (pixel-accurate primary view!)
            this.spawnPos
              .set(heroPos[0], heroPos[1], heroPos[2])
              .applyQuaternion(flipQuat)
            this.spawnTarget
              .set(heroTarget[0], heroTarget[1], heroTarget[2])
              .applyQuaternion(flipQuat)
          } else if (traj.length > 0 && validBox) {
            this.spawnPos.copy(traj[0])
            this.spawnTarget.copy(center)
            if (this.spawnPos.distanceTo(this.spawnTarget) < 0.15) {
              this.spawnTarget.set(
                center.x,
                center.y,
                center.z - Math.max(0.8, radius * 0.6),
              )
            }
          } else if (validBox) {
            this.spawnTarget.copy(center)
            // Position comfortably near the front (+Z) face looking into the space
            // so deep single-view / Live Photo .spz/.ply frustums frame cleanly
            // without spawning far back in empty void.
            const frontPad = Math.max(
              0.6,
              Math.min(radius * 0.45, Math.max(1.2, size.z * 0.14)),
            )
            this.spawnPos.set(
              center.x,
              center.y + size.y * 0.04,
              worldBox.max.z + frontPad,
            )
          } else {
            this.spawnPos.set(0, 0, 2.2)
            this.spawnTarget.set(0, 0, 0)
          }
        }

        const lookCam = this.camera.clone()
        lookCam.position.copy(this.spawnPos)
        lookCam.lookAt(this.spawnTarget)
        const e = new THREE.Euler().setFromQuaternion(lookCam.quaternion, 'YXZ')
        this.spawnYaw = e.y
        this.spawnPitch = Math.max(-1.3, Math.min(1.3, e.x))
        this.resetCamera()
      },
      resetCamera() {
        this.teleportTarget = null
        this.camera.position.copy(this.spawnPos)
        this.yaw = this.spawnYaw
        this.pitch = this.spawnPitch
        this.camera.quaternion.setFromEuler(
          new THREE.Euler(this.pitch, this.yaw, 0, 'YXZ'),
        )
        this.orbit.target.copy(this.spawnTarget)
        this.orbit.update()
      },
    }
    runtimeRef.current = runtime

    // Wait for splats to decode and frame the virtual space cleanly.
    void splatMesh.initialized
      .then(() => {
        if (disposed) return
        const numSplats = splatMesh.packedSplats?.numSplats ?? 0
        if (
          source.kind === 'file' &&
          !source.heroPosition &&
          !source.heroSurface &&
          splatMesh.packedSplats
        ) {
          const detected = readDetectedHeroCamera(splatMesh.packedSplats)
          if (detected) {
            runtime.detectedCamera = detected
            if (typeof detected.heroFovY === 'number') {
              baseHeroFov = detected.heroFovY
            }
            if (typeof detected.heroAspect === 'number') {
              heroPhotoAspect = detected.heroAspect
            }
            spark.blurAmount = 0
            onCameraDetectedRef.current?.(detected)
          }
        }
        runtime.reframe(flipUp)
        if (runtime.detectedCamera) {
          camera.fov = computeFittedFov(mount.clientWidth || width, mount.clientHeight || height)
          camera.updateProjectionMatrix()
        }
        onLoaded?.({
          splatCount: numSplats,
          sceneRadius: runtime.sceneRadius,
        })
      })
      .catch((err) => {
        if (disposed) return
        console.error('Splat load error', err)
        onError?.(
          err instanceof Error
            ? err.message
            : 'Could not decode this Gaussian Splat file.',
        )
      })

    // ——— Keyboard controls (WASD / Arrows / QE / Shift) ———
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT')
      ) {
        return
      }
      const code = e.code
      if (
        code === 'KeyW' ||
        code === 'KeyA' ||
        code === 'KeyS' ||
        code === 'KeyD' ||
        code === 'KeyQ' ||
        code === 'KeyE' ||
        code === 'KeyC' ||
        code === 'Space' ||
        code === 'ShiftLeft' ||
        code === 'ShiftRight' ||
        code === 'ArrowUp' ||
        code === 'ArrowDown' ||
        code === 'ArrowLeft' ||
        code === 'ArrowRight'
      ) {
        keysRef.current.add(code)
        runtime.teleportTarget = null
        if (autoTourRef.current) onAutoTourStopRef.current?.()
        if (code === 'Space' || code.startsWith('Arrow')) {
          e.preventDefault()
        }
      }
    }

    const onKeyUp = (e: KeyboardEvent) => {
      keysRef.current.delete(e.code)
    }

    const onBlur = () => {
      keysRef.current.clear()
    }

    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    window.addEventListener('blur', onBlur)

    // ——— Pointer look + wheel dolly + double-click teleport (Walk mode) ———
    const canvas = renderer.domElement
    let dragPointerId: number | null = null
    let lastX = 0
    let lastY = 0
    let movedDist = 0
    let lastTapTime = 0
    let lastTapX = 0
    let lastTapY = 0
    const activeTouches = new Map<number, { x: number; y: number }>()
    let lastPinchDist = 0

    const attemptTeleport = (clientX: number, clientY: number) => {
      if (navModeRef.current !== 'walk') return
      const rect = canvas.getBoundingClientRect()
      if (rect.width < 2 || rect.height < 2) return
      const ndc = new THREE.Vector2(
        ((clientX - rect.left) / rect.width) * 2 - 1,
        -((clientY - rect.top) / rect.height) * 2 + 1,
      )
      const raycaster = new THREE.Raycaster()
      raycaster.setFromCamera(ndc, camera)
      const hits: Array<{
        distance: number
        point: THREE.Vector3
        object: THREE.Object3D
      }> = []
      if (heroMesh) {
        const meshHits = raycaster.intersectObject(heroMesh, false)
        for (const h of meshHits) {
          hits.push({ distance: h.distance, point: h.point, object: h.object })
        }
      }
      splatMesh.raycast(raycaster, hits)
      if (hits.length === 0) return
      hits.sort((a, b) => a.distance - b.distance)
      const hit = hits[0]
      if (!hit || !Number.isFinite(hit.distance) || hit.distance < 0.25) return

      const standoff = Math.min(
        Math.max(0.55, runtime.sceneRadius * 0.14),
        hit.distance * 0.45,
      )
      const dirToCam = new THREE.Vector3()
        .subVectors(camera.position, hit.point)
        .normalize()
      const dest = hit.point.clone().addScaledVector(dirToCam, standoff)
      runtime.teleportTarget = dest
      if (autoTourRef.current) onAutoTourStopRef.current?.()
      onTeleportNoticeRef.current?.('Gliding to selected point…')
    }

    const onPointerDown = (e: PointerEvent) => {
      if (navModeRef.current !== 'walk') return
      if (e.pointerType === 'touch') {
        activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY })
      }
      if (dragPointerId === null) {
        dragPointerId = e.pointerId
        lastX = e.clientX
        lastY = e.clientY
        movedDist = 0
        try {
          canvas.setPointerCapture(e.pointerId)
        } catch {
          /* ignore */
        }
      }
      if (activeTouches.size === 2) {
        const pts = Array.from(activeTouches.values())
        lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y)
      }
    }

    const onPointerMove = (e: PointerEvent) => {
      if (navModeRef.current !== 'walk') return
      if (e.pointerType === 'touch' && activeTouches.has(e.pointerId)) {
        activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY })
      }

      if (activeTouches.size === 2) {
        const pts = Array.from(activeTouches.values())
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y)
        const delta = dist - lastPinchDist
        lastPinchDist = dist
        if (Math.abs(delta) > 0.5) {
          const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(
            camera.quaternion,
          )
          camera.position.addScaledVector(
            fwd,
            delta * 0.006 * runtime.baseSpeed * speedScaleRef.current,
          )
          runtime.teleportTarget = null
          if (autoTourRef.current) onAutoTourStopRef.current?.()
        }
        return
      }

      if (e.pointerId !== dragPointerId) return
      const dx = e.clientX - lastX
      const dy = e.clientY - lastY
      lastX = e.clientX
      lastY = e.clientY
      movedDist += Math.hypot(dx, dy)

      const lookSensitivity = e.pointerType === 'touch' ? 0.0042 : 0.0032
      runtime.yaw -= dx * lookSensitivity
      runtime.pitch = Math.max(
        -1.42,
        Math.min(1.42, runtime.pitch - dy * lookSensitivity),
      )
      if (movedDist > 6 && autoTourRef.current) {
        onAutoTourStopRef.current?.()
      }
    }

    const onPointerUp = (e: PointerEvent) => {
      activeTouches.delete(e.pointerId)
      if (e.pointerId === dragPointerId) {
        dragPointerId = null
        try {
          canvas.releasePointerCapture(e.pointerId)
        } catch {
          /* ignore */
        }
        if (navModeRef.current === 'walk' && movedDist < 10) {
          const now = performance.now()
          if (
            now - lastTapTime < 340 &&
            Math.hypot(e.clientX - lastTapX, e.clientY - lastTapY) < 36
          ) {
            attemptTeleport(e.clientX, e.clientY)
            lastTapTime = 0
          } else {
            lastTapTime = now
            lastTapX = e.clientX
            lastTapY = e.clientY
          }
        }
      }
    }

    const onWheel = (e: WheelEvent) => {
      if (navModeRef.current !== 'walk') return
      e.preventDefault()
      const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion)
      const step =
        -Math.sign(e.deltaY) *
        Math.min(Math.abs(e.deltaY), 120) *
        0.003 *
        runtime.baseSpeed *
        speedScaleRef.current
      camera.position.addScaledVector(fwd, step)
      runtime.teleportTarget = null
      if (autoTourRef.current) onAutoTourStopRef.current?.()
    }

    canvas.addEventListener('pointerdown', onPointerDown)
    canvas.addEventListener('pointermove', onPointerMove)
    canvas.addEventListener('pointerup', onPointerUp)
    canvas.addEventListener('pointercancel', onPointerUp)
    canvas.addEventListener('wheel', onWheel, { passive: false })

    // ——— Animation loop ———
    const forwardVec = new THREE.Vector3()
    const rightVec = new THREE.Vector3()
    const moveVec = new THREE.Vector3()
    const euler = new THREE.Euler(0, 0, 0, 'YXZ')
    let rafId = 0
    let prevTime = performance.now()
    let tourPhase = 0

    const tick = (now: number) => {
      if (disposed) return
      rafId = requestAnimationFrame(tick)
      const dt = Math.min(0.05, Math.max(0.001, (now - prevTime) / 1000))
      prevTime = now

      if (navModeRef.current === 'orbit') {
        if (autoTourRef.current) {
          const isNarrowHero =
            isHybridHero && (source.kind === 'file' ? (source.baselineRatio ?? 0) < 0.25 : false)
          if (isNarrowHero) {
            // Cinematic Apple-Spatial-style parallax figure-8 inside observable Hero cone
            tourPhase += dt * 0.65
            const baseOffset = runtime.spawnPos.clone().sub(runtime.spawnTarget)
            const dist = Math.max(0.5, baseOffset.length())
            const yawArc = Math.sin(tourPhase) * 0.26 // ±15° horizontal parallax
            const pitchArc = Math.sin(tourPhase * 2) * 0.07 // ±4° gentle vertical breathing
            const cosP = Math.cos(pitchArc)
            const sinP = Math.sin(pitchArc)
            const cosY = Math.cos(yawArc)
            const sinY = Math.sin(yawArc)
            // Rotate baseOffset gently around Y then X relative to Hero forward axis
            const bx = baseOffset.x
            const by = baseOffset.y
            const bz = baseOffset.z
            const rx = bx * cosY + bz * sinY
            const rz = -bx * sinY + bz * cosY
            camera.position.set(
              runtime.spawnTarget.x + rx * cosP,
              runtime.spawnTarget.y + by + dist * sinP,
              runtime.spawnTarget.z + rz * cosP,
            )
            orbit.target.copy(runtime.spawnTarget)
          } else {
            tourPhase += dt * 0.35
            const offset = camera.position.clone().sub(orbit.target)
            const radius = Math.max(0.8, Math.hypot(offset.x, offset.z))
            camera.position.x = orbit.target.x + Math.sin(tourPhase) * radius
            camera.position.z = orbit.target.z + Math.cos(tourPhase) * radius
          }
        }
        orbit.update()
      } else {
        if (autoTourRef.current) {
          tourPhase += dt * 0.75
          const sway = Math.max(0.28, Math.min(1.1, runtime.sceneRadius * 0.26))
          const bob = Math.max(0.05, Math.min(0.2, runtime.sceneRadius * 0.04))
          const baseForward = new THREE.Vector3()
            .subVectors(runtime.spawnTarget, runtime.spawnPos)
            .normalize()
          const baseRight = new THREE.Vector3()
            .crossVectors(baseForward, THREE.Object3D.DEFAULT_UP)
            .normalize()
          if (baseRight.lengthSq() < 0.01) baseRight.set(1, 0, 0)

          let trajSpan = 0
          if (runtime.trajectoryPoints.length >= 2) {
            trajSpan = runtime.trajectoryPoints[0].distanceTo(
              runtime.trajectoryPoints[runtime.trajectoryPoints.length - 1],
            )
          }

          if (
            runtime.trajectoryPoints.length >= 2 &&
            trajSpan > runtime.sceneRadius * 0.15
          ) {
            // Smooth ping-pong along the reconstructed video camera path + parallax
            const u = 0.5 - 0.5 * Math.cos(tourPhase * 0.75)
            const scaled = u * (runtime.trajectoryPoints.length - 1)
            const idx0 = Math.floor(scaled)
            const idx1 = Math.min(
              runtime.trajectoryPoints.length - 1,
              idx0 + 1,
            )
            const frac = scaled - idx0
            camera.position
              .lerpVectors(
                runtime.trajectoryPoints[idx0],
                runtime.trajectoryPoints[idx1],
                frac,
              )
              .addScaledVector(baseRight, Math.sin(tourPhase) * sway * 0.45)
          } else {
            camera.position
              .copy(runtime.spawnPos)
              .addScaledVector(baseRight, Math.sin(tourPhase) * sway)
              .addScaledVector(
                baseForward,
                Math.sin(tourPhase * 2) * sway * 0.28,
              )
          }
          camera.position.y += Math.sin(tourPhase * 1.4) * bob
          camera.lookAt(runtime.spawnTarget)
          euler.setFromQuaternion(camera.quaternion, 'YXZ')
          runtime.yaw = euler.y
          runtime.pitch = euler.x
        } else {
          euler.set(runtime.pitch, runtime.yaw, 0, 'YXZ')
          camera.quaternion.setFromEuler(euler)

          // Smooth teleport glide
          if (runtime.teleportTarget) {
            const alpha = 1 - Math.exp(-7 * dt)
            camera.position.lerp(runtime.teleportTarget, alpha)
            if (camera.position.distanceTo(runtime.teleportTarget) < 0.02) {
              camera.position.copy(runtime.teleportTarget)
              runtime.teleportTarget = null
            }
          }

          // Keyboard + mobile joystick movement
          const keys = keysRef.current
          let fwdInput = 0
          let strafeInput = 0
          let upInput = 0

          if (keys.has('KeyW') || keys.has('ArrowUp')) fwdInput += 1
          if (keys.has('KeyS') || keys.has('ArrowDown')) fwdInput -= 1
          if (keys.has('KeyD') || keys.has('ArrowRight')) strafeInput += 1
          if (keys.has('KeyA') || keys.has('ArrowLeft')) strafeInput -= 1
          if (keys.has('KeyE') || keys.has('Space')) upInput += 1
          if (keys.has('KeyQ') || keys.has('KeyC')) upInput -= 1

          fwdInput += -joyRef.current.y
          strafeInput += joyRef.current.x
          upInput += joyRef.current.up

          if (fwdInput !== 0 || strafeInput !== 0 || upInput !== 0) {
            const sprint =
              keys.has('ShiftLeft') || keys.has('ShiftRight') ? 2.2 : 1.0
            const speed =
              runtime.baseSpeed * speedScaleRef.current * sprint * dt

            forwardVec.set(-Math.sin(runtime.yaw), 0, -Math.cos(runtime.yaw))
            rightVec.set(Math.cos(runtime.yaw), 0, -Math.sin(runtime.yaw))

            moveVec
              .set(0, 0, 0)
              .addScaledVector(forwardVec, fwdInput)
              .addScaledVector(rightVec, strafeInput)
            if (moveVec.lengthSq() > 1) moveVec.normalize()
            camera.position.addScaledVector(moveVec, speed)
            camera.position.y += upInput * speed * 0.75
          }
        }
      }

      renderer.render(scene, camera)
    }

    rafId = requestAnimationFrame(tick)

    const onResize = () => {
      const w = mount.clientWidth
      const h = mount.clientHeight
      if (w < 2 || h < 2) return
      camera.fov = computeFittedFov(w, h)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h, false)
    }
    const ro = new ResizeObserver(onResize)
    ro.observe(mount)

    return () => {
      disposed = true
      cancelAnimationFrame(rafId)
      ro.disconnect()
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
      window.removeEventListener('blur', onBlur)
      canvas.removeEventListener('pointerdown', onPointerDown)
      canvas.removeEventListener('pointermove', onPointerMove)
      canvas.removeEventListener('pointerup', onPointerUp)
      canvas.removeEventListener('pointercancel', onPointerUp)
      canvas.removeEventListener('wheel', onWheel)
      orbit.dispose()
      if (heroMesh) {
        scene.remove(heroMesh)
      }
      heroGeometry?.dispose()
      heroMaterial?.dispose()
      heroTexture?.dispose()
      scene.remove(splatMesh)
      splatMesh.dispose()
      scene.remove(spark)
      spark.dispose()
      try {
        renderer.forceContextLoss()
      } catch {
        /* ignore */
      }
      renderer.dispose()
      if (renderer.domElement.parentElement === mount) {
        mount.removeChild(renderer.domElement)
      }
      runtimeRef.current = null
    }
    // flipUp is handled by its own effect to avoid recreating WebGL context.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, isMobile, onLoaded, onError])

  // Virtual thumbstick handlers (touch / mobile walk controls)
  const onJoyDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation()
    const rect = e.currentTarget.getBoundingClientRect()
    joyPointerIdRef.current = e.pointerId
    joyCenterRef.current = {
      x: rect.left + rect.width / 2,
      y: rect.top + rect.height / 2,
    }
    e.currentTarget.setPointerCapture(e.pointerId)
    if (autoTourRef.current) onAutoTourStopRef.current?.()
  }

  const onJoyMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerId !== joyPointerIdRef.current) return
    e.stopPropagation()
    const maxR = 36
    const dx = e.clientX - joyCenterRef.current.x
    const dy = e.clientY - joyCenterRef.current.y
    const dist = Math.hypot(dx, dy)
    const clamped = dist > maxR ? maxR / dist : 1
    const nx = (dx * clamped) / maxR
    const ny = (dy * clamped) / maxR
    joyRef.current.x = nx
    joyRef.current.y = ny
    setJoyKnob({ x: nx * maxR, y: ny * maxR })
  }

  const onJoyUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerId !== joyPointerIdRef.current) return
    e.stopPropagation()
    joyPointerIdRef.current = null
    joyRef.current.x = 0
    joyRef.current.y = 0
    setJoyKnob({ x: 0, y: 0 })
  }

  return (
    <div className="space-viewer-wrap">
      <div className="viewer-mount" ref={mountRef} />

      {navMode === 'walk' && (
        <div
          className={`space-touch-pad ${isMobile ? 'is-mobile' : ''}`}
          aria-label="Virtual space movement pad"
        >
          <div
            className="space-joystick"
            onPointerDown={onJoyDown}
            onPointerMove={onJoyMove}
            onPointerUp={onJoyUp}
            onPointerCancel={onJoyUp}
            role="application"
            aria-label="Move thumbstick"
          >
            <div
              className="space-joystick-knob"
              style={{
                transform: `translate3d(${joyKnob.x}px, ${joyKnob.y}px, 0)`,
              }}
            />
          </div>

          <div className="space-elev-btns">
            <button
              type="button"
              className="btn ghost space-elev-btn"
              onPointerDown={() => {
                joyRef.current.up = 1
                if (autoTourRef.current) onAutoTourStopRef.current?.()
              }}
              onPointerUp={() => {
                joyRef.current.up = 0
              }}
              onPointerLeave={() => {
                joyRef.current.up = 0
              }}
              aria-label="Move up"
            >
              ↑
            </button>
            <button
              type="button"
              className="btn ghost space-elev-btn"
              onPointerDown={() => {
                joyRef.current.up = -1
                if (autoTourRef.current) onAutoTourStopRef.current?.()
              }}
              onPointerUp={() => {
                joyRef.current.up = 0
              }}
              onPointerLeave={() => {
                joyRef.current.up = 0
              }}
              aria-label="Move down"
            >
              ↓
            </button>
            {isMobile && typeof window !== 'undefined' && 'DeviceOrientationEvent' in window && (
              <button
                type="button"
                className={`btn ghost space-elev-btn ${gyroEnabled ? 'is-active' : ''}`}
                onClick={() => void toggleGyro()}
                title="Toggle gyroscope look"
              >
                Gyro
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  )
})

export default SpaceViewer
