import { useEffect, useRef, useImperativeHandle, forwardRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { buildDepthGeometry, createPhotoTexture } from '../lib/geometry'
import { tripoToYUp } from '../lib/glbEncode'
import type { GlbInspection } from '../lib/glbLoad'
import { downloadCanvasPng } from '../lib/capture'
import {
  DEFAULT_STUDIO_LOOKDEV,
  type StudioLightPreset,
  type StudioLookDev,
} from './studioLookDev'

/** Client TripoSR solid mesh (full 360° orbit). */
export interface SolidMeshViewData {
  positions: Float32Array
  normals?: Float32Array
  tangents?: Float32Array
  uvs?: Float32Array
  colors: Float32Array
  indices: Uint32Array
  atlasRgba?: Uint8Array
  normalRgba?: Uint8Array
  ormRgba?: Uint8Array
  atlasSize?: number
  alreadyYUp?: boolean
  resolution: number
  modelLabel: string
  modelId: string
  approxMb: number
  device: string
  matteLabel: string
  vertexCount: number
  triangleCount: number
  rawTriangleCount?: number
  chunkCount?: number
}

/** Locally opened .glb file (Photo→3D model, 3D Space Blender export, or external glTF 2.0). */
export interface LoadedGlbViewData {
  bytes: Uint8Array
  fileName: string
  inspection: GlbInspection
}

export interface ViewerMeshData {
  /** Null when lazy depth hasn't been requested yet or viewing a standalone .glb */
  depth: Float32Array | null
  depthWidth: number
  depthHeight: number
  textureSource: HTMLCanvasElement | null
  meshGrid: number
  /** When set, prefer solid mesh over parallax depth preview */
  solid?: SolidMeshViewData
  /** When set, render an opened binary .glb file via GLTFLoader */
  glb?: LoadedGlbViewData
}

export interface DepthViewerHandle {
  saveView: (fileName?: string) => Promise<void>
  resetCamera: () => void
}

interface Props {
  mesh: ViewerMeshData
  /** Prefer TripoSR solid mesh when present */
  useSolid?: boolean
  /** Blender-style studio look-dev settings for solid 3D / GLB turntable */
  lookDev?: StudioLookDev
  /** Play embedded glTF animation (e.g. HeroCameraPath on 3D Space .glb exports) */
  playAnimation?: boolean
  onAnimationStop?: () => void
  onReady?: () => void
  onError?: (message: string) => void
}

interface StudioMeshEntry {
  mesh: THREE.Mesh
  wireMesh: THREE.Mesh
  baseMaterial: THREE.Material | THREE.Material[]
  clayMaterial: THREE.MeshStandardMaterial
  normalMaterial: THREE.MeshNormalMaterial
}

interface StudioRig {
  lightRig: THREE.Group
  hemi: THREE.HemisphereLight
  key: THREE.DirectionalLight
  fill: THREE.DirectionalLight
  rim: THREE.DirectionalLight
  shadowFloor: THREE.Mesh | null
  studioDisc: THREE.Mesh | null
  meshes: StudioMeshEntry[]
  saveGpuMem: boolean
  isSpaceScene: boolean
}

interface ViewerApi {
  renderer: THREE.WebGLRenderer
  camera: THREE.PerspectiveCamera
  controls: OrbitControls
  scene: THREE.Scene
  defaultPos: THREE.Vector3
  defaultTarget: THREE.Vector3
  defaultFov: number
  studio: StudioRig | null
  mixer: THREE.AnimationMixer | null
  animatedCamera: THREE.Object3D | null
}

function applyLightPreset(
  rig: StudioRig,
  preset: StudioLightPreset,
  scene: THREE.Scene,
): void {
  const boost = rig.saveGpuMem ? 1.25 : 1.0
  if (preset === 'dramatic') {
    scene.background = new THREE.Color(0x050609)
    scene.environmentIntensity = 0.12
    rig.hemi.color.setHex(0x7c96bd)
    rig.hemi.groundColor.setHex(0x100d10)
    rig.hemi.intensity = 0.16 * boost
    rig.key.color.setHex(0xfff0dd)
    rig.key.intensity = 3.1 * boost
    rig.key.position.set(2.8, 2.5, 2.0)
    rig.fill.color.setHex(0x4574e6)
    rig.fill.intensity = 0.14 * boost
    rig.fill.position.set(-2.8, 0.7, 0.8)
    rig.rim.color.setHex(0xffb978)
    rig.rim.intensity = 0.85 * boost
    rig.rim.position.set(-1.1, 2.7, -3.0)
  } else if (preset === 'daylight') {
    scene.background = new THREE.Color(0x0f1620)
    scene.environmentIntensity = 0.85
    rig.hemi.color.setHex(0xdceeff)
    rig.hemi.groundColor.setHex(0x46423c)
    rig.hemi.intensity = 1.15 * boost
    rig.key.color.setHex(0xfff7ea)
    rig.key.intensity = 1.65 * boost
    rig.key.position.set(1.8, 3.8, 2.4)
    rig.fill.color.setHex(0xc4dcff)
    rig.fill.intensity = 0.65 * boost
    rig.fill.position.set(-2.6, 1.8, 1.8)
    rig.rim.color.setHex(0xeef5ff)
    rig.rim.intensity = 0.45 * boost
    rig.rim.position.set(0.2, 2.2, -2.8)
  } else {
    // Neutral Blender-style 3-point studio
    scene.background = new THREE.Color(0x090d13)
    scene.environmentIntensity = 0.68
    rig.hemi.color.setHex(0xf4f8ff)
    rig.hemi.groundColor.setHex(0x282d36)
    rig.hemi.intensity = 0.72 * boost
    rig.key.color.setHex(0xffffff)
    rig.key.intensity = 1.45 * boost
    rig.key.position.set(2.2, 3.2, 2.8)
    rig.fill.color.setHex(0xd2e2ff)
    rig.fill.intensity = 0.52 * boost
    rig.fill.position.set(-2.5, 1.2, 1.6)
    rig.rim.color.setHex(0xfff0dc)
    rig.rim.intensity = 0.6 * boost
    rig.rim.position.set(0.0, 2.2, -3.0)
  }
}

function applyStudioLookDev(api: ViewerApi, lookDev: StudioLookDev): void {
  const rig = api.studio
  if (!rig) return

  api.renderer.toneMappingExposure = lookDev.exposure
  applyLightPreset(rig, lookDev.lightPreset, api.scene)
  rig.lightRig.rotation.y = (lookDev.lightAngleDeg * Math.PI) / 180

  const shadowsOn = lookDev.showShadows && !rig.saveGpuMem && !rig.isSpaceScene
  rig.key.castShadow = shadowsOn
  if (rig.shadowFloor) rig.shadowFloor.visible = shadowsOn
  if (rig.studioDisc) {
    rig.studioDisc.visible = !rig.isSpaceScene && lookDev.shading !== 'normal'
  }

  for (const entry of rig.meshes) {
    entry.mesh.castShadow = shadowsOn
    entry.mesh.receiveShadow = shadowsOn
    if (lookDev.shading === 'clay') {
      entry.mesh.material = entry.clayMaterial
      entry.wireMesh.visible = false
    } else if (lookDev.shading === 'normal') {
      entry.mesh.material = entry.normalMaterial
      entry.wireMesh.visible = false
    } else if (lookDev.shading === 'wireframe') {
      entry.mesh.material = entry.clayMaterial
      entry.wireMesh.visible = true
    } else {
      entry.mesh.material = entry.baseMaterial
      entry.wireMesh.visible = false
    }
  }
}

/** Create a subtle radial cyclorama gradient floor texture so grounded meshes sit cleanly in space. */
function createStudioFloorTexture(): THREE.CanvasTexture {
  const size = 256
  const c = document.createElement('canvas')
  c.width = size
  c.height = size
  const ctx = c.getContext('2d')
  if (ctx) {
    const grad = ctx.createRadialGradient(
      size * 0.5,
      size * 0.5,
      size * 0.02,
      size * 0.5,
      size * 0.5,
      size * 0.5,
    )
    grad.addColorStop(0, 'rgba(130, 152, 178, 0.22)')
    grad.addColorStop(0.52, 'rgba(72, 92, 114, 0.08)')
    grad.addColorStop(1, 'rgba(10, 14, 20, 0.0)')
    ctx.fillStyle = grad
    ctx.fillRect(0, 0, size, size)
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.needsUpdate = true
  return tex
}

function disposeMaterialAndTextures(mat: THREE.Material): void {
  const rec = mat as unknown as Record<string, unknown>
  for (const key of [
    'map',
    'normalMap',
    'roughnessMap',
    'metalnessMap',
    'aoMap',
    'emissiveMap',
    'alphaMap',
    'bumpMap',
    'displacementMap',
  ]) {
    const tex = rec[key]
    if (tex && typeof (tex as { dispose?: () => void }).dispose === 'function') {
      ;(tex as { dispose: () => void }).dispose()
    }
  }
  mat.dispose()
}

const DepthViewer = forwardRef<DepthViewerHandle, Props>(function DepthViewer(
  {
    mesh,
    useSolid = true,
    lookDev = DEFAULT_STUDIO_LOOKDEV,
    playAnimation = false,
    onAnimationStop,
    onReady,
    onError,
  },
  ref,
) {
  const mountRef = useRef<HTMLDivElement>(null)
  const previewCanvasRef = useRef<HTMLCanvasElement>(null)
  const apiRef = useRef<ViewerApi | null>(null)
  const lookDevRef = useRef<StudioLookDev>(lookDev)
  const playAnimRef = useRef<boolean>(playAnimation)
  const onAnimationStopRef = useRef(onAnimationStop)
  const onErrorRef = useRef(onError)

  const hasGlb = Boolean(mesh.glb)
  const hasSolid = Boolean(!hasGlb && useSolid && mesh.solid)
  const needsWebGL = Boolean(hasGlb || hasSolid || mesh.depth)

  useEffect(() => {
    lookDevRef.current = lookDev
    if (apiRef.current) {
      applyStudioLookDev(apiRef.current, lookDev)
    }
  }, [lookDev])

  useEffect(() => {
    playAnimRef.current = playAnimation
  }, [playAnimation])

  useEffect(() => {
    onAnimationStopRef.current = onAnimationStop
  }, [onAnimationStop])

  useEffect(() => {
    onErrorRef.current = onError
  }, [onError])

  useImperativeHandle(ref, () => ({
    async saveView(fileName = 'photo3d-view.png') {
      const api = apiRef.current
      if (api) {
        api.renderer.render(api.scene, api.camera)
        await downloadCanvasPng(api.renderer.domElement, fileName)
        return
      }
      if (mesh.textureSource) {
        await downloadCanvasPng(mesh.textureSource, fileName)
      }
    },
    resetCamera() {
      const api = apiRef.current
      if (!api) return
      api.camera.fov = api.defaultFov
      api.camera.updateProjectionMatrix()
      api.camera.position.copy(api.defaultPos)
      api.controls.target.copy(api.defaultTarget)
      api.controls.update()
    },
  }))

  // 2D photo preview (0 MB WebGL!) when lazy depth has not run yet on iOS.
  useEffect(() => {
    if (needsWebGL || !mesh.textureSource) return
    const canvas = previewCanvasRef.current
    if (!canvas) return
    const src = mesh.textureSource
    canvas.width = src.width
    canvas.height = src.height
    const ctx = canvas.getContext('2d')
    if (ctx) {
      ctx.drawImage(src, 0, 0)
    }
    onReady?.()
    return () => {
      canvas.width = 0
      canvas.height = 0
    }
  }, [needsWebGL, mesh.textureSource, onReady])

  useEffect(() => {
    if (!needsWebGL) return
    const mount = mountRef.current
    if (!mount) return

    const width = mount.clientWidth || window.innerWidth
    const height = mount.clientHeight || window.innerHeight

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x090d13)

    const loadedGlb = mesh.glb ?? null
    const solid = !loadedGlb && useSolid && mesh.solid ? mesh.solid : null
    const fullOrbit = Boolean(solid || loadedGlb)
    const isSpaceGlb = Boolean(loadedGlb?.inspection.isSpaceScene)
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.03, 300)
    const defaultPos = new THREE.Vector3(0, fullOrbit ? 0.95 : 0, fullOrbit ? 2.6 : 2.35)
    const defaultTarget = new THREE.Vector3(0, fullOrbit ? 0.72 : 0, 0)
    camera.position.copy(defaultPos)

    const saveGpuMem =
      typeof navigator !== 'undefined' &&
      (/iPhone|iPad|iPod|Android|Mobile/i.test(navigator.userAgent) ||
        (navigator.maxTouchPoints > 1 && window.innerWidth < 900))
    const texOpts = saveGpuMem ? { mipmaps: false } : undefined

    const renderer = new THREE.WebGLRenderer({
      antialias: !saveGpuMem,
      preserveDrawingBuffer: true,
      powerPreference: saveGpuMem ? 'default' : 'high-performance',
      alpha: false,
    })
    renderer.setPixelRatio(
      Math.min(window.devicePixelRatio || 1, saveGpuMem ? 1.5 : 2),
    )
    renderer.setSize(width, height, false)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    if (fullOrbit) {
      // Blender 4 AgX filmic tone mapping for natural highlight rolloff & skin/albedo fidelity
      renderer.toneMapping = isSpaceGlb ? THREE.NoToneMapping : THREE.AgXToneMapping
      renderer.toneMappingExposure = lookDevRef.current.exposure
      if (!saveGpuMem && !isSpaceGlb) {
        renderer.shadowMap.enabled = true
        renderer.shadowMap.type = THREE.PCFShadowMap
      }
    }
    mount.appendChild(renderer.domElement)
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    renderer.domElement.style.display = 'block'
    renderer.domElement.setAttribute(
      'aria-label',
      loadedGlb
        ? 'Photo3D GLB model viewer'
        : solid
          ? 'Photo3D solid mesh viewer'
          : 'Photo3D parallax viewer',
    )

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controls.enablePan = true
    controls.screenSpacePanning = true
    controls.rotateSpeed = fullOrbit ? 0.7 : 0.55
    controls.zoomSpeed = 0.7
    controls.panSpeed = 0.45

    if (fullOrbit) {
      controls.minDistance = 0.35
      controls.maxDistance = 20
      controls.minPolarAngle = 0.05
      controls.maxPolarAngle = Math.PI - 0.05
      controls.minAzimuthAngle = -Infinity
      controls.maxAzimuthAngle = Infinity
    } else {
      controls.minDistance = 1.45
      controls.maxDistance = 3.35
      controls.minPolarAngle = Math.PI * 0.38
      controls.maxPolarAngle = Math.PI * 0.62
      controls.minAzimuthAngle = -Math.PI * 0.22
      controls.maxAzimuthAngle = Math.PI * 0.22
    }

    const onControlsStart = () => {
      if (playAnimRef.current) {
        onAnimationStopRef.current?.()
      }
    }
    controls.addEventListener('start', onControlsStart)

    const disposables: Array<{ dispose: () => void }> = []
    let studioRig: StudioRig | null = null
    let disposed = false

    const buildStudioRigScaffold = (isSpace: boolean): StudioRig => {
      if (!saveGpuMem) {
        const pmrem = new THREE.PMREMGenerator(renderer)
        const envScene = new RoomEnvironment()
        const envRt = pmrem.fromScene(envScene, 0.04)
        scene.environment = envRt.texture
        envScene.dispose()
        pmrem.dispose()
        disposables.push(envRt)
      }

      const lightRig = new THREE.Group()
      const hemi = new THREE.HemisphereLight(0xf4f8ff, 0x282d36, 0.78)
      lightRig.add(hemi)

      const key = new THREE.DirectionalLight(0xffffff, 1.35)
      key.position.set(2.2, 3.2, 2.8)
      if (!saveGpuMem && !isSpace) {
        key.castShadow = true
        key.shadow.mapSize.set(1024, 1024)
        key.shadow.camera.near = 0.5
        key.shadow.camera.far = 12
        key.shadow.camera.left = -1.6
        key.shadow.camera.right = 1.6
        key.shadow.camera.top = 2.0
        key.shadow.camera.bottom = -0.6
        key.shadow.bias = -0.0005
        key.shadow.normalBias = 0.015
        key.shadow.radius = 3.5
      }
      lightRig.add(key)

      const fill = new THREE.DirectionalLight(0xd2e2ff, 0.52)
      fill.position.set(-2.5, 1.2, 1.6)
      lightRig.add(fill)

      const rim = new THREE.DirectionalLight(0xfff0dc, 0.55)
      rim.position.set(0.0, 2.2, -3.0)
      lightRig.add(rim)
      scene.add(lightRig)

      let studioDisc: THREE.Mesh | null = null
      let shadowFloor: THREE.Mesh | null = null
      if (!isSpace) {
        const floorGeo = new THREE.CircleGeometry(2.6, 64)
        const floorTex = createStudioFloorTexture()
        const discMat = new THREE.MeshBasicMaterial({
          map: floorTex,
          transparent: true,
          depthWrite: false,
        })
        studioDisc = new THREE.Mesh(floorGeo, discMat)
        studioDisc.rotation.x = -Math.PI / 2
        studioDisc.position.y = -0.003
        scene.add(studioDisc)
        disposables.push(floorGeo, floorTex, discMat)

        if (!saveGpuMem) {
          const shadowGeo = new THREE.CircleGeometry(2.4, 48)
          const shadowMat = new THREE.ShadowMaterial({
            opacity: 0.36,
            transparent: true,
          })
          shadowFloor = new THREE.Mesh(shadowGeo, shadowMat)
          shadowFloor.rotation.x = -Math.PI / 2
          shadowFloor.position.y = 0
          shadowFloor.receiveShadow = true
          scene.add(shadowFloor)
          disposables.push(shadowGeo, shadowMat)
        }
      }

      return {
        lightRig,
        hemi,
        key,
        fill,
        rim,
        shadowFloor,
        studioDisc,
        meshes: [],
        saveGpuMem,
        isSpaceScene: isSpace,
      }
    }

    const api: ViewerApi = {
      renderer,
      camera,
      controls,
      scene,
      defaultPos: defaultPos.clone(),
      defaultTarget: defaultTarget.clone(),
      defaultFov: camera.fov,
      studio: null,
      mixer: null,
      animatedCamera: null,
    }

    if (loadedGlb) {
      studioRig = buildStudioRigScaffold(isSpaceGlb)
      api.studio = studioRig
      applyStudioLookDev(api, lookDevRef.current)

      const loader = new GLTFLoader()
      const copyBuf = new ArrayBuffer(loadedGlb.bytes.byteLength)
      new Uint8Array(copyBuf).set(loadedGlb.bytes)

      loader.parse(
        copyBuf,
        '',
        (gltf) => {
          if (disposed) {
            gltf.scene.traverse((obj) => {
              if (obj instanceof THREE.Mesh) {
                obj.geometry.dispose()
                const mats = Array.isArray(obj.material)
                  ? obj.material
                  : [obj.material]
                for (const m of mats) disposeMaterialAndTextures(m)
              }
            })
            return
          }

          const wireMaterial = new THREE.MeshBasicMaterial({
            color: 0x0b1a22,
            wireframe: true,
            transparent: true,
            opacity: 0.42,
            depthWrite: false,
          })
          disposables.push(wireMaterial)

          const loadedMeshes: THREE.Mesh[] = []
          gltf.scene.traverse((obj) => {
            if (obj instanceof THREE.Mesh) loadedMeshes.push(obj)
          })

          for (const m of loadedMeshes) {
            const origMat = m.material
            const firstMat = Array.isArray(origMat) ? origMat[0] : origMat
            const stdMat =
              firstMat instanceof THREE.MeshStandardMaterial ? firstMat : null
            const side = firstMat?.side ?? THREE.FrontSide

            // Keep Photo3D Space HeroPhoto meshes crisp and unlit in default view
            // while still allowing Clay / Normal / Wire inspection in Studio.
            let baseMaterial: THREE.Material | THREE.Material[] = origMat
            if (isSpaceGlb && stdMat && stdMat.name === 'HeroPhoto' && stdMat.map) {
              const unlit = new THREE.MeshBasicMaterial({
                map: stdMat.map,
                side: THREE.DoubleSide,
              })
              baseMaterial = unlit
              disposables.push(unlit)
            }

            const clayMaterial = new THREE.MeshStandardMaterial({
              color: 0xc99c82,
              normalMap: stdMat?.normalMap ?? null,
              normalScale: new THREE.Vector2(1, 1),
              aoMap: stdMat?.aoMap ?? null,
              aoMapIntensity: stdMat?.aoMap ? 0.9 : 0,
              roughness: 0.64,
              metalness: 0.0,
              side,
            })
            const normalMaterial = new THREE.MeshNormalMaterial({
              normalMap: stdMat?.normalMap ?? null,
              normalScale: new THREE.Vector2(1, 1),
              side,
            })
            const wireMesh = new THREE.Mesh(m.geometry, wireMaterial)
            wireMesh.visible = false
            m.add(wireMesh)

            studioRig!.meshes.push({
              mesh: m,
              wireMesh,
              baseMaterial,
              clayMaterial,
              normalMaterial,
            })
            disposables.push(clayMaterial, normalMaterial)
          }

          disposables.push({
            dispose: () => {
              for (const m of loadedMeshes) {
                m.geometry.dispose()
                const mats = Array.isArray(m.material) ? m.material : [m.material]
                for (const mat of mats) disposeMaterialAndTextures(mat)
              }
              for (const entry of studioRig?.meshes ?? []) {
                const baseMats = Array.isArray(entry.baseMaterial)
                  ? entry.baseMaterial
                  : [entry.baseMaterial]
                for (const mat of baseMats) disposeMaterialAndTextures(mat)
              }
            },
          })

          scene.add(gltf.scene)
          gltf.scene.updateMatrixWorld(true)

          const box = new THREE.Box3().setFromObject(gltf.scene)
          const size = box.getSize(new THREE.Vector3())
          const center = box.getCenter(new THREE.Vector3())
          const maxDim = Math.max(size.x, size.y, size.z, 1e-6)

          const embeddedCam = gltf.cameras.find(
            (c): c is THREE.PerspectiveCamera =>
              c instanceof THREE.PerspectiveCamera,
          )

          if (isSpaceGlb && embeddedCam) {
            embeddedCam.updateMatrixWorld(true)
            const camPos = new THREE.Vector3()
            const camQuat = new THREE.Quaternion()
            embeddedCam.getWorldPosition(camPos)
            embeddedCam.getWorldQuaternion(camQuat)
            const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camQuat)

            const baseFov =
              Number.isFinite(embeddedCam.fov) && embeddedCam.fov > 10 && embeddedCam.fov < 120
                ? embeddedCam.fov
                : 54
            const viewAspect = width / Math.max(1, height)
            const camAspect =
              Number.isFinite(embeddedCam.aspect) && embeddedCam.aspect > 0.2
                ? embeddedCam.aspect
                : 4 / 3
            let fittedFov = baseFov
            if (viewAspect < camAspect) {
              const halfRad = (baseFov * Math.PI) / 360
              fittedFov = Math.min(
                84,
                (2 * Math.atan(Math.tan(halfRad) * (camAspect / viewAspect)) * 180) /
                  Math.PI,
              )
            }

            // Guard against older single-photo Space .glb exports whose HeroCamera
            // was written at [0,0,0] inside the centered mesh bounding box.
            let target: THREE.Vector3
            const halfRad = (baseFov * Math.PI) / 360
            const tanHalf = Math.max(0.1, Math.tan(halfRad))
            const insideOrBehind =
              !box.isEmpty() &&
              (box.containsPoint(camPos) || camPos.z <= box.max.z + 0.02)
            if (insideOrBehind) {
              const distY = (size.y * 0.5) / tanHalf
              const distX = (size.x * 0.5) / (tanHalf * camAspect)
              const standoff = Math.max(distY, distX, size.z * 0.6) * 1.05
              camPos.set(center.x, center.y, center.z + standoff)
              target = center.clone()
            } else {
              const lookDist = Math.max(0.5, camPos.distanceTo(center))
              target = camPos.clone().addScaledVector(forward, lookDist)
            }

            camera.fov = fittedFov
            camera.near = Math.max(0.01, Math.min(0.1, embeddedCam.near || 0.05))
            camera.far = Math.max(100, embeddedCam.far || 250)
            camera.updateProjectionMatrix()

            api.defaultFov = fittedFov
            api.defaultPos.copy(camPos)
            api.defaultTarget.copy(target)
            camera.position.copy(camPos)
            controls.target.copy(target)
            controls.minDistance = Math.max(0.15, maxDim * 0.05)
            controls.maxDistance = Math.max(12, maxDim * 4)
            controls.update()

            if (gltf.animations.length > 0) {
              const mixer = new THREE.AnimationMixer(gltf.scene)
              for (const clip of gltf.animations) {
                mixer.clipAction(clip).play()
              }
              api.mixer = mixer
              api.animatedCamera = embeddedCam
            }
          } else {
            // Solid 3D object GLB: ground cleanly on y = 0 studio floor with max extent 1.6
            const scale = 1.6 / maxDim
            const cx = (box.min.x + box.max.x) * 0.5
            const cz = (box.min.z + box.max.z) * 0.5
            gltf.scene.scale.multiplyScalar(scale)
            gltf.scene.position.set(
              gltf.scene.position.x - cx * scale,
              gltf.scene.position.y - box.min.y * scale,
              gltf.scene.position.z - cz * scale,
            )
            const meshHeight = size.y * scale
            api.defaultFov = 40
            api.defaultTarget.set(0, meshHeight * 0.48, 0)
            api.defaultPos.set(0, meshHeight * 0.58 + 0.14, 3.15)
            camera.fov = 40
            camera.updateProjectionMatrix()
            camera.position.copy(api.defaultPos)
            controls.target.copy(api.defaultTarget)
            controls.minDistance = 0.95
            controls.maxDistance = 6.5
            controls.update()
          }

          applyStudioLookDev(api, lookDevRef.current)
          onReady?.()
        },
        (err) => {
          if (disposed) return
          console.error('GLB parse failed:', err)
          onErrorRef.current?.(
            err instanceof Error
              ? err.message
              : 'Could not decode this .glb file.',
          )
        },
      )
    } else if (solid) {
      studioRig = buildStudioRigScaffold(false)

      const hasAtlas = Boolean(
        solid.uvs &&
          solid.atlasRgba &&
          solid.atlasSize &&
          solid.uvs.length >= (solid.positions.length / 3) * 2,
      )
      const geometry = new THREE.BufferGeometry()

      let pbrMaterial: THREE.MeshStandardMaterial
      let normalTex: THREE.DataTexture | null = null
      let ormTex: THREE.DataTexture | null = null

      const makeDataTex = (
        rgba: Uint8Array,
        size: number,
        colorSpace: THREE.ColorSpace,
      ): THREE.DataTexture => {
        const tex = new THREE.DataTexture(rgba, size, size, THREE.RGBAFormat)
        tex.colorSpace = colorSpace
        tex.flipY = false
        tex.wrapS = THREE.ClampToEdgeWrapping
        tex.wrapT = THREE.ClampToEdgeWrapping
        tex.magFilter = THREE.LinearFilter
        tex.minFilter = saveGpuMem
          ? THREE.LinearFilter
          : THREE.LinearMipmapLinearFilter
        tex.generateMipmaps = !saveGpuMem
        tex.needsUpdate = true
        disposables.push(tex)
        return tex
      }

      if (hasAtlas && solid.uvs && solid.atlasRgba && solid.atlasSize) {
        geometry.setAttribute(
          'position',
          new THREE.BufferAttribute(solid.positions, 3),
        )
        if (solid.normals && solid.normals.length === solid.positions.length) {
          geometry.setAttribute(
            'normal',
            new THREE.BufferAttribute(solid.normals, 3),
          )
        }
        geometry.setAttribute('uv', new THREE.BufferAttribute(solid.uvs, 2))
        if (
          solid.tangents &&
          solid.tangents.length === (solid.positions.length / 3) * 4
        ) {
          geometry.setAttribute(
            'tangent',
            new THREE.BufferAttribute(solid.tangents, 4),
          )
        }
        geometry.setIndex(new THREE.Uint32BufferAttribute(solid.indices, 1))
        if (!solid.normals || solid.normals.length !== solid.positions.length) {
          geometry.computeVertexNormals()
        }
        geometry.computeBoundingBox()

        const atlasTex = makeDataTex(
          solid.atlasRgba,
          solid.atlasSize,
          THREE.SRGBColorSpace,
        )
        if (solid.normalRgba) {
          normalTex = makeDataTex(
            solid.normalRgba,
            solid.atlasSize,
            THREE.NoColorSpace,
          )
        }
        if (solid.ormRgba) {
          ormTex = makeDataTex(
            solid.ormRgba,
            solid.atlasSize,
            THREE.NoColorSpace,
          )
        }

        pbrMaterial = new THREE.MeshStandardMaterial({
          map: atlasTex,
          normalMap: normalTex,
          normalScale: new THREE.Vector2(1, 1),
          roughnessMap: ormTex,
          metalnessMap: ormTex,
          aoMap: ormTex,
          aoMapIntensity: ormTex ? 0.85 : 0,
          roughness: ormTex ? 1.0 : 0.58,
          metalness: ormTex ? 1.0 : 0.0,
          side: THREE.FrontSide,
        })
      } else {
        const oriented = solid.alreadyYUp ? solid : tripoToYUp(solid)
        geometry.setAttribute(
          'position',
          new THREE.BufferAttribute(oriented.positions, 3),
        )
        geometry.setAttribute(
          'color',
          new THREE.BufferAttribute(oriented.colors, 3),
        )
        geometry.setIndex(new THREE.Uint32BufferAttribute(oriented.indices, 1))
        geometry.computeVertexNormals()
        geometry.computeBoundingBox()

        pbrMaterial = new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.58,
          metalness: 0.0,
          side: THREE.FrontSide,
        })
      }

      const clayMaterial = new THREE.MeshStandardMaterial({
        color: 0xc99c82,
        normalMap: normalTex,
        normalScale: new THREE.Vector2(1, 1),
        aoMap: ormTex,
        aoMapIntensity: ormTex ? 0.9 : 0,
        roughness: 0.64,
        metalness: 0.0,
        side: THREE.FrontSide,
      })

      const normalMaterial = new THREE.MeshNormalMaterial({
        normalMap: normalTex,
        normalScale: new THREE.Vector2(1, 1),
        side: THREE.FrontSide,
      })

      const wireMaterial = new THREE.MeshBasicMaterial({
        color: 0x0b1a22,
        wireframe: true,
        transparent: true,
        opacity: 0.42,
        depthWrite: false,
      })

      const solidMesh = new THREE.Mesh(geometry, pbrMaterial)
      const wireMesh = new THREE.Mesh(geometry, wireMaterial)
      wireMesh.visible = false
      solidMesh.add(wireMesh)

      // Ground mesh cleanly on y = 0 studio floor with max extent 1.6
      let meshHeight = 1.4
      if (geometry.boundingBox) {
        const box = geometry.boundingBox
        const size = box.getSize(new THREE.Vector3())
        const maxDim = Math.max(size.x, size.y, size.z, 1e-6)
        const scale = 1.6 / maxDim
        const cx = (box.min.x + box.max.x) * 0.5
        const cz = (box.min.z + box.max.z) * 0.5
        solidMesh.scale.setScalar(scale)
        solidMesh.position.set(-cx * scale, -box.min.y * scale, -cz * scale)
        meshHeight = size.y * scale
      }
      scene.add(solidMesh)

      // Frame camera cleanly with studio headroom/footroom between top bar and footer
      api.defaultTarget.set(0, meshHeight * 0.48, 0)
      api.defaultPos.set(0, meshHeight * 0.58 + 0.14, 3.15)
      camera.position.copy(api.defaultPos)
      controls.target.copy(api.defaultTarget)
      controls.minDistance = 0.95
      controls.maxDistance = 5.5
      controls.update()

      disposables.push(
        geometry,
        pbrMaterial,
        clayMaterial,
        normalMaterial,
        wireMaterial,
      )

      studioRig.meshes.push({
        mesh: solidMesh,
        wireMesh,
        baseMaterial: pbrMaterial,
        clayMaterial,
        normalMaterial,
      })
      api.studio = studioRig
      applyStudioLookDev(api, lookDevRef.current)
    } else if (mesh.depth && mesh.textureSource) {
      controls.target.copy(defaultTarget)
      controls.update()

      const texture = createPhotoTexture(mesh.textureSource, texOpts)
      const geometry = buildDepthGeometry({
        depth: mesh.depth,
        depthWidth: mesh.depthWidth,
        depthHeight: mesh.depthHeight,
        grid: mesh.meshGrid,
        depthScale: 0.62,
        worldWidth: 2.6,
        tearSteep: true,
        tearThreshold: 0.42,
      })
      const material = new THREE.MeshBasicMaterial({
        map: texture,
        side: THREE.DoubleSide,
      })
      const photoMesh = new THREE.Mesh(geometry, material)
      scene.add(photoMesh)
      disposables.push(texture, geometry, material)

      const backGeo = new THREE.PlaneGeometry(8, 8)
      const backMat = new THREE.MeshBasicMaterial({
        color: 0x0a1219,
        transparent: true,
        opacity: 0.9,
      })
      const back = new THREE.Mesh(backGeo, backMat)
      back.position.z = -0.8
      scene.add(back)
      disposables.push(backGeo, backMat)
    }

    apiRef.current = api

    const animCamPos = new THREE.Vector3()
    let frame = 0
    let prevTime = performance.now()
    const tick = (now: number) => {
      if (disposed) return
      frame = requestAnimationFrame(tick)
      const dt = Math.min(0.05, Math.max(0.001, (now - prevTime) / 1000))
      prevTime = now

      if (playAnimRef.current && api.mixer) {
        api.mixer.update(dt)
        if (api.animatedCamera) {
          api.animatedCamera.updateMatrixWorld(true)
          api.animatedCamera.getWorldPosition(animCamPos)
          camera.position.copy(animCamPos)
        }
      }
      controls.update()
      renderer.render(scene, camera)
    }
    frame = requestAnimationFrame(tick)
    if (!loadedGlb) {
      onReady?.()
    }

    const onResize = () => {
      const w = mount.clientWidth
      const h = mount.clientHeight
      if (w < 2 || h < 2) return
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h, false)
    }
    const ro = new ResizeObserver(onResize)
    ro.observe(mount)

    return () => {
      disposed = true
      cancelAnimationFrame(frame)
      ro.disconnect()
      controls.removeEventListener('start', onControlsStart)
      controls.dispose()
      api.mixer?.stopAllAction()
      for (const d of disposables) d.dispose()
      try {
        renderer.forceContextLoss()
      } catch {
        /* ignore */
      }
      renderer.dispose()
      if (renderer.domElement.parentElement === mount) {
        mount.removeChild(renderer.domElement)
      }
      apiRef.current = null
    }
  }, [needsWebGL, mesh, useSolid, onReady])

  if (!needsWebGL) {
    return (
      <div className="viewer-mount photo-preview-stage">
        <canvas
          ref={previewCanvasRef}
          className="photo-preview-canvas"
          aria-label="Photo3D photo preview"
        />
      </div>
    )
  }

  return <div className="viewer-mount" ref={mountRef} />
})

export default DepthViewer
