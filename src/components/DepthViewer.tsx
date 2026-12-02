import { useEffect, useRef, useImperativeHandle, forwardRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { buildDepthGeometry, createPhotoTexture } from '../lib/geometry'
import { tripoToYUp } from '../lib/glbEncode'
import { downloadCanvasPng } from '../lib/capture'

/** Client TripoSR solid mesh (full 360° orbit). */
export interface SolidMeshViewData {
  positions: Float32Array
  normals?: Float32Array
  uvs?: Float32Array
  colors: Float32Array
  indices: Uint32Array
  atlasRgba?: Uint8Array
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
  chunkCount?: number
}

/** Cloud / downloaded GLB (object URL). */
export interface GlbMeshViewData {
  objectUrl: string
  providerLabel: string
  providerId: string
  byteLength: number
  faceCount?: number
  vertexCount?: number
}

export interface ViewerMeshData {
  /** Null when lazy depth hasn't been requested yet (zero-WebGL 2D photo preview on iOS) */
  depth: Float32Array | null
  depthWidth: number
  depthHeight: number
  textureSource: HTMLCanvasElement
  meshGrid: number
  /** When set, prefer solid mesh over parallax depth preview */
  solid?: SolidMeshViewData
  /** Cloud / local GLB — preferred over solid when useGlb */
  glb?: GlbMeshViewData
}

export interface DepthViewerHandle {
  saveView: (fileName?: string) => Promise<void>
  resetCamera: () => void
}

interface Props {
  mesh: ViewerMeshData
  /** Prefer TripoSR solid mesh when present */
  useSolid?: boolean
  /** Prefer cloud/local GLB when present */
  useGlb?: boolean
  onReady?: () => void
}

interface ViewerApi {
  renderer: THREE.WebGLRenderer
  camera: THREE.PerspectiveCamera
  controls: OrbitControls
  scene: THREE.Scene
  defaultPos: THREE.Vector3
  defaultTarget: THREE.Vector3
}

const DepthViewer = forwardRef<DepthViewerHandle, Props>(function DepthViewer(
  { mesh, useSolid = true, useGlb = true, onReady },
  ref,
) {
  const mountRef = useRef<HTMLDivElement>(null)
  const previewCanvasRef = useRef<HTMLCanvasElement>(null)
  const apiRef = useRef<ViewerApi | null>(null)

  const hasGlb = Boolean(useGlb && mesh.glb)
  const hasSolid = Boolean(!hasGlb && useSolid && mesh.solid)
  const needsWebGL = Boolean(hasGlb || hasSolid || mesh.depth)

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
      api.camera.position.copy(api.defaultPos)
      api.controls.target.copy(api.defaultTarget)
      api.controls.update()
    },
  }))

  // 2D photo preview (0 MB WebGL!) when lazy depth has not run yet on iOS.
  useEffect(() => {
    if (needsWebGL) return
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
    scene.background = new THREE.Color(0x05080c)

    const glb = useGlb && mesh.glb ? mesh.glb : null
    const solid = !glb && useSolid && mesh.solid ? mesh.solid : null
    const fullOrbit = Boolean(glb || solid)
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 40)
    const defaultPos = new THREE.Vector3(
      0,
      fullOrbit ? 0.15 : 0,
      fullOrbit ? 2.6 : 2.35,
    )
    const defaultTarget = new THREE.Vector3(0, 0, 0)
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
      renderer.toneMapping = THREE.ACESFilmicToneMapping
      renderer.toneMappingExposure = 1.05
    }
    mount.appendChild(renderer.domElement)
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    renderer.domElement.style.display = 'block'
    renderer.domElement.setAttribute(
      'aria-label',
      glb
        ? 'Photo3D GLB viewer'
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
      controls.minDistance = 1.1
      controls.maxDistance = 5.5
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
    controls.target.copy(defaultTarget)
    controls.update()

    const disposables: Array<{ dispose: () => void }> = []
    let glbRoot: THREE.Object3D | null = null
    let glbCancelled = false

    const addStudioLights = () => {
      if (!saveGpuMem) {
        const pmrem = new THREE.PMREMGenerator(renderer)
        const envScene = new RoomEnvironment()
        const envRt = pmrem.fromScene(envScene, 0.04)
        scene.environment = envRt.texture
        envScene.dispose()
        pmrem.dispose()
        disposables.push(envRt)
      }
      const hemi = new THREE.HemisphereLight(
        0xf6f9ff,
        0x262a34,
        saveGpuMem ? 1.35 : 0.85,
      )
      scene.add(hemi)
      const key = new THREE.DirectionalLight(0xffffff, saveGpuMem ? 1.45 : 1.15)
      key.position.set(2.2, 3.2, 2.8)
      scene.add(key)
      const fill = new THREE.DirectionalLight(
        0xd2e0ff,
        saveGpuMem ? 0.65 : 0.45,
      )
      fill.position.set(-2.5, 1.1, 1.4)
      scene.add(fill)
      const rim = new THREE.DirectionalLight(0xfff1de, saveGpuMem ? 0.55 : 0.4)
      rim.position.set(0.0, 2.0, -3.0)
      scene.add(rim)
    }

    if (glb) {
      addStudioLights()
      const loader = new GLTFLoader()
      loader.load(
        glb.objectUrl,
        (gltf) => {
          if (glbCancelled) return
          const root = gltf.scene
          const box = new THREE.Box3().setFromObject(root)
          const size = box.getSize(new THREE.Vector3())
          const center = box.getCenter(new THREE.Vector3())
          root.position.sub(center)
          const maxDim = Math.max(size.x, size.y, size.z, 1e-6)
          root.scale.multiplyScalar(1.6 / maxDim)
          scene.add(root)
          glbRoot = root
        },
        undefined,
        (err) => {
          console.error('GLB load failed', err)
        },
      )
    } else if (solid) {
      addStudioLights()
      const hasAtlas = Boolean(
        solid.uvs &&
          solid.atlasRgba &&
          solid.atlasSize &&
          solid.uvs.length >= (solid.positions.length / 3) * 2,
      )
      const geometry = new THREE.BufferGeometry()
      let material: THREE.MeshStandardMaterial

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
        geometry.setIndex(new THREE.Uint32BufferAttribute(solid.indices, 1))
        if (!solid.normals || solid.normals.length !== solid.positions.length) {
          geometry.computeVertexNormals()
        }
        geometry.computeBoundingBox()

        const atlasTex = new THREE.DataTexture(
          solid.atlasRgba,
          solid.atlasSize,
          solid.atlasSize,
          THREE.RGBAFormat,
        )
        atlasTex.colorSpace = THREE.SRGBColorSpace
        atlasTex.flipY = false
        atlasTex.wrapS = THREE.ClampToEdgeWrapping
        atlasTex.wrapT = THREE.ClampToEdgeWrapping
        atlasTex.magFilter = THREE.LinearFilter
        atlasTex.minFilter = saveGpuMem
          ? THREE.LinearFilter
          : THREE.LinearMipmapLinearFilter
        atlasTex.generateMipmaps = !saveGpuMem
        atlasTex.needsUpdate = true
        disposables.push(atlasTex)

        material = new THREE.MeshStandardMaterial({
          map: atlasTex,
          roughness: 0.58,
          metalness: 0.0,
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

        material = new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.58,
          metalness: 0.0,
          side: THREE.FrontSide,
        })
      }

      const solidMesh = new THREE.Mesh(geometry, material)

      if (geometry.boundingBox) {
        const size = geometry.boundingBox.getSize(new THREE.Vector3())
        const center = geometry.boundingBox.getCenter(new THREE.Vector3())
        const maxDim = Math.max(size.x, size.y, size.z, 1e-6)
        const scale = 1.6 / maxDim
        solidMesh.scale.setScalar(scale)
        solidMesh.position.copy(center).multiplyScalar(-scale)
      }

      scene.add(solidMesh)
      disposables.push(geometry, material)
    } else if (mesh.depth) {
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

    apiRef.current = {
      renderer,
      camera,
      controls,
      scene,
      defaultPos: defaultPos.clone(),
      defaultTarget: defaultTarget.clone(),
    }

    let frame = 0
    let alive = true
    const tick = () => {
      if (!alive) return
      frame = requestAnimationFrame(tick)
      controls.update()
      renderer.render(scene, camera)
    }
    tick()
    onReady?.()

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
      alive = false
      glbCancelled = true
      cancelAnimationFrame(frame)
      ro.disconnect()
      controls.dispose()
      if (glbRoot) {
        scene.remove(glbRoot)
        glbRoot.traverse((obj) => {
          const meshObj = obj as THREE.Mesh
          if (meshObj.geometry) meshObj.geometry.dispose()
          const mat = meshObj.material
          if (Array.isArray(mat)) mat.forEach((m) => m.dispose())
          else if (mat) mat.dispose()
        })
      }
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
  }, [needsWebGL, mesh, useSolid, useGlb, onReady])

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
