import { useEffect, useRef, useImperativeHandle, forwardRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import {
  buildDepthGeometry,
  buildBackgroundGeometry,
  createPhotoTexture,
  createAlphaTexture,
} from '../lib/geometry'
import { downloadCanvasPng } from '../lib/capture'

export interface MidLayerMeshData {
  texture: HTMLCanvasElement
  depth: Float32Array
  depthWidth: number
  depthHeight: number
  drop: Float32Array
  dropWidth: number
  dropHeight: number
  worldScale: number
  coverage: number
}

export interface LayeredMeshData {
  backgroundTexture: HTMLCanvasElement
  backgroundDepth: Float32Array
  depthWidth: number
  depthHeight: number
  foregroundDrop: Float32Array
  /** Drop mask is at original depth resolution — store dims */
  dropWidth: number
  dropHeight: number
  backgroundWorldScale: number
  /** Soft subject alpha for FG compositing (hair/fur) */
  softAlpha?: Float32Array
  softAlphaWidth?: number
  softAlphaHeight?: number
  /** G2 mid layer when present */
  mid?: MidLayerMeshData
  modelLabel: string
  modelId: string
  approxMb: number
  device: string
  generative: boolean
  matteLabel?: string
  matteId?: string
}

export interface ViewerMeshData {
  depth: Float32Array
  depthWidth: number
  depthHeight: number
  textureSource: HTMLCanvasElement
  meshGrid: number
  /** When set and useLayers, render FG+BG (+ mid) instead of single mesh */
  layers?: LayeredMeshData
  /** Original depth dims for FG (when layers use expanded BG depth) */
  fgDepth?: Float32Array
  fgDepthWidth?: number
  fgDepthHeight?: number
}

export interface DepthViewerHandle {
  saveView: (fileName?: string) => Promise<void>
  resetCamera: () => void
}

interface Props {
  mesh: ViewerMeshData
  /** Prefer layered scene when layers exist */
  useLayers?: boolean
  /** Show wider orbit when enhanced */
  enhancedOrbit?: boolean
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
  { mesh, useLayers = true, enhancedOrbit = false, onReady },
  ref,
) {
  const mountRef = useRef<HTMLDivElement>(null)
  const apiRef = useRef<ViewerApi | null>(null)

  useImperativeHandle(ref, () => ({
    async saveView(fileName = 'photo3d-view.png') {
      const api = apiRef.current
      if (!api) return
      api.renderer.render(api.scene, api.camera)
      await downloadCanvasPng(api.renderer.domElement, fileName)
    },
    resetCamera() {
      const api = apiRef.current
      if (!api) return
      api.camera.position.copy(api.defaultPos)
      api.controls.target.copy(api.defaultTarget)
      api.controls.update()
    },
  }))

  useEffect(() => {
    const mount = mountRef.current
    if (!mount) return

    const width = mount.clientWidth || window.innerWidth
    const height = mount.clientHeight || window.innerHeight

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x05080c)

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 40)
    const defaultPos = new THREE.Vector3(0, 0, 2.35)
    const defaultTarget = new THREE.Vector3(0, 0, 0)
    camera.position.copy(defaultPos)

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
      alpha: false,
    })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.setSize(width, height, false)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    mount.appendChild(renderer.domElement)
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    renderer.domElement.style.display = 'block'
    renderer.domElement.setAttribute('aria-label', 'Photo3D parallax viewer')

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controls.enablePan = true
    controls.screenSpacePanning = true
    controls.rotateSpeed = 0.55
    controls.zoomSpeed = 0.7
    controls.panSpeed = 0.45

    const wide = enhancedOrbit && useLayers && Boolean(mesh.layers)
    controls.minDistance = wide ? 1.25 : 1.45
    controls.maxDistance = wide ? 3.85 : 3.35
    controls.minPolarAngle = Math.PI * (wide ? 0.32 : 0.38)
    controls.maxPolarAngle = Math.PI * (wide ? 0.68 : 0.62)
    controls.minAzimuthAngle = -Math.PI * (wide ? 0.38 : 0.22)
    controls.maxAzimuthAngle = Math.PI * (wide ? 0.38 : 0.22)
    controls.target.copy(defaultTarget)
    controls.update()

    const disposables: Array<{ dispose: () => void }> = []

    // Layered fill already holds extra canvases; skip mip chains on touch /
    // iOS-class devices to keep GPU memory under Safari's jetsam threshold.
    const saveGpuMem =
      typeof navigator !== 'undefined' &&
      (/iPhone|iPad|iPod|Android|Mobile/i.test(navigator.userAgent) ||
        (navigator.maxTouchPoints > 1 && window.innerWidth < 900))
    const texOpts = saveGpuMem ? { mipmaps: false } : undefined

    const layered = useLayers && mesh.layers
    if (layered && mesh.layers) {
      const L = mesh.layers
      const bgTex = createPhotoTexture(L.backgroundTexture, texOpts)
      const bgGeo = buildBackgroundGeometry({
        depth: L.backgroundDepth,
        depthWidth: L.depthWidth,
        depthHeight: L.depthHeight,
        grid: Math.min(mesh.meshGrid + 32, saveGpuMem ? 192 : 320),
        depthScale: 0.58,
        worldWidth: 2.6 * L.backgroundWorldScale,
        tearSteep: false,
      })
      const bgMat = new THREE.MeshBasicMaterial({
        map: bgTex,
        side: THREE.DoubleSide,
        depthWrite: true,
      })
      const bgMesh = new THREE.Mesh(bgGeo, bgMat)
      // Farther than mid / FG
      bgMesh.position.z = -0.04
      scene.add(bgMesh)
      disposables.push(bgTex, bgGeo, bgMat)

      if (L.mid && L.mid.coverage > 0) {
        const M = L.mid
        const midTex = createPhotoTexture(M.texture, texOpts)
        const midGeo = buildDepthGeometry({
          depth: M.depth,
          depthWidth: M.depthWidth,
          depthHeight: M.depthHeight,
          grid: Math.min(mesh.meshGrid + 16, saveGpuMem ? 176 : 288),
          depthScale: 0.5,
          worldWidth: 2.6 * M.worldScale,
          tearSteep: true,
          tearThreshold: 0.5,
          dropMask: M.drop,
          dropMaskWidth: M.dropWidth,
          dropMaskHeight: M.dropHeight,
          dropSampleCorners: true,
          zBias: -0.05,
        })
        const midMat = new THREE.MeshBasicMaterial({
          map: midTex,
          side: THREE.DoubleSide,
          depthWrite: true,
        })
        const midMesh = new THREE.Mesh(midGeo, midMat)
        scene.add(midMesh)
        disposables.push(midTex, midGeo, midMat)
      }

      const fgDepth = mesh.fgDepth ?? mesh.depth
      const fgDw = mesh.fgDepthWidth ?? mesh.depthWidth
      const fgDh = mesh.fgDepthHeight ?? mesh.depthHeight
      const fgTex = createPhotoTexture(mesh.textureSource, texOpts)
      const fgGeo = buildDepthGeometry({
        depth: fgDepth,
        depthWidth: fgDw,
        depthHeight: fgDh,
        grid: mesh.meshGrid,
        depthScale: 0.62,
        worldWidth: 2.6,
        // Soft silhouette drop + high tear threshold (avoid body punch-through).
        tearSteep: true,
        tearThreshold: 0.55,
        dropMask: L.foregroundDrop,
        dropMaskWidth: L.dropWidth,
        dropMaskHeight: L.dropHeight,
        dropSampleCorners: true,
      })

      const useSoftAlpha =
        L.softAlpha &&
        L.softAlphaWidth &&
        L.softAlphaHeight &&
        L.softAlpha.length === L.softAlphaWidth * L.softAlphaHeight

      let fgMat: THREE.MeshBasicMaterial
      if (useSoftAlpha && L.softAlpha && L.softAlphaWidth && L.softAlphaHeight) {
        const alphaTex = createAlphaTexture(
          L.softAlpha,
          L.softAlphaWidth,
          L.softAlphaHeight,
        )
        fgMat = new THREE.MeshBasicMaterial({
          map: fgTex,
          alphaMap: alphaTex,
          transparent: true,
          // Soft fringe without full sort pain; hole band still from dropMask.
          alphaTest: 0.08,
          side: THREE.DoubleSide,
          depthWrite: true,
        })
        disposables.push(alphaTex)
      } else {
        fgMat = new THREE.MeshBasicMaterial({
          map: fgTex,
          side: THREE.DoubleSide,
          depthWrite: true,
        })
      }
      const fgMesh = new THREE.Mesh(fgGeo, fgMat)
      scene.add(fgMesh)
      disposables.push(fgTex, fgGeo, fgMat)
    } else {
      const texture = createPhotoTexture(mesh.textureSource, texOpts)
      const geometry = buildDepthGeometry({
        depth: mesh.depth,
        depthWidth: mesh.depthWidth,
        depthHeight: mesh.depthHeight,
        grid: mesh.meshGrid,
        depthScale: 0.62,
        worldWidth: 2.6,
        // F0 baseline: tear steep triangles even without fill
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
      cancelAnimationFrame(frame)
      ro.disconnect()
      controls.dispose()
      for (const d of disposables) d.dispose()
      // Safari often keeps GPU memory after dispose(); force context loss
      // before fill so peak stays under ~1.1 GB with ORT WASM.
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
  }, [mesh, useLayers, enhancedOrbit, onReady])

  return <div className="viewer-mount" ref={mountRef} />
})

export default DepthViewer
