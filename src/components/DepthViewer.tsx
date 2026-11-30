import { useEffect, useRef, useImperativeHandle, forwardRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import {
  buildDepthGeometry,
  createPhotoTexture,
} from '../lib/geometry'
import { downloadCanvasPng } from '../lib/capture'

export interface ViewerMeshData {
  depth: Float32Array
  depthWidth: number
  depthHeight: number
  textureSource: HTMLCanvasElement
  meshGrid: number
}

export interface DepthViewerHandle {
  saveView: (fileName?: string) => Promise<void>
  resetCamera: () => void
}

interface Props {
  mesh: ViewerMeshData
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
  { mesh, onReady },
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
    // Soft clamps: keep orbit in a plausible parallax range (avoid edge-on smear)
    controls.minDistance = 1.45
    controls.maxDistance = 3.35
    controls.minPolarAngle = Math.PI * 0.38
    controls.maxPolarAngle = Math.PI * 0.62
    controls.minAzimuthAngle = -Math.PI * 0.22
    controls.maxAzimuthAngle = Math.PI * 0.22
    controls.target.copy(defaultTarget)
    controls.update()

    const texture = createPhotoTexture(mesh.textureSource)
    const geometry = buildDepthGeometry({
      depth: mesh.depth,
      depthWidth: mesh.depthWidth,
      depthHeight: mesh.depthHeight,
      grid: mesh.meshGrid,
      depthScale: 0.62,
      worldWidth: 2.6,
    })

    const material = new THREE.MeshBasicMaterial({
      map: texture,
      side: THREE.DoubleSide,
    })
    const photoMesh = new THREE.Mesh(geometry, material)
    scene.add(photoMesh)

    const backGeo = new THREE.PlaneGeometry(8, 8)
    const backMat = new THREE.MeshBasicMaterial({
      color: 0x0a1219,
      transparent: true,
      opacity: 0.9,
    })
    const back = new THREE.Mesh(backGeo, backMat)
    back.position.z = -0.8
    scene.add(back)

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
      geometry.dispose()
      material.dispose()
      texture.dispose()
      backGeo.dispose()
      backMat.dispose()
      renderer.dispose()
      if (renderer.domElement.parentElement === mount) {
        mount.removeChild(renderer.domElement)
      }
      apiRef.current = null
    }
  }, [mesh, onReady])

  return <div className="viewer-mount" ref={mountRef} />
})

export default DepthViewer
