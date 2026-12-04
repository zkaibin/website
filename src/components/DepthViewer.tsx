import { useEffect, useRef, useImperativeHandle, forwardRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { buildDepthGeometry, createPhotoTexture } from '../lib/geometry'
import { tripoToYUp } from '../lib/glbEncode'
import { downloadCanvasPng } from '../lib/capture'

export type StudioShadingMode = 'pbr' | 'clay' | 'normal' | 'wireframe'
export type StudioLightPreset = 'studio' | 'dramatic' | 'daylight'

export interface StudioLookDev {
  shading: StudioShadingMode
  lightPreset: StudioLightPreset
  lightAngleDeg: number
  exposure: number
  showShadows: boolean
}

export const DEFAULT_STUDIO_LOOKDEV: StudioLookDev = {
  shading: 'pbr',
  lightPreset: 'studio',
  lightAngleDeg: 0,
  exposure: 1.05,
  showShadows: true,
}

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

export interface ViewerMeshData {
  /** Null when lazy depth hasn't been requested yet (zero-WebGL 2D photo preview on iOS) */
  depth: Float32Array | null
  depthWidth: number
  depthHeight: number
  textureSource: HTMLCanvasElement
  meshGrid: number
  /** When set, prefer solid mesh over parallax depth preview */
  solid?: SolidMeshViewData
}

export interface DepthViewerHandle {
  saveView: (fileName?: string) => Promise<void>
  resetCamera: () => void
}

interface Props {
  mesh: ViewerMeshData
  /** Prefer TripoSR solid mesh when present */
  useSolid?: boolean
  /** Blender-style studio look-dev settings for solid 3D turntable */
  lookDev?: StudioLookDev
  onReady?: () => void
}

interface StudioRig {
  lightRig: THREE.Group
  hemi: THREE.HemisphereLight
  key: THREE.DirectionalLight
  fill: THREE.DirectionalLight
  rim: THREE.DirectionalLight
  shadowFloor: THREE.Mesh | null
  studioDisc: THREE.Mesh | null
  solidMesh: THREE.Mesh
  wireMesh: THREE.Mesh
  pbrMaterial: THREE.MeshStandardMaterial
  clayMaterial: THREE.MeshStandardMaterial
  normalMaterial: THREE.MeshNormalMaterial
  saveGpuMem: boolean
}

interface ViewerApi {
  renderer: THREE.WebGLRenderer
  camera: THREE.PerspectiveCamera
  controls: OrbitControls
  scene: THREE.Scene
  defaultPos: THREE.Vector3
  defaultTarget: THREE.Vector3
  studio: StudioRig | null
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

function applyStudioLookDev(
  api: ViewerApi,
  lookDev: StudioLookDev,
): void {
  const rig = api.studio
  if (!rig) return

  api.renderer.toneMappingExposure = lookDev.exposure
  applyLightPreset(rig, lookDev.lightPreset, api.scene)
  rig.lightRig.rotation.y = (lookDev.lightAngleDeg * Math.PI) / 180

  const shadowsOn = lookDev.showShadows && !rig.saveGpuMem
  rig.key.castShadow = shadowsOn
  rig.solidMesh.castShadow = shadowsOn
  rig.solidMesh.receiveShadow = shadowsOn
  if (rig.shadowFloor) rig.shadowFloor.visible = shadowsOn
  if (rig.studioDisc) rig.studioDisc.visible = lookDev.shading !== 'normal'

  if (lookDev.shading === 'clay') {
    rig.solidMesh.material = rig.clayMaterial
    rig.wireMesh.visible = false
  } else if (lookDev.shading === 'normal') {
    rig.solidMesh.material = rig.normalMaterial
    rig.wireMesh.visible = false
  } else if (lookDev.shading === 'wireframe') {
    rig.solidMesh.material = rig.clayMaterial
    rig.wireMesh.visible = true
  } else {
    rig.solidMesh.material = rig.pbrMaterial
    rig.wireMesh.visible = false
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

const DepthViewer = forwardRef<DepthViewerHandle, Props>(function DepthViewer(
  { mesh, useSolid = true, lookDev = DEFAULT_STUDIO_LOOKDEV, onReady },
  ref,
) {
  const mountRef = useRef<HTMLDivElement>(null)
  const previewCanvasRef = useRef<HTMLCanvasElement>(null)
  const apiRef = useRef<ViewerApi | null>(null)
  const lookDevRef = useRef<StudioLookDev>(lookDev)

  const hasSolid = Boolean(useSolid && mesh.solid)
  const needsWebGL = Boolean(hasSolid || mesh.depth)

  useEffect(() => {
    lookDevRef.current = lookDev
    if (apiRef.current) {
      applyStudioLookDev(apiRef.current, lookDev)
    }
  }, [lookDev])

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
    scene.background = new THREE.Color(0x090d13)

    const solid = useSolid && mesh.solid ? mesh.solid : null
    const fullOrbit = Boolean(solid)
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.05, 40)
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
      renderer.toneMapping = THREE.AgXToneMapping
      renderer.toneMappingExposure = lookDevRef.current.exposure
      if (!saveGpuMem) {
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
      solid ? 'Photo3D solid mesh viewer' : 'Photo3D parallax viewer',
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
      controls.minDistance = 0.95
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

    const disposables: Array<{ dispose: () => void }> = []
    let studioRig: StudioRig | null = null

    if (solid) {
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
      if (!saveGpuMem) {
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
      defaultTarget.set(0, meshHeight * 0.48, 0)
      defaultPos.set(0, meshHeight * 0.58 + 0.14, 3.15)
      camera.position.copy(defaultPos)
      controls.target.copy(defaultTarget)
      controls.update()

      // Studio ground disc + soft contact shadow catcher at y = 0
      const floorGeo = new THREE.CircleGeometry(2.6, 64)
      const floorTex = createStudioFloorTexture()
      const discMat = new THREE.MeshBasicMaterial({
        map: floorTex,
        transparent: true,
        depthWrite: false,
      })
      const studioDisc = new THREE.Mesh(floorGeo, discMat)
      studioDisc.rotation.x = -Math.PI / 2
      studioDisc.position.y = -0.003
      scene.add(studioDisc)
      disposables.push(floorGeo, floorTex, discMat)

      let shadowFloor: THREE.Mesh | null = null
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

      disposables.push(
        geometry,
        pbrMaterial,
        clayMaterial,
        normalMaterial,
        wireMaterial,
      )

      studioRig = {
        lightRig,
        hemi,
        key,
        fill,
        rim,
        shadowFloor,
        studioDisc,
        solidMesh,
        wireMesh,
        pbrMaterial,
        clayMaterial,
        normalMaterial,
        saveGpuMem,
      }
    } else if (mesh.depth) {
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

    const api: ViewerApi = {
      renderer,
      camera,
      controls,
      scene,
      defaultPos: defaultPos.clone(),
      defaultTarget: defaultTarget.clone(),
      studio: studioRig,
    }
    apiRef.current = api
    if (studioRig) {
      applyStudioLookDev(api, lookDevRef.current)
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
