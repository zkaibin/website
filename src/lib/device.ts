import { getEpOverride } from './diagnostics'

export type QualityTier = 'quality' | 'fallback'

export interface DeviceProfile {
  isMobile: boolean
  /** iPhone / iPad / iPod (incl. iPadOS desktop UA) */
  isIOS: boolean
  /** Safari browser (incl. iOS WebKit shells) */
  isSafari: boolean
  hasWebGPU: boolean
  /** True when adapter is software / SwiftShader / forced fallback */
  webgpuSoftware: boolean
  /** Prefer constrained batching / fallback safeguards on lower-memory devices */
  preferFallback: boolean
  /** Force WASM for ORT ML stages (Safari/iOS WebGPU ORT crashes / spikes RAM) */
  forceWasmML: boolean
  /**
   * Run serialized coarse + overlapping fine tiles for depth estimation so
   * iPhone Safari matches desktop 518px detail with ~5.6× smaller ViT peak RAM.
   */
  useTiledDepth: boolean
  /**
   * On iOS, defer loading Depth Anything V2 until the user explicitly requests
   * Depth parallax so On-device 3D / Cloud GLB start with 0 MB of depth WASM.
   */
  lazyDepth: boolean
  /**
   * Run each ML stage (depth, matte, TripoSR encoder, TripoSR decoder) in its
   * own ephemeral Web Worker and call worker.terminate() afterward so WebKit
   * unmaps 100% of WASM linear memory between stages.
   */
  useIsolatedWorkers: boolean
  /** Immediately dispose ML model sessions before WebGL / next-stage allocation */
  disposeModelsAfterUse: boolean
  maxTextureEdge: number
  /** Target effective long edge for depth estimation (518 desktop & tiled iOS) */
  inferenceLongEdge: number
  /** Maximum single inference pass long edge when tiling depth */
  depthTileEdge: number
  meshGrid: number
  /** Number of Z cell layers per serialized TripoSR marching-cubes chunk */
  tripoSlabCells: number
  /** Decoder query batch size per TripoSR inference chunk */
  tripoBatchSize: number
}

type GpuInfo = {
  vendor?: string
  architecture?: string
  description?: string
  device?: string
}

type LooseAdapter = {
  isFallbackAdapter?: boolean
  info?: GpuInfo
  requestAdapterInfo?: () => Promise<GpuInfo>
}

function estimateDeviceMemoryGb(): number | null {
  const nav = navigator as Navigator & { deviceMemory?: number }
  return typeof nav.deviceMemory === 'number' ? nav.deviceMemory : null
}

function detectIOS(ua: string, maxTouchPoints: number): boolean {
  if (/iPhone|iPad|iPod/i.test(ua)) return true
  // iPadOS 13+ can report as Macintosh with touch
  if (/Macintosh/i.test(ua) && maxTouchPoints > 1) {
    return true
  }
  return false
}

function detectSafari(ua: string, isIOS: boolean): boolean {
  // Chrome/Chromium/Edge/Firefox on iOS all use WebKit — treat all iOS as Safari-memory-class.
  if (isIOS) return true
  return /Safari/i.test(ua) && !/Chrome|Chromium|Edg|OPR|Firefox/i.test(ua)
}

function looksLikeSoftwareGpu(info: {
  isFallbackAdapter?: boolean
  vendor?: string
  architecture?: string
  description?: string
  device?: string
}): boolean {
  if (info.isFallbackAdapter) return true
  const blob = [
    info.vendor,
    info.architecture,
    info.description,
    info.device,
  ]
    .filter(Boolean)
    .join(' ')
    .toLowerCase()
  return /swiftshader|llvmpipe|softpipe|software|microsoft basic render|lavapipe/.test(
    blob,
  )
}

/** Pure profile builder (unit-testable across desktop / iOS / mobile configs). */
export function buildDeviceProfile(params: {
  userAgent: string
  maxTouchPoints: number
  innerWidth: number
  hasWebGPU: boolean
  webgpuSoftware: boolean
  deviceMemoryGb: number | null
  hasWorker?: boolean
  epOverride?: 'wasm' | 'webgpu' | null
}): DeviceProfile {
  const isIOS = detectIOS(params.userAgent, params.maxTouchPoints)
  const isSafari = detectSafari(params.userAgent, isIOS)
  const isMobile =
    isIOS ||
    /Android|Mobile/i.test(params.userAgent) ||
    (params.maxTouchPoints > 1 && params.innerWidth < 900)

  const preferFallback =
    isMobile ||
    isIOS ||
    (params.deviceMemoryGb !== null && params.deviceMemoryGb < 4) ||
    params.webgpuSoftware

  // iOS 26 Safari exposes navigator.gpu, but ORT Web's WebGPU EP currently leaks
  // GPU-process memory / crashes tabs on iOS 26 WebKit (and unified memory still
  // peaks higher during JS->WASM->GPU upload). Default to WASM unless overridden
  // via `?ep=webgpu` for testing.
  let forceWasmML = isIOS || isSafari
  if (params.epOverride === 'webgpu') forceWasmML = false
  else if (params.epOverride === 'wasm') forceWasmML = true

  const useIsolatedWorkers = params.hasWorker !== false

  if (isIOS) {
    return {
      isMobile: true,
      isIOS: true,
      isSafari,
      hasWebGPU: params.hasWebGPU,
      webgpuSoftware: params.webgpuSoftware,
      preferFallback: true,
      forceWasmML,
      useTiledDepth: true,
      lazyDepth: true,
      useIsolatedWorkers,
      disposeModelsAfterUse: true,
      // Keep desktop-class depth detail (518px via <=336px serialized tiles)
      // and 256 mesh grid (~3.7 MB geometry) while isolating every model in its own Worker.
      maxTextureEdge: 1536,
      inferenceLongEdge: 518,
      depthTileEdge: 336,
      meshGrid: 256,
      tripoSlabCells: 16,
      tripoBatchSize: 512,
    }
  }

  if (preferFallback) {
    return {
      isMobile,
      isIOS: false,
      isSafari,
      hasWebGPU: params.hasWebGPU,
      webgpuSoftware: params.webgpuSoftware,
      preferFallback: true,
      forceWasmML,
      useTiledDepth: isMobile,
      lazyDepth: false,
      useIsolatedWorkers,
      disposeModelsAfterUse: isMobile,
      maxTextureEdge: isMobile ? 1536 : 2048,
      inferenceLongEdge: isMobile ? 518 : 392,
      depthTileEdge: 392,
      meshGrid: isMobile ? 224 : 192,
      tripoSlabCells: 24,
      tripoBatchSize: 2048,
    }
  }

  return {
    isMobile,
    isIOS: false,
    isSafari,
    hasWebGPU: params.hasWebGPU,
    webgpuSoftware: params.webgpuSoftware,
    preferFallback: false,
    forceWasmML,
    useTiledDepth: false,
    lazyDepth: false,
    useIsolatedWorkers,
    disposeModelsAfterUse: false,
    maxTextureEdge: 3072,
    inferenceLongEdge: 518,
    depthTileEdge: 518,
    meshGrid: 256,
    tripoSlabCells: 32,
    tripoBatchSize: 8192,
  }
}

export function summarizeDeviceProfile(profile: DeviceProfile): string {
  const os = profile.isIOS ? 'iOS' : profile.isMobile ? 'Mobile' : 'Desktop'
  const browser = profile.isSafari ? 'WebKit' : 'Browser'
  const gpu = profile.hasWebGPU
    ? profile.webgpuSoftware
      ? 'WebGPU(sw)'
      : 'WebGPU'
    : 'no-WebGPU'
  const ep = profile.forceWasmML ? 'wasm' : 'webgpu|wasm'
  return `${os}/${browser} · ${gpu} · EP:${ep} · workers:${profile.useIsolatedWorkers ? 'isolated' : 'main'}`
}

export async function detectDevice(): Promise<DeviceProfile> {
  const epOverride = getEpOverride()
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : ''
  const maxTouchPoints =
    typeof navigator !== 'undefined' &&
    typeof navigator.maxTouchPoints === 'number'
      ? navigator.maxTouchPoints
      : 0
  const isIOS = detectIOS(ua, maxTouchPoints)

  let hasWebGPU = false
  let webgpuSoftware = false
  // Skip probing navigator.gpu on iOS unless `?ep=webgpu` is explicitly requested:
  // avoids initializing WebKit's GPU/Metal WebGPU process unnecessarily.
  if (!isIOS || epOverride === 'webgpu') {
    try {
      hasWebGPU = typeof navigator !== 'undefined' && 'gpu' in navigator
      if (hasWebGPU) {
        const gpu = (navigator as Navigator & { gpu?: GPU }).gpu
        const raw = await gpu?.requestAdapter({
          powerPreference: 'high-performance',
        })
        const adapter = raw as unknown as LooseAdapter | null | undefined
        hasWebGPU = Boolean(adapter)
        if (adapter) {
          let rawInfo: GpuInfo | undefined = adapter.info
          if (!rawInfo && typeof adapter.requestAdapterInfo === 'function') {
            try {
              rawInfo = await adapter.requestAdapterInfo()
            } catch {
              /* ignore */
            }
          }
          const info: GpuInfo = {
            vendor: rawInfo?.vendor,
            architecture: rawInfo?.architecture,
            description: rawInfo?.description,
            device: rawInfo?.device,
          }
          webgpuSoftware = looksLikeSoftwareGpu({
            vendor: info.vendor,
            architecture: info.architecture,
            description: info.description,
            device: info.device,
            isFallbackAdapter: Boolean(adapter.isFallbackAdapter),
          })
        }
      }
    } catch {
      hasWebGPU = false
      webgpuSoftware = false
    }
  }

  return buildDeviceProfile({
    userAgent: ua,
    maxTouchPoints,
    innerWidth: typeof window !== 'undefined' ? window.innerWidth : 1280,
    hasWebGPU,
    webgpuSoftware,
    deviceMemoryGb: estimateDeviceMemoryGb(),
    hasWorker: typeof Worker !== 'undefined',
    epOverride,
  })
}

export function tierForProfile(profile: DeviceProfile): QualityTier {
  // Desktop and isolated-worker tiled iOS both target desktop quality (Base q8) first,
  // with automatic graceful fallback to Small fp16 inside estimateDepth if OOM.
  if (profile.isIOS) return 'quality'
  return profile.preferFallback ? 'fallback' : 'quality'
}
