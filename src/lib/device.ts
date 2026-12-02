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
  /** Force WASM for ORT ML stages (Safari/iOS WebGPU ORT spikes RAM) */
  forceWasmML: boolean
  /**
   * Run serialized coarse + overlapping fine tiles for depth estimation so
   * iPhone Safari matches desktop 518px detail with ~5.6× smaller ViT peak RAM.
   */
  useTiledDepth: boolean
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
  // Chrome/Chromium/Edge/Firefox/Android WebView on iOS still use WebKit —
  // treat all iOS browsers as Safari-memory-class.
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

  // Safari/iOS WebGPU + ORT spikes GPU/unified RAM; WASM is predictable and bounded.
  const forceWasmML = isIOS || isSafari

  if (isIOS) {
    return {
      isMobile: true,
      isIOS: true,
      isSafari,
      hasWebGPU: params.hasWebGPU,
      webgpuSoftware: params.webgpuSoftware,
      preferFallback: true,
      forceWasmML: true,
      useTiledDepth: true,
      disposeModelsAfterUse: true,
      // Keep desktop-class depth detail (518px via <=336px serialized tiles)
      // and 256 mesh grid (~3.7 MB geometry) while disposing models before WebGL.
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
    forceWasmML: false,
    useTiledDepth: false,
    disposeModelsAfterUse: false,
    maxTextureEdge: 3072,
    inferenceLongEdge: 518,
    depthTileEdge: 518,
    meshGrid: 256,
    tripoSlabCells: 32,
    tripoBatchSize: 8192,
  }
}

export async function detectDevice(): Promise<DeviceProfile> {
  let hasWebGPU = false
  let webgpuSoftware = false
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
        // GPUAdapterInfo fields are prototype getters — do NOT object-spread
        // them (spread yields {}); read each property explicitly.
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

  return buildDeviceProfile({
    userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : '',
    maxTouchPoints:
      typeof navigator !== 'undefined' &&
      typeof navigator.maxTouchPoints === 'number'
        ? navigator.maxTouchPoints
        : 0,
    innerWidth: typeof window !== 'undefined' ? window.innerWidth : 1280,
    hasWebGPU,
    webgpuSoftware,
    deviceMemoryGb: estimateDeviceMemoryGb(),
  })
}

export function tierForProfile(profile: DeviceProfile): QualityTier {
  // Desktop and tiled-chunked iOS both target desktop quality (Base q8) first,
  // with automatic graceful fallback to Small fp16 inside estimateDepth if OOM.
  if (profile.isIOS) return 'quality'
  return profile.preferFallback ? 'fallback' : 'quality'
}
