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
  /** Prefer lower-res / smaller models on constrained devices */
  preferFallback: boolean
  /** Force WASM for inpaint (Safari/iOS WebGPU ORT spikes RAM) */
  forceWasmInpaint: boolean
  maxTextureEdge: number
  /** Longest edge for the fill working canvas (before side pad) */
  fillMaxEdge: number
  /**
   * Opt-in “Higher quality (slower)” fill work edge — may need sequential
   * multi-tile on phone; still one 512² tensor at a time.
   */
  fillMaxEdgeHQ: number
  inferenceLongEdge: number
  meshGrid: number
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

function detectIOS(): boolean {
  const ua = navigator.userAgent
  if (/iPhone|iPad|iPod/i.test(ua)) return true
  // iPadOS 13+ can report as Macintosh with touch
  if (
    /Macintosh/i.test(ua) &&
    typeof navigator.maxTouchPoints === 'number' &&
    navigator.maxTouchPoints > 1
  ) {
    return true
  }
  return false
}

function detectSafari(): boolean {
  const ua = navigator.userAgent
  // Chrome/Chromium/Edge/Firefox/Android WebView on iOS still use WebKit but
  // include CriOS/FxiOS/EdgiOS — treat all iOS as Safari-memory-class.
  if (detectIOS()) return true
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

export async function detectDevice(): Promise<DeviceProfile> {
  const isIOS = detectIOS()
  const isSafari = detectSafari()
  const isMobile =
    isIOS ||
    /Android|Mobile/i.test(navigator.userAgent) ||
    (navigator.maxTouchPoints > 1 && window.innerWidth < 900)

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

  const mem = estimateDeviceMemoryGb()
  // Quality-first: only force Small on phones, very low memory, or software GPU.
  // iOS Safari: always constrained — tab is jetsammed around ~1–1.5 GB.
  const preferFallback =
    isMobile || isIOS || (mem !== null && mem < 4) || webgpuSoftware

  // Safari/iOS WebGPU + ORT peaks hard during tile infer; WASM is steadier.
  const forceWasmInpaint = isIOS || isSafari

  if (isIOS) {
    return {
      isMobile: true,
      isIOS,
      isSafari,
      hasWebGPU,
      webgpuSoftware,
      preferFallback: true,
      forceWasmInpaint: true,
      // Keep display texture modest; fill ≤ ~448 + 7% pad still fits one 512 tile.
      // HQ opt-in raises work edge for sequential multi-tile (peak still ~1.1 GB).
      maxTextureEdge: 1024,
      fillMaxEdge: 448,
      fillMaxEdgeHQ: 704,
      inferenceLongEdge: 392,
      meshGrid: 160,
    }
  }

  if (preferFallback) {
    return {
      isMobile,
      isIOS,
      isSafari,
      hasWebGPU,
      webgpuSoftware,
      preferFallback: true,
      forceWasmInpaint,
      maxTextureEdge: isMobile ? 1280 : 2048,
      fillMaxEdge: isMobile ? 640 : 1024,
      fillMaxEdgeHQ: isMobile ? 896 : 1280,
      inferenceLongEdge: 392,
      meshGrid: 160,
    }
  }

  return {
    isMobile,
    isIOS,
    isSafari,
    hasWebGPU,
    webgpuSoftware,
    preferFallback: false,
    forceWasmInpaint: false,
    maxTextureEdge: 3072,
    fillMaxEdge: 1536,
    fillMaxEdgeHQ: 1792,
    inferenceLongEdge: 518,
    meshGrid: 256,
  }
}

export function tierForProfile(profile: DeviceProfile): QualityTier {
  return profile.preferFallback ? 'fallback' : 'quality'
}
