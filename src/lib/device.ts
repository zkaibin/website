export type QualityTier = 'quality' | 'fallback'

export interface DeviceProfile {
  isMobile: boolean
  hasWebGPU: boolean
  /** True when adapter is software / SwiftShader / forced fallback */
  webgpuSoftware: boolean
  /** Prefer lower-res / smaller models on constrained devices */
  preferFallback: boolean
  maxTextureEdge: number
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
  const isMobile =
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) ||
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
  const preferFallback =
    isMobile || (mem !== null && mem < 4) || webgpuSoftware

  if (preferFallback) {
    return {
      isMobile,
      hasWebGPU,
      webgpuSoftware,
      preferFallback: true,
      maxTextureEdge: isMobile ? 1536 : 2048,
      inferenceLongEdge: 392,
      meshGrid: 160,
    }
  }

  return {
    isMobile,
    hasWebGPU,
    webgpuSoftware,
    preferFallback: false,
    maxTextureEdge: 3072,
    inferenceLongEdge: 518,
    meshGrid: 256,
  }
}

export function tierForProfile(profile: DeviceProfile): QualityTier {
  return profile.preferFallback ? 'fallback' : 'quality'
}
