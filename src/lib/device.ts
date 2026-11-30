export type QualityTier = 'quality' | 'fallback'

export interface DeviceProfile {
  isMobile: boolean
  hasWebGPU: boolean
  /** Prefer lower-res path on constrained devices */
  preferFallback: boolean
  maxTextureEdge: number
  inferenceLongEdge: number
  meshGrid: number
}

function estimateDeviceMemoryGb(): number | null {
  const nav = navigator as Navigator & { deviceMemory?: number }
  return typeof nav.deviceMemory === 'number' ? nav.deviceMemory : null
}

export async function detectDevice(): Promise<DeviceProfile> {
  const isMobile =
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) ||
    (navigator.maxTouchPoints > 1 && window.innerWidth < 900)

  let hasWebGPU = false
  try {
    hasWebGPU = typeof navigator !== 'undefined' && 'gpu' in navigator
    if (hasWebGPU) {
      const adapter = await (
        navigator as Navigator & {
          gpu?: { requestAdapter: () => Promise<unknown> }
        }
      ).gpu?.requestAdapter()
      hasWebGPU = Boolean(adapter)
    }
  } catch {
    hasWebGPU = false
  }

  const mem = estimateDeviceMemoryGb()
  // Quality-first: only force Small on phones or very low reported memory.
  // Missing WebGPU alone is fine — WASM can still run Base.
  const preferFallback = isMobile || (mem !== null && mem < 4)

  if (preferFallback) {
    return {
      isMobile,
      hasWebGPU,
      preferFallback: true,
      maxTextureEdge: isMobile ? 1536 : 2048,
      inferenceLongEdge: 392,
      meshGrid: 160,
    }
  }

  return {
    isMobile,
    hasWebGPU,
    preferFallback: false,
    maxTextureEdge: 3072,
    inferenceLongEdge: 518,
    meshGrid: 256,
  }
}

export function tierForProfile(profile: DeviceProfile): QualityTier {
  return profile.preferFallback ? 'fallback' : 'quality'
}
