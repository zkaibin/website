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
