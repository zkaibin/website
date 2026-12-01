/**
 * H2 person / portrait gate for Hybrid H1.
 * Heuristic only (no extra weights) — cars/pets stay on G0–G2.
 */

export type PersonGateMode = 'auto' | 'force' | 'off'

export interface PersonGateResult {
  /** Take the person-aware H1 path */
  isPerson: boolean
  /** 0..1 confidence from heuristics (1 when forced) */
  score: number
  reason: string
  mode: PersonGateMode
}

function percentileOf(values: number[], p: number): number {
  if (values.length === 0) return 0
  const copy = values.slice().sort((a, b) => a - b)
  const idx = Math.min(
    copy.length - 1,
    Math.max(0, Math.floor(p * (copy.length - 1))),
  )
  return copy[idx]
}

/** Cheap YCbCr-ish skin test in sRGB 0..255. */
function looksLikeSkin(r: number, g: number, b: number): boolean {
  if (r < 60 || g < 30 || b < 15) return false
  if (r < g || r < b) return false
  if (r - Math.min(g, b) < 15) return false
  if (Math.abs(r - g) < 8 && b > g * 0.9) return false
  // Reject strong greens / blues (grass, sky, car paint).
  if (g > r * 1.05 && b < 90) return false
  if (b > r * 1.1 && b > g) return false
  return true
}

/**
 * Auto person gate from near-depth blob + optional RGB skin in the upper
 * subject. Manual force/off overrides.
 */
export function evaluatePersonGate(
  depth: Float32Array,
  width: number,
  height: number,
  textureSource: HTMLCanvasElement | null | undefined,
  mode: PersonGateMode = 'auto',
): PersonGateResult {
  if (mode === 'force') {
    return {
      isPerson: true,
      score: 1,
      reason: 'Manual portrait / person fill',
      mode,
    }
  }
  if (mode === 'off') {
    return {
      isPerson: false,
      score: 0,
      reason: 'Person path disabled',
      mode,
    }
  }

  const n = width * height
  if (n < 16) {
    return {
      isPerson: false,
      score: 0,
      reason: 'Depth too small',
      mode,
    }
  }

  // Near subject ≈ upper depth percentiles (higher = closer in Photo3D).
  const samples: number[] = []
  const stride = Math.max(1, Math.floor(n / 2500))
  for (let i = 0; i < n; i += stride) samples.push(depth[i])
  const nearCut = percentileOf(samples, 0.62)

  let minX = width
  let maxX = 0
  let minY = height
  let maxY = 0
  let fgCount = 0
  const fg = new Uint8Array(n)
  for (let i = 0; i < n; i++) {
    if (depth[i] >= nearCut) {
      fg[i] = 1
      fgCount++
      const x = i % width
      const y = (i / width) | 0
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y
    }
  }

  const coverage = fgCount / n
  if (fgCount < 24 || coverage < 0.04 || coverage > 0.72) {
    return {
      isPerson: false,
      score: Math.min(0.35, coverage),
      reason: `Coverage ${Math.round(coverage * 100)}% not person-like`,
      mode,
    }
  }

  const bw = Math.max(1, maxX - minX + 1)
  const bh = Math.max(1, maxY - minY + 1)
  const aspect = bh / bw
  const cx = (minX + maxX) * 0.5 / Math.max(1, width - 1)
  const centerBias = 1 - Math.min(1, Math.abs(cx - 0.5) * 2.2)

  let skinScore = 0.35
  if (textureSource && textureSource.width > 8 && textureSource.height > 8) {
    try {
      const sw = Math.min(96, textureSource.width)
      const sh = Math.max(
        8,
        Math.round((sw / textureSource.width) * textureSource.height),
      )
      const c = document.createElement('canvas')
      c.width = sw
      c.height = sh
      const ctx = c.getContext('2d', { willReadFrequently: true })
      if (ctx) {
        ctx.drawImage(textureSource, 0, 0, sw, sh)
        const img = ctx.getImageData(0, 0, sw, sh)
        let skin = 0
        let probed = 0
        // Upper 45% of FG bbox — faces / neck / hairline.
        const y0 = Math.floor((minY / height) * sh)
        const y1 = Math.min(
          sh - 1,
          Math.floor(((minY + bh * 0.45) / height) * sh),
        )
        const x0 = Math.floor((minX / width) * sw)
        const x1 = Math.min(sw - 1, Math.floor((maxX / width) * sw))
        for (let y = y0; y <= y1; y++) {
          for (let x = x0; x <= x1; x++) {
            const dx = Math.min(width - 1, Math.round((x / sw) * (width - 1)))
            const dy = Math.min(height - 1, Math.round((y / sh) * (height - 1)))
            if (!fg[dy * width + dx]) continue
            const p = (y * sw + x) * 4
            probed++
            if (looksLikeSkin(img.data[p], img.data[p + 1], img.data[p + 2])) {
              skin++
            }
          }
        }
        if (probed > 12) {
          skinScore = skin / probed
        }
        c.width = 0
        c.height = 0
      }
    } catch {
      /* ignore skin probe */
    }
  }

  // Tallish subject + moderate coverage + some skin → person.
  // Wide low-skin blobs → car / sofa; fur pets often low skin + different aspect.
  const aspectScore =
    aspect >= 1.35 ? 1 : aspect >= 1.05 ? 0.7 : aspect >= 0.85 ? 0.45 : 0.2
  const coverageScore =
    coverage >= 0.1 && coverage <= 0.45
      ? 1
      : coverage >= 0.06 && coverage <= 0.58
        ? 0.65
        : 0.25

  const score =
    aspectScore * 0.34 +
    coverageScore * 0.22 +
    Math.min(1, skinScore * 1.35) * 0.32 +
    centerBias * 0.12

  const isPerson = score >= 0.55 && (skinScore >= 0.12 || aspect >= 1.25)
  return {
    isPerson,
    score,
    reason: isPerson
      ? `Person-like (score ${score.toFixed(2)}, skin ${skinScore.toFixed(2)}, aspect ${aspect.toFixed(2)})`
      : `Non-person (score ${score.toFixed(2)}, skin ${skinScore.toFixed(2)}, aspect ${aspect.toFixed(2)})`,
    mode,
  }
}
