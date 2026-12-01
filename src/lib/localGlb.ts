/**
 * Same TripoSR ONNX model as the desktop browser path, run on a LAN host
 * (Mac Mini local API from `server/`). Used when Safari cannot hold the
 * ~485 MB encoder in-tab.
 */

export type LocalGlbProgress = {
  stage: 'probe' | 'upload' | 'generate' | 'download' | 'done'
  progress: number
  label: string
}

export interface LocalGlbResult {
  objectUrl: string
  blob: Blob
  byteLength: number
  providerId: string
  providerLabel: string
  seconds?: number
  resolution: number
}

const DEFAULT_PORT = 8787

export function normalizeLocalApiBase(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, '')
  if (!trimmed) return ''
  if (/^https?:\/\//i.test(trimmed)) return trimmed
  return `http://${trimmed}`
}

export async function probeLocalApi(
  baseUrl: string,
  signal?: AbortSignal,
): Promise<{ ok: boolean; version?: string; detail?: string }> {
  const base = normalizeLocalApiBase(baseUrl)
  if (!base) return { ok: false, detail: 'No API URL set.' }
  try {
    const res = await fetch(`${base}/health`, {
      signal,
      mode: 'cors',
      cache: 'no-store',
    })
    if (!res.ok) return { ok: false, detail: `Health ${res.status}` }
    const json = (await res.json()) as { ok?: boolean; version?: string }
    return { ok: Boolean(json.ok), version: json.version }
  } catch (err) {
    return {
      ok: false,
      detail: err instanceof Error ? err.message : 'Unreachable',
    }
  }
}

/**
 * POST the photo to the local Mac Mini API; returns a GLB blob (same ONNX model).
 */
export async function generateLocalGlb(
  source: HTMLCanvasElement,
  baseUrl: string,
  options?: {
    signal?: AbortSignal
    onProgress?: (p: LocalGlbProgress) => void
    resolution?: number
    token?: string
  },
): Promise<LocalGlbResult> {
  const base = normalizeLocalApiBase(baseUrl)
  if (!base) throw new Error('Set a local API URL (your Mac Mini LAN address).')

  const signal = options?.signal
  const onProgress = options?.onProgress
  const resolution = Math.max(48, Math.min(160, options?.resolution ?? 96))

  onProgress?.({
    stage: 'probe',
    progress: 4,
    label: 'Checking local Photo3D API…',
  })
  const health = await probeLocalApi(base, signal)
  if (!health.ok) {
    throw new Error(
      `Local API not reachable at ${base}. Start server/ on the Mac Mini and use its LAN IP (port ${DEFAULT_PORT}).${
        health.detail ? ` (${health.detail})` : ''
      }`,
    )
  }

  onProgress?.({
    stage: 'upload',
    progress: 12,
    label: 'Encoding photo for local API…',
  })
  const blob = await canvasToJpeg(source, 1280, 0.92)
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  const form = new FormData()
  form.append('image', blob, 'photo.jpg')

  const headers: Record<string, string> = {}
  const token = options?.token?.trim()
  if (token) headers.Authorization = `Bearer ${token}`

  onProgress?.({
    stage: 'generate',
    progress: 22,
    label: `Generating on local TripoSR (res ${resolution}³)…`,
  })

  const res = await fetch(`${base}/v1/image-to-glb?resolution=${resolution}`, {
    method: 'POST',
    body: form,
    headers,
    signal,
    mode: 'cors',
  })
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const errJson = (await res.json()) as { detail?: string }
      if (errJson.detail) detail = String(errJson.detail)
    } catch {
      /* ignore */
    }
    throw new Error(`Local GLB failed: ${detail}`)
  }

  onProgress?.({
    stage: 'download',
    progress: 90,
    label: 'Receiving GLB…',
  })
  const glbBlob = await res.blob()
  const objectUrl = URL.createObjectURL(glbBlob)
  const secondsHeader = res.headers.get('X-Photo3D-Seconds')
  const seconds = secondsHeader ? Number(secondsHeader) : undefined

  onProgress?.({
    stage: 'done',
    progress: 100,
    label: 'Local GLB ready — same TripoSR ONNX as desktop',
  })

  return {
    objectUrl,
    blob: glbBlob,
    byteLength: glbBlob.size,
    providerId: 'photo3d-local-api',
    providerLabel: `Local TripoSR ONNX (${base})`,
    seconds: Number.isFinite(seconds) ? seconds : undefined,
    resolution,
  }
}

function canvasToJpeg(
  source: HTMLCanvasElement,
  maxEdge: number,
  quality: number,
): Promise<Blob> {
  const scale = Math.min(1, maxEdge / Math.max(source.width, source.height))
  const w = Math.max(1, Math.round(source.width * scale))
  const h = Math.max(1, Math.round(source.height * scale))
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  const ctx = c.getContext('2d')
  if (!ctx) throw new Error('2D canvas unavailable.')
  ctx.drawImage(source, 0, 0, w, h)
  return new Promise((resolve, reject) => {
    c.toBlob(
      (b) => {
        c.width = 0
        c.height = 0
        if (!b) reject(new Error('Could not encode JPEG.'))
        else resolve(b)
      },
      'image/jpeg',
      quality,
    )
  })
}
