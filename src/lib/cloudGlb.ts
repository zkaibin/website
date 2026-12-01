/**
 * Free cloud image→GLB via Hugging Face Spaces (Gradio queue).
 *
 * Primary: tencent/Hunyuan3D-2 `shape_generation` (public ZeroGPU Space).
 * Photo is uploaded to the Space host — not private. No API key required.
 *
 * License note: Hunyuan community license restricts commercial use; check
 * https://huggingface.co/tencent/Hunyuan3D-2 before shipping commercially.
 */

export type CloudGlbProgress = {
  stage: 'upload' | 'queue' | 'generate' | 'download' | 'done'
  progress: number
  label: string
}

export interface CloudGlbResult {
  /** Object URL for the downloaded GLB (caller should revoke) */
  objectUrl: string
  blob: Blob
  byteLength: number
  providerId: string
  providerLabel: string
  spaceUrl: string
  faceCount?: number
  vertexCount?: number
  seed?: number
  durationSec?: number
}

const HUNYUAN = {
  id: 'tencent/Hunyuan3D-2',
  label: 'Hunyuan3D-2 (HF Space)',
  host: 'https://tencent-hunyuan3d-2.hf.space',
  spaceUrl: 'https://huggingface.co/spaces/tencent/Hunyuan3D-2',
  /** Dependency id for shape_generation in Space config */
  fnIndex: 5,
  apiName: 'shape_generation',
} as const

function sessionHash(): string {
  const bytes = new Uint8Array(16)
  crypto.getRandomValues(bytes)
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
}

function canvasToJpegBlob(
  source: HTMLCanvasElement,
  maxEdge = 1024,
  quality = 0.92,
): Promise<Blob> {
  const scale = Math.min(1, maxEdge / Math.max(source.width, source.height))
  const w = Math.max(1, Math.round(source.width * scale))
  const h = Math.max(1, Math.round(source.height * scale))
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  const ctx = c.getContext('2d')
  if (!ctx) throw new Error('2D canvas unavailable for cloud upload.')
  ctx.drawImage(source, 0, 0, w, h)
  return new Promise((resolve, reject) => {
    c.toBlob(
      (blob) => {
        c.width = 0
        c.height = 0
        if (!blob) reject(new Error('Could not encode JPEG for upload.'))
        else resolve(blob)
      },
      'image/jpeg',
      quality,
    )
  })
}

async function uploadFile(
  host: string,
  blob: Blob,
  filename: string,
  signal?: AbortSignal,
): Promise<string> {
  const form = new FormData()
  form.append('files', blob, filename)
  const res = await fetch(`${host}/upload`, { method: 'POST', body: form, signal })
  if (!res.ok) {
    throw new Error(`Cloud upload failed (${res.status}). The HF Space may be waking up — retry.`)
  }
  const paths = (await res.json()) as string[]
  if (!paths?.[0]) throw new Error('Cloud upload returned no path.')
  return paths[0]
}

type QueueMessage = {
  msg?: string
  event_id?: string
  success?: boolean
  output?: {
    data?: unknown[]
    error?: string | null
  }
  rank?: number
  queue_size?: number
  rank_eta?: number
}

async function joinQueue(
  host: string,
  body: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<string> {
  const res = await fetch(`${host}/queue/join`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok) {
    throw new Error(`Cloud queue join failed (${res.status}).`)
  }
  const json = (await res.json()) as { event_id?: string }
  if (!json.event_id) throw new Error('Cloud queue did not return an event id.')
  return json.event_id
}

/**
 * Listen to Gradio sse_v3 `/queue/data` until process_completed.
 */
async function waitForQueueResult(
  host: string,
  hash: string,
  eventId: string,
  signal: AbortSignal | undefined,
  onProgress?: (p: CloudGlbProgress) => void,
): Promise<QueueMessage> {
  const res = await fetch(`${host}/queue/data?session_hash=${hash}`, {
    headers: { Accept: 'text/event-stream' },
    signal,
  })
  if (!res.ok || !res.body) {
    throw new Error(`Cloud queue stream failed (${res.status}).`)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    for (;;) {
      const sep = buffer.indexOf('\n\n')
      if (sep < 0) break
      const raw = buffer.slice(0, sep)
      buffer = buffer.slice(sep + 2)
      const dataLine = raw
        .split('\n')
        .find((l) => l.startsWith('data: '))
      if (!dataLine) continue
      let msg: QueueMessage
      try {
        msg = JSON.parse(dataLine.slice(6)) as QueueMessage
      } catch {
        continue
      }

      if (msg.msg === 'estimation') {
        const rank = msg.rank ?? 0
        const size = msg.queue_size ?? rank + 1
        onProgress?.({
          stage: 'queue',
          progress: Math.min(35, 8 + rank * 2),
          label:
            rank > 0
              ? `Queued on HF Space… position ${rank + 1}/${size}`
              : 'Starting on HF Space…',
        })
      } else if (msg.msg === 'process_starts') {
        onProgress?.({
          stage: 'generate',
          progress: 40,
          label: 'Generating mesh on Hunyuan3D-2…',
        })
      } else if (msg.msg === 'process_generating') {
        onProgress?.({
          stage: 'generate',
          progress: 55,
          label: 'Generating mesh on Hunyuan3D-2…',
        })
      } else if (msg.msg === 'process_completed') {
        if (msg.event_id && msg.event_id !== eventId) continue
        return msg
      } else if (msg.msg === 'close_stream') {
        throw new Error('Cloud stream closed before the mesh finished.')
      }
    }
  }
  throw new Error('Cloud stream ended unexpectedly.')
}

function pickGlbUrl(data: unknown[]): string | null {
  for (const item of data) {
    if (!item || typeof item !== 'object') continue
    const rec = item as Record<string, unknown>
    // Gradio File update: { value: FileData, __type__: 'update' }
    const value = (rec.value as Record<string, unknown> | undefined) ?? rec
    const url = value.url
    const path = value.path
    const name = String(value.orig_name ?? path ?? url ?? '')
    if (typeof url === 'string' && /\.glb(\?|$)/i.test(name + url)) {
      return url
    }
    if (typeof url === 'string' && url.includes('.glb')) return url
  }
  // Fallback: first file-like url
  for (const item of data) {
    if (!item || typeof item !== 'object') continue
    const rec = item as Record<string, unknown>
    const value = (rec.value as Record<string, unknown> | undefined) ?? rec
    if (typeof value.url === 'string' && value.url.length > 0) {
      return value.url as string
    }
  }
  return null
}

function readStats(data: unknown[]): {
  faceCount?: number
  vertexCount?: number
  seed?: number
  durationSec?: number
} {
  for (const item of data) {
    if (!item || typeof item !== 'object') continue
    const rec = item as Record<string, unknown>
    if ('number_of_faces' in rec || 'number_of_vertices' in rec) {
      return {
        faceCount: Number(rec.number_of_faces) || undefined,
        vertexCount: Number(rec.number_of_vertices) || undefined,
        durationSec:
          typeof rec.time === 'object' &&
          rec.time &&
          typeof (rec.time as { total?: number }).total === 'number'
            ? (rec.time as { total: number }).total
            : undefined,
      }
    }
  }
  const seed = data.find((x) => typeof x === 'number')
  return { seed: typeof seed === 'number' ? seed : undefined }
}

/**
 * Upload a photo canvas to the public Hunyuan3D-2 Space and return a GLB blob.
 */
export async function generateCloudGlb(
  source: HTMLCanvasElement,
  options?: {
    signal?: AbortSignal
    onProgress?: (p: CloudGlbProgress) => void
    /** Higher quality: more steps / resolution (slower, more GPU time) */
    higherQuality?: boolean
  },
): Promise<CloudGlbResult> {
  const signal = options?.signal
  const onProgress = options?.onProgress
  const hq = Boolean(options?.higherQuality)
  const host = HUNYUAN.host

  onProgress?.({
    stage: 'upload',
    progress: 2,
    label: 'Encoding photo for cloud upload…',
  })
  const blob = await canvasToJpegBlob(source, hq ? 1280 : 1024)
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  onProgress?.({
    stage: 'upload',
    progress: 6,
    label: 'Uploading photo to Hugging Face Space…',
  })
  const path = await uploadFile(host, blob, 'photo.jpg', signal)
  const fileUrl = `${host}/file=${path}`
  const filedata = {
    path,
    url: fileUrl,
    orig_name: 'photo.jpg',
    size: blob.size,
    mime_type: 'image/jpeg',
    meta: { _type: 'gradio.FileData' },
  }

  const hash = sessionHash()
  const steps = hq ? 30 : 20
  const octree = hq ? 256 : 128
  const chunks = hq ? 8000 : 4000

  // Matches shape_generation inputs order from Space config.
  const joinBody = {
    data: [
      null, // caption
      filedata, // image
      null,
      null,
      null,
      null, // multi-view unused
      steps,
      5.0,
      1234,
      octree,
      true, // rembg
      chunks,
      false, // randomize seed
    ],
    fn_index: HUNYUAN.fnIndex,
    session_hash: hash,
    event_data: null,
  }

  onProgress?.({
    stage: 'queue',
    progress: 12,
    label: 'Joining Hunyuan3D-2 queue…',
  })
  const eventId = await joinQueue(host, joinBody, signal)

  const completed = await waitForQueueResult(
    host,
    hash,
    eventId,
    signal,
    onProgress,
  )

  if (!completed.success) {
    const err =
      completed.output?.error ||
      'Cloud generation failed (Space busy, GPU timeout, or bad input).'
    throw new Error(String(err))
  }

  const data = completed.output?.data
  if (!Array.isArray(data) || data.length === 0) {
    throw new Error('Cloud generation returned no mesh data.')
  }

  const glbUrl = pickGlbUrl(data)
  if (!glbUrl) throw new Error('Cloud generation returned no GLB file.')

  onProgress?.({
    stage: 'download',
    progress: 88,
    label: 'Downloading GLB…',
  })
  const glbRes = await fetch(glbUrl, { signal })
  if (!glbRes.ok) {
    throw new Error(`Failed to download GLB (${glbRes.status}).`)
  }
  const glbBlob = await glbRes.blob()
  const objectUrl = URL.createObjectURL(glbBlob)
  const stats = readStats(data)

  onProgress?.({
    stage: 'done',
    progress: 100,
    label: 'Cloud GLB ready — drag for full 360°',
  })

  return {
    objectUrl,
    blob: glbBlob,
    byteLength: glbBlob.size,
    providerId: HUNYUAN.id,
    providerLabel: HUNYUAN.label,
    spaceUrl: HUNYUAN.spaceUrl,
    faceCount: stats.faceCount,
    vertexCount: stats.vertexCount,
    seed: stats.seed,
    durationSec: stats.durationSec,
  }
}

export function cloudGlbProviderLabel(): string {
  return HUNYUAN.label
}
