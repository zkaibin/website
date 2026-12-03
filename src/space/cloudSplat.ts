/**
 * Free Cloud Video/Multi-View → 3D Gaussian Splat (.ply) via Hugging Face Spaces.
 *
 * Primary provider: Official `depth-anything/depth-anything-3` Space
 * (Apache-2.0, public ZeroGPU A10G, 120s free anonymous quota, CORS-enabled).
 *
 * Depth Anything 3 jointly recovers camera poses + dense multi-view 3D geometry
 * from unposed video keyframes. When the Space returns a direct `.ply` splat we
 * load it directly; when it returns its dense multi-view `scene.glb` + camera
 * frustums we convert it client-side into a standard 3DGS `.ply` with adaptive
 * Gaussian scales and extract the reconstructed camera trajectory for Tour mode.
 *
 * Privacy: Extracted keyframes are uploaded to the public Hugging Face Space.
 * No API key is required; HF ZeroGPU queues / daily limits apply.
 */

import type { ExtractedKeyframe } from './videoIngest'
import { glbPointCloudToGaussianPly } from './glbToGaussianPly'

export type CloudSplatProgress = {
  stage: 'upload' | 'prepare' | 'queue' | 'reconstruct' | 'download' | 'done'
  progress: number
  label: string
}

export interface CloudSplatResult {
  fileBytes: Uint8Array
  blob: Blob
  fileName: string
  byteLength: number
  splatCount?: number
  providerId: string
  providerLabel: string
  spaceUrl: string
  frameCount: number
  durationSec: number
  /** Reconstructed camera positions from the input clip (if recovered) */
  cameraTrajectory?: Array<[number, number, number]>
  /** True when the PLY uses OpenCV (+Y down) coordinates and needs an X-180 flip */
  isOpenCvCoords: boolean
}

export interface GradioSseEvent {
  event: string
  data: unknown
}

const DA3_SPACE = {
  id: 'depth-anything/depth-anything-3',
  label: 'Depth Anything 3 (HF Space)',
  host: 'https://depth-anything-depth-anything-3.hf.space',
  spaceUrl: 'https://huggingface.co/spaces/depth-anything/depth-anything-3',
} as const

type QueueMessage = {
  msg?: string
  event_id?: string
  success?: boolean
  title?: string
  output?: {
    data?: unknown[]
    error?: string | null
  }
  rank?: number
  queue_size?: number
}

function sessionHash(): string {
  const bytes = new Uint8Array(16)
  crypto.getRandomValues(bytes)
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
}

/**
 * Parse complete SSE event frames (`event: ...\ndata: ...\n\n`) from a buffer
 * and return the parsed events alongside the trailing incomplete remainder.
 */
export function parseGradioSseChunk(buffer: string): {
  events: GradioSseEvent[]
  remainder: string
} {
  const normalized = buffer.replace(/\r\n/g, '\n')
  const events: GradioSseEvent[] = []
  let rest = normalized

  for (;;) {
    const sep = rest.indexOf('\n\n')
    if (sep < 0) break
    const block = rest.slice(0, sep)
    rest = rest.slice(sep + 2)

    let event = 'message'
    const dataLines: string[] = []
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) {
        event = line.slice(6).trim()
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim())
      }
    }
    if (dataLines.length === 0) continue
    const rawData = dataLines.join('\n')
    let parsed: unknown = rawData
    try {
      parsed = JSON.parse(rawData)
    } catch {
      /* keep raw string */
    }
    events.push({ event, data: parsed })
  }

  return { events, remainder: rest }
}

function normalizeSpaceUrl(rawUrl: string, host: string): string {
  if (/^https?:\/\//i.test(rawUrl)) return rawUrl
  if (rawUrl.startsWith('/gradio_api/') || rawUrl.startsWith('/file=')) {
    return `${host}${rawUrl}`
  }
  return `${host}/gradio_api/file=${rawUrl}`
}

function findMatchingUrlInGradioData(
  data: unknown,
  extRegex: RegExp,
  host: string,
): string | null {
  const urls: string[] = []

  const visit = (node: unknown) => {
    if (!node) return
    if (typeof node === 'string') {
      if (extRegex.test(node)) {
        urls.push(normalizeSpaceUrl(node, host))
      }
      return
    }
    if (Array.isArray(node)) {
      for (const item of node) visit(item)
      return
    }
    if (typeof node === 'object') {
      const rec = node as Record<string, unknown>
      const url = typeof rec.url === 'string' ? rec.url : undefined
      const path = typeof rec.path === 'string' ? rec.path : undefined
      const orig = typeof rec.orig_name === 'string' ? rec.orig_name : ''
      if (url && extRegex.test(`${url} ${orig} ${path ?? ''}`)) {
        urls.push(normalizeSpaceUrl(url, host))
      } else if (path && extRegex.test(path)) {
        urls.push(normalizeSpaceUrl(path, host))
      }
      if ('value' in rec) visit(rec.value)
    }
  }

  visit(data)
  return urls[0] ?? null
}

/**
 * Recursively scan a Gradio response payload for an exported `.ply` Gaussian
 * Splat file URL.
 */
export function extractPlyUrlFromGradioData(
  data: unknown,
  host: string = DA3_SPACE.host,
): string | null {
  return findMatchingUrlInGradioData(data, /\.ply(\?|$)/i, host)
}

/**
 * Recursively scan a Gradio response payload for an exported `.glb` scene URL.
 */
export function extractGlbUrlFromGradioData(
  data: unknown,
  host: string = DA3_SPACE.host,
): string | null {
  return findMatchingUrlInGradioData(data, /\.glb(\?|$)/i, host)
}

/**
 * Parse the `element vertex <N>` count from a binary or ASCII PLY header.
 */
export function parsePlyVertexCount(bytes: Uint8Array): number | undefined {
  const headerSlice = bytes.subarray(0, Math.min(bytes.length, 4096))
  const text = new TextDecoder('ascii', { fatal: false }).decode(headerSlice)
  if (!text.startsWith('ply')) return undefined
  const match = text.match(/element\s+vertex\s+(\d+)/)
  if (!match) return undefined
  const count = Number(match[1])
  return Number.isFinite(count) && count > 0 ? count : undefined
}

/**
 * Check whether a PLY header explicitly declares OpenGL +Y-up coordinates
 * (e.g. files exported by Photo3D Space) so we don't flip them upside down.
 */
export function isPlyOpenGlYUp(bytes: Uint8Array): boolean {
  const headerSlice = bytes.subarray(0, Math.min(bytes.length, 4096))
  const text = new TextDecoder('ascii', { fatal: false }).decode(headerSlice)
  return /comment\s+coordinate_system\s+opengl_y_up/i.test(text)
}

async function resolveSpaceFnIndices(
  host: string,
  signal?: AbortSignal,
): Promise<{ handleUploadsFn: number; gradioDemoFn: number }> {
  const res = await fetch(`${host}/config`, { signal })
  if (!res.ok) {
    throw new Error(
      `Could not reach Hugging Face Space config (${res.status}). It may be waking up — retry.`,
    )
  }
  const cfg = (await res.json()) as {
    dependencies?: Array<{ api_name?: string }>
  }
  const deps = cfg.dependencies ?? []
  const handleUploadsFn = deps.findIndex(
    (d) => d.api_name === 'handle_uploads',
  )
  const gradioDemoFn = deps.findIndex((d) => d.api_name === 'gradio_demo')
  if (handleUploadsFn < 0 || gradioDemoFn < 0) {
    throw new Error(
      'Depth Anything 3 Space API signature changed (missing handle_uploads or gradio_demo).',
    )
  }
  return { handleUploadsFn, gradioDemoFn }
}

async function uploadKeyframesToSpace(
  host: string,
  keyframes: readonly ExtractedKeyframe[],
  signal?: AbortSignal,
): Promise<Array<Record<string, unknown>>> {
  const form = new FormData()
  for (const frame of keyframes) {
    form.append('files', frame.blob, frame.fileName)
  }

  const res = await fetch(`${host}/gradio_api/upload`, {
    method: 'POST',
    body: form,
    signal,
  })
  if (!res.ok) {
    throw new Error(
      `Cloud upload failed (${res.status}). The Hugging Face Space may be waking up — try again in a moment.`,
    )
  }
  const paths = (await res.json()) as string[]
  if (!Array.isArray(paths) || paths.length === 0) {
    throw new Error('Cloud upload returned no server file paths.')
  }

  return paths.map((p, i) => {
    const frame = keyframes[i]
    return {
      path: p,
      url: `${host}/gradio_api/file=${p}`,
      orig_name:
        frame?.fileName ?? `frame_${String(i + 1).padStart(3, '0')}.jpg`,
      size: frame?.blob.size ?? null,
      mime_type: 'image/jpeg',
      meta: { _type: 'gradio.FileData' },
    }
  })
}

async function runGradioQueue(
  host: string,
  fnIndex: number,
  data: unknown[],
  signal?: AbortSignal,
  onStatus?: (msg: QueueMessage) => void,
): Promise<unknown[]> {
  const hash = sessionHash()
  const joinRes = await fetch(`${host}/gradio_api/queue/join`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      data,
      fn_index: fnIndex,
      session_hash: hash,
      event_data: null,
    }),
    signal,
  })
  if (!joinRes.ok) {
    throw new Error(`Cloud queue join failed (${joinRes.status}).`)
  }
  const joined = (await joinRes.json()) as { event_id?: string }
  if (!joined.event_id) {
    throw new Error('Cloud queue did not return an event_id.')
  }

  const sseRes = await fetch(
    `${host}/gradio_api/queue/data?session_hash=${hash}`,
    {
      headers: { Accept: 'text/event-stream' },
      signal,
    },
  )
  if (!sseRes.ok || !sseRes.body) {
    throw new Error(`Cloud queue stream failed (${sseRes.status}).`)
  }

  const reader = sseRes.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  try {
    while (true) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const { events, remainder } = parseGradioSseChunk(buffer)
      buffer = remainder

      for (const ev of events) {
        if (!ev.data || typeof ev.data !== 'object') continue
        const msg = ev.data as QueueMessage
        onStatus?.(msg)
        if (msg.msg === 'process_completed') {
          if (msg.event_id && msg.event_id !== joined.event_id) continue
          if (msg.success === false) {
            const detail =
              msg.output?.error ||
              msg.title ||
              'Hugging Face ZeroGPU Space failed (queue busy or GPU quota exceeded).'
            throw new Error(String(detail))
          }
          if (Array.isArray(msg.output?.data)) return msg.output.data
          throw new Error('Cloud Space completed with empty output.')
        }
        if (msg.msg === 'close_stream') {
          throw new Error('Cloud queue stream closed before completion.')
        }
      }
    }
  } finally {
    reader.releaseLock()
  }

  throw new Error('Cloud queue stream ended unexpectedly.')
}

async function downloadBytesWithProgress(
  url: string,
  signal: AbortSignal | undefined,
  onFraction: (fraction: number, loadedBytes: number) => void,
): Promise<Uint8Array> {
  const res = await fetch(url, { signal })
  if (!res.ok) {
    throw new Error(`Failed to download reconstructed scene (${res.status}).`)
  }
  const total = Number(res.headers.get('content-length') || 0)
  if (!res.body) {
    const ab = await res.arrayBuffer()
    onFraction(1, ab.byteLength)
    return new Uint8Array(ab)
  }

  const reader = res.body.getReader()
  const chunks: Uint8Array[] = []
  let received = 0

  try {
    while (true) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      const { done, value } = await reader.read()
      if (done) break
      if (value) {
        chunks.push(value)
        received += value.byteLength
        onFraction(total > 0 ? Math.min(1, received / total) : 0.5, received)
      }
    }
  } finally {
    reader.releaseLock()
  }

  const out = new Uint8Array(received)
  let offset = 0
  for (const chunk of chunks) {
    out.set(chunk, offset)
    offset += chunk.byteLength
  }
  return out
}

/**
 * Reconstruct a navigable 3D Gaussian Splat space from video/Live Photo
 * keyframes using the public Depth Anything 3 Hugging Face Space.
 */
export async function generateCloudSplat(
  keyframes: readonly ExtractedKeyframe[],
  options?: {
    highDetail?: boolean
    baseName?: string
    isMobile?: boolean
    signal?: AbortSignal
    onProgress?: (p: CloudSplatProgress) => void
  },
): Promise<CloudSplatResult> {
  if (keyframes.length === 0) {
    throw new Error('No keyframes available to reconstruct.')
  }

  const t0 = performance.now()
  const signal = options?.signal
  const onProgress = options?.onProgress
  const host = DA3_SPACE.host
  const resMethod = options?.highDetail ? 'high_res' : 'low_res'
  // DA3 Space slider enforces minimum=1000 (1000K points); client converter subsamples for mobile.
  const maxPointsK = 1000

  onProgress?.({
    stage: 'upload',
    progress: 4,
    label: 'Connecting to Depth Anything 3 Space…',
  })

  const { handleUploadsFn, gradioDemoFn } = await resolveSpaceFnIndices(
    host,
    signal,
  )
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  onProgress?.({
    stage: 'upload',
    progress: 10,
    label: `Uploading ${keyframes.length} sharp keyframe${keyframes.length === 1 ? '' : 's'}…`,
  })

  const fileDataList = await uploadKeyframesToSpace(host, keyframes, signal)
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  onProgress?.({
    stage: 'prepare',
    progress: 20,
    label: 'Registering multi-view session on Space…',
  })

  const uploadOutput = await runGradioQueue(
    host,
    handleUploadsFn,
    [null, fileDataList, 10],
    signal,
  )
  const targetDir =
    typeof uploadOutput[1] === 'string' && uploadOutput[1] !== 'None'
      ? uploadOutput[1]
      : null
  if (!targetDir) {
    throw new Error('Cloud Space did not return a valid session directory.')
  }

  onProgress?.({
    stage: 'queue',
    progress: 26,
    label: 'Joining Depth Anything 3 ZeroGPU queue…',
  })

  // 11 inputs: target_dir, show_cam, filter_black_bg, filter_white_bg,
  // process_res_method, selected_first_frame (gr.State), save_percentage,
  // num_max_points (K), infer_gs, gs_trj_mode, gs_video_quality.
  const demoOutput = await runGradioQueue(
    host,
    gradioDemoFn,
    [
      targetDir,
      true,
      false,
      false,
      resMethod,
      '',
      10,
      maxPointsK,
      false,
      'smooth',
      'low',
    ],
    signal,
    (msg) => {
      if (msg.msg === 'estimation') {
        const rank = msg.rank ?? 0
        const size = msg.queue_size ?? rank + 1
        onProgress?.({
          stage: 'queue',
          progress: Math.min(40, 28 + rank * 2),
          label:
            rank > 0
              ? `Queued on ZeroGPU… position ${rank + 1}/${size}`
              : 'Starting Depth Anything 3 on ZeroGPU…',
        })
      } else if (msg.msg === 'process_starts') {
        onProgress?.({
          stage: 'reconstruct',
          progress: 46,
          label: 'Estimating camera poses & 3D scene geometry…',
        })
      } else if (msg.msg === 'process_generating') {
        onProgress?.({
          stage: 'reconstruct',
          progress: 64,
          label: 'Reconstructing multi-view 3D space…',
        })
      }
    },
  )

  const plyUrl = extractPlyUrlFromGradioData(demoOutput, host)
  const glbUrl = extractGlbUrlFromGradioData(demoOutput, host)
  const safeBase =
    (options?.baseName || 'space')
      .replace(/[^a-zA-Z0-9_-]+/g, '-')
      .slice(0, 48) || 'space'
  const fileName = `${safeBase}-3dgs.ply`

  if (plyUrl) {
    onProgress?.({
      stage: 'download',
      progress: 76,
      label: 'Downloading 3D Gaussian Splat (.ply)…',
    })
    const fileBytes = await downloadBytesWithProgress(
      plyUrl,
      signal,
      (frac, loaded) => {
        const mb = (loaded / (1024 * 1024)).toFixed(1)
        onProgress?.({
          stage: 'download',
          progress: Math.min(98, Math.round(76 + frac * 22)),
          label: `Downloading 3DGS scene (${mb} MB)…`,
        })
      },
    )
    const splatCount = parsePlyVertexCount(fileBytes)
    if (!splatCount) {
      throw new Error('Downloaded file was not a valid 3DGS PLY.')
    }
    const blob = new Blob([fileBytes.buffer as ArrayBuffer], {
      type: 'application/octet-stream',
    })
    const durationSec = (performance.now() - t0) / 1000
    onProgress?.({
      stage: 'done',
      progress: 100,
      label: `3DGS virtual space ready (${splatCount.toLocaleString()} splats).`,
    })
    return {
      fileBytes,
      blob,
      fileName,
      byteLength: fileBytes.byteLength,
      splatCount,
      providerId: DA3_SPACE.id,
      providerLabel: DA3_SPACE.label,
      spaceUrl: DA3_SPACE.spaceUrl,
      frameCount: keyframes.length,
      durationSec,
      isOpenCvCoords: true,
    }
  }

  if (!glbUrl) {
    throw new Error(
      'Cloud reconstruction returned neither a .ply splat nor a .glb 3D scene.',
    )
  }

  onProgress?.({
    stage: 'download',
    progress: 72,
    label: 'Downloading reconstructed 3D scene…',
  })

  const glbBytes = await downloadBytesWithProgress(
    glbUrl,
    signal,
    (frac, loaded) => {
      const mb = (loaded / (1024 * 1024)).toFixed(1)
      onProgress?.({
        stage: 'download',
        progress: Math.min(92, Math.round(72 + frac * 20)),
        label: `Downloading reconstructed space (${mb} MB)…`,
      })
    },
  )

  onProgress?.({
    stage: 'download',
    progress: 94,
    label: 'Synthesizing adaptive 3D Gaussian Splats…',
  })

  const converted = glbPointCloudToGaussianPly(glbBytes, {
    maxSplats: options?.isMobile ? 220_000 : 340_000,
    viewCount: keyframes.length,
  })

  const blob = new Blob([converted.plyBytes.buffer as ArrayBuffer], {
    type: 'application/octet-stream',
  })
  const durationSec = (performance.now() - t0) / 1000

  onProgress?.({
    stage: 'done',
    progress: 100,
    label: `3DGS virtual space ready (${converted.splatCount.toLocaleString()} splats).`,
  })

  return {
    fileBytes: converted.plyBytes,
    blob,
    fileName,
    byteLength: converted.plyBytes.byteLength,
    splatCount: converted.splatCount,
    providerId: DA3_SPACE.id,
    providerLabel: DA3_SPACE.label,
    spaceUrl: DA3_SPACE.spaceUrl,
    frameCount: keyframes.length,
    durationSec,
    cameraTrajectory:
      converted.cameraPositions.length > 0
        ? converted.cameraPositions
        : undefined,
    isOpenCvCoords: false,
  }
}
