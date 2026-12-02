/**
 * Cross-platform memory hygiene, event-loop yielding, and single-buffer binary
 * streaming helpers to stay safely under iPhone Safari's ~1.1 GB jetsam cap.
 */

/** Yield to the browser event loop / next animation frame so UI paints and GC can run. */
export function yieldToBrowser(ms = 0): Promise<void> {
  return new Promise((resolve) => {
    const setTimer =
      typeof window !== 'undefined' && typeof window.setTimeout === 'function'
        ? window.setTimeout.bind(window)
        : setTimeout
    if (ms > 0) {
      setTimer(resolve, ms)
      return
    }
    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => resolve())
    } else {
      setTimer(resolve, 0)
    }
  })
}

/**
 * Multi-frame pause so Safari/WebKit can reclaim WASM heaps, canvas backing
 * stores, and GPU buffers between serialized chunks.
 */
export async function settleMemory(
  isConstrained: boolean,
  ms = 0,
): Promise<void> {
  const wait = ms > 0 ? ms : isConstrained ? 80 : 0
  await yieldToBrowser(0)
  if (wait > 0) {
    await yieldToBrowser(wait)
    if (isConstrained) {
      await yieldToBrowser(0)
    }
  }
}

/**
 * Release a 2D canvas's pixel backing store immediately (Safari retains detached
 * canvas memory until width/height are zeroed).
 */
export function releaseCanvas(
  canvas: { width: number; height: number } | null | undefined,
): void {
  if (!canvas) return
  try {
    canvas.width = 0
    canvas.height = 0
  } catch {
    /* ignore */
  }
}

/**
 * Download a binary resource into a SINGLE pre-allocated Uint8Array when
 * Content-Length is known, avoiding the 2× RAM spike caused by buffering
 * chunks and concatenating them into a second buffer.
 */
export async function fetchBinarySingleBuffer(
  url: string,
  signal: AbortSignal | undefined,
  onProgress?: (received: number, total: number) => void,
  fetchImpl: typeof fetch = fetch,
): Promise<Uint8Array> {
  const res = await fetchImpl(url, { signal })
  if (!res.ok) {
    throw new Error(`Failed to download ${url} (${res.status}).`)
  }

  const total = Number(res.headers.get('content-length') || 0)
  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer())
    onProgress?.(buf.byteLength, buf.byteLength)
    return buf
  }

  const reader = res.body.getReader()

  // Fast, low-peak path: write chunks directly into one exact-size Uint8Array.
  if (Number.isFinite(total) && total > 0) {
    let out = new Uint8Array(total)
    let offset = 0
    try {
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        if (!value || value.byteLength === 0) continue
        if (offset + value.byteLength > out.byteLength) {
          // Rare: server sent more bytes than Content-Length (e.g. transparent decompression).
          const grown = new Uint8Array(
            Math.max(out.byteLength * 2, offset + value.byteLength),
          )
          grown.set(out.subarray(0, offset), 0)
          out = grown
        }
        out.set(value, offset)
        offset += value.byteLength
        onProgress?.(offset, Math.max(total, offset))
      }
    } catch (err) {
      try {
        await reader.cancel()
      } catch {
        /* ignore */
      }
      throw err
    }
    return offset === out.byteLength ? out : out.subarray(0, offset)
  }

  // Unknown length fallback: collect chunks then compact once and drop refs.
  const chunks: Uint8Array[] = []
  let received = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      if (!value || value.byteLength === 0) continue
      chunks.push(value)
      received += value.byteLength
      onProgress?.(received, received)
    }
  } catch (err) {
    chunks.length = 0
    try {
      await reader.cancel()
    } catch {
      /* ignore */
    }
    throw err
  }

  const out = new Uint8Array(received)
  let offset = 0
  for (let i = 0; i < chunks.length; i++) {
    out.set(chunks[i]!, offset)
    offset += chunks[i]!.byteLength
    // Release each chunk reference as soon as it is copied.
    chunks[i] = new Uint8Array(0)
  }
  chunks.length = 0
  return out
}
