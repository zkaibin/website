/**
 * Generic runner for ephemeral per-stage Web Workers.
 * Guarantees `worker.terminate()` runs on completion, error, or abort so
 * WebKit / iOS Safari immediately unmaps 100% of the worker's WASM linear memory.
 */

import {
  updateStageBreadcrumb,
  type ActiveWorkerKind,
} from './diagnostics'

export type WorkerOutboundMessage<TProgress, TResult> =
  | { type: 'progress'; progress: TProgress }
  | { type: 'stage'; stage: string; detail?: string; ep?: string }
  | { type: 'result'; result: TResult }
  | { type: 'error'; message: string }

export async function runIsolatedWorker<TRequest, TProgress, TResult>(options: {
  workerKind: ActiveWorkerKind
  createWorker: () => Worker
  request: TRequest
  transfer?: Transferable[]
  signal?: AbortSignal
  onProgress?: (progress: TProgress) => void
  onStage?: (stage: string, detail?: string, ep?: string) => void
}): Promise<TResult> {
  const {
    workerKind,
    createWorker,
    request,
    transfer = [],
    signal,
    onProgress,
    onStage,
  } = options

  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError')
  }

  const worker = createWorker()
  updateStageBreadcrumb(`${workerKind}:worker-spawn`, 'Isolated worker started', {
    activeWorker: workerKind,
  })

  return new Promise<TResult>((resolve, reject) => {
    let settled = false

    const cleanup = (reason: string) => {
      if (signal) {
        signal.removeEventListener('abort', onAbort)
      }
      worker.onmessage = null
      worker.onerror = null
      worker.onmessageerror = null
      try {
        worker.terminate()
      } catch {
        /* ignore */
      }
      updateStageBreadcrumb(`${workerKind}:worker-terminate`, reason, {
        activeWorker: 'none',
        terminatedWorker: workerKind,
      })
    }

    const onAbort = () => {
      if (settled) return
      settled = true
      cleanup('Aborted — worker terminated')
      reject(new DOMException('Aborted', 'AbortError'))
    }

    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true })
    }

    worker.onmessage = (
      ev: MessageEvent<WorkerOutboundMessage<TProgress, TResult>>,
    ) => {
      const msg = ev.data
      if (!msg || settled) return

      if (msg.type === 'progress') {
        onProgress?.(msg.progress)
      } else if (msg.type === 'stage') {
        updateStageBreadcrumb(msg.stage, msg.detail ?? '', {
          activeWorker: workerKind,
          ep: msg.ep,
        })
        onStage?.(msg.stage, msg.detail, msg.ep)
      } else if (msg.type === 'result') {
        settled = true
        cleanup('Stage finished — worker terminated (WASM freed)')
        resolve(msg.result)
      } else if (msg.type === 'error') {
        settled = true
        cleanup(`Worker error: ${msg.message}`)
        reject(new Error(msg.message || `${workerKind} worker failed.`))
      }
    }

    worker.onerror = (ev: ErrorEvent) => {
      if (settled) return
      settled = true
      const message =
        ev.message ||
        `On-device 3D module failed to load (${workerKind}). The app was likely updated while this page was open — reload the page and try again.`
      cleanup(`Worker crashed: ${message}`)
      reject(new Error(message))
    }

    worker.onmessageerror = () => {
      if (settled) return
      settled = true
      cleanup('Worker message serialization error')
      reject(new Error(`${workerKind} worker message deserialization error.`))
    }

    try {
      worker.postMessage(request, transfer)
    } catch (err) {
      if (!settled) {
        settled = true
        cleanup('Worker postMessage failed')
        reject(err instanceof Error ? err : new Error(String(err)))
      }
    }
  })
}
