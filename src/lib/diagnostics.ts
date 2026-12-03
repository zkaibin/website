/**
 * Crash-resume breadcrumbs (persisted to localStorage before each heavy stage)
 * and live stage/memory diagnostics for the `?debug=1` HUD overlay.
 *
 * When iOS WebKit jetsams a tab mid-pipeline, JavaScript catch blocks never run.
 * Persisting `{ status: 'running', stage, ... }` synchronously before each stage
 * lets the next page load report the exact stage where the crash occurred.
 */

export type RunKind = 'depth' | 'tripo' | 'cloud' | 'local' | 'space'
export type ActiveWorkerKind =
  | 'none'
  | 'depth'
  | 'matte'
  | 'tripo-encoder'
  | 'tripo-decoder'
  | 'da3-space'

export interface StageHistoryEntry {
  stage: string
  detail: string
  at: number
  worker: ActiveWorkerKind
}

export interface StageBreadcrumb {
  runId: string
  kind: RunKind
  stage: string
  detail: string
  startedAt: number
  updatedAt: number
  status: 'running' | 'completed' | 'cancelled' | 'error'
  activeWorker: ActiveWorkerKind
  lastTerminatedWorker: ActiveWorkerKind
  deviceSummary: string
  ep: string
  history: StageHistoryEntry[]
}

export interface MemorySignals {
  jsHeapUsedMb: number | null
  jsHeapTotalMb: number | null
  jsHeapLimitMb: number | null
  uaSpecificMb: number | null
  deviceMemoryGb: number | null
  hasJsHeapApi: boolean
}

export interface DiagnosticsSnapshot {
  current: StageBreadcrumb | null
  interruptedCrash: StageBreadcrumb | null
  memory: MemorySignals
}

export const BREADCRUMB_STORAGE_KEY = 'photo3d-run-breadcrumb-v1'
const MAX_HISTORY = 18

type Listener = (snapshot: DiagnosticsSnapshot) => void

const listeners = new Set<Listener>()
let currentCrumb: StageBreadcrumb | null = null
let cachedInterrupted: StageBreadcrumb | null = null
let cachedUaSpecificMb: number | null = null
let uaMeasureInFlight = false

function safeStorage(): Storage | null {
  try {
    if (typeof localStorage !== 'undefined') return localStorage
  } catch {
    /* private mode / restricted storage */
  }
  return null
}

function makeRunId(): string {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`
}

function writeBreadcrumb(
  crumb: StageBreadcrumb | null,
  storage: Storage | null = safeStorage(),
): void {
  if (!storage) return
  try {
    if (!crumb) {
      storage.removeItem(BREADCRUMB_STORAGE_KEY)
    } else {
      storage.setItem(BREADCRUMB_STORAGE_KEY, JSON.stringify(crumb))
    }
  } catch {
    /* ignore quota errors */
  }
}

export function readStoredBreadcrumb(
  storage: Storage | null = safeStorage(),
): StageBreadcrumb | null {
  if (!storage) return null
  try {
    const raw = storage.getItem(BREADCRUMB_STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as Partial<StageBreadcrumb>
    if (!parsed || typeof parsed.stage !== 'string' || typeof parsed.status !== 'string') {
      return null
    }
    return {
      runId: String(parsed.runId || 'unknown'),
      kind: (parsed.kind as RunKind) || 'tripo',
      stage: parsed.stage,
      detail: String(parsed.detail || ''),
      startedAt: Number(parsed.startedAt) || Date.now(),
      updatedAt: Number(parsed.updatedAt) || Date.now(),
      status: parsed.status as StageBreadcrumb['status'],
      activeWorker: (parsed.activeWorker as ActiveWorkerKind) || 'none',
      lastTerminatedWorker:
        (parsed.lastTerminatedWorker as ActiveWorkerKind) || 'none',
      deviceSummary: String(parsed.deviceSummary || ''),
      ep: String(parsed.ep || ''),
      history: Array.isArray(parsed.history) ? parsed.history : [],
    }
  } catch {
    return null
  }
}

/**
 * Inspect localStorage on app boot: returns the previous run's breadcrumb ONLY
 * when its status was left `'running'` (meaning the tab crashed / was jetsammed).
 */
export function readInterruptedCrashBreadcrumb(
  storage: Storage | null = safeStorage(),
): StageBreadcrumb | null {
  const stored = readStoredBreadcrumb(storage)
  if (!stored || stored.status !== 'running') {
    cachedInterrupted = null
    return null
  }
  cachedInterrupted = stored
  return stored
}

export function clearCrashBreadcrumb(
  storage: Storage | null = safeStorage(),
): void {
  cachedInterrupted = null
  const stored = readStoredBreadcrumb(storage)
  if (stored && stored.status === 'running') {
    writeBreadcrumb(null, storage)
  }
  notify()
}

export function beginRunBreadcrumb(
  params: {
    kind: RunKind
    stage: string
    detail: string
    deviceSummary: string
    ep: string
    activeWorker?: ActiveWorkerKind
  },
  storage: Storage | null = safeStorage(),
): StageBreadcrumb {
  const now = Date.now()
  const worker = params.activeWorker ?? 'none'
  const crumb: StageBreadcrumb = {
    runId: makeRunId(),
    kind: params.kind,
    stage: params.stage,
    detail: params.detail,
    startedAt: now,
    updatedAt: now,
    status: 'running',
    activeWorker: worker,
    lastTerminatedWorker: 'none',
    deviceSummary: params.deviceSummary,
    ep: params.ep,
    history: [{ stage: params.stage, detail: params.detail, at: now, worker }],
  }
  currentCrumb = crumb
  writeBreadcrumb(crumb, storage)
  notify()
  return crumb
}

export function updateStageBreadcrumb(
  stage: string,
  detail = '',
  options?: {
    activeWorker?: ActiveWorkerKind
    terminatedWorker?: ActiveWorkerKind
    ep?: string
  },
  storage: Storage | null = safeStorage(),
): void {
  if (!currentCrumb) return
  const now = Date.now()
  const nextWorker = options?.activeWorker ?? currentCrumb.activeWorker
  const nextTerminated =
    options?.terminatedWorker ?? currentCrumb.lastTerminatedWorker
  const nextEp = options?.ep ?? currentCrumb.ep

  const history = currentCrumb.history.slice(-(MAX_HISTORY - 1))
  const last = history[history.length - 1]
  // Deduplicate rapid repeated percentage updates within the same stage
  if (last && last.stage === stage) {
    history[history.length - 1] = {
      stage,
      detail,
      at: now,
      worker: nextWorker,
    }
  } else {
    history.push({ stage, detail, at: now, worker: nextWorker })
  }

  currentCrumb = {
    ...currentCrumb,
    stage,
    detail,
    updatedAt: now,
    activeWorker: nextWorker,
    lastTerminatedWorker: nextTerminated,
    ep: nextEp,
    history,
  }
  writeBreadcrumb(currentCrumb, storage)
  notify()
}

export function finishRunBreadcrumb(
  status: 'completed' | 'cancelled' | 'error',
  detail = '',
  storage: Storage | null = safeStorage(),
): void {
  if (!currentCrumb) return
  const now = Date.now()
  const history = currentCrumb.history.slice(-(MAX_HISTORY - 1))
  history.push({
    stage: `${currentCrumb.kind}:${status}`,
    detail,
    at: now,
    worker: 'none',
  })
  currentCrumb = {
    ...currentCrumb,
    stage: status === 'completed' ? `${currentCrumb.kind}:done` : currentCrumb.stage,
    detail: detail || currentCrumb.detail,
    updatedAt: now,
    status,
    activeWorker: 'none',
    history,
  }
  writeBreadcrumb(currentCrumb, storage)
  notify()
}

export function isDebugOverlayEnabled(
  search: string = typeof window !== 'undefined' ? window.location.search : '',
): boolean {
  try {
    const params = new URLSearchParams(search)
    const val = params.get('debug')
    return val === '1' || val === 'true'
  } catch {
    return false
  }
}

export function getEpOverride(
  search: string = typeof window !== 'undefined' ? window.location.search : '',
): 'wasm' | 'webgpu' | null {
  try {
    const val = new URLSearchParams(search).get('ep')?.toLowerCase()
    if (val === 'wasm' || val === 'webgpu') return val
    return null
  } catch {
    return null
  }
}

export function readMemorySignals(): MemorySignals {
  const perf =
    typeof performance !== 'undefined'
      ? (performance as Performance & {
          memory?: {
            usedJSHeapSize: number
            totalJSHeapSize: number
            jsHeapSizeLimit: number
          }
          measureUserAgentSpecificMemory?: () => Promise<{ bytes: number }>
        })
      : null

  const nav =
    typeof navigator !== 'undefined'
      ? (navigator as Navigator & { deviceMemory?: number })
      : null

  const mb = (bytes: number) => Math.round((bytes / (1024 * 1024)) * 10) / 10

  // Trigger non-blocking UA memory measurement if browser supports it (COOP/COEP).
  if (
    perf &&
    typeof perf.measureUserAgentSpecificMemory === 'function' &&
    typeof crossOriginIsolated === 'boolean' &&
    crossOriginIsolated &&
    !uaMeasureInFlight
  ) {
    uaMeasureInFlight = true
    void perf
      .measureUserAgentSpecificMemory()
      .then((m) => {
        if (m && typeof m.bytes === 'number') {
          cachedUaSpecificMb = mb(m.bytes)
        }
      })
      .catch(() => {
        /* ignore unsupported / throttled */
      })
      .finally(() => {
        uaMeasureInFlight = false
      })
  }

  return {
    jsHeapUsedMb: perf?.memory ? mb(perf.memory.usedJSHeapSize) : null,
    jsHeapTotalMb: perf?.memory ? mb(perf.memory.totalJSHeapSize) : null,
    jsHeapLimitMb: perf?.memory ? mb(perf.memory.jsHeapSizeLimit) : null,
    uaSpecificMb: cachedUaSpecificMb,
    deviceMemoryGb:
      nav && typeof nav.deviceMemory === 'number' ? nav.deviceMemory : null,
    hasJsHeapApi: Boolean(perf?.memory),
  }
}

export function getDiagnosticsSnapshot(): DiagnosticsSnapshot {
  return {
    current: currentCrumb,
    interruptedCrash: cachedInterrupted,
    memory: readMemorySignals(),
  }
}

export function subscribeDiagnostics(listener: Listener): () => void {
  listeners.add(listener)
  listener(getDiagnosticsSnapshot())
  return () => {
    listeners.delete(listener)
  }
}

function notify(): void {
  if (listeners.size === 0) return
  const snap = getDiagnosticsSnapshot()
  for (const fn of listeners) {
    try {
      fn(snap)
    } catch {
      /* ignore listener errors */
    }
  }
}

export function formatCrashReport(crumb: StageBreadcrumb): string {
  const elapsedSec = Math.max(
    0,
    Math.round((crumb.updatedAt - crumb.startedAt) / 100) / 10,
  )
  const trail = crumb.history
    .slice(-8)
    .map((h) => {
      const dt = Math.max(0, Math.round((h.at - crumb.startedAt) / 100) / 10)
      return `+${dt}s ${h.stage}${h.worker !== 'none' ? ` [${h.worker}]` : ''}${h.detail ? ` (${h.detail})` : ''}`
    })
    .join('\n')

  return [
    `Photo3D crash breadcrumb`,
    `Last stage: ${crumb.stage}`,
    `Detail: ${crumb.detail || '(none)'}`,
    `Run kind: ${crumb.kind} · elapsed ${elapsedSec}s · activeWorker=${crumb.activeWorker} · lastTerminated=${crumb.lastTerminatedWorker}`,
    `Device: ${crumb.deviceSummary || 'unknown'} · EP=${crumb.ep || 'unknown'}`,
    `Trail:\n${trail}`,
  ].join('\n')
}
