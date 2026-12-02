import { useEffect, useState } from 'react'
import {
  formatCrashReport,
  getDiagnosticsSnapshot,
  readMemorySignals,
  subscribeDiagnostics,
  type DiagnosticsSnapshot,
} from '../lib/diagnostics'
import { summarizeDeviceProfile, type DeviceProfile } from '../lib/device'

interface Props {
  profile: DeviceProfile | null
  phase: string
}

export default function DebugOverlay({ profile, phase }: Props) {
  const [snap, setSnap] = useState<DiagnosticsSnapshot>(() =>
    getDiagnosticsSnapshot(),
  )
  const [nowMs, setNowMs] = useState(() => Date.now())
  const [collapsed, setCollapsed] = useState(false)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    const unsub = subscribeDiagnostics((next) => {
      setSnap(next)
      setNowMs(Date.now())
    })
    const timer = window.setInterval(() => {
      setNowMs(Date.now())
      setSnap((prev) => ({
        ...prev,
        memory: readMemorySignals(),
      }))
    }, 600)
    return () => {
      unsub()
      window.clearInterval(timer)
    }
  }, [])

  const cur = snap.current
  const mem = snap.memory
  const elapsedSec = cur
    ? Math.max(0, Math.round((nowMs - cur.startedAt) / 100) / 10)
    : 0

  const memLine = mem.hasJsHeapApi
    ? `JS heap: ${mem.jsHeapUsedMb ?? '?'} / ${mem.jsHeapTotalMb ?? '?'} MB (lim ${mem.jsHeapLimitMb ?? '?'} MB)`
    : 'JS heap: unavailable on WebKit (use Xcode/Safari Web Inspector)'

  const extraMemParts: string[] = []
  if (mem.uaSpecificMb !== null) extraMemParts.push(`UA mem: ${mem.uaSpecificMb} MB`)
  if (mem.deviceMemoryGb !== null) extraMemParts.push(`devMem: ${mem.deviceMemoryGb} GB`)
  if (typeof window !== 'undefined') {
    extraMemParts.push(`DPR: ${window.devicePixelRatio || 1}`)
  }

  const onCopy = async () => {
    const text = cur
      ? formatCrashReport(cur)
      : [
          `Photo3D debug snapshot`,
          `Phase: ${phase}`,
          `Device: ${profile ? summarizeDeviceProfile(profile) : 'detecting…'}`,
          memLine,
          extraMemParts.join(' · '),
        ].join('\n')
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    } catch {
      /* ignore clipboard denial */
    }
  }

  return (
    <aside className="debug-hud" aria-label="Memory and stage debug overlay">
      <div className="debug-hud-head">
        <span className="debug-hud-title">DEBUG · {phase}</span>
        <div className="debug-hud-btns">
          <button type="button" onClick={() => void onCopy()}>
            {copied ? 'Copied' : 'Copy'}
          </button>
          <button type="button" onClick={() => setCollapsed((v) => !v)}>
            {collapsed ? 'Expand' : 'Hide'}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="debug-hud-body">
          <div className="debug-row">
            <span className="debug-k">Stage</span>
            <span className="debug-v">
              {cur ? `${cur.stage} (${cur.status}, +${elapsedSec}s)` : 'idle'}
            </span>
          </div>
          {cur?.detail && (
            <div className="debug-row">
              <span className="debug-k">Detail</span>
              <span className="debug-v">{cur.detail}</span>
            </div>
          )}
          <div className="debug-row">
            <span className="debug-k">Worker</span>
            <span className="debug-v">
              active: <strong>{cur?.activeWorker ?? 'none'}</strong> · last freed:{' '}
              {cur?.lastTerminatedWorker ?? 'none'}
            </span>
          </div>
          <div className="debug-row">
            <span className="debug-k">Device</span>
            <span className="debug-v">
              {profile ? summarizeDeviceProfile(profile) : 'detecting…'}
              {profile?.lazyDepth ? ' · lazyDepth' : ''}
            </span>
          </div>
          <div className="debug-row">
            <span className="debug-k">Memory</span>
            <span className="debug-v">
              {memLine}
              {extraMemParts.length > 0 ? ` · ${extraMemParts.join(' · ')}` : ''}
            </span>
          </div>
          {cur && cur.history.length > 0 && (
            <div className="debug-trail">
              {cur.history.slice(-6).map((h, idx) => {
                const dt = Math.max(
                  0,
                  Math.round((h.at - cur.startedAt) / 100) / 10,
                )
                return (
                  <div key={`${h.stage}-${idx}`} className="debug-trail-line">
                    +{dt}s {h.stage}
                    {h.worker !== 'none' ? ` [${h.worker}]` : ''}
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}
    </aside>
  )
}
