import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  beginRunBreadcrumb,
  clearCrashBreadcrumb,
  finishRunBreadcrumb,
  formatCrashReport,
  getEpOverride,
  isDebugOverlayEnabled,
  readInterruptedCrashBreadcrumb,
  updateStageBreadcrumb,
} from '../src/lib/diagnostics.ts'

function createMemoryStorage(): Storage {
  const map = new Map<string, string>()
  return {
    get length() {
      return map.size
    },
    clear() {
      map.clear()
    },
    getItem(key: string) {
      return map.has(key) ? map.get(key)! : null
    },
    key(index: number) {
      return Array.from(map.keys())[index] ?? null
    },
    removeItem(key: string) {
      map.delete(key)
    },
    setItem(key: string, value: string) {
      map.set(key, String(value))
    },
  }
}

describe('crash-resume breadcrumbs & debug helpers', () => {
  it('persists active stage before crash and surfaces interrupted crash on reload', () => {
    const storage = createMemoryStorage()

    beginRunBreadcrumb(
      {
        kind: 'tripo',
        stage: 'tripo:webgl-release',
        detail: 'Unmounting WebGL',
        deviceSummary: 'iOS/WebKit · EP:wasm · workers:isolated',
        ep: 'wasm',
      },
      storage,
    )
    updateStageBreadcrumb(
      'tripo:encoder:create-session',
      'Creating ORT session (wasm)',
      { activeWorker: 'tripo-encoder', terminatedWorker: 'matte' },
      storage,
    )

    // Simulate tab jetsam kill — finishRunBreadcrumb never called.
    const crash = readInterruptedCrashBreadcrumb(storage)
    assert.ok(crash, 'expected interrupted crash breadcrumb on reload')
    assert.equal(crash.stage, 'tripo:encoder:create-session')
    assert.equal(crash.activeWorker, 'tripo-encoder')
    assert.equal(crash.lastTerminatedWorker, 'matte')
    assert.equal(crash.status, 'running')
    assert.equal(crash.history.length, 2)

    const report = formatCrashReport(crash)
    assert.match(report, /Last stage: tripo:encoder:create-session/)
    assert.match(report, /activeWorker=tripo-encoder/)
    assert.match(report, /lastTerminated=matte/)

    clearCrashBreadcrumb(storage)
    assert.equal(readInterruptedCrashBreadcrumb(storage), null)
  })

  it('does not report a crash when a run finishes or is cancelled cleanly', () => {
    const storage = createMemoryStorage()

    beginRunBreadcrumb(
      {
        kind: 'depth',
        stage: 'depth:chunk-1',
        detail: 'Global coarse pass',
        deviceSummary: 'iOS/WebKit',
        ep: 'wasm',
        activeWorker: 'depth',
      },
      storage,
    )
    finishRunBreadcrumb('completed', '518×392 (5 chunks)', storage)
    assert.equal(readInterruptedCrashBreadcrumb(storage), null)

    beginRunBreadcrumb(
      {
        kind: 'tripo',
        stage: 'matte:download',
        detail: 'BiRefNet Lite',
        deviceSummary: 'iOS/WebKit',
        ep: 'wasm',
        activeWorker: 'matte',
      },
      storage,
    )
    finishRunBreadcrumb('cancelled', 'User cancelled', storage)
    assert.equal(readInterruptedCrashBreadcrumb(storage), null)
  })

  it('parses ?debug=1 and ?ep=wasm|webgpu query flags', () => {
    assert.equal(isDebugOverlayEnabled('?debug=1'), true)
    assert.equal(isDebugOverlayEnabled('?foo=bar&debug=true'), true)
    assert.equal(isDebugOverlayEnabled('?debug=0'), false)
    assert.equal(isDebugOverlayEnabled(''), false)

    assert.equal(getEpOverride('?ep=webgpu'), 'webgpu')
    assert.equal(getEpOverride('?debug=1&ep=wasm'), 'wasm')
    assert.equal(getEpOverride('?ep=invalid'), null)
    assert.equal(getEpOverride(''), null)
  })
})
