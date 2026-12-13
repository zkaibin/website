/**
 * Headless Chrome check: a photographed page is cropped to the sheet and the
 * PDF embeds that cropped bitmap, not the original camera frame.
 *
 * Skips when Chrome is not installed. Starts its own Vite server.
 */
import { describe, it, before, after } from 'node:test'
import assert from 'node:assert/strict'
import { spawn, type ChildProcess } from 'node:child_process'
import { mkdtemp, writeFile, rm } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { fileURLToPath } from 'node:url'
import { deflateSync } from 'node:zlib'
import { setTimeout as sleep } from 'node:timers/promises'
import { createServer } from 'node:net'
import { detectPageQuad } from '../src/paper/pageDetect.ts'
import { solveHomography, warpPerspective } from '../src/paper/perspectiveWarp.ts'
import type { ScanPoint } from '../src/paper/pageDetect.ts'

const CHROME = [
  '/usr/local/bin/google-chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
].find((path) => existsSync(path))

describe('paper scan end-to-end', { skip: CHROME ? false : 'Chrome is not installed' }, () => {
  let vite: ChildProcess | null = null
  let chrome: ChildProcess | null = null
  let port = 0
  let ws: WebSocket | null = null
  let send: (method: string, params?: Record<string, unknown>) => Promise<unknown>
  const dir = { path: '' }

  before(async () => {
    dir.path = await mkdtemp(`${tmpdir()}/paper-scan-e2e-`)
    port = await freePort()
    const viteBin = fileURLToPath(new URL('../node_modules/vite/bin/vite.js', import.meta.url))
    vite = spawn(
      process.execPath,
      [
        viteBin,
        '--host',
        '127.0.0.1',
        '--port',
        String(port),
        '--strictPort',
        '--bypass-lock',
      ],
      {
        cwd: fileURLToPath(new URL('..', import.meta.url)),
        stdio: 'ignore',
      },
    )
    await waitForHttp(`http://127.0.0.1:${port}/website/?mode=paper`, 40)

    const debugPort = await freePort()
    chrome = spawn(
      CHROME!,
      [
        '--headless=new',
        '--no-sandbox',
        '--disable-gpu',
        '--disable-dev-shm-usage',
        `--remote-debugging-port=${debugPort}`,
        `--user-data-dir=${dir.path}/chrome`,
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
        '--window-size=1280,900',
        'about:blank',
      ],
      { stdio: 'ignore' },
    )
    let versionUrl = ''
    for (let i = 0; i < 40; i++) {
      try {
        const version = (await (
          await fetch(`http://127.0.0.1:${debugPort}/json/version`)
        ).json()) as { webSocketDebuggerUrl: string }
        versionUrl = version.webSocketDebuggerUrl
        break
      } catch {
        await sleep(150)
      }
    }
    if (!versionUrl) throw new Error('Chrome did not open a DevTools port')
    const targets = (await (await fetch(`http://127.0.0.1:${debugPort}/json/list`)).json()) as Array<{
      type: string
      webSocketDebuggerUrl: string
    }>
    const page = targets.find((target) => target.type === 'page')
    if (!page) throw new Error('Chrome has no page target')
    ws = new WebSocket(page.webSocketDebuggerUrl)
    await new Promise<void>((resolve, reject) => {
      ws!.addEventListener('open', () => resolve())
      ws!.addEventListener('error', () => reject(new Error('DevTools socket failed')))
    })
    let msgId = 0
    const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>()
    ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(String(ev.data)) as {
        id?: number
        result?: unknown
        error?: { message?: string }
      }
      if (!msg.id || !pending.has(msg.id)) return
      const waiter = pending.get(msg.id)!
      pending.delete(msg.id)
      if (msg.error) waiter.reject(new Error(msg.error.message || 'cdp error'))
      else waiter.resolve(msg.result)
    })
    send = (method, params = {}) => {
      const id = ++msgId
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject })
        ws!.send(JSON.stringify({ id, method, params }))
      })
    }
    await send('Page.enable')
    await send('Runtime.enable')
    await send('DOM.enable')
  })

  after(async () => {
    try {
      ws?.close()
    } catch {
      /* ignore */
    }
    chrome?.kill('SIGKILL')
    vite?.kill('SIGKILL')
    await sleep(200)
    if (dir.path) {
      await rm(dir.path, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }).catch(
        () => undefined,
      )
    }
  })

  it('crops a photographed page into the PDF', async () => {
    const width = 960
    const height = 720
    const corners: [ScanPoint, ScanPoint, ScanPoint, ScanPoint] = [
      { x: 210, y: 120 },
      { x: 780, y: 168 },
      { x: 740, y: 640 },
      { x: 170, y: 590 },
    ]
    const photo = paintDeskPhoto(width, height, corners)
    const detection = detectPageQuad(photo, width, height)
    assert.ok(detection.corners, 'fixture must detect a page')
    const expected = warpPerspective(photo, width, height, detection.corners, 2000)
    const photoPath = `${dir.path}/angled-desk.png`
    await writeFile(photoPath, encodePng(photo, width, height))

    await send('Page.navigate', { url: `http://127.0.0.1:${port}/website/?mode=paper` })
    await waitForText(send, 'Scan with camera')

    await evalJs(send, `(() => {
      const btn = [...document.querySelectorAll('button')].find((b) => b.textContent.includes('Scan with camera'))
      btn.click()
      return true
    })()`)
    const camera = await waitForJs(
      send,
      `(() => {
        const video = document.querySelector('video')
        const shutter = document.querySelector('button[aria-label="Capture page"]')
        const overlay = document.querySelector('canvas.paper-scan-overlay-canvas')
        return {
          hasVideo: Boolean(video),
          videoWidth: video ? video.videoWidth : 0,
          shutter: Boolean(shutter),
          overlay: Boolean(overlay),
          fallback: document.body.innerText.includes('Choose a photo'),
        }
      })()`,
      (value) =>
        Boolean(
          value &&
            (value.videoWidth > 0 || value.fallback) &&
            value.shutter,
        ),
      8000,
    )
    assert.equal(camera.shutter, true, 'camera screen should offer a shutter')
    assert.equal(camera.overlay, true, 'camera preview should include the edge overlay')
    assert.ok(
      camera.videoWidth > 0,
      `fake camera should produce frames (fallback=${camera.fallback})`,
    )

    await evalJs(send, `(() => {
      const btn = [...document.querySelectorAll('button')].find((b) => b.textContent.trim() === 'Cancel')
      btn.click()
      return true
    })()`)
    await waitForText(send, 'Scan with camera')

    const doc = (await send('DOM.getDocument', { depth: 0 })) as {
      root: { nodeId: number }
    }
    const found = (await send('DOM.querySelector', {
      nodeId: doc.root.nodeId,
      selector: 'input[type="file"][multiple]',
    })) as { nodeId: number }
    assert.ok(found.nodeId, 'upload input missing')
    await send('DOM.setFileInputFiles', { nodeId: found.nodeId, files: [photoPath] })

    await waitForText(send, 'Adjust the page edges')
    const outline = await evalJs<{ points: string | null }>(
      send,
      `(() => ({ points: document.querySelector('[data-testid="scan-review"] polygon')?.getAttribute('points') || null }))()`,
    )
    assert.ok(outline.points && outline.points.split(' ').length >= 4, 'detected outline should be visible')

    await evalJs(send, `(() => {
      const btn = [...document.querySelectorAll('button')].find((b) => b.textContent.trim() === 'Add page')
      if (!btn) throw new Error('Add page missing')
      btn.click()
      return true
    })()`)
    await waitForText(send, 'Export PDF')

    const preview = await evalJs<{ w: number; h: number; corner: number[] }>(
      send,
      `(() => {
        const canvas = document.querySelector('canvas.paper-preview-canvas')
        const ctx = canvas.getContext('2d')
        const px = ctx.getImageData(3, 3, 1, 1).data
        return { w: canvas.width, h: canvas.height, corner: [px[0], px[1], px[2]] }
      })()`,
    )
    assert.notEqual(preview.w, width, 'cropped page must not keep the photo width')
    assert.notEqual(preview.h, height, 'cropped page must not keep the photo height')
    assert.ok(
      Math.abs(preview.w - expected.width) <= 4 && Math.abs(preview.h - expected.height) <= 4,
      `preview ${preview.w}x${preview.h} should match the warp ${expected.width}x${expected.height}`,
    )
    assert.ok(
      preview.corner[0]! > 180 && preview.corner[1]! > 180,
      `cropped corner should be paper, not the desk (${preview.corner.join(',')})`,
    )

    await evalJs(send, `(() => {
      window.__pdfUrls = []
      const orig = URL.createObjectURL
      URL.createObjectURL = function (blob) {
        const url = orig.call(URL, blob)
        if (blob && blob.type === 'application/pdf') window.__pdfUrls.push(url)
        return url
      }
      const btn = [...document.querySelectorAll('button')].find((b) => /Export PDF/.test(b.textContent))
      btn.click()
      return true
    })()`)
    const pdf = await waitForJs(
      send,
      `(async () => {
        const url = window.__pdfUrls && window.__pdfUrls[0]
        if (!url) return null
        const buf = new Uint8Array(await (await fetch(url)).arrayBuffer())
        const text = new TextDecoder('latin1').decode(buf)
        const widthMatch = text.match(/\\/Width (\\d+)/)
        const heightMatch = text.match(/\\/Height (\\d+)/)
        const box = text.match(/\\/MediaBox \\[([^\\]]+)\\]/)
        const pages = (text.match(/\\/Type \\/Page\\b/g) || []).length
        return {
          bytes: buf.byteLength,
          width: widthMatch ? Number(widthMatch[1]) : 0,
          height: heightMatch ? Number(heightMatch[1]) : 0,
          box: box ? box[1] : '',
          pages,
        }
      })()`,
      (value) => Boolean(value && value.pages >= 1 && value.width > 0),
      8000,
    )
    assert.equal(pdf.pages, 1)
    assert.equal(pdf.width, preview.w)
    assert.equal(pdf.height, preview.h)
    assert.ok(pdf.width < width && pdf.height < height)
    const parts = pdf.box.trim().split(/\s+/).map(Number)
    const pageW = parts[2] ?? 0
    const pageH = parts[3] ?? 0
    if (preview.h > preview.w) assert.ok(pageH > pageW, `PDF should be portrait (${pdf.box})`)
    else assert.ok(pageW > pageH, `PDF should be landscape (${pdf.box})`)
  })
})

function paintDeskPhoto(
  width: number,
  height: number,
  corners: [ScanPoint, ScanPoint, ScanPoint, ScanPoint],
): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(width * height * 4)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const grain = Math.sin(x * 0.07 + y * 0.02) * 8 + Math.sin(y * 0.15) * 5
      const n = ((x * 13 + y * 29) ^ (x * 3 + y)) & 15
      const i = (y * width + x) * 4
      rgba[i] = byte(118 + grain + n)
      rgba[i + 1] = byte(82 + grain * 0.65)
      rgba[i + 2] = byte(52 + grain * 0.3)
      rgba[i + 3] = 255
    }
  }
  const toPage = solveHomography(corners, [
    { x: 0, y: 0 },
    { x: 1, y: 0 },
    { x: 1, y: 1 },
    { x: 0, y: 1 },
  ])
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const d = toPage[6]! * x + toPage[7]! * y + 1
      const u = (toPage[0]! * x + toPage[1]! * y + toPage[2]!) / d
      const v = (toPage[3]! * x + toPage[4]! * y + toPage[5]!) / d
      if (u < 0 || u > 1 || v < 0 || v > 1) continue
      const i = (y * width + x) * 4
      const ink = u > 0.1 && u < 0.9 && (v * 28) % 1 > 0.82
      rgba[i] = ink ? 30 : 246
      rgba[i + 1] = ink ? 30 : 243
      rgba[i + 2] = ink ? 30 : 236
      rgba[i + 3] = 255
    }
  }
  return rgba
}

function byte(v: number): number {
  return v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v)
}

function encodePng(rgba: Uint8ClampedArray, w: number, h: number): Buffer {
  const raw = Buffer.alloc((w * 4 + 1) * h)
  for (let y = 0; y < h; y++) {
    const row = y * (w * 4 + 1)
    raw[row] = 0
    Buffer.from(rgba.buffer, rgba.byteOffset + y * w * 4, w * 4).copy(raw, row + 1)
  }
  const idat = deflateSync(raw)
  const ihdr = Buffer.alloc(13)
  ihdr.writeUInt32BE(w, 0)
  ihdr.writeUInt32BE(h, 4)
  ihdr[8] = 8
  ihdr[9] = 6
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', idat),
    pngChunk('IEND', Buffer.alloc(0)),
  ])
}

function pngChunk(type: string, data: Buffer): Buffer {
  const t = Buffer.from(type)
  const len = Buffer.alloc(4)
  len.writeUInt32BE(data.length, 0)
  const crc = Buffer.alloc(4)
  crc.writeUInt32BE(crc32(Buffer.concat([t, data])) >>> 0, 0)
  return Buffer.concat([len, t, data, crc])
}

const CRC_TABLE = (() => {
  const table = new Uint32Array(256)
  for (let n = 0; n < 256; n++) {
    let c = n
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    table[n] = c >>> 0
  }
  return table
})()

function crc32(buf: Buffer): number {
  let c = 0xffffffff
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]!) & 0xff]! ^ (c >>> 8)
  return (c ^ 0xffffffff) >>> 0
}

async function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = createServer()
    server.listen(0, '127.0.0.1', () => {
      const address = server.address()
      const n = typeof address === 'object' && address ? address.port : 0
      server.close(() => resolve(n))
    })
    server.on('error', reject)
  })
}

async function waitForHttp(url: string, tries: number): Promise<void> {
  for (let i = 0; i < tries; i++) {
    try {
      const res = await fetch(url)
      if (res.ok || res.status === 404) return
    } catch {
      /* vite still booting */
    }
    await sleep(250)
  }
  throw new Error(`Timed out waiting for ${url}`)
}

async function evalJs<T>(
  send: (method: string, params?: Record<string, unknown>) => Promise<unknown>,
  expression: string,
): Promise<T> {
  const result = (await send('Runtime.evaluate', {
    expression,
    returnByValue: true,
    awaitPromise: true,
  })) as {
    result?: { value?: T }
    exceptionDetails?: { text?: string; exception?: { description?: string } }
  }
  if (result.exceptionDetails) {
    throw new Error(
      result.exceptionDetails.exception?.description || result.exceptionDetails.text || 'eval failed',
    )
  }
  return result.result?.value as T
}

async function waitForText(
  send: (method: string, params?: Record<string, unknown>) => Promise<unknown>,
  text: string,
): Promise<void> {
  await waitForJs(
    send,
    `document.body && document.body.innerText.includes(${JSON.stringify(text)})`,
    (value) => value === true,
    10000,
  )
}

async function waitForJs<T>(
  send: (method: string, params?: Record<string, unknown>) => Promise<unknown>,
  expression: string,
  ready: (value: T) => boolean,
  timeoutMs: number,
): Promise<T> {
  const start = Date.now()
  let last: T | undefined
  while (Date.now() - start < timeoutMs) {
    last = await evalJs<T>(send, expression)
    if (ready(last)) return last
    await sleep(200)
  }
  throw new Error(`Timed out waiting for page condition. Last value: ${JSON.stringify(last)}`)
}
