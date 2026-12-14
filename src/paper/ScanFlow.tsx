import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import type { DeviceProfile } from '../lib/device'
import { releaseCanvas } from '../lib/memory'
import {
  detectPageQuad,
  fullFrameCorners,
  type PageDetection,
  type ScanPoint,
} from './pageDetect'
import { ingestWorksheetFiles } from './pageIngest'
import { suggestPdfPageSize, warpPerspective } from './perspectiveWarp'
import {
  applyDocumentFilter,
  type DocumentFilter,
} from './scanFilter'

export interface ScanReviewItem {
  canvas: HTMLCanvasElement
  fileName: string
  detection: PageDetection
  /** Already attached to a batch page — cancelling must not free it. */
  keepOnCancel: boolean
}

export interface AcceptedScanPage {
  canvas: HTMLCanvasElement
  fileName: string
  filter: DocumentFilter
  cropped: boolean
  suggestedPageSize: 'a4' | 'letter' | 'fit'
  /** Set when this accept replaces an existing batch page. */
  replaceId?: string
}

interface Props {
  profile: DeviceProfile | null
  initialPhase: 'camera' | 'review'
  queue: ScanReviewItem[]
  replaceId?: string
  pageCount: number
  onAccept: (page: AcceptedScanPage) => void
  onClose: () => void
}

type Phase = 'camera' | 'review'
type Facing = 'environment' | 'user'

const CORNER_LABELS = ['Top-left corner', 'Top-right corner', 'Bottom-right corner', 'Bottom-left corner'] as const

export default function ScanFlow({
  profile,
  initialPhase,
  queue,
  replaceId,
  pageCount,
  onAccept,
  onClose,
}: Props) {
  const maxEdge = profile?.isMobile ? 1700 : 2000
  const [phase, setPhase] = useState<Phase>(initialPhase)
  const [fromCamera, setFromCamera] = useState(initialPhase === 'camera')
  const [items, setItems] = useState<ScanReviewItem[]>(queue)
  const [index, setIndex] = useState(0)
  const [facing, setFacing] = useState<Facing>('environment')
  const [cameraError, setCameraError] = useState<string | null>(null)
  const [cameraReady, setCameraReady] = useState(false)
  const [liveLabel, setLiveLabel] = useState('Point the camera at a page')
  const [filter, setFilter] = useState<DocumentFilter>('color')
  const [corners, setCorners] = useState<[ScanPoint, ScanPoint, ScanPoint, ScanPoint] | null>(
    null,
  )
  const [busy, setBusy] = useState<string | null>(null)
  const [accepted, setAccepted] = useState(0)

  const videoRef = useRef<HTMLVideoElement>(null)
  const overlayRef = useRef<HTMLCanvasElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const libraryRef = useRef<HTMLInputElement>(null)
  const itemsRef = useRef(items)
  const indexRef = useRef(index)
  const closedRef = useRef(false)
  const dialogRef = useRef<HTMLDialogElement>(null)
  const closeAllRef = useRef<() => void>(() => {})

  useEffect(() => {
    itemsRef.current = items
  }, [items])
  useEffect(() => {
    indexRef.current = index
  }, [index])

  const current = phase === 'review' ? items[index] ?? null : null
  const reviewCorners =
    corners ??
    (current
      ? (current.detection.corners ??
        fullFrameCorners(current.canvas.width, current.canvas.height))
      : null)

  useEffect(() => {
    if (phase !== 'camera') return
    let cancelled = false
    const videoEl = videoRef.current

    const start = async () => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError('This browser has no camera API. Choose a photo instead.')
        return
      }
      if (!window.isSecureContext) {
        setCameraError('The camera needs a secure page (HTTPS). Choose a photo instead.')
        return
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: { ideal: facing },
            width: { ideal: 1920, max: 2560 },
            height: { ideal: 1080, max: 1920 },
          },
        })
        if (cancelled) {
          stopStream(stream)
          return
        }
        streamRef.current = stream
        const video = videoRef.current
        if (!video) {
          setCameraError('Could not start the camera preview.')
          return
        }
        video.srcObject = stream
        video.muted = true
        video.playsInline = true
        await video.play()
        if (!cancelled) {
          setCameraError(null)
          setCameraReady(true)
        }
      } catch (err) {
        if (cancelled) return
        const name = err instanceof DOMException ? err.name : ''
        if (name === 'NotAllowedError' || name === 'SecurityError') {
          setCameraError('Camera permission was blocked. You can choose a photo instead.')
        } else if (name === 'NotFoundError' || name === 'OverconstrainedError') {
          setCameraError('No usable camera was found. Choose a photo instead.')
        } else {
          setCameraError('Could not start the camera. Choose a photo instead.')
        }
      }
    }

    void start()
    return () => {
      cancelled = true
      const stream = streamRef.current
      streamRef.current = null
      stopStream(stream)
      if (videoEl) videoEl.srcObject = null
      setCameraReady(false)
    }
  }, [phase, facing])

  useEffect(() => {
    if (phase !== 'camera' || !cameraReady) return
    let running = true
    let busyDetect = false
    let last = 0
    const scratch = document.createElement('canvas')
    const scratchCtx = scratch.getContext('2d', { willReadFrequently: true })

    const tick = () => {
      if (!running) return
      const video = videoRef.current
      const overlay = overlayRef.current
      if (!video || !overlay || !scratchCtx || video.videoWidth < 2) {
        requestAnimationFrame(tick)
        return
      }
      const now = performance.now()
      if (now - last > 140 && !busyDetect) {
        last = now
        busyDetect = true
        try {
          const dw = 360
          const dh = Math.max(2, Math.round((video.videoHeight / video.videoWidth) * dw))
          scratch.width = dw
          scratch.height = dh
          scratchCtx.drawImage(video, 0, 0, dw, dh)
          const frame = scratchCtx.getImageData(0, 0, dw, dh)
          const detection = detectPageQuad(frame.data, dw, dh)
          drawLiveOverlay(overlay, video, detection, dw, dh)
          const nextLabel =
            detection.corners && detection.confidence >= 0.55
              ? 'Page edges found — tap the shutter'
              : detection.corners
                ? 'Edges are uncertain — you can adjust them after the shot'
                : 'Looking for a page…'
          setLiveLabel((prev) => (prev === nextLabel ? prev : nextLabel))
        } catch {
          /* keep the last overlay */
        } finally {
          busyDetect = false
        }
      }
      requestAnimationFrame(tick)
    }
    const raf = requestAnimationFrame(tick)
    return () => {
      running = false
      cancelAnimationFrame(raf)
      releaseCanvas(scratch)
    }
  }, [phase, cameraReady])

  const closeAll = () => {
    if (closedRef.current) return
    closedRef.current = true
    const list = itemsRef.current
    const cursor = indexRef.current
    for (let i = phase === 'review' ? cursor : 0; i < list.length; i++) {
      const item = list[i]
      if (item && !item.keepOnCancel) releaseCanvas(item.canvas)
    }
    onClose()
  }

  const dismiss = () => {
    const dialog = dialogRef.current
    if (dialog?.open) dialog.close()
    else closeAll()
  }

  useLayoutEffect(() => {
    closeAllRef.current = closeAll
    const dialog = dialogRef.current
    if (!dialog || closedRef.current) return
    if (!dialog.open) dialog.showModal()
    const handleDialogClose = () => {
      closeAllRef.current()
    }
    dialog.addEventListener('close', handleDialogClose)
    return () => {
      dialog.removeEventListener('close', handleDialogClose)
    }
  })

  useEffect(() => {
    if (phase !== 'camera' || !cameraReady) return
    document.getElementById('paper-scan-shutter')?.focus()
  }, [phase, cameraReady])

  const advanceAfterAccept = () => {
    setCorners(null)
    if (fromCamera && !replaceId) {
      setAccepted((n) => n + 1)
      setCameraReady(false)
      setCameraError(null)
      setPhase('camera')
      setItems([])
      setIndex(0)
      return
    }
    const next = indexRef.current + 1
    if (next < itemsRef.current.length) {
      setIndex(next)
      setAccepted((n) => n + 1)
      return
    }
    closedRef.current = true
    onClose()
  }

  const commit = async (useFullImage: boolean) => {
    const item = itemsRef.current[indexRef.current]
    if (!item || busy) return
    setBusy(useFullImage ? 'Adding full photo…' : 'Flattening page…')
    try {
      const source = item.canvas
      let canvas = source
      let cropped = false
      let suggested = suggestPdfPageSize(source.width, source.height)
      const activeCorners = useFullImage
        ? fullFrameCorners(source.width, source.height)
        : (corners ??
          item.detection.corners ??
          fullFrameCorners(source.width, source.height))
      const full = useFullImage || nearlyFullFrame(activeCorners, source.width, source.height)
      if (!full) {
        const ctx = source.getContext('2d', { willReadFrequently: true })
        if (!ctx) throw new Error('Could not read the photo.')
        const pixels = ctx.getImageData(0, 0, source.width, source.height)
        const warped = warpPerspective(
          pixels.data,
          source.width,
          source.height,
          activeCorners,
          maxEdge,
        )
        canvas = rgbaToCanvasRelease(warped.rgba, warped.width, warped.height)
        cropped = true
        suggested = warped.suggestedPageSize
        if (!item.keepOnCancel) releaseCanvas(source)
      }
      onAccept({
        canvas,
        fileName: item.fileName,
        filter,
        cropped,
        suggestedPageSize: suggested,
        replaceId,
      })
      advanceAfterAccept()
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : 'Could not crop that page.')
    } finally {
      setBusy(null)
    }
  }

  const capture = () => {
    const video = videoRef.current
    if (!video || video.videoWidth < 2) return
    const shot = document.createElement('canvas')
    shot.width = video.videoWidth
    shot.height = video.videoHeight
    const ctx = shot.getContext('2d')
    if (!ctx) return
    ctx.drawImage(video, 0, 0)
    const limited = limitCanvas(shot, maxEdge)
    const read = limited.getContext('2d', { willReadFrequently: true })
    if (!read) return
    const pixels = read.getImageData(0, 0, limited.width, limited.height)
    const detection = detectPageQuad(pixels.data, limited.width, limited.height)
    const item: ScanReviewItem = {
      canvas: limited,
      fileName: `scan-page-${pageCount + accepted + 1}.jpg`,
      detection,
      keepOnCancel: false,
    }
    setCorners(null)
    setFromCamera(true)
    setItems([item])
    setIndex(0)
    setPhase('review')
  }

  const onFallbackFiles = async (files: File[], captureName: boolean) => {
    if (files.length === 0) return
    setBusy('Reading photo…')
    try {
      const { pages, warnings } = await ingestWorksheetFiles(files.slice(0, 1), maxEdge)
      const page = pages[0]
      if (!page) {
        setCameraError(warnings[0] ?? 'Could not read that photo.')
        return
      }
      const read = page.rawCanvas.getContext('2d', { willReadFrequently: true })
      const pixels = read?.getImageData(0, 0, page.rawCanvas.width, page.rawCanvas.height)
      const detection = pixels
        ? detectPageQuad(pixels.data, page.rawCanvas.width, page.rawCanvas.height)
        : { corners: null, confidence: 0, coverage: 0, fillsFrame: false }
      setCorners(null)
      setFromCamera(true)
      setItems([
        {
          canvas: page.rawCanvas,
          fileName: captureName ? `scan-page-${pageCount + accepted + 1}.jpg` : page.fileName,
          detection,
          keepOnCancel: false,
        },
      ])
      setIndex(0)
      setCameraError(null)
      setPhase('review')
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : 'Could not read that photo.')
    } finally {
      setBusy(null)
    }
  }

  const rotateReview = () => {
    const item = items[index]
    if (!item) return
    const src = item.canvas
    const rotated = document.createElement('canvas')
    rotated.width = src.height
    rotated.height = src.width
    const ctx = rotated.getContext('2d', { willReadFrequently: true })
    if (!ctx) return
    ctx.translate(rotated.width / 2, rotated.height / 2)
    ctx.rotate(Math.PI / 2)
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(src, -src.width / 2, -src.height / 2)
    const pixels = ctx.getImageData(0, 0, rotated.width, rotated.height)
    const detection = detectPageQuad(pixels.data, rotated.width, rotated.height)
    if (!item.keepOnCancel) releaseCanvas(src)
    setCorners(null)
    const nextItem: ScanReviewItem = {
      ...item,
      canvas: rotated,
      detection,
      keepOnCancel: false,
    }
    setItems((prev) => prev.map((entry, i) => (i === index ? nextItem : entry)))
  }

  return (
    <dialog
      ref={dialogRef}
      className="paper-scan-overlay"
      aria-labelledby="paper-scan-heading"
    >
      <input
        ref={fileRef}
        type="file"
        accept="image/*"
        capture="environment"
        hidden
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : []
          e.target.value = ''
          void onFallbackFiles(files, true)
        }}
      />
      <input
        ref={libraryRef}
        type="file"
        accept="image/*"
        hidden
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : []
          e.target.value = ''
          void onFallbackFiles(files, false)
        }}
      />

      {phase === 'camera' ? (
        <div className="paper-scan-shell">
          <header className="paper-scan-bar">
            <button type="button" className="btn ghost paper-sm-btn" onClick={dismiss}>
              {pageCount + accepted > 0 ? 'Done' : 'Cancel'}
            </button>
            <div className="paper-scan-title">
              <h1 id="paper-scan-heading">Scan a page</h1>
              <span>{liveLabel}</span>
            </div>
            <button
              type="button"
              className="btn ghost paper-sm-btn"
              onClick={() => {
                setCameraReady(false)
                setCameraError(null)
                setFacing((prev) => (prev === 'environment' ? 'user' : 'environment'))
              }}
            >
              Flip
            </button>
          </header>

          <div className="paper-scan-stage">
            <video
              ref={videoRef}
              className="paper-scan-video"
              autoPlay
              muted
              playsInline
            />
            <canvas ref={overlayRef} className="paper-scan-overlay-canvas" />
            {!cameraReady && !cameraError && (
              <p className="paper-scan-center-note">Starting camera…</p>
            )}
            {cameraError && (
              <div className="paper-scan-fallback">
                <p>{cameraError}</p>
                <button
                  type="button"
                  className="btn primary"
                  onClick={() => fileRef.current?.click()}
                >
                  Take a photo
                </button>
                <button
                  type="button"
                  className="btn ghost"
                  onClick={() => libraryRef.current?.click()}
                >
                  Choose a photo
                </button>
              </div>
            )}
          </div>

          <footer className="paper-scan-footer">
            <button
              type="button"
              className="btn ghost paper-sm-btn"
              onClick={() => libraryRef.current?.click()}
            >
              Upload
            </button>
            <button
              type="button"
              id="paper-scan-shutter"
              className="paper-scan-shutter"
              aria-label="Capture page"
              disabled={!cameraReady || Boolean(busy)}
              onClick={capture}
            />
            <span className="paper-scan-count">
              {pageCount + accepted} page{pageCount + accepted === 1 ? '' : 's'}
            </span>
          </footer>
          {busy && <p className="paper-scan-busy">{busy}</p>}
        </div>
      ) : current && reviewCorners ? (
        <ReviewStage
          item={current}
          index={index}
          total={items.length}
          corners={reviewCorners}
          filter={filter}
          confidence={current.detection.confidence}
          busy={busy}
          fromCamera={fromCamera}
          onCorners={setCorners}
          onFilter={setFilter}
          onFull={() => void commit(true)}
          onReset={() => {
            const seed =
              current.detection.corners ??
              fullFrameCorners(current.canvas.width, current.canvas.height)
            setCorners(seed)
          }}
          onRotate={rotateReview}
          onRetake={() => {
            if (!current.keepOnCancel) releaseCanvas(current.canvas)
            setItems([])
            setCorners(null)
            setCameraReady(false)
            setCameraError(null)
            setPhase('camera')
          }}
          onAdd={() => void commit(false)}
          onClose={dismiss}
        />
      ) : (
        <div className="paper-scan-shell">
          <p className="paper-scan-center-note">Nothing to review.</p>
          <button type="button" className="btn ghost" onClick={dismiss}>
            Close
          </button>
        </div>
      )}
    </dialog>
  )
}

function ReviewStage({
  item,
  index,
  total,
  corners,
  filter,
  confidence,
  busy,
  fromCamera,
  onCorners,
  onFilter,
  onFull,
  onReset,
  onRotate,
  onRetake,
  onAdd,
  onClose,
}: {
  item: ScanReviewItem
  index: number
  total: number
  corners: [ScanPoint, ScanPoint, ScanPoint, ScanPoint]
  filter: DocumentFilter
  confidence: number
  busy: string | null
  fromCamera: boolean
  onCorners: (next: [ScanPoint, ScanPoint, ScanPoint, ScanPoint]) => void
  onFilter: (filter: DocumentFilter) => void
  onFull: () => void
  onReset: () => void
  onRotate: () => void
  onRetake: () => void
  onAdd: () => void
  onClose: () => void
}) {
  const stageRef = useRef<HTMLDivElement>(null)
  const viewRef = useRef<HTMLCanvasElement>(null)
  const previewRef = useRef<HTMLCanvasElement>(null)
  const dragRef = useRef<number | null>(null)
  const [fit, setFit] = useState<{ ox: number; oy: number; scale: number } | null>(null)
  const low = confidence < 0.55

  useEffect(() => {
    const view = viewRef.current
    if (!view) return
    view.width = item.canvas.width
    view.height = item.canvas.height
    const ctx = view.getContext('2d')
    ctx?.drawImage(item.canvas, 0, 0)
  }, [item])

  useEffect(() => {
    const measure = () => {
      const stage = stageRef.current
      const view = viewRef.current
      if (!stage || !view || view.width < 2) return
      const placed = containRect(stage.clientWidth, stage.clientHeight, view.width, view.height)
      view.style.left = `${placed.x}px`
      view.style.top = `${placed.y}px`
      view.style.width = `${placed.w}px`
      view.style.height = `${placed.h}px`
      setFit({
        ox: placed.x,
        oy: placed.y,
        scale: placed.w / view.width,
      })
    }
    measure()
    window.addEventListener('resize', measure)
    const t = window.setTimeout(measure, 50)
    return () => {
      window.removeEventListener('resize', measure)
      window.clearTimeout(t)
    }
  }, [item])

  useEffect(() => {
    const preview = previewRef.current
    if (!preview) return
    const timer = window.setTimeout(() => {
      const ctx = item.canvas.getContext('2d', { willReadFrequently: true })
      if (!ctx) return
      const pixels = ctx.getImageData(0, 0, item.canvas.width, item.canvas.height)
      const warped = nearlyFullFrame(corners, item.canvas.width, item.canvas.height)
        ? {
            rgba: pixels.data,
            width: item.canvas.width,
            height: item.canvas.height,
          }
        : warpPerspective(pixels.data, item.canvas.width, item.canvas.height, corners, 520)
      const filtered =
        filter === 'color'
          ? warped.rgba
          : applyDocumentFilter(warped.rgba, warped.width, warped.height, filter)
      const scale = Math.min(1, 280 / Math.max(warped.width, warped.height))
      const pw = Math.max(1, Math.round(warped.width * scale))
      const ph = Math.max(1, Math.round(warped.height * scale))
      preview.width = pw
      preview.height = ph
      const pctx = preview.getContext('2d')
      if (!pctx) return
      const srcCanvas = rgbaToCanvasRelease(filtered, warped.width, warped.height)
      pctx.imageSmoothingEnabled = true
      pctx.drawImage(srcCanvas, 0, 0, pw, ph)
      releaseCanvas(srcCanvas)
    }, 90)
    return () => window.clearTimeout(timer)
  }, [corners, filter, item])

  const toImage = (clientX: number, clientY: number): ScanPoint | null => {
    const stage = stageRef.current
    if (!stage || !fit) return null
    const rect = stage.getBoundingClientRect()
    return {
      x: clamp((clientX - rect.left - fit.ox) / fit.scale, -8, item.canvas.width + 8),
      y: clamp((clientY - rect.top - fit.oy) / fit.scale, -8, item.canvas.height + 8),
    }
  }

  const moveCorner = (cornerIndex: number, point: ScanPoint) => {
    const next = corners.map((corner, i) => (i === cornerIndex ? point : corner)) as [
      ScanPoint,
      ScanPoint,
      ScanPoint,
      ScanPoint,
    ]
    if (!quadIsConvex(next)) return
    onCorners(next)
  }

  const onPointerDown = (cornerIndex: number, event: ReactPointerEvent<SVGCircleElement>) => {
    event.currentTarget.setPointerCapture(event.pointerId)
    dragRef.current = cornerIndex
  }
  const onPointerMove = (event: ReactPointerEvent<SVGCircleElement>) => {
    if (dragRef.current === null) return
    const point = toImage(event.clientX, event.clientY)
    if (!point) return
    moveCorner(dragRef.current, point)
  }
  const onPointerUp = () => {
    dragRef.current = null
  }

  const polygon =
    fit &&
    corners
      .map((corner) => `${fit.ox + corner.x * fit.scale},${fit.oy + corner.y * fit.scale}`)
      .join(' ')

  return (
    <div className="paper-scan-shell">
      <header className="paper-scan-bar">
          <button type="button" className="btn ghost paper-sm-btn" onClick={onClose} disabled={Boolean(busy)}>
            Cancel
          </button>
          <div className="paper-scan-title">
            <h1 id="paper-scan-heading">Adjust the page edges</h1>
          <span className={low ? 'is-warn' : 'is-good'}>
            {low
              ? 'Low confidence — drag the corners, or use the full photo'
              : 'Page edges detected — drag a corner if the outline is off'}
            {total > 1 ? ` · ${index + 1} of ${total}` : ''}
          </span>
        </div>
        <button type="button" className="btn ghost paper-sm-btn" onClick={onRotate} disabled={Boolean(busy)}>
          Rotate
        </button>
      </header>

      <div className="paper-scan-stage" ref={stageRef}>
        <canvas ref={viewRef} className="paper-scan-still" />
        <svg
          className="paper-scan-handles"
          data-testid="scan-review"
        >
          {polygon && (
            <polygon
              points={polygon}
              className={low ? 'is-warn' : 'is-good'}
            />
          )}
          {fit &&
            corners.map((corner, cornerIndex) => (
              <circle
                key={CORNER_LABELS[cornerIndex]}
                cx={fit.ox + corner.x * fit.scale}
                cy={fit.oy + corner.y * fit.scale}
                r={16}
                role="slider"
                tabIndex={0}
                aria-label={CORNER_LABELS[cornerIndex]}
                aria-valuemin={0}
                aria-valuemax={Math.round(cornerIndex % 2 === 0 ? item.canvas.width : item.canvas.height)}
                aria-valuenow={Math.round(cornerIndex % 2 === 0 ? corner.x : corner.y)}
                className={low ? 'is-warn' : 'is-good'}
                onPointerDown={(event) => onPointerDown(cornerIndex, event)}
                onPointerMove={onPointerMove}
                onPointerUp={onPointerUp}
                onPointerCancel={onPointerUp}
                onKeyDown={(event) => {
                  const step = event.shiftKey ? 24 : 8
                  const delta =
                    event.key === 'ArrowLeft'
                      ? { x: -step, y: 0 }
                      : event.key === 'ArrowRight'
                        ? { x: step, y: 0 }
                        : event.key === 'ArrowUp'
                          ? { x: 0, y: -step }
                          : event.key === 'ArrowDown'
                            ? { x: 0, y: step }
                            : null
                  if (!delta) return
                  event.preventDefault()
                  moveCorner(cornerIndex, {
                    x: corner.x + delta.x,
                    y: corner.y + delta.y,
                  })
                }}
              />
            ))}
        </svg>
      </div>

      <footer className="paper-scan-review-footer">
        <div className="paper-scan-preview-wrap">
          <canvas ref={previewRef} className="paper-scan-preview" />
          <span>Flat preview</span>
        </div>
        <div className="paper-scan-review-controls">
          <div className="paper-seg-group" role="group" aria-label="Document filter">
            {(
              [
                ['color', 'Color'],
                ['enhance', 'Enhanced'],
                ['bw', 'Black & white'],
              ] as Array<[DocumentFilter, string]>
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                className={`btn ghost paper-chip ${filter === id ? 'is-active' : ''}`}
                onClick={() => onFilter(id)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="paper-scan-review-actions">
            <button type="button" className="btn ghost paper-sm-btn" onClick={onReset} disabled={Boolean(busy)}>
              Reset corners
            </button>
            <button
              type="button"
              className={`btn paper-sm-btn ${low ? 'primary' : 'ghost'}`}
              onClick={onFull}
              disabled={Boolean(busy)}
            >
              Use full photo
            </button>
            {fromCamera && (
              <button type="button" className="btn ghost paper-sm-btn" onClick={onRetake} disabled={Boolean(busy)}>
                Retake
              </button>
            )}
            <button
              type="button"
              className={`btn paper-sm-btn ${low ? 'ghost' : 'primary'}`}
              onClick={onAdd}
              autoFocus
              disabled={Boolean(busy)}
            >
              {busy ? busy : 'Add page'}
            </button>
          </div>
        </div>
      </footer>
    </div>
  )
}

function drawLiveOverlay(
  overlay: HTMLCanvasElement,
  video: HTMLVideoElement,
  detection: PageDetection,
  detectW: number,
  detectH: number,
): void {
  const rect = video.getBoundingClientRect()
  if (rect.width < 2 || rect.height < 2) return
  const dpr = Math.min(2, window.devicePixelRatio || 1)
  const pxW = Math.round(rect.width * dpr)
  const pxH = Math.round(rect.height * dpr)
  if (overlay.width !== pxW || overlay.height !== pxH) {
    overlay.width = pxW
    overlay.height = pxH
  }
  const ctx = overlay.getContext('2d')
  if (!ctx) return
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, rect.width, rect.height)
  if (!detection.corners) return
  const placed = containRect(rect.width, rect.height, video.videoWidth, video.videoHeight)
  const sx = placed.w / detectW
  const sy = placed.h / detectH
  const pts = detection.corners.map((corner) => ({
    x: placed.x + corner.x * sx,
    y: placed.y + corner.y * sy,
  }))
  ctx.beginPath()
  ctx.moveTo(pts[0]!.x, pts[0]!.y)
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i]!.x, pts[i]!.y)
  ctx.closePath()
  const confident = detection.confidence >= 0.55
  ctx.lineWidth = 3
  ctx.strokeStyle = confident ? 'rgba(61, 255, 192, 0.95)' : 'rgba(255, 184, 107, 0.95)'
  ctx.fillStyle = confident ? 'rgba(61, 255, 192, 0.14)' : 'rgba(255, 184, 107, 0.12)'
  ctx.fill()
  ctx.stroke()
  for (const pt of pts) {
    ctx.beginPath()
    ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2)
    ctx.fillStyle = ctx.strokeStyle
    ctx.fill()
  }
}

function containRect(
  boxW: number,
  boxH: number,
  contentW: number,
  contentH: number,
): { x: number; y: number; w: number; h: number } {
  const scale = Math.min(boxW / contentW, boxH / contentH)
  const w = contentW * scale
  const h = contentH * scale
  return { x: (boxW - w) / 2, y: (boxH - h) / 2, w, h }
}

function nearlyFullFrame(
  corners: readonly ScanPoint[],
  width: number,
  height: number,
): boolean {
  const frame = fullFrameCorners(width, height)
  const limit = Math.max(width, height) * 0.02
  return corners.every(
    (corner, index) =>
      Math.hypot(corner.x - frame[index]!.x, corner.y - frame[index]!.y) <= limit,
  )
}

function quadIsConvex(corners: readonly ScanPoint[]): boolean {
  let sign = 0
  for (let i = 0; i < 4; i++) {
    const a = corners[i]!
    const b = corners[(i + 1) % 4]!
    const c = corners[(i + 2) % 4]!
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
    if (Math.abs(cross) < 1) continue
    const next = cross > 0 ? 1 : -1
    if (sign === 0) sign = next
    else if (next !== sign) return false
  }
  return sign !== 0
}

function limitCanvas(src: HTMLCanvasElement, maxEdge: number): HTMLCanvasElement {
  const longest = Math.max(src.width, src.height)
  if (longest <= maxEdge) return src
  const scale = maxEdge / longest
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.round(src.width * scale))
  canvas.height = Math.max(1, Math.round(src.height * scale))
  const ctx = canvas.getContext('2d')
  if (!ctx) return src
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(src, 0, 0, canvas.width, canvas.height)
  releaseCanvas(src)
  return canvas
}

function rgbaToCanvasRelease(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')
  if (!ctx) return canvas
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0)
  return canvas
}

function stopStream(stream: MediaStream | null): void {
  stream?.getTracks().forEach((track) => track.stop())
}

function clamp(value: number, lo: number, hi: number): number {
  return value < lo ? lo : value > hi ? hi : value
}
