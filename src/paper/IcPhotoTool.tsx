import {
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import { downloadBlob } from '../lib/capture'
import type { DeviceProfile } from '../lib/device'
import { detectLargestFace } from '../lib/faceLandmarks'
import {
  estimateSubjectMatte,
  matteModelApproxMb,
  preferredMatteKind,
} from '../lib/matte'
import { releaseCanvas } from '../lib/memory'
import {
  adjustIcCrop,
  cropRectFromFaceGuide,
  encodeIcJpeg,
  estimateBackgroundWhiteness,
  estimateHeadGuide,
  faceHeightMmInCrop,
  fallbackCenterCrop,
  ICA_DIGITAL_HEIGHT_PX,
  ICA_DIGITAL_WIDTH_PX,
  ICA_PRINT_HEIGHT_MM,
  ICA_PRINT_WIDTH_MM,
  renderIcPhoto,
  validateFaceHeightMm,
  type IcCropGuide,
  type IcCropRect,
} from './icPhoto'

interface Props {
  profile: DeviceProfile | null
}

type Facing = 'user' | 'environment'
type Phase = 'landing' | 'camera' | 'edit'

const PREVIEW_W = 320
const PREVIEW_H = 411 // 400×514 aspect

export default function IcPhotoTool({ profile }: Props) {
  const titleId = useId()
  const fileInputRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const sourceRef = useRef<HTMLCanvasElement | null>(null)
  const previewRef = useRef<HTMLCanvasElement>(null)
  const dragRef = useRef<{
    pointerId: number
    lastX: number
    lastY: number
  } | null>(null)

  const [phase, setPhase] = useState<Phase>('landing')
  const [facing, setFacing] = useState<Facing>('user')
  const [cameraError, setCameraError] = useState<string | null>(null)
  const [cameraReady, setCameraReady] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [busyMessage, setBusyMessage] = useState<string | null>(null)
  const [statusToast, setStatusToast] = useState<string | null>(null)
  const [fileName, setFileName] = useState('ica-photo.jpg')
  const [crop, setCrop] = useState<IcCropRect | null>(null)
  const [guide, setGuide] = useState<IcCropGuide | null>(null)
  const [faceFound, setFaceFound] = useState(false)
  const [whiteBg, setWhiteBg] = useState(false)
  const [matteAlpha, setMatteAlpha] = useState<Float32Array | null>(null)
  const [matteSize, setMatteSize] = useState<{ w: number; h: number } | null>(
    null,
  )
  const [bgHint, setBgHint] = useState<{
    likelyWhite: boolean
    score: number
  } | null>(null)
  const [exporting, setExporting] = useState(false)
  const [sourceVersion, setSourceVersion] = useState(0)

  useEffect(() => {
    if (!statusToast) return
    const t = window.setTimeout(() => setStatusToast(null), 4400)
    return () => window.clearTimeout(t)
  }, [statusToast])

  useEffect(() => {
    return () => {
      stopStream(streamRef.current)
      streamRef.current = null
      if (sourceRef.current) {
        releaseCanvas(sourceRef.current)
        sourceRef.current = null
      }
    }
  }, [])

  // Camera stream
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
        setCameraError(
          'The camera needs a secure page (HTTPS). Choose a photo instead.',
        )
        return
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: { ideal: facing },
            width: { ideal: 1920, max: 2560 },
            height: { ideal: 1440, max: 1920 },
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
          setCameraError(
            'Camera permission was blocked. You can choose a photo instead.',
          )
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

  const paintPreview = useCallback(() => {
    const source = sourceRef.current
    const preview = previewRef.current
    if (!source || !preview || !crop) return
    let cropAlpha: Float32Array | undefined
    let alphaW: number | undefined
    let alphaH: number | undefined
    if (whiteBg && matteAlpha && matteSize) {
      const mapped = sampleAlphaForCrop(
        matteAlpha,
        matteSize.w,
        matteSize.h,
        source.width,
        source.height,
        crop,
        PREVIEW_W,
        PREVIEW_H,
      )
      cropAlpha = mapped.alpha
      alphaW = mapped.width
      alphaH = mapped.height
    }
    const rendered = renderIcPhoto(
      source,
      crop,
      PREVIEW_W,
      PREVIEW_H,
      whiteBg
        ? {
            alpha: cropAlpha,
            alphaWidth: alphaW,
            alphaHeight: alphaH,
            background: '#ffffff',
          }
        : { background: '#ffffff' },
    )
    try {
      const ctx = preview.getContext('2d')
      if (!ctx) return
      preview.width = PREVIEW_W
      preview.height = PREVIEW_H
      ctx.drawImage(rendered, 0, 0)
      const pixels = ctx.getImageData(0, 0, PREVIEW_W, PREVIEW_H)
      setBgHint(
        estimateBackgroundWhiteness(pixels.data, PREVIEW_W, PREVIEW_H),
      )
    } finally {
      releaseCanvas(rendered)
    }
  }, [crop, matteAlpha, matteSize, whiteBg])

  useEffect(() => {
    if (phase === 'edit') paintPreview()
  }, [phase, paintPreview, sourceVersion])

  const adoptSource = useCallback(
    async (canvas: HTMLCanvasElement, name: string) => {
      if (sourceRef.current) releaseCanvas(sourceRef.current)
      sourceRef.current = canvas
      setFileName(sanitizeJpegName(name))
      setMatteAlpha(null)
      setMatteSize(null)
      setWhiteBg(false)
      setBusyMessage('Detecting face for ICA framing…')
      setPhase('edit')
      setSourceVersion((v) => v + 1)

      try {
        const face = await detectLargestFace(canvas)
        if (face) {
          const nextGuide = estimateHeadGuide(face)
          const nextCrop = cropRectFromFaceGuide(
            canvas.width,
            canvas.height,
            nextGuide,
          )
          setGuide(nextGuide)
          setCrop(nextCrop)
          setFaceFound(true)
          setStatusToast(
            'Face found — drag to pan, use zoom to match the 25–35 mm chin-to-crown band.',
          )
        } else {
          setGuide(null)
          setCrop(fallbackCenterCrop(canvas.width, canvas.height))
          setFaceFound(false)
          setStatusToast(
            'No face detected — centered a 35×45 mm crop. Adjust manually before downloading.',
          )
        }
      } catch {
        setGuide(null)
        setCrop(fallbackCenterCrop(canvas.width, canvas.height))
        setFaceFound(false)
        setStatusToast('Face detection failed — adjust the crop manually.')
      } finally {
        setBusyMessage(null)
      }
    },
    [],
  )

  const ingestFile = useCallback(
    async (file: File) => {
      setBusyMessage(`Loading ${file.name || 'photo'}…`)
      try {
        const canvas = await decodeImageToCanvas(
          file,
          profile?.isMobile ? 2200 : 3200,
        )
        await adoptSource(canvas, file.name || 'ica-photo.jpg')
      } catch (err) {
        setStatusToast(
          err instanceof Error ? err.message : 'Could not read that image.',
        )
        setBusyMessage(null)
      }
    },
    [adoptSource, profile],
  )

  const onFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (file) void ingestFile(file)
  }

  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file) void ingestFile(file)
  }

  const captureFromCamera = () => {
    const video = videoRef.current
    if (!video || video.videoWidth < 2) return
    const shot = document.createElement('canvas')
    shot.width = video.videoWidth
    shot.height = video.videoHeight
    const ctx = shot.getContext('2d')
    if (!ctx) {
      setStatusToast('Could not capture a frame from the camera.')
      return
    }
    // Mirror front camera so the saved photo matches the live preview.
    if (facing === 'user') {
      ctx.translate(shot.width, 0)
      ctx.scale(-1, 1)
    }
    ctx.drawImage(video, 0, 0)
    stopStream(streamRef.current)
    streamRef.current = null
    setCameraReady(false)
    void adoptSource(shot, 'ica-camera-photo.jpg')
  }

  const resetToLanding = () => {
    stopStream(streamRef.current)
    streamRef.current = null
    if (sourceRef.current) {
      releaseCanvas(sourceRef.current)
      sourceRef.current = null
    }
    setCrop(null)
    setGuide(null)
    setMatteAlpha(null)
    setMatteSize(null)
    setWhiteBg(false)
    setPhase('landing')
    setBusyMessage(null)
  }

  const onCropPointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!crop || !sourceRef.current) return
    e.currentTarget.setPointerCapture(e.pointerId)
    dragRef.current = {
      pointerId: e.pointerId,
      lastX: e.clientX,
      lastY: e.clientY,
    }
  }

  const onCropPointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const drag = dragRef.current
    const source = sourceRef.current
    if (!drag || drag.pointerId !== e.pointerId || !crop || !source) return
    const rect = e.currentTarget.getBoundingClientRect()
    const scaleX = crop.width / Math.max(1, rect.width)
    const scaleY = crop.height / Math.max(1, rect.height)
    const dx = (e.clientX - drag.lastX) * scaleX
    const dy = (e.clientY - drag.lastY) * scaleY
    drag.lastX = e.clientX
    drag.lastY = e.clientY
    setCrop(
      adjustIcCrop(source.width, source.height, crop, {
        panX: -dx,
        panY: -dy,
      }),
    )
  }

  const onCropPointerUp = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (dragRef.current?.pointerId === e.pointerId) dragRef.current = null
  }

  const onZoom = (delta: number) => {
    const source = sourceRef.current
    if (!source || !crop) return
    setCrop(
      adjustIcCrop(source.width, source.height, crop, {
        scale: delta,
      }),
    )
  }

  const redetectFace = async () => {
    const source = sourceRef.current
    if (!source) return
    setBusyMessage('Re-detecting face…')
    try {
      const face = await detectLargestFace(source)
      if (!face) {
        setStatusToast('Still no face detected — keep adjusting manually.')
        return
      }
      const nextGuide = estimateHeadGuide(face)
      setGuide(nextGuide)
      setCrop(cropRectFromFaceGuide(source.width, source.height, nextGuide))
      setFaceFound(true)
      setStatusToast('Crop re-centered on the detected face.')
    } finally {
      setBusyMessage(null)
    }
  }

  const applyWhiteBackground = async () => {
    const source = sourceRef.current
    if (!source || !profile) {
      setStatusToast('Device profile still loading — try again in a moment.')
      return
    }
    if (whiteBg && matteAlpha) {
      setWhiteBg(false)
      return
    }
    const kind = preferredMatteKind(profile)
    setBusyMessage(
      `Cutting out subject for white background (~${matteModelApproxMb(kind)} MB model, on-device)…`,
    )
    try {
      // Matte on a moderate canvas for speed; composite at preview/export size.
      const matteW = Math.min(512, source.width)
      const matteH = Math.max(
        1,
        Math.round((matteW / source.width) * source.height),
      )
      const scratch = document.createElement('canvas')
      scratch.width = matteW
      scratch.height = matteH
      try {
        const ctx = scratch.getContext('2d')
        if (!ctx) throw new Error('2D canvas unavailable for matte.')
        ctx.drawImage(source, 0, 0, matteW, matteH)
        const matte = await estimateSubjectMatte(
          scratch,
          matteW,
          matteH,
          profile,
          { kind },
        )
        setMatteAlpha(matte.alpha)
        setMatteSize({ w: matteW, h: matteH })
        setWhiteBg(true)
        setStatusToast(
          `White background applied with ${matte.label} (on-device). Face pixels are unchanged.`,
        )
      } finally {
        releaseCanvas(scratch)
      }
    } catch (err) {
      setStatusToast(
        err instanceof Error
          ? err.message
          : 'Could not replace the background. Try a plainer wall photo.',
      )
    } finally {
      setBusyMessage(null)
    }
  }

  const downloadDigital = async () => {
    const source = sourceRef.current
    if (!source || !crop) return
    setExporting(true)
    setBusyMessage('Encoding 400×514 ICA JPEG…')
    try {
      // Sample matte alpha into crop space if needed
      let cropAlpha: Float32Array | undefined
      let alphaW: number | undefined
      let alphaH: number | undefined
      if (whiteBg && matteAlpha && matteSize) {
        const mapped = sampleAlphaForCrop(
          matteAlpha,
          matteSize.w,
          matteSize.h,
          source.width,
          source.height,
          crop,
          ICA_DIGITAL_WIDTH_PX,
          ICA_DIGITAL_HEIGHT_PX,
        )
        cropAlpha = mapped.alpha
        alphaW = mapped.width
        alphaH = mapped.height
      }
      const out = renderIcPhoto(
        source,
        crop,
        ICA_DIGITAL_WIDTH_PX,
        ICA_DIGITAL_HEIGHT_PX,
        whiteBg
          ? {
              alpha: cropAlpha,
              alphaWidth: alphaW,
              alphaHeight: alphaH,
              background: '#ffffff',
            }
          : { background: '#ffffff' },
      )
      try {
        const blob = await encodeIcJpeg(out)
        await downloadBlob(blob, fileName)
        setStatusToast(
          `Downloaded ${ICA_DIGITAL_WIDTH_PX}×${ICA_DIGITAL_HEIGHT_PX} JPEG (${formatBytes(blob.size)}) for ICA e-Services.`,
        )
      } finally {
        releaseCanvas(out)
      }
    } catch (err) {
      setStatusToast(
        err instanceof Error ? err.message : 'Could not export the ICA JPEG.',
      )
    } finally {
      setExporting(false)
      setBusyMessage(null)
    }
  }

  const faceMm = crop && guide ? faceHeightMmInCrop(crop, guide) : null
  const faceCheck =
    faceMm != null ? validateFaceHeightMm(faceMm) : null

  const hiddenInput = (
    <input
      ref={fileInputRef}
      type="file"
      accept="image/*,.heic,.heif"
      hidden
      onChange={onFileInputChange}
    />
  )

  if (phase === 'camera') {
    return (
      <section className="ic-camera" aria-labelledby={titleId}>
        {hiddenInput}
        <header className="ic-camera-bar">
          <h2 id={titleId}>Take ICA photo</h2>
          <div className="ic-camera-actions">
            <button
              type="button"
              className="btn ghost"
              onClick={() =>
                setFacing((f) => (f === 'user' ? 'environment' : 'user'))
              }
            >
              Flip camera
            </button>
            <button
              type="button"
              className="btn ghost"
              onClick={() => {
                stopStream(streamRef.current)
                streamRef.current = null
                setPhase('landing')
              }}
            >
              Cancel
            </button>
          </div>
        </header>
        <div className="ic-camera-stage">
          <video
            ref={videoRef}
            className={`ic-camera-video ${facing === 'user' ? 'is-mirrored' : ''}`}
            playsInline
            muted
            autoPlay
          />
          <div className="ic-camera-guide" aria-hidden="true">
            <div className="ic-camera-frame" />
          </div>
          {!cameraReady && !cameraError && (
            <p className="ic-camera-note">Starting camera…</p>
          )}
          {cameraError && (
            <div className="ic-camera-error">
              <p>{cameraError}</p>
              <button
                type="button"
                className="btn primary"
                onClick={() => fileInputRef.current?.click()}
              >
                Choose a photo
              </button>
            </div>
          )}
        </div>
        <p className="ic-camera-hint">
          Look straight at the camera, neutral expression, eyes open. ICA
          prefers someone else take the photo rather than a selfie. Plain white
          / light wall behind you.
        </p>
        <button
          type="button"
          className="btn primary ic-capture-btn"
          disabled={!cameraReady}
          onClick={captureFromCamera}
        >
          Capture
        </button>
      </section>
    )
  }

  if (phase === 'edit' && crop) {
    return (
      <section className="ic-workspace" aria-labelledby={titleId}>
        {hiddenInput}
        <header className="ic-topbar">
          <div>
            <p className="ic-kicker">Singapore ICA · IC / Passport</p>
            <h2 id={titleId}>Adjust &amp; export</h2>
          </div>
          <div className="ic-topbar-actions">
            <button type="button" className="btn ghost" onClick={resetToLanding}>
              Start over
            </button>
            <button
              type="button"
              className="btn primary"
              disabled={exporting}
              onClick={() => void downloadDigital()}
            >
              Download 400×514 JPEG
            </button>
          </div>
        </header>

        {(busyMessage || statusToast) && (
          <p className="paper-busy-banner" role="status">
            {busyMessage ?? statusToast}
          </p>
        )}

        <div className="ic-edit-grid">
          <div className="ic-preview-pane">
            <canvas
              ref={previewRef}
              className="ic-preview-canvas"
              width={PREVIEW_W}
              height={PREVIEW_H}
              onPointerDown={onCropPointerDown}
              onPointerMove={onCropPointerMove}
              onPointerUp={onCropPointerUp}
              onPointerCancel={onCropPointerUp}
              aria-label="ICA photo preview. Drag to pan the crop."
            />
            <p className="ic-preview-caption">
              Preview · {ICA_PRINT_WIDTH_MM}×{ICA_PRINT_HEIGHT_MM} mm · drag to
              pan
            </p>
          </div>

          <aside className="ic-side">
            <div className="ic-controls">
              <div className="ic-zoom">
                <span>Zoom</span>
                <span className="ic-zoom-btns">
                  <button
                    type="button"
                    className="btn ghost"
                    aria-label="Zoom out"
                    onClick={() => onZoom(1.08)}
                  >
                    −
                  </button>
                  <button
                    type="button"
                    className="btn ghost"
                    aria-label="Zoom in"
                    onClick={() => onZoom(1 / 1.08)}
                  >
                    +
                  </button>
                </span>
              </div>

              <button
                type="button"
                className="btn ghost"
                onClick={() => void redetectFace()}
              >
                Re-center on face
              </button>
              <button
                type="button"
                className={`btn ghost ${whiteBg ? 'is-active' : ''}`}
                onClick={() => void applyWhiteBackground()}
              >
                {whiteBg ? 'Keep original background' : 'Replace background with white'}
              </button>
              <button
                type="button"
                className="btn ghost"
                onClick={() => fileInputRef.current?.click()}
              >
                Choose another photo
              </button>
            </div>

            <ul className="ic-checklist" aria-label="ICA checklist">
              <li className={faceFound ? 'is-ok' : 'is-warn'}>
                {faceFound ? 'Face detected' : 'Face not detected — check framing'}
              </li>
              <li className={faceCheck?.ok ? 'is-ok' : 'is-warn'}>
                {faceCheck?.label ??
                  'Face height unknown — aim for chin-to-crown 25–35 mm'}
              </li>
              <li className={bgHint?.likelyWhite || whiteBg ? 'is-ok' : 'is-warn'}>
                {whiteBg
                  ? 'White background applied (on-device cutout)'
                  : bgHint?.likelyWhite
                    ? 'Background looks light / white'
                    : 'Background may not be plain white — use a white wall or Replace background'}
              </li>
              <li className="is-ok">
                Export {ICA_DIGITAL_WIDTH_PX}×{ICA_DIGITAL_HEIGHT_PX} px JPEG
                (ICA e-Services)
              </li>
              <li>Colour · neutral expression · eyes open · shoulders visible</li>
              <li>Taken within 3 months · no filters or facial retouching</li>
            </ul>

            <p className="ic-disclaimer">
              Helper only — always confirm against{' '}
              <a
                href="https://www.ica.gov.sg/photo-guidelines"
                target="_blank"
                rel="noopener noreferrer"
              >
                ICA photo guidelines
              </a>
              . Processing stays on-device; photos are never uploaded.
            </p>
          </aside>
        </div>
      </section>
    )
  }

  // Landing
  return (
    <section className="hero paper-hero" aria-labelledby={titleId}>
      <div className="hero-atmosphere paper-atmosphere ic-atmosphere" aria-hidden="true" />
      <div className="hero-grain" aria-hidden="true" />
      {hiddenInput}

      <div className="hero-content paper-hero-content">
        <p className="hero-kicker">Paper Tools · Singapore ICA</p>
        <h1 id={titleId} className="brand">
          IC Photo
        </h1>
        <p className="hero-lede">
          Take or upload a portrait, auto-frame to ICA passport / IC size
          ({ICA_PRINT_WIDTH_MM}×{ICA_PRINT_HEIGHT_MM} mm), and download a{' '}
          {ICA_DIGITAL_WIDTH_PX}×{ICA_DIGITAL_HEIGHT_PX} JPEG for e-Services —
          entirely on your device.
        </p>

        <div
          className={`dropzone paper-dropzone ${dragging ? 'is-dragging' : ''}`}
          onDragEnter={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragOver={(e) => e.preventDefault()}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault()
              fileInputRef.current?.click()
            }
          }}
          onClick={() => fileInputRef.current?.click()}
          aria-label="Upload a portrait for ICA IC photo"
        >
          <span className="dropzone-title">Drop a portrait photo</span>
          <span className="dropzone-sub">
            JPG / PNG / WebP / HEIC · plain white or light wall behind you
          </span>
          <span className="dropzone-cta">Choose photo</span>
        </div>

        <div className="paper-landing-actions">
          <button
            type="button"
            className="btn primary"
            onClick={() => setPhase('camera')}
          >
            Take with camera
          </button>
        </div>

        <div className="paper-feature-pills" aria-label="ICA photo requirements">
          <span>{ICA_PRINT_WIDTH_MM}×{ICA_PRINT_HEIGHT_MM} mm print size</span>
          <span>{ICA_DIGITAL_WIDTH_PX}×{ICA_DIGITAL_HEIGHT_PX} px upload</span>
          <span>Chin–crown 25–35 mm</span>
          <span>Plain white background</span>
          <span>On-device · never uploaded</span>
        </div>

        {(busyMessage || statusToast) && (
          <p className="paper-busy-inline" role="status">
            {busyMessage ?? statusToast}
          </p>
        )}
      </div>
    </section>
  )
}

function stopStream(stream: MediaStream | null | undefined): void {
  if (!stream) return
  for (const track of stream.getTracks()) track.stop()
}

function sanitizeJpegName(raw: string): string {
  const base = raw
    .trim()
    .replace(/\.[^.]+$/, '')
    .replace(/[\\/:*?"<>|]+/g, '-')
  return `${base || 'ica-photo'}.jpg`
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`
  return `${(n / (1024 * 1024)).toFixed(1)} MB`
}

async function decodeImageToCanvas(
  file: File,
  maxEdge: number,
): Promise<HTMLCanvasElement> {
  let bitmap: ImageBitmap
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' })
  } catch {
    try {
      bitmap = await createImageBitmap(file)
    } catch {
      throw new Error(
        'Could not decode this image. Try JPEG or PNG (HEIC needs Safari / iOS).',
      )
    }
  }
  try {
    const scale = Math.min(1, maxEdge / Math.max(bitmap.width, bitmap.height))
    const w = Math.max(1, Math.round(bitmap.width * scale))
    const h = Math.max(1, Math.round(bitmap.height * scale))
    const canvas = document.createElement('canvas')
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('2D canvas unavailable.')
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(bitmap, 0, 0, w, h)
    return canvas
  } finally {
    bitmap.close()
  }
}

/** Map full-image matte alpha into the ICA crop at export resolution. */
function sampleAlphaForCrop(
  alpha: Float32Array,
  aw: number,
  ah: number,
  srcW: number,
  srcH: number,
  crop: IcCropRect,
  outW: number,
  outH: number,
): { alpha: Float32Array; width: number; height: number } {
  const out = new Float32Array(outW * outH)
  for (let y = 0; y < outH; y++) {
    const syImg = crop.y + ((y + 0.5) / outH) * crop.height
    const sy = Math.min(ah - 1, Math.max(0, Math.floor((syImg / srcH) * ah)))
    for (let x = 0; x < outW; x++) {
      const sxImg = crop.x + ((x + 0.5) / outW) * crop.width
      const sx = Math.min(aw - 1, Math.max(0, Math.floor((sxImg / srcW) * aw)))
      out[y * outW + x] = alpha[sy * aw + sx]!
    }
  }
  return { alpha: out, width: outW, height: outH }
}
