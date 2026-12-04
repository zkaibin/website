import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import {
  applyBoxToEditMask,
  applyBrushStrokeToEditMask,
  EDIT_MASK_ERASE,
  EDIT_MASK_RESTORE,
} from './worksheetCleaner'

export type PreviewViewMode = 'cleaned' | 'split' | 'mask' | 'original'
export type CanvasToolMode =
  | 'inspect'
  | 'erase-brush'
  | 'erase-box'
  | 'restore-brush'
  | 'restore-box'
export type CanvasZoomMode = 'fit' | 1 | 1.5

interface WorksheetCanvasProps {
  width: number
  height: number
  originalRgba: Uint8ClampedArray
  normalizedRgba: Uint8ClampedArray
  cleanedRgba: Uint8ClampedArray
  maskOverlayRgba: Uint8ClampedArray
  manualEditMask: Uint8Array
  viewMode: PreviewViewMode
  toolMode: CanvasToolMode
  brushRadius: number
  zoom: CanvasZoomMode
  onCommitEditMask: (nextMask: Uint8Array) => void
}

interface BoxOverlay {
  x0: number
  y0: number
  x1: number
  y1: number
}

export default function WorksheetCanvas({
  width,
  height,
  originalRgba,
  normalizedRgba,
  cleanedRgba,
  maskOverlayRgba,
  manualEditMask,
  viewMode,
  toolMode,
  brushRadius,
  zoom,
  onCommitEditMask,
}: WorksheetCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [splitRatio, setSplitRatio] = useState(0.5)
  const [draggingSplit, setDraggingSplit] = useState(false)
  const [boxOverlay, setBoxOverlay] = useState<BoxOverlay | null>(null)
  const [hoverPos, setHoverPos] = useState<{ x: number; y: number } | null>(
    null,
  )

  const drawingRef = useRef(false)
  const lastPtRef = useRef<{ x: number; y: number } | null>(null)
  const boxStartRef = useRef<{ x: number; y: number } | null>(null)
  const draftMaskRef = useRef<Uint8Array | null>(null)

  const renderBaseCanvas = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas || width <= 0 || height <= 0) return
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    if (viewMode === 'split') {
      const splitX = Math.max(
        0,
        Math.min(width, Math.round(width * splitRatio)),
      )
      const composite = new Uint8ClampedArray(width * height * 4)
      for (let y = 0; y < height; y++) {
        const rowOff = y * width * 4
        const cutOff = rowOff + splitX * 4
        const endOff = rowOff + width * 4
        if (splitX > 0) {
          composite.set(originalRgba.subarray(rowOff, cutOff), rowOff)
        }
        if (splitX < width) {
          composite.set(cleanedRgba.subarray(cutOff, endOff), cutOff)
        }
      }
      ctx.putImageData(new ImageData(composite, width, height), 0, 0)
      return
    }

    const activeRgba =
      viewMode === 'original'
        ? originalRgba
        : viewMode === 'mask'
          ? maskOverlayRgba
          : cleanedRgba
    ctx.putImageData(
      new ImageData(new Uint8ClampedArray(activeRgba), width, height),
      0,
      0,
    )
  }, [
    width,
    height,
    originalRgba,
    cleanedRgba,
    maskOverlayRgba,
    viewMode,
    splitRatio,
  ])

  useEffect(() => {
    renderBaseCanvas()
  }, [renderBaseCanvas])

  const clientToImageCoords = useCallback(
    (clientX: number, clientY: number): { x: number; y: number } | null => {
      const canvas = canvasRef.current
      if (!canvas) return null
      const rect = canvas.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return null
      const x = ((clientX - rect.left) / rect.width) * width
      const y = ((clientY - rect.top) / rect.height) * height
      return {
        x: Math.max(0, Math.min(width - 1, x)),
        y: Math.max(0, Math.min(height - 1, y)),
      }
    },
    [width, height],
  )

  /** Paint instant visual feedback onto canvas during brush drag so it feels 60fps. */
  const paintLiveBrushPreview = useCallback(
    (
      x0: number,
      y0: number,
      x1: number,
      y1: number,
      isErase: boolean,
    ) => {
      const canvas = canvasRef.current
      if (!canvas) return
      const ctx = canvas.getContext('2d')
      if (!ctx) return

      if (isErase) {
        ctx.save()
        ctx.strokeStyle =
          viewMode === 'mask' ? 'rgba(255, 88, 102, 0.75)' : '#ffffff'
        ctx.fillStyle =
          viewMode === 'mask' ? 'rgba(255, 88, 102, 0.75)' : '#ffffff'
        ctx.lineWidth = brushRadius * 2
        ctx.lineCap = 'round'
        ctx.lineJoin = 'round'
        ctx.beginPath()
        ctx.moveTo(x0, y0)
        ctx.lineTo(x1, y1)
        ctx.stroke()
        ctx.restore()
      } else {
        // Restore normalized original pixels along the brushed patch
        const r = Math.ceil(brushRadius)
        const minX = Math.max(0, Math.floor(Math.min(x0, x1) - r))
        const maxX = Math.min(width - 1, Math.ceil(Math.max(x0, x1) + r))
        const minY = Math.max(0, Math.floor(Math.min(y0, y1) - r))
        const maxY = Math.min(height - 1, Math.ceil(Math.max(y0, y1) + r))
        const pw = maxX - minX + 1
        const ph = maxY - minY + 1
        if (pw <= 0 || ph <= 0) return

        const patch = ctx.getImageData(minX, minY, pw, ph)
        const data = patch.data
        const r2 = brushRadius * brushRadius
        const dxSeg = x1 - x0
        const dySeg = y1 - y0
        const segLen2 = dxSeg * dxSeg + dySeg * dySeg

        for (let py = 0; py < ph; py++) {
          const iy = minY + py
          for (let px = 0; px < pw; px++) {
            const ix = minX + px
            let t = 0
            if (segLen2 > 0.001) {
              t = Math.max(
                0,
                Math.min(
                  1,
                  ((ix - x0) * dxSeg + (iy - y0) * dySeg) / segLen2,
                ),
              )
            }
            const cx = x0 + t * dxSeg
            const cy = y0 + t * dySeg
            if ((ix - cx) * (ix - cx) + (iy - cy) * (iy - cy) <= r2) {
              const srcI = (iy * width + ix) * 4
              const dstI = (py * pw + px) * 4
              data[dstI] = normalizedRgba[srcI]!
              data[dstI + 1] = normalizedRgba[srcI + 1]!
              data[dstI + 2] = normalizedRgba[srcI + 2]!
              data[dstI + 3] = 255
            }
          }
        }
        ctx.putImageData(patch, minX, minY)
      }
    },
    [brushRadius, height, normalizedRgba, viewMode, width],
  )

  const onPointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (toolMode === 'inspect') {
      if (viewMode === 'split') {
        const pt = clientToImageCoords(e.clientX, e.clientY)
        if (pt) {
          setDraggingSplit(true)
          setSplitRatio(Math.max(0.02, Math.min(0.98, pt.x / width)))
          e.currentTarget.setPointerCapture(e.pointerId)
        }
      }
      return
    }

    const pt = clientToImageCoords(e.clientX, e.clientY)
    if (!pt) return
    e.currentTarget.setPointerCapture(e.pointerId)
    drawingRef.current = true
    draftMaskRef.current = new Uint8Array(manualEditMask)

    if (toolMode === 'erase-brush' || toolMode === 'restore-brush') {
      const val =
        toolMode === 'erase-brush' ? EDIT_MASK_ERASE : EDIT_MASK_RESTORE
      applyBrushStrokeToEditMask(
        draftMaskRef.current,
        width,
        height,
        pt.x,
        pt.y,
        pt.x,
        pt.y,
        brushRadius,
        val,
      )
      paintLiveBrushPreview(pt.x, pt.y, pt.x, pt.y, toolMode === 'erase-brush')
      lastPtRef.current = pt
    } else {
      boxStartRef.current = pt
      setBoxOverlay({ x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y })
    }
  }

  const onPointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const pt = clientToImageCoords(e.clientX, e.clientY)
    if (pt) {
      setHoverPos(pt)
    }

    if (draggingSplit && pt) {
      setSplitRatio(Math.max(0.02, Math.min(0.98, pt.x / width)))
      return
    }

    if (!drawingRef.current || !pt || !draftMaskRef.current) return

    if (toolMode === 'erase-brush' || toolMode === 'restore-brush') {
      const prev = lastPtRef.current ?? pt
      const val =
        toolMode === 'erase-brush' ? EDIT_MASK_ERASE : EDIT_MASK_RESTORE
      applyBrushStrokeToEditMask(
        draftMaskRef.current,
        width,
        height,
        prev.x,
        prev.y,
        pt.x,
        pt.y,
        brushRadius,
        val,
      )
      paintLiveBrushPreview(
        prev.x,
        prev.y,
        pt.x,
        pt.y,
        toolMode === 'erase-brush',
      )
      lastPtRef.current = pt
    } else if (boxStartRef.current) {
      setBoxOverlay({
        x0: boxStartRef.current.x,
        y0: boxStartRef.current.y,
        x1: pt.x,
        y1: pt.y,
      })
    }
  }

  const finishInteraction = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (draggingSplit) {
      setDraggingSplit(false)
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId)
      }
      return
    }

    if (!drawingRef.current || !draftMaskRef.current) return
    drawingRef.current = false
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId)
    }

    if (
      (toolMode === 'erase-box' || toolMode === 'restore-box') &&
      boxStartRef.current
    ) {
      const pt =
        clientToImageCoords(e.clientX, e.clientY) ??
        (boxOverlay
          ? { x: boxOverlay.x1, y: boxOverlay.y1 }
          : boxStartRef.current)
      const val = toolMode === 'erase-box' ? EDIT_MASK_ERASE : EDIT_MASK_RESTORE
      applyBoxToEditMask(
        draftMaskRef.current,
        width,
        height,
        boxStartRef.current.x,
        boxStartRef.current.y,
        pt.x,
        pt.y,
        val,
      )
      setBoxOverlay(null)
      boxStartRef.current = null
    }

    lastPtRef.current = null
    const committed = draftMaskRef.current
    draftMaskRef.current = null
    onCommitEditMask(committed)
  }

  const isBrush = toolMode === 'erase-brush' || toolMode === 'restore-brush'
  const isBox = toolMode === 'erase-box' || toolMode === 'restore-box'
  const isEraseTool = toolMode === 'erase-brush' || toolMode === 'erase-box'

  const canvasStyle =
    zoom === 'fit'
      ? undefined
      : {
          width: `${Math.round(width * (zoom === 1 ? 0.65 : 1))}px`,
          maxWidth: 'none',
          maxHeight: 'none',
        }

  return (
    <div
      className={`paper-canvas-viewport ${zoom !== 'fit' ? 'is-zoomed' : ''}`}
    >
      <div className="paper-canvas-frame">
        <canvas
          ref={canvasRef}
          className={`paper-preview-canvas ${
            isBrush || isBox
              ? 'is-editing'
              : viewMode === 'split'
                ? 'is-split-drag'
                : ''
          }`}
          style={canvasStyle}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={finishInteraction}
          onPointerCancel={finishInteraction}
          onPointerLeave={() => setHoverPos(null)}
        />

        {viewMode === 'split' && (
          <div
            className="paper-split-guide"
            style={{ left: `${splitRatio * 100}%` }}
            aria-hidden="true"
          >
            <span className="paper-split-tag is-left">Original</span>
            <span className="paper-split-knob">⇆</span>
            <span className="paper-split-tag is-right">Cleaned</span>
          </div>
        )}

        {boxOverlay && width > 0 && height > 0 && (
          <div
            className={`paper-box-marquee ${isEraseTool ? 'is-erase' : 'is-restore'}`}
            style={{
              left: `${(Math.min(boxOverlay.x0, boxOverlay.x1) / width) * 100}%`,
              top: `${(Math.min(boxOverlay.y0, boxOverlay.y1) / height) * 100}%`,
              width: `${(Math.abs(boxOverlay.x1 - boxOverlay.x0) / width) * 100}%`,
              height: `${(Math.abs(boxOverlay.y1 - boxOverlay.y0) / height) * 100}%`,
            }}
            aria-hidden="true"
          />
        )}

        {isBrush && hoverPos && width > 0 && height > 0 && (
          <div
            className={`paper-brush-cursor ${isEraseTool ? 'is-erase' : 'is-restore'}`}
            style={{
              left: `${(hoverPos.x / width) * 100}%`,
              top: `${(hoverPos.y / height) * 100}%`,
              width: `${((brushRadius * 2) / width) * 100}%`,
              height: `${((brushRadius * 2) / height) * 100}%`,
            }}
            aria-hidden="true"
          />
        )}
      </div>
    </div>
  )
}
