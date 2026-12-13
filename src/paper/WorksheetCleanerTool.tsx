import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from 'react'
import { downloadBlob } from '../lib/capture'
import type { DeviceProfile } from '../lib/device'
import { releaseCanvas } from '../lib/memory'
import {
  detectPageQuad,
  shouldOfferCropReview,
} from './pageDetect'
import {
  ingestWorksheetFiles,
  nextPageId,
  processWorksheetPage,
  rgbaToCanvas,
  rgbaToJpegBytes,
  rgbaToThumbDataUrl,
  type DecodedPaperPage,
  type PreparedSourcePixels,
} from './pageIngest'
import ScanFlow, {
  type AcceptedScanPage,
  type ScanReviewItem,
} from './ScanFlow'
import {
  applyDocumentFilter,
  type DocumentFilter,
} from './scanFilter'
import {
  buildPdfFromJpegs,
  DEFAULT_PDF_OPTIONS,
  type PdfExportOptions,
  type PdfMarginPreset,
  type PdfOrientation,
  type PdfPageSize,
  type PdfPagesPerSheet,
} from './pdfExport'
import { createSampleWorksheetPages } from './sampleWorksheet'
import WorksheetCanvas, {
  type CanvasToolMode,
  type CanvasZoomMode,
  type PreviewViewMode,
} from './WorksheetCanvas'
import {
  cleanWorksheetRgba,
  DEFAULT_CLEAN_SETTINGS,
  PRESET_SETTINGS,
  type CleanPresetId,
  type CleanSettings,
  type CleanWorksheetResult,
} from './worksheetCleaner'

interface WorksheetPageItem {
  id: string
  fileName: string
  rawCanvas: HTMLCanvasElement
  rotationDeg: 0 | 90 | 180 | 270
  deskewDeg: number
  settings: CleanSettings
  source: PreparedSourcePixels
  result: CleanWorksheetResult
  manualEditMask: Uint8Array
  undoStack: Uint8Array[]
  redoStack: Uint8Array[]
  thumbUrl: string
  documentFilter: DocumentFilter
  /** True when this page was perspective-cropped from a photo. */
  cropped: boolean
}

interface Props {
  profile: DeviceProfile | null
}

const MAX_UNDO = 12

const PRESET_META: Array<{ id: CleanPresetId; label: string; hint: string }> = [
  {
    id: 'auto',
    label: 'Smart Auto',
    hint: 'Removes colored pen, highlighter & grey pencil; keeps black printed text',
  },
  {
    id: 'color-only',
    label: 'Color Ink Only',
    hint: 'Removes blue/red/green pen & highlighter; preserves grey diagrams & shading',
  },
  {
    id: 'heavy',
    label: 'Heavy (+ Black Pen)',
    hint: 'Also strips loose black-pen working steps & scribbles outside printed lines',
  },
  {
    id: 'scan-only',
    label: 'Scan & Whiten',
    hint: 'Flattens shadows & whitens paper without erasing handwriting',
  },
]

function finishClean(
  result: CleanWorksheetResult,
  filter: DocumentFilter,
): CleanWorksheetResult {
  if (filter === 'color') return result
  return {
    ...result,
    cleanedRgba: applyDocumentFilter(
      result.cleanedRgba,
      result.width,
      result.height,
      filter,
    ),
  }
}

function buildPageItem(
  decoded: DecodedPaperPage,
  settings: CleanSettings,
  filter: DocumentFilter = 'color',
): WorksheetPageItem {
  const { source, result } = processWorksheetPage(
    decoded.rawCanvas,
    0,
    0,
    settings,
    null,
  )
  const filtered = finishClean(result, filter)
  const manualEditMask = new Uint8Array(source.width * source.height)
  const thumbUrl = rgbaToThumbDataUrl(
    filtered.cleanedRgba,
    filtered.width,
    filtered.height,
  )
  return {
    id: decoded.id,
    fileName: decoded.fileName,
    rawCanvas: decoded.rawCanvas,
    rotationDeg: 0,
    deskewDeg: 0,
    settings: { ...settings },
    source,
    result: filtered,
    manualEditMask,
    undoStack: [],
    redoStack: [],
    thumbUrl,
    documentFilter: filter,
    cropped: false,
  }
}

/** iOS Safari often ignores `<a download>` for PDF blobs; the share sheet saves it. */
async function sharePdfIfNeeded(
  blob: Blob,
  fileName: string,
  isIOS: boolean,
): Promise<'shared' | 'cancelled' | 'unavailable'> {
  if (!isIOS || typeof navigator.share !== 'function' || typeof navigator.canShare !== 'function') {
    return 'unavailable'
  }
  const file = new File([blob], fileName, { type: 'application/pdf' })
  if (!navigator.canShare({ files: [file] })) return 'unavailable'
  try {
    await navigator.share({ files: [file], title: fileName })
    return 'shared'
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') return 'cancelled'
    return 'unavailable'
  }
}

function sanitizePdfFilename(raw: string): string {
  const cleaned = raw
    .trim()
    .replace(/[\\/:*?"<>|]+/g, '-')
    .replace(/\.pdf$/i, '')
  return `${cleaned || 'clean-worksheet'}.pdf`
}

export default function WorksheetCleanerTool({ profile }: Props) {
  const [pages, setPages] = useState<WorksheetPageItem[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [viewMode, setViewMode] = useState<PreviewViewMode>('split')
  const [toolMode, setToolMode] = useState<CanvasToolMode>('inspect')
  const [brushRadius, setBrushRadius] = useState(28)
  const [zoom, setZoom] = useState<CanvasZoomMode>('fit')
  const [pdfOptions, setPdfOptions] = useState<PdfExportOptions>(
    DEFAULT_PDF_OPTIONS,
  )
  const [pdfFileName, setPdfFileName] = useState('clean-practice-worksheet')
  const [dragging, setDragging] = useState(false)
  const [busyMessage, setBusyMessage] = useState<string | null>(null)
  const [exportingPdf, setExportingPdf] = useState(false)
  const [statusToast, setStatusToast] = useState<string | null>(null)
  const [scanSession, setScanSession] = useState<
    | null
    | { kind: 'camera' }
    | { kind: 'review'; items: ScanReviewItem[]; replaceId?: string }
  >(null)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const pagesRef = useRef<WorksheetPageItem[]>([])
  const pdfTouchedRef = useRef(false)

  useEffect(() => {
    pagesRef.current = pages
  }, [pages])

  // Clean up allocated page canvases on unmount
  useEffect(() => {
    return () => {
      for (const p of pagesRef.current) {
        releaseCanvas(p.rawCanvas)
      }
    }
  }, [])

  useEffect(() => {
    if (!statusToast) return
    const t = window.setTimeout(() => setStatusToast(null), 4400)
    return () => window.clearTimeout(t)
  }, [statusToast])

  const activePage =
    pages.find((p) => p.id === activeId) ?? pages[0] ?? null
  const activeIndex = activePage
    ? pages.findIndex((p) => p.id === activePage.id)
    : -1

  const workingMaxEdge = profile?.isMobile ? 1600 : 2000

  const appendDecodedPages = useCallback(
    (decodedList: DecodedPaperPage[], defaultName?: string) => {
      if (decodedList.length === 0) return
      const seedSettings =
        pagesRef.current[0]?.settings ?? DEFAULT_CLEAN_SETTINGS
      const built = decodedList.map((d) => buildPageItem(d, seedSettings))
      const hadPages = pagesRef.current.length > 0
      setPages((prev) => [...prev, ...built])
      if (!hadPages) {
        setActiveId(built[0]!.id)
        if (defaultName) {
          setPdfFileName(defaultName)
        } else {
          const firstBase = built[0]!.fileName
            .replace(/\.[^.]+$/, '')
            .replace(/[-_]?p\d+$/i, '')
          setPdfFileName(`${firstBase || 'worksheet'}-clean`)
        }
      }
    },
    [],
  )

  const handleFiles = useCallback(
    async (fileList: File[]) => {
      if (fileList.length === 0) return
      setBusyMessage(`Loading ${fileList.length} file${fileList.length === 1 ? '' : 's'}…`)
      try {
        const { pages: decoded, warnings } = await ingestWorksheetFiles(
          fileList,
          workingMaxEdge,
          (done, total, label) => {
            setBusyMessage(`${label} (${done}/${total})`)
          },
        )
        if (decoded.length > 0) {
          const immediate: DecodedPaperPage[] = []
          const review: ScanReviewItem[] = []
          const weakNames: string[] = []
          for (const page of decoded) {
            const ctx = page.rawCanvas.getContext('2d', { willReadFrequently: true })
            if (!ctx) {
              immediate.push(page)
              continue
            }
            try {
              const pixels = ctx.getImageData(
                0,
                0,
                page.rawCanvas.width,
                page.rawCanvas.height,
              )
              const detection = detectPageQuad(
                pixels.data,
                page.rawCanvas.width,
                page.rawCanvas.height,
              )
              if (shouldOfferCropReview(detection)) {
                review.push({
                  canvas: page.rawCanvas,
                  fileName: page.fileName,
                  detection,
                  keepOnCancel: false,
                })
              } else {
                immediate.push(page)
                if (!detection.fillsFrame && detection.confidence < 0.45) {
                  weakNames.push(page.fileName)
                }
              }
            } catch {
              immediate.push(page)
            }
          }
          if (immediate.length > 0) appendDecodedPages(immediate)
          if (review.length > 0) {
            setScanSession({ kind: 'review', items: review })
          }
          const weakNote =
            weakNames.length > 0
              ? ` Couldn't find page edges on ${weakNames[0]} — added the full photo.`
              : ''
          if (review.length > 0 && immediate.length === 0) {
            setStatusToast(
              `Review the detected page edges, then add ${review.length === 1 ? 'the page' : `${review.length} pages`}.`,
            )
          } else if (decoded.length > 0) {
            setStatusToast(
              warnings.length > 0
                ? `Added ${immediate.length} page${immediate.length === 1 ? '' : 's'}. ${warnings[0]}`
                : `Added ${immediate.length || review.length} page${(immediate.length || review.length) === 1 ? '' : 's'}.${weakNote}${review.length > 0 ? ' Adjust the outlined pages next.' : ' Ready to inspect or export PDF.'}`,
            )
          }
        } else if (warnings.length > 0) {
          setStatusToast(warnings[0]!)
        }
      } catch (err) {
        console.error(err)
        setStatusToast(
          err instanceof Error
            ? err.message
            : 'Could not read selected worksheet files.',
        )
      } finally {
        setBusyMessage(null)
      }
    },
    [appendDecodedPages, workingMaxEdge],
  )

  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDragging(false)
    if (e.dataTransfer.files.length > 0) {
      void handleFiles(Array.from(e.dataTransfer.files))
    }
  }

  const onFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : []
    e.target.value = ''
    if (files.length > 0) void handleFiles(files)
  }

  const loadSampleBatch = () => {
    setBusyMessage('Generating 2-page sample student worksheet…')
    window.setTimeout(() => {
      try {
        const samples = createSampleWorksheetPages()
        appendDecodedPages(samples, 'sample-math-practice-clean')
        setViewMode('split')
        setStatusToast(
          'Loaded 2-page sample worksheet — drag the split bar to compare Original vs Cleaned.',
        )
      } finally {
        setBusyMessage(null)
      }
    }, 20)
  }

  /** Re-run cleaning on the active page when settings or geometry change. */
  const updateActivePage = useCallback(
    (
      updater: (page: WorksheetPageItem) => {
        settings?: CleanSettings
        rotationDeg?: 0 | 90 | 180 | 270
        deskewDeg?: number
        manualEditMask?: Uint8Array
        pushUndo?: boolean
        documentFilter?: DocumentFilter
      },
    ) => {
      if (!activePage) return
      const targetId = activePage.id

      setPages((prev) =>
        prev.map((page) => {
          if (page.id !== targetId) return page
          const patch = updater(page)
          const nextSettings = patch.settings ?? page.settings
          const nextRot = patch.rotationDeg ?? page.rotationDeg
          const nextDeskew = patch.deskewDeg ?? page.deskewDeg
          const nextFilter = patch.documentFilter ?? page.documentFilter
          const geometryChanged =
            nextRot !== page.rotationDeg ||
            nextDeskew !== page.deskewDeg ||
            nextSettings.autoTrimBorders !== page.settings.autoTrimBorders

          let nextSource = page.source
          let nextEditMask = patch.manualEditMask ?? page.manualEditMask
          let nextUndo = page.undoStack
          let nextRedo = page.redoStack

          if (patch.pushUndo && patch.manualEditMask) {
            nextUndo = [...page.undoStack.slice(-(MAX_UNDO - 1)), page.manualEditMask]
            nextRedo = []
          }

          let nextResult: CleanWorksheetResult
          if (geometryChanged) {
            const processed = processWorksheetPage(
              page.rawCanvas,
              nextRot,
              nextDeskew,
              nextSettings,
              null,
            )
            nextSource = processed.source
            nextResult = processed.result
            nextEditMask = new Uint8Array(nextSource.width * nextSource.height)
            nextUndo = []
            nextRedo = []
          } else {
            nextResult = cleanWorksheetRgba(
              nextSource.rgba,
              nextSource.width,
              nextSource.height,
              nextSettings,
              nextEditMask,
            )
          }
          nextResult = finishClean(nextResult, nextFilter)

          const thumbUrl = rgbaToThumbDataUrl(
            nextResult.cleanedRgba,
            nextResult.width,
            nextResult.height,
          )

          return {
            ...page,
            rotationDeg: nextRot,
            deskewDeg: nextDeskew,
            settings: nextSettings,
            documentFilter: nextFilter,
            source: nextSource,
            result: nextResult,
            manualEditMask: nextEditMask,
            undoStack: nextUndo,
            redoStack: nextRedo,
            thumbUrl,
          }
        }),
      )
    },
    [activePage],
  )

  const updateSetting = <K extends keyof CleanSettings>(
    key: K,
    value: CleanSettings[K],
  ) => {
    updateActivePage((p) => ({
      settings: { ...p.settings, [key]: value },
    }))
  }

  const applyPreset = (presetId: CleanPresetId) => {
    updateActivePage((p) => ({
      settings: {
        ...PRESET_SETTINGS[presetId],
        autoTrimBorders: p.settings.autoTrimBorders,
      },
    }))
  }

  const applySettingsToAllPages = () => {
    if (!activePage || pages.length <= 1) return
    const targetSettings = { ...activePage.settings }
    const targetFilter = activePage.documentFilter
    setBusyMessage(`Applying settings to all ${pages.length} pages…`)
    window.setTimeout(() => {
      try {
        setPages((prev) =>
          prev.map((page) => {
            if (page.id === activePage.id) return page
            const geometryChanged =
              targetSettings.autoTrimBorders !== page.settings.autoTrimBorders
            const processed = geometryChanged
              ? processWorksheetPage(
                  page.rawCanvas,
                  page.rotationDeg,
                  page.deskewDeg,
                  targetSettings,
                  null,
                )
              : {
                  source: page.source,
                  result: cleanWorksheetRgba(
                    page.source.rgba,
                    page.source.width,
                    page.source.height,
                    targetSettings,
                    page.manualEditMask,
                  ),
                }
            const nextMask = geometryChanged
              ? new Uint8Array(processed.source.width * processed.source.height)
              : page.manualEditMask
            const filtered = finishClean(processed.result, targetFilter)
            return {
              ...page,
              settings: { ...targetSettings },
              documentFilter: targetFilter,
              source: processed.source,
              result: filtered,
              manualEditMask: nextMask,
              undoStack: geometryChanged ? [] : page.undoStack,
              redoStack: geometryChanged ? [] : page.redoStack,
              thumbUrl: rgbaToThumbDataUrl(
                filtered.cleanedRgba,
                filtered.width,
                filtered.height,
              ),
            }
          }),
        )
        setStatusToast(`Applied cleaning settings to all ${pages.length} pages.`)
      } finally {
        setBusyMessage(null)
      }
    }, 16)
  }

  const rotatePage = (pageId: string, delta: 90 | -90) => {
    setPages((prev) =>
      prev.map((page) => {
        if (page.id !== pageId) return page
        const nextRot = (((page.rotationDeg + delta) % 360) + 360) % 360 as
          | 0
          | 90
          | 180
          | 270
        const processed = processWorksheetPage(
          page.rawCanvas,
          nextRot,
          page.deskewDeg,
          page.settings,
          null,
        )
        const filtered = finishClean(processed.result, page.documentFilter)
        return {
          ...page,
          rotationDeg: nextRot,
          source: processed.source,
          result: filtered,
          manualEditMask: new Uint8Array(
            processed.source.width * processed.source.height,
          ),
          undoStack: [],
          redoStack: [],
          thumbUrl: rgbaToThumbDataUrl(
            filtered.cleanedRgba,
            filtered.width,
            filtered.height,
          ),
        }
      }),
    )
  }

  const movePage = (index: number, dir: -1 | 1) => {
    const nextIdx = index + dir
    if (nextIdx < 0 || nextIdx >= pages.length) return
    setPages((prev) => {
      const copy = [...prev]
      const [item] = copy.splice(index, 1)
      copy.splice(nextIdx, 0, item!)
      return copy
    })
  }

  const removePage = (pageId: string) => {
    setPages((prev) => {
      const idx = prev.findIndex((p) => p.id === pageId)
      if (idx === -1) return prev
      releaseCanvas(prev[idx]!.rawCanvas)
      const next = prev.filter((p) => p.id !== pageId)
      if (activeId === pageId) {
        const fallback = next[Math.min(idx, next.length - 1)] ?? null
        setActiveId(fallback?.id ?? null)
      }
      return next
    })
  }

  const resetBatch = () => {
    for (const p of pages) releaseCanvas(p.rawCanvas)
    setPages([])
    setActiveId(null)
    setToolMode('inspect')
    setStatusToast(null)
  }

  const handleCommitEditMask = (nextMask: Uint8Array) => {
    updateActivePage(() => ({
      manualEditMask: nextMask,
      pushUndo: true,
    }))
  }

  const handleUndo = () => {
    if (!activePage || activePage.undoStack.length === 0) return
    const targetId = activePage.id
    setPages((prev) =>
      prev.map((page) => {
        if (page.id !== targetId || page.undoStack.length === 0) return page
        const prevMask = page.undoStack[page.undoStack.length - 1]!
        const nextUndo = page.undoStack.slice(0, -1)
        const nextRedo = [...page.redoStack, page.manualEditMask]
        const nextResult = finishClean(
          cleanWorksheetRgba(
            page.source.rgba,
            page.source.width,
            page.source.height,
            page.settings,
            prevMask,
          ),
          page.documentFilter,
        )
        return {
          ...page,
          manualEditMask: prevMask,
          undoStack: nextUndo,
          redoStack: nextRedo,
          result: nextResult,
          thumbUrl: rgbaToThumbDataUrl(
            nextResult.cleanedRgba,
            nextResult.width,
            nextResult.height,
          ),
        }
      }),
    )
  }

  const handleRedo = () => {
    if (!activePage || activePage.redoStack.length === 0) return
    const targetId = activePage.id
    setPages((prev) =>
      prev.map((page) => {
        if (page.id !== targetId || page.redoStack.length === 0) return page
        const restoredMask = page.redoStack[page.redoStack.length - 1]!
        const nextRedo = page.redoStack.slice(0, -1)
        const nextUndo = [...page.undoStack, page.manualEditMask]
        const nextResult = finishClean(
          cleanWorksheetRgba(
            page.source.rgba,
            page.source.width,
            page.source.height,
            page.settings,
            restoredMask,
          ),
          page.documentFilter,
        )
        return {
          ...page,
          manualEditMask: restoredMask,
          undoStack: nextUndo,
          redoStack: nextRedo,
          result: nextResult,
          thumbUrl: rgbaToThumbDataUrl(
            nextResult.cleanedRgba,
            nextResult.width,
            nextResult.height,
          ),
        }
      }),
    )
  }

  const handleClearManualEdits = () => {
    if (!activePage) return
    const hasEdits = activePage.manualEditMask.some((v) => v !== 0)
    if (!hasEdits) return
    updateActivePage((p) => ({
      manualEditMask: new Uint8Array(p.source.width * p.source.height),
      pushUndo: true,
    }))
    setStatusToast('Cleared manual brush/box edits on this page.')
  }

  const buildPdfBlob = async (): Promise<Blob> => {
    const jpegPages = []
    for (let i = 0; i < pages.length; i++) {
      const p = pages[i]!
      setBusyMessage(`Encoding page ${i + 1} of ${pages.length} to PDF…`)
      const jpegBytes = await rgbaToJpegBytes(
        p.result.cleanedRgba,
        p.result.width,
        p.result.height,
        0.9,
      )
      jpegPages.push({
        jpegBytes,
        width: p.result.width,
        height: p.result.height,
        label: p.fileName,
      })
    }
    const pdfBytes = buildPdfFromJpegs(jpegPages, {
      ...pdfOptions,
      title: pdfFileName.trim() || 'Cleaned Practice Worksheet',
    })
    return new Blob([pdfBytes.buffer as ArrayBuffer], {
      type: 'application/pdf',
    })
  }

  const handleExportPdf = async () => {
    if (pages.length === 0 || exportingPdf) return
    setExportingPdf(true)
    try {
      const blob = await buildPdfBlob()
      const fileName = sanitizePdfFilename(pdfFileName)
      const shared = await sharePdfIfNeeded(blob, fileName, Boolean(profile?.isIOS))
      if (shared === 'cancelled') return
      if (shared === 'unavailable') await downloadBlob(blob, fileName)
      setStatusToast(
        `${shared === 'shared' ? 'Shared' : 'Exported'} ${fileName} (${pages.length} page${pages.length === 1 ? '' : 's'}, ${(blob.size / 1024).toFixed(0)} KB).`,
      )
    } catch (err) {
      console.error(err)
      setStatusToast(
        err instanceof Error ? err.message : 'PDF export failed.',
      )
    } finally {
      setExportingPdf(false)
      setBusyMessage(null)
    }
  }

  const handlePrintPdf = async () => {
    if (pages.length === 0 || exportingPdf) return
    setExportingPdf(true)
    try {
      const blob = await buildPdfBlob()
      const url = URL.createObjectURL(blob)
      const win = window.open(url, '_blank', 'noopener')
      if (!win) {
        // Fallback if popup blocked: trigger download
        await downloadBlob(blob, sanitizePdfFilename(pdfFileName))
        setStatusToast('Popup blocked — downloaded PDF instead for printing.')
      } else {
        setStatusToast('Opened print-ready PDF in a new tab.')
      }
      window.setTimeout(() => URL.revokeObjectURL(url), 60_000)
    } catch (err) {
      console.error(err)
      setStatusToast(
        err instanceof Error ? err.message : 'Could not prepare printable PDF.',
      )
    } finally {
      setExportingPdf(false)
      setBusyMessage(null)
    }
  }

  const handleSaveCurrentPng = async () => {
    if (!activePage) return
    const canvas = rgbaToCanvas(
      activePage.result.cleanedRgba,
      activePage.result.width,
      activePage.result.height,
    )
    try {
      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob((b) => resolve(b), 'image/png'),
      )
      if (!blob) throw new Error('Could not export PNG.')
      const base = activePage.fileName.replace(/\.[^.]+$/, '') || 'worksheet'
      await downloadBlob(blob, `${base}-clean.png`)
      setStatusToast(`Saved ${base}-clean.png.`)
    } finally {
      releaseCanvas(canvas)
    }
  }

  const acceptScannedPage = (payload: AcceptedScanPage) => {
    if (payload.replaceId) {
      setPages((prev) =>
        prev.map((page) => {
          if (page.id !== payload.replaceId) return page
          if (page.rawCanvas !== payload.canvas) releaseCanvas(page.rawCanvas)
          const built = buildPageItem(
            {
              id: page.id,
              fileName: page.fileName,
              rawCanvas: payload.canvas,
              width: payload.canvas.width,
              height: payload.canvas.height,
            },
            page.settings,
            payload.filter,
          )
          return {
            ...built,
            id: page.id,
            cropped: payload.cropped || page.cropped,
          }
        }),
      )
      setStatusToast(payload.cropped ? 'Updated the cropped page.' : 'Updated this page.')
      return
    }

    const hadPages = pagesRef.current.length > 0
    const built = buildPageItem(
      {
        id: nextPageId(),
        fileName: payload.fileName,
        rawCanvas: payload.canvas,
        width: payload.canvas.width,
        height: payload.canvas.height,
      },
      pagesRef.current[0]?.settings ?? DEFAULT_CLEAN_SETTINGS,
      payload.filter,
    )
    built.cropped = payload.cropped
    setPages((prev) => [...prev, built])
    setStatusToast(
      payload.cropped
        ? 'Added the flattened page. Scan another or export the PDF.'
        : 'Added the full photo.',
    )
    if (!hadPages) {
      setActiveId(built.id)
      const base = payload.fileName.replace(/\.[^.]+$/, '')
      setPdfFileName(`${base || 'scan'}-clean`)
    }
    if (payload.cropped && !pdfTouchedRef.current && !hadPages) {
      setPdfOptions((prev) => ({
        ...prev,
        pageSize: payload.suggestedPageSize,
        orientation: 'auto',
        margin: 'none',
      }))
    }
  }

  const openRecrop = () => {
    if (!activePage) return
    const ctx = activePage.rawCanvas.getContext('2d', {
      willReadFrequently: true,
    })
    if (!ctx) return
    const pixels = ctx.getImageData(
      0,
      0,
      activePage.rawCanvas.width,
      activePage.rawCanvas.height,
    )
    const detection = detectPageQuad(
      pixels.data,
      activePage.rawCanvas.width,
      activePage.rawCanvas.height,
    )
    setScanSession({
      kind: 'review',
      replaceId: activePage.id,
      items: [
        {
          canvas: activePage.rawCanvas,
          fileName: activePage.fileName,
          detection,
          keepOnCancel: true,
        },
      ],
    })
  }

  const scanOverlay = scanSession ? (
    <ScanFlow
      profile={profile}
      initialPhase={scanSession.kind}
      queue={scanSession.kind === 'review' ? scanSession.items : []}
      replaceId={scanSession.kind === 'review' ? scanSession.replaceId : undefined}
      pageCount={pages.length}
      onAccept={acceptScannedPage}
      onClose={() => setScanSession(null)}
    />
  ) : null

  const hiddenInputs = (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*,application/pdf,.pdf"
        multiple
        hidden
        onChange={onFileInputChange}
      />
    </>
  )

  // ——— Landing / Empty state ———
  if (pages.length === 0) {
    return (
      <section className="hero paper-hero" aria-label="Worksheet scanner and cleaner">
        {scanOverlay}
        <div className="hero-atmosphere paper-atmosphere" aria-hidden="true" />
        <div className="hero-grain" aria-hidden="true" />
        {hiddenInputs}

        <div className="hero-content paper-hero-content">
          <p className="hero-kicker">
            Study &amp; Paper Tools · On-Device Worksheet Cleaner
          </p>
          <h1 className="brand">Paper Studio</h1>
          <p className="hero-lede">
            Scan a batch of student worksheets or exam papers, automatically
            erase handwritten answers, pencil working steps &amp; grading marks
            while keeping the original printed questions, and export a crisp
            print-ready PDF to practice again.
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
            aria-label="Upload student worksheets or scanned PDF"
          >
            <span className="dropzone-title">
              Drop student papers or scanned worksheets
            </span>
            <span className="dropzone-sub">
              Batch JPG / PNG / WebP photos or scanned PDF · Blue &amp; red pen,
              highlighter, pencil &amp; working steps
            </span>
            <span className="dropzone-cta">Choose worksheet pages</span>
          </div>

          <div className="paper-landing-actions">
            <button
              type="button"
              className="btn ghost"
              onClick={() => setScanSession({ kind: 'camera' })}
            >
              Scan with camera
            </button>
            <button
              type="button"
              className="btn ghost"
              onClick={loadSampleBatch}
            >
              Try 2-page sample worksheet
            </button>
          </div>

          <div className="paper-feature-pills" aria-label="Key capabilities">
            <span>Removes blue, red &amp; green ink + highlighters</span>
            <span>Erases graphite pencil working steps</span>
            <span>Finds page edges &amp; flattens the photo</span>
            <span>Flattens shadows &amp; whitens paper</span>
            <span>Manual brush &amp; box touch-up</span>
            <span>Multi-page A4 / Letter / 2-up PDF</span>
          </div>

          {busyMessage && (
            <p className="paper-busy-inline" role="status">
              {busyMessage}
            </p>
          )}
          {statusToast && (
            <p className="paper-busy-inline" role="status">
              {statusToast}
            </p>
          )}

          <p className="privacy-note">
            100% private in your browser — student papers are processed and
            converted to PDF locally on your device and never uploaded.
          </p>
        </div>
      </section>
    )
  }

  // ——— Batch Workspace ———
  const hasManualEdits = Boolean(
    activePage && activePage.manualEditMask.some((v) => v !== 0),
  )

  return (
    <section
      className="paper-workspace"
      aria-label="Batch worksheet cleaner workspace"
      onDragOver={(e) => e.preventDefault()}
      onDrop={onDrop}
    >
      {scanOverlay}
      {hiddenInputs}

      <header className="paper-topbar">
        <div className="paper-topbar-left">
          <span className="explore-logo">Paper Studio</span>
          <span className="paper-page-pill">
            {pages.length} page{pages.length === 1 ? '' : 's'}
          </span>
          {activePage && (
            <span className="paper-topbar-meta">
              {activePage.fileName} · {activePage.result.width}×
              {activePage.result.height}
              {' · '}
              {Math.round(activePage.result.stats.removedInkRatio * 100)}% ink
              cleaned
            </span>
          )}
        </div>

        <div className="paper-topbar-actions">
          <button
            type="button"
            className="btn ghost paper-sm-btn"
            onClick={() => fileInputRef.current?.click()}
          >
            + Add pages
          </button>
          <button
            type="button"
            className="btn ghost paper-sm-btn"
            onClick={() => setScanSession({ kind: 'camera' })}
          >
            Camera
          </button>
          <button
            type="button"
            className="btn ghost paper-sm-btn"
            onClick={resetBatch}
          >
            New batch
          </button>
          <button
            type="button"
            className="btn ghost paper-sm-btn"
            onClick={() => void handlePrintPdf()}
            disabled={exportingPdf}
          >
            Print
          </button>
          <button
            type="button"
            className="btn primary paper-sm-btn"
            onClick={() => void handleExportPdf()}
            disabled={exportingPdf}
          >
            {exportingPdf
              ? 'Building PDF…'
              : `Export PDF (${pages.length})`}
          </button>
        </div>
      </header>

      {busyMessage && (
        <div className="paper-busy-banner" role="status">
          {busyMessage}
        </div>
      )}

      {statusToast && (
        <div className="status-toast paper-toast" role="status">
          {statusToast}
        </div>
      )}

      <div className="paper-grid">
        {/* Left Rail: Batch Pages */}
        <aside className="paper-rail" aria-label="Scanned worksheet pages">
          <div className="paper-rail-head">
            <span>Batch pages</span>
            <span className="paper-rail-count">{pages.length}</span>
          </div>

          <div className="paper-rail-list">
            {pages.map((pg, idx) => {
              const isActive = activePage?.id === pg.id
              return (
                <div
                  key={pg.id}
                  className={`paper-thumb-card ${isActive ? 'is-active' : ''}`}
                  onClick={() => setActiveId(pg.id)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault()
                      setActiveId(pg.id)
                    }
                  }}
                >
                  <div className="paper-thumb-img-wrap">
                    <img
                      src={pg.thumbUrl}
                      alt={`Cleaned page ${idx + 1}: ${pg.fileName}`}
                    />
                    <span className="paper-thumb-num">#{idx + 1}</span>
                  </div>
                  <div className="paper-thumb-foot">
                    <span className="paper-thumb-name" title={pg.fileName}>
                      {pg.fileName}
                    </span>
                    <div
                      className="paper-thumb-btns"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <button
                        type="button"
                        title="Move page up"
                        aria-label={`Move page ${idx + 1} up`}
                        disabled={idx === 0}
                        onClick={() => movePage(idx, -1)}
                      >
                        ↑
                      </button>
                      <button
                        type="button"
                        title="Move page down"
                        aria-label={`Move page ${idx + 1} down`}
                        disabled={idx === pages.length - 1}
                        onClick={() => movePage(idx, 1)}
                      >
                        ↓
                      </button>
                      <button
                        type="button"
                        title="Rotate 90° clockwise"
                        aria-label={`Rotate page ${idx + 1} clockwise`}
                        onClick={() => rotatePage(pg.id, 90)}
                      >
                        ↻
                      </button>
                      <button
                        type="button"
                        className="is-danger"
                        title="Remove page"
                        aria-label={`Remove page ${idx + 1}`}
                        onClick={() => removePage(pg.id)}
                      >
                        ×
                      </button>
                    </div>
                  </div>
                </div>
              )
            })}
          </div>

          <button
            type="button"
            className="btn ghost paper-add-rail-btn"
            onClick={() => fileInputRef.current?.click()}
          >
            + Add more pages
          </button>
        </aside>

        {/* Center Stage: Preview & Touch-Up Canvas */}
        <main className="paper-stage">
          <div className="paper-stage-toolbar">
            <div className="paper-seg-group" role="group" aria-label="Preview mode">
              {(
                [
                  ['cleaned', 'Cleaned'],
                  ['split', 'Split compare'],
                  ['mask', 'Removed mask'],
                  ['original', 'Original'],
                ] as Array<[PreviewViewMode, string]>
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  className={`btn ghost paper-chip ${viewMode === id ? 'is-active' : ''}`}
                  onClick={() => setViewMode(id)}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="paper-seg-group" role="group" aria-label="Zoom">
              {(
                [
                  ['fit', 'Fit'],
                  [1, '100%'],
                  [1.5, '150%'],
                ] as Array<[CanvasZoomMode, string]>
              ).map(([z, label]) => (
                <button
                  key={String(z)}
                  type="button"
                  className={`btn ghost paper-chip ${zoom === z ? 'is-active' : ''}`}
                  onClick={() => setZoom(z)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="paper-touchup-bar">
            <div className="paper-seg-group" role="group" aria-label="Touch-up tools">
              {(
                [
                  ['inspect', 'Compare'],
                  ['erase-brush', 'Erase brush'],
                  ['erase-box', 'Erase box'],
                  ['restore-brush', 'Restore brush'],
                  ['restore-box', 'Restore box'],
                ] as Array<[CanvasToolMode, string]>
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  className={`btn ghost paper-chip ${
                    toolMode === id
                      ? id.startsWith('erase')
                        ? 'is-active is-erase-chip'
                        : 'is-active'
                      : ''
                  }`}
                  onClick={() => {
                    setToolMode(id)
                    if (id !== 'inspect' && viewMode === 'original') {
                      setViewMode('cleaned')
                    }
                  }}
                >
                  {label}
                </button>
              ))}
            </div>

            {(toolMode === 'erase-brush' || toolMode === 'restore-brush') && (
              <label className="paper-inline-slider">
                <span>Size</span>
                <input
                  type="range"
                  min={8}
                  max={84}
                  step={2}
                  value={brushRadius}
                  onChange={(e) => setBrushRadius(Number(e.target.value))}
                />
                <span>{brushRadius}px</span>
              </label>
            )}

            <div className="paper-seg-group">
              <button
                type="button"
                className="btn ghost paper-chip"
                disabled={!activePage || activePage.undoStack.length === 0}
                onClick={handleUndo}
              >
                Undo
              </button>
              <button
                type="button"
                className="btn ghost paper-chip"
                disabled={!activePage || activePage.redoStack.length === 0}
                onClick={handleRedo}
              >
                Redo
              </button>
              {hasManualEdits && (
                <button
                  type="button"
                  className="btn ghost paper-chip"
                  onClick={handleClearManualEdits}
                >
                  Clear edits
                </button>
              )}
              {activePage && (
                <button
                  type="button"
                  className="btn ghost paper-chip"
                  onClick={() => rotatePage(activePage.id, 90)}
                  title="Rotate current page 90° clockwise"
                >
                  Rotate ↻
                </button>
              )}
            </div>
          </div>

          {activePage && (
            <WorksheetCanvas
              width={activePage.result.width}
              height={activePage.result.height}
              originalRgba={activePage.source.rgba}
              normalizedRgba={activePage.result.normalizedRgba}
              cleanedRgba={activePage.result.cleanedRgba}
              maskOverlayRgba={activePage.result.maskOverlayRgba}
              manualEditMask={activePage.manualEditMask}
              viewMode={viewMode}
              toolMode={toolMode}
              brushRadius={brushRadius}
              zoom={zoom}
              onCommitEditMask={handleCommitEditMask}
            />
          )}

          <p className="paper-stage-hint">
            {toolMode === 'inspect'
              ? viewMode === 'split'
                ? 'Drag across the page to slide the Original / Cleaned divider. Switch to Erase box to quickly wipe leftover black-pen working steps.'
                : 'Tip: Use Split compare or Removed mask to verify no printed question was erased, or use Restore brush/box on colored diagrams.'
              : toolMode === 'erase-box'
                ? 'Drag a rectangle over any remaining handwritten working steps to wipe them to clean paper.'
                : toolMode === 'restore-box'
                  ? 'Drag a rectangle over any printed diagram or colored header to restore it.'
                  : toolMode === 'erase-brush'
                    ? 'Paint directly over leftover handwriting or smudges to erase them.'
                    : 'Paint over any erased area to restore the original paper pixels.'}
          </p>
        </main>

        {/* Right Panel: Cleaning Settings & PDF Export */}
        {activePage && (
          <aside className="paper-controls" aria-label="Cleaning and PDF controls">
            <div className="paper-card">
              <div className="paper-card-head">
                <span className="studio-label">Cleaning preset</span>
                <span className="paper-card-sub">
                  Page {activeIndex + 1}/{pages.length}
                </span>
              </div>
              <div className="paper-preset-grid">
                {PRESET_META.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    className={`btn ghost paper-preset-btn ${
                      activePage.settings.preset === p.id ? 'is-active' : ''
                    }`}
                    title={p.hint}
                    onClick={() => applyPreset(p.id)}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="paper-card">
              <span className="studio-label">Handwriting removal</span>

              <div className="paper-ink-pills" role="group" aria-label="Ink colors to remove">
                <button
                  type="button"
                  className={`btn ghost paper-chip ${
                    activePage.settings.removeBlueInk ? 'is-active' : ''
                  }`}
                  onClick={() =>
                    updateSetting(
                      'removeBlueInk',
                      !activePage.settings.removeBlueInk,
                    )
                  }
                >
                  Blue pen
                </button>
                <button
                  type="button"
                  className={`btn ghost paper-chip ${
                    activePage.settings.removeRedInk ? 'is-active' : ''
                  }`}
                  onClick={() =>
                    updateSetting(
                      'removeRedInk',
                      !activePage.settings.removeRedInk,
                    )
                  }
                >
                  Red / Grading
                </button>
                <button
                  type="button"
                  className={`btn ghost paper-chip ${
                    activePage.settings.removeOtherColor ? 'is-active' : ''
                  }`}
                  onClick={() =>
                    updateSetting(
                      'removeOtherColor',
                      !activePage.settings.removeOtherColor,
                    )
                  }
                >
                  Green / Highlighter
                </button>
              </div>

              {(activePage.settings.removeBlueInk ||
                activePage.settings.removeRedInk ||
                activePage.settings.removeOtherColor) && (
                <label className="studio-slider">
                  <span>Color sens.</span>
                  <input
                    type="range"
                    min={10}
                    max={100}
                    step={2}
                    value={activePage.settings.colorSensitivity}
                    onChange={(e) =>
                      updateSetting('colorSensitivity', Number(e.target.value))
                    }
                  />
                  <span className="studio-val">
                    {activePage.settings.colorSensitivity}%
                  </span>
                </label>
              )}

              <label className="studio-toggle">
                <input
                  type="checkbox"
                  checked={activePage.settings.removePencil}
                  onChange={(e) =>
                    updateSetting('removePencil', e.target.checked)
                  }
                />
                <span>Remove grey pencil working steps</span>
              </label>

              {activePage.settings.removePencil && (
                <label className="studio-slider">
                  <span>Pencil cut</span>
                  <input
                    type="range"
                    min={10}
                    max={95}
                    step={2}
                    value={activePage.settings.pencilStrength}
                    onChange={(e) =>
                      updateSetting('pencilStrength', Number(e.target.value))
                    }
                  />
                  <span className="studio-val">
                    {activePage.settings.pencilStrength}%
                  </span>
                </label>
              )}

              <label className="studio-toggle">
                <input
                  type="checkbox"
                  checked={activePage.settings.removeBlackHandwriting}
                  onChange={(e) =>
                    updateSetting('removeBlackHandwriting', e.target.checked)
                  }
                />
                <span>Remove loose black-pen steps (auto)</span>
              </label>

              {activePage.settings.removeBlackHandwriting && (
                <label className="studio-slider">
                  <span>Black pen</span>
                  <input
                    type="range"
                    min={15}
                    max={95}
                    step={2}
                    value={activePage.settings.blackHandwritingStrength}
                    onChange={(e) =>
                      updateSetting(
                        'blackHandwritingStrength',
                        Number(e.target.value),
                      )
                    }
                  />
                  <span className="studio-val">
                    {activePage.settings.blackHandwritingStrength}%
                  </span>
                </label>
              )}
            </div>

            <div className="paper-card">
              <span className="studio-label">Page cleanup &amp; alignment</span>

              <label className="studio-toggle">
                <input
                  type="checkbox"
                  checked={activePage.settings.whitenPaper}
                  onChange={(e) =>
                    updateSetting('whitenPaper', e.target.checked)
                  }
                />
                <span>Flatten shadows &amp; whiten paper</span>
              </label>

              {activePage.settings.whitenPaper && (
                <label className="studio-slider">
                  <span>Whiten</span>
                  <input
                    type="range"
                    min={20}
                    max={100}
                    step={2}
                    value={activePage.settings.paperStrength}
                    onChange={(e) =>
                      updateSetting('paperStrength', Number(e.target.value))
                    }
                  />
                  <span className="studio-val">
                    {activePage.settings.paperStrength}%
                  </span>
                </label>
              )}

              <label className="studio-toggle">
                <input
                  type="checkbox"
                  checked={activePage.settings.enhancePrint}
                  onChange={(e) =>
                    updateSetting('enhancePrint', e.target.checked)
                  }
                />
                <span>Crisp high-contrast print text</span>
              </label>

              <label className="studio-toggle">
                <input
                  type="checkbox"
                  checked={activePage.settings.autoTrimBorders}
                  onChange={(e) =>
                    updateSetting('autoTrimBorders', e.target.checked)
                  }
                />
                <span>Auto-trim dark desk edges</span>
              </label>

              <span className="paper-sub-label">Document look</span>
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
                    className={`btn ghost paper-chip ${
                      activePage.documentFilter === id ? 'is-active' : ''
                    }`}
                    onClick={() =>
                      updateActivePage(() => ({ documentFilter: id }))
                    }
                  >
                    {label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                className="btn ghost paper-full-btn"
                onClick={openRecrop}
              >
                Adjust page edges
              </button>

              <label className="studio-slider">
                <span>Deskew</span>
                <input
                  type="range"
                  min={-8}
                  max={8}
                  step={0.5}
                  value={activePage.deskewDeg}
                  onChange={(e) =>
                    updateActivePage(() => ({
                      deskewDeg: Number(e.target.value),
                    }))
                  }
                />
                <span className="studio-val">
                  {activePage.deskewDeg > 0
                    ? `+${activePage.deskewDeg}°`
                    : `${activePage.deskewDeg}°`}
                </span>
              </label>

              {pages.length > 1 && (
                <button
                  type="button"
                  className="btn ghost paper-full-btn"
                  onClick={applySettingsToAllPages}
                >
                  Apply settings to all {pages.length} pages
                </button>
              )}
            </div>

            <div className="paper-card paper-export-card">
              <span className="studio-label">Print-ready PDF export</span>

              <label className="paper-text-field">
                <span>File name</span>
                <input
                  type="text"
                  value={pdfFileName}
                  onChange={(e) => setPdfFileName(e.target.value)}
                  placeholder="clean-practice-worksheet"
                />
              </label>

              <div className="studio-row">
                <span className="paper-sub-label">Paper size</span>
                <div className="studio-pills">
                  {(
                    [
                      ['a4', 'A4'],
                      ['letter', 'Letter'],
                      ['fit', 'Fit image'],
                    ] as Array<[PdfPageSize, string]>
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      className={`btn ghost studio-pill ${
                        pdfOptions.pageSize === id ? 'is-active' : ''
                      }`}
                      onClick={() => {
                        pdfTouchedRef.current = true
                        setPdfOptions((prev) => ({ ...prev, pageSize: id }))
                      }}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="studio-row">
                <span className="paper-sub-label">Orientation &amp; layout</span>
                <div className="studio-pills">
                  {(
                    [
                      ['auto', 'Auto'],
                      ['portrait', 'Portrait'],
                      ['landscape', 'Landscape'],
                    ] as Array<[PdfOrientation, string]>
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      className={`btn ghost studio-pill ${
                        pdfOptions.orientation === id ? 'is-active' : ''
                      }`}
                      onClick={() => {
                        pdfTouchedRef.current = true
                        setPdfOptions((prev) => ({ ...prev, orientation: id }))
                      }}
                    >
                      {label}
                    </button>
                  ))}
                  {([1, 2] as PdfPagesPerSheet[]).map((n) => (
                    <button
                      key={n}
                      type="button"
                      className={`btn ghost studio-pill ${
                        pdfOptions.pagesPerSheet === n ? 'is-active' : ''
                      }`}
                      onClick={() => {
                        pdfTouchedRef.current = true
                        setPdfOptions((prev) => ({ ...prev, pagesPerSheet: n }))
                      }}
                    >
                      {n === 1 ? '1 / sheet' : '2-up'}
                    </button>
                  ))}
                </div>
              </div>

              <div className="studio-row">
                <span className="paper-sub-label">Margins</span>
                <div className="studio-pills">
                  {(
                    [
                      ['none', 'None'],
                      ['narrow', 'Narrow'],
                      ['standard', 'Standard'],
                    ] as Array<[PdfMarginPreset, string]>
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      className={`btn ghost studio-pill ${
                        pdfOptions.margin === id ? 'is-active' : ''
                      }`}
                      onClick={() => {
                        pdfTouchedRef.current = true
                        setPdfOptions((prev) => ({ ...prev, margin: id }))
                      }}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="paper-export-actions">
                <button
                  type="button"
                  className="btn primary paper-full-btn"
                  onClick={() => void handleExportPdf()}
                  disabled={exportingPdf}
                >
                  {exportingPdf
                    ? 'Building PDF…'
                    : `Download Clean PDF (${pages.length} page${pages.length === 1 ? '' : 's'})`}
                </button>
                <div className="paper-export-subrow">
                  <button
                    type="button"
                    className="btn ghost paper-sm-btn"
                    onClick={() => void handlePrintPdf()}
                    disabled={exportingPdf}
                  >
                    Open for print
                  </button>
                  <button
                    type="button"
                    className="btn ghost paper-sm-btn"
                    onClick={() => void handleSaveCurrentPng()}
                  >
                    Save page PNG
                  </button>
                </div>
              </div>
            </div>
          </aside>
        )}
      </div>
    </section>
  )
}
