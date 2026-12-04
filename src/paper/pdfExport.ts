export type PdfPageSize = 'a4' | 'letter' | 'fit'
export type PdfOrientation = 'auto' | 'portrait' | 'landscape'
export type PdfMarginPreset = 'none' | 'narrow' | 'standard'
export type PdfPagesPerSheet = 1 | 2

export interface PdfImagePage {
  /** Raw JPEG bytes (must start with 0xFF 0xD8 and end with 0xFF 0xD9). */
  jpegBytes: Uint8Array
  width: number
  height: number
  label?: string
}

export interface PdfExportOptions {
  title?: string
  pageSize: PdfPageSize
  orientation: PdfOrientation
  margin: PdfMarginPreset
  pagesPerSheet: PdfPagesPerSheet
}

export const DEFAULT_PDF_OPTIONS: PdfExportOptions = {
  title: 'Cleaned Practice Worksheet',
  pageSize: 'a4',
  orientation: 'auto',
  margin: 'narrow',
  pagesPerSheet: 1,
}

const A4_PT = { w: 595.28, h: 841.89 }
const LETTER_PT = { w: 612, h: 792 }

function marginPoints(preset: PdfMarginPreset): number {
  switch (preset) {
    case 'none':
      return 0
    case 'narrow':
      return 18 // ~6.35 mm
    case 'standard':
      return 36 // ~12.7 mm
  }
}

export function computeSheetDimensionsPt(
  pageSize: PdfPageSize,
  orientation: PdfOrientation,
  sampleWidth: number,
  sampleHeight: number,
  pagesPerSheet: PdfPagesPerSheet,
): { widthPt: number; heightPt: number } {
  if (pageSize === 'fit') {
    const scale = 72 / 150
    const singleW = Math.max(144, Math.min(1440, sampleWidth * scale))
    const singleH = Math.max(144, Math.min(1440, sampleHeight * scale))
    if (pagesPerSheet === 2) {
      return { widthPt: singleW * 2 + 18, heightPt: singleH }
    }
    return { widthPt: singleW, heightPt: singleH }
  }

  const base = pageSize === 'letter' ? LETTER_PT : A4_PT
  let landscape: boolean
  if (orientation === 'landscape') {
    landscape = true
  } else if (orientation === 'portrait') {
    landscape = false
  } else if (pagesPerSheet === 2) {
    // 2-up works best in landscape for portrait worksheets, portrait for landscape ones
    landscape = sampleHeight >= sampleWidth
  } else {
    landscape = sampleWidth > sampleHeight
  }

  return landscape
    ? { widthPt: base.h, heightPt: base.w }
    : { widthPt: base.w, heightPt: base.h }
}

function fitRectInSlot(
  imgW: number,
  imgH: number,
  slotX: number,
  slotY: number,
  slotW: number,
  slotH: number,
): { x: number; y: number; w: number; h: number } {
  const safeImgW = Math.max(1, imgW)
  const safeImgH = Math.max(1, imgH)
  const scale = Math.min(slotW / safeImgW, slotH / safeImgH)
  const w = safeImgW * scale
  const h = safeImgH * scale
  const x = slotX + (slotW - w) * 0.5
  const y = slotY + (slotH - h) * 0.5
  return { x, y, w, h }
}

function escapePdfString(value: string): string {
  // Keep ASCII-safe PDF literal string with escaped parens & backslashes
  let out = ''
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i)
    if (code === 0x28 || code === 0x29 || code === 0x5c) {
      out += '\\' + value[i]
    } else if (code >= 0x20 && code <= 0x7e) {
      out += value[i]
    } else {
      out += ' '
    }
  }
  return out.trim() || 'Worksheet'
}

function formatPdfDate(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0')
  return (
    `D:${date.getUTCFullYear()}` +
    `${pad(date.getUTCMonth() + 1)}` +
    `${pad(date.getUTCDate())}` +
    `${pad(date.getUTCHours())}` +
    `${pad(date.getUTCMinutes())}` +
    `${pad(date.getUTCSeconds())}Z`
  )
}

function fmt(n: number): string {
  return Number(n.toFixed(3)).toString()
}

function encodeAscii(str: string): Uint8Array {
  const bytes = new Uint8Array(str.length)
  for (let i = 0; i < str.length; i++) {
    bytes[i] = str.charCodeAt(i) & 0xff
  }
  return bytes
}

function concatUint8Arrays(chunks: Uint8Array[]): Uint8Array {
  let total = 0
  for (const c of chunks) total += c.byteLength
  const out = new Uint8Array(total)
  let offset = 0
  for (const c of chunks) {
    out.set(c, offset)
    offset += c.byteLength
  }
  return out
}

/**
 * Build a standards-compliant multi-page PDF 1.4 binary document embedding
 * JPEG-compressed cleaned worksheet pages with zero external dependencies.
 */
export function buildPdfFromJpegs(
  pages: readonly PdfImagePage[],
  options: PdfExportOptions = DEFAULT_PDF_OPTIONS,
  now: Date = new Date(),
): Uint8Array {
  if (pages.length === 0) {
    throw new Error('Cannot export PDF with zero pages.')
  }

  for (let i = 0; i < pages.length; i++) {
    const p = pages[i]!
    if (
      p.jpegBytes.byteLength < 4 ||
      p.jpegBytes[0] !== 0xff ||
      p.jpegBytes[1] !== 0xd8
    ) {
      throw new Error(`Page ${i + 1} does not contain valid JPEG data.`)
    }
    if (p.width <= 0 || p.height <= 0) {
      throw new Error(`Page ${i + 1} has invalid dimensions.`)
    }
  }

  const perSheet = options.pagesPerSheet === 2 ? 2 : 1
  const sheets: PdfImagePage[][] = []
  for (let i = 0; i < pages.length; i += perSheet) {
    sheets.push(pages.slice(i, i + perSheet))
  }

  // Object allocation plan:
  // 1: Catalog
  // 2: Pages
  // 3: Info
  // For each sheet s:
  //   - 1 or 2 Image XObject(s)
  //   - 1 Content stream
  //   - 1 Page dict
  const objects: Array<{ id: number; body: Uint8Array }> = []
  let nextId = 4
  const pageObjectIds: number[] = []

  const marginPt = marginPoints(options.margin)
  const gapPt = 16

  for (const sheetPages of sheets) {
    const first = sheetPages[0]!
    const { widthPt, heightPt } = computeSheetDimensionsPt(
      options.pageSize,
      options.orientation,
      first.width,
      first.height,
      perSheet,
    )

    const innerW = Math.max(36, widthPt - marginPt * 2)
    const innerH = Math.max(36, heightPt - marginPt * 2)

    const xObjectEntries: string[] = []
    const drawCommands: string[] = []

    const sideBySide = widthPt >= heightPt

    sheetPages.forEach((pg, slotIdx) => {
      const imgObjId = nextId++
      const imName = `/Im${slotIdx}`
      xObjectEntries.push(`${imName} ${imgObjId} 0 R`)

      const imgHeader = encodeAscii(
        `<< /Type /XObject /Subtype /Image /Width ${Math.round(pg.width)} /Height ${Math.round(pg.height)} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${pg.jpegBytes.byteLength} >>\nstream\n`,
      )
      const imgFooter = encodeAscii('\nendstream')
      objects.push({
        id: imgObjId,
        body: concatUint8Arrays([imgHeader, pg.jpegBytes, imgFooter]),
      })

      let slotX = marginPt
      let slotY = marginPt
      let slotW = innerW
      let slotH = innerH

      if (perSheet === 2) {
        if (sideBySide) {
          slotW = (innerW - gapPt) * 0.5
          slotX = marginPt + slotIdx * (slotW + gapPt)
        } else {
          slotH = (innerH - gapPt) * 0.5
          // Top slot first (higher Y in PDF coordinates), bottom slot second
          slotY =
            slotIdx === 0 ? marginPt + slotH + gapPt : marginPt
        }
      }

      const fitted = fitRectInSlot(
        pg.width,
        pg.height,
        slotX,
        slotY,
        slotW,
        slotH,
      )
      drawCommands.push(
        `q ${fmt(fitted.w)} 0 0 ${fmt(fitted.h)} ${fmt(fitted.x)} ${fmt(fitted.y)} cm ${imName} Do Q`,
      )
    })

    const contentStreamBytes = encodeAscii(drawCommands.join('\n'))
    const contentObjId = nextId++
    objects.push({
      id: contentObjId,
      body: concatUint8Arrays([
        encodeAscii(`<< /Length ${contentStreamBytes.byteLength} >>\nstream\n`),
        contentStreamBytes,
        encodeAscii('\nendstream'),
      ]),
    })

    const pageObjId = nextId++
    pageObjectIds.push(pageObjId)
    objects.push({
      id: pageObjId,
      body: encodeAscii(
        `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${fmt(widthPt)} ${fmt(heightPt)}] /Resources << /XObject << ${xObjectEntries.join(' ')} >> >> /Contents ${contentObjId} 0 R >>`,
      ),
    })
  }

  const catalogObj = {
    id: 1,
    body: encodeAscii('<< /Type /Catalog /Pages 2 0 R >>'),
  }
  const pagesObj = {
    id: 2,
    body: encodeAscii(
      `<< /Type /Pages /Kids [${pageObjectIds.map((id) => `${id} 0 R`).join(' ')}] /Count ${pageObjectIds.length} >>`,
    ),
  }
  const infoObj = {
    id: 3,
    body: encodeAscii(
      `<< /Title (${escapePdfString(options.title || 'Cleaned Practice Worksheet')}) /Producer (Photo3D Paper Tools) /CreationDate (${formatPdfDate(now)}) >>`,
    ),
  }

  const allObjects = [catalogObj, pagesObj, infoObj, ...objects].sort(
    (a, b) => a.id - b.id,
  )

  const parts: Uint8Array[] = []
  let byteOffset = 0
  const push = (chunk: Uint8Array) => {
    parts.push(chunk)
    byteOffset += chunk.byteLength
  }

  // Binary PDF 1.4 header
  push(new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x2d, 0x31, 0x2e, 0x34, 0x0a]))
  push(new Uint8Array([0x25, 0xe2, 0xe3, 0xcf, 0xd3, 0x0a]))

  const offsets = new Array<number>(allObjects.length + 1).fill(0)

  for (const obj of allObjects) {
    offsets[obj.id] = byteOffset
    push(encodeAscii(`${obj.id} 0 obj\n`))
    push(obj.body)
    push(encodeAscii('\nendobj\n'))
  }

  const xrefOffset = byteOffset
  const xrefLines: string[] = [
    'xref\n',
    `0 ${allObjects.length + 1}\n`,
    '0000000000 65535 f \r\n',
  ]
  for (let id = 1; id <= allObjects.length; id++) {
    xrefLines.push(`${String(offsets[id]).padStart(10, '0')} 00000 n \r\n`)
  }
  push(encodeAscii(xrefLines.join('')))

  push(
    encodeAscii(
      `trailer\n<< /Size ${allObjects.length + 1} /Root 1 0 R /Info 3 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`,
    ),
  )

  return concatUint8Arrays(parts)
}

/**
 * Extract embedded JPEG (`/DCTDecode`) images from a scanned PDF file.
 * Walks JPEG markers cleanly so embedded thumbnails or trailing streams are
 * handled safely without pulling in a multi-megabyte PDF parser.
 */
export function extractJpegsFromPdf(
  pdfBytes: Uint8Array,
  minByteLength = 2048,
): Uint8Array[] {
  const results: Uint8Array[] = []
  const len = pdfBytes.byteLength
  let i = 0

  while (i + 3 < len) {
    // JPEG SOI (FF D8) followed by a valid marker prefix (FF C0..FE)
    if (
      pdfBytes[i] === 0xff &&
      pdfBytes[i + 1] === 0xd8 &&
      pdfBytes[i + 2] === 0xff &&
      pdfBytes[i + 3]! >= 0xc0
    ) {
      const end = findJpegEndOffset(pdfBytes, i)
      if (end > i) {
        const sliceLen = end - i
        if (sliceLen >= minByteLength) {
          results.push(pdfBytes.slice(i, end))
        }
        i = end
        continue
      }
    }
    i++
  }

  return results
}

function findJpegEndOffset(buf: Uint8Array, start: number): number {
  const len = buf.byteLength
  let pos = start + 2

  while (pos + 1 < len) {
    if (buf[pos] !== 0xff) {
      pos++
      continue
    }
    while (pos < len && buf[pos] === 0xff) pos++
    if (pos >= len) return -1
    const marker = buf[pos]!
    pos++

    if (marker === 0xd9) {
      // EOI
      return pos
    }
    if (marker === 0x00 || (marker >= 0xd0 && marker <= 0xd8) || marker === 0x01) {
      continue
    }
    if (marker === 0xda) {
      // SOS: skip header then scan entropy-coded data for unstuffed EOI (FF D9)
      if (pos + 2 > len) return -1
      const segLen = (buf[pos]! << 8) | buf[pos + 1]!
      pos += segLen
      while (pos + 1 < len) {
        if (buf[pos] === 0xff) {
          const next = buf[pos + 1]!
          if (next === 0x00 || (next >= 0xd0 && next <= 0xd7)) {
            pos += 2
            continue
          }
          if (next === 0xd9) {
            return pos + 2
          }
          if (next === 0xff) {
            pos++
            continue
          }
          // Another marker (e.g. progressive JPEG second SOS or DQT/DHT)
          break
        }
        pos++
      }
      continue
    }

    if (pos + 2 > len) return -1
    const segLen = (buf[pos]! << 8) | buf[pos + 1]!
    if (segLen < 2 || pos + segLen > len) return -1
    pos += segLen
  }

  return -1
}
