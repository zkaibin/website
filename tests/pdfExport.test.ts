import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  buildPdfFromJpegs,
  computeSheetDimensionsPt,
  DEFAULT_PDF_OPTIONS,
  extractJpegsFromPdf,
  type PdfImagePage,
} from '../src/paper/pdfExport.ts'

/** Minimal syntactically valid JPEG stream (SOI + APP0 + SOS payload + EOI). */
function makeSyntheticJpeg(payloadSize = 2400, seed = 0x41): Uint8Array {
  const header = [
    0xff, 0xd8, // SOI
    0xff, 0xe0, 0x00, 0x10, // APP0 length 16
    0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00,
    0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
    0xff, 0xda, 0x00, 0x08, // SOS length 8
    0x01, 0x01, 0x00, 0x00, 0x3f, 0x00,
  ]
  const out = new Uint8Array(header.length + payloadSize + 2)
  out.set(header, 0)
  for (let i = 0; i < payloadSize; i++) {
    // Avoid accidental 0xFF marker bytes inside entropy payload
    out[header.length + i] = ((seed + i) % 0xfe) + 1
  }
  out[out.length - 2] = 0xff
  out[out.length - 1] = 0xd9 // EOI
  return out
}

function bytesToLatin1(bytes: Uint8Array): string {
  let s = ''
  for (let i = 0; i < bytes.byteLength; i++) {
    s += String.fromCharCode(bytes[i]!)
  }
  return s
}

describe('pdfExport', () => {
  it('generates a structurally valid multi-page PDF 1.4 with exact xref byte offsets', () => {
    const pages: PdfImagePage[] = [
      { jpegBytes: makeSyntheticJpeg(2500, 11), width: 1240, height: 1754 },
      { jpegBytes: makeSyntheticJpeg(2600, 29), width: 1240, height: 1754 },
    ]
    const pdf = buildPdfFromJpegs(
      pages,
      {
        title: 'Algebra Practice (Clean)',
        pageSize: 'a4',
        orientation: 'auto',
        margin: 'narrow',
        pagesPerSheet: 1,
      },
      new Date('2026-12-04T08:30:00Z'),
    )

    const text = bytesToLatin1(pdf)
    assert.ok(text.startsWith('%PDF-1.4\n'), 'PDF must start with %PDF-1.4 header')
    assert.ok(text.includes('/Type /Catalog /Pages 2 0 R'))
    assert.ok(text.includes('/Count 2'))
    assert.ok(text.includes('/Title (Algebra Practice \\(Clean\\))'))
    assert.ok(text.includes('/CreationDate (D:20261204083000Z)'))
    assert.ok(text.includes('/Filter /DCTDecode'))
    assert.ok(text.endsWith('%%EOF\n'))

    // Verify startxref points directly to "xref\n"
    const startXrefMatch = text.match(/startxref\n(\d+)\n%%EOF/)
    assert.ok(startXrefMatch, 'startxref offset missing')
    const xrefPos = Number(startXrefMatch[1])
    assert.equal(text.slice(xrefPos, xrefPos + 5), 'xref\n')

    // Verify every object entry in the xref table points to "<id> 0 obj\n"
    const xrefBody = text.slice(xrefPos, text.indexOf('trailer\n', xrefPos))
    const entries = xrefBody
      .split('\r\n')
      .filter((line) => /^\d{10} \d{5} n $/.test(line))
    assert.equal(entries.length, 9, '3 root objs + 2 pages * 3 objs = 9 objects')

    entries.forEach((entry, idx) => {
      const objId = idx + 1
      const off = Number(entry.slice(0, 10))
      assert.equal(
        text.slice(off, off + `${objId} 0 obj\n`.length),
        `${objId} 0 obj\n`,
        `xref offset for object ${objId} must match exact byte position`,
      )
    })
  })

  it('packs 2 worksheets per sheet in 2-up layout', () => {
    const pages: PdfImagePage[] = [
      { jpegBytes: makeSyntheticJpeg(2200, 1), width: 1000, height: 1400 },
      { jpegBytes: makeSyntheticJpeg(2200, 2), width: 1000, height: 1400 },
      { jpegBytes: makeSyntheticJpeg(2200, 3), width: 1000, height: 1400 },
    ]
    const pdf = buildPdfFromJpegs(pages, {
      ...DEFAULT_PDF_OPTIONS,
      pageSize: 'a4',
      orientation: 'auto',
      pagesPerSheet: 2,
    })

    const text = bytesToLatin1(pdf)
    // 3 pages at 2-up -> 2 physical PDF sheets
    assert.ok(text.includes('/Count 2'))
    // Sheet 1 draws both /Im0 and /Im1
    assert.ok(text.includes('/Im0 Do Q'))
    assert.ok(text.includes('/Im1 Do Q'))
    // Auto orientation for portrait pages in 2-up chooses landscape A4 (841.89 x 595.28)
    assert.ok(text.includes('/MediaBox [0 0 841.89 595.28]'))
  })

  it('computes A4, Letter, and Fit sheet dimensions accurately', () => {
    const a4Portrait = computeSheetDimensionsPt('a4', 'auto', 1000, 1400, 1)
    assert.equal(a4Portrait.widthPt, 595.28)
    assert.equal(a4Portrait.heightPt, 841.89)

    const letterLandscape = computeSheetDimensionsPt('letter', 'auto', 1600, 1100, 1)
    assert.equal(letterLandscape.widthPt, 792)
    assert.equal(letterLandscape.heightPt, 612)

    const fit = computeSheetDimensionsPt('fit', 'auto', 1500, 1000, 1)
    assert.equal(fit.widthPt, 720)
    assert.equal(fit.heightPt, 480)
  })

  it('round-trips embedded JPEG pages back out of a PDF with extractJpegsFromPdf', () => {
    const p1 = makeSyntheticJpeg(2300, 17)
    const p2 = makeSyntheticJpeg(2450, 53)
    const pdf = buildPdfFromJpegs(
      [
        { jpegBytes: p1, width: 1200, height: 1600 },
        { jpegBytes: p2, width: 1200, height: 1600 },
      ],
      DEFAULT_PDF_OPTIONS,
    )

    const extracted = extractJpegsFromPdf(pdf)
    assert.equal(extracted.length, 2)
    assert.deepEqual(extracted[0], p1)
    assert.deepEqual(extracted[1], p2)
  })

  it('rejects empty page lists and invalid JPEG streams', () => {
    assert.throws(() => buildPdfFromJpegs([]), /zero pages/)
    assert.throws(
      () =>
        buildPdfFromJpegs([
          { jpegBytes: new Uint8Array([0x00, 0x01, 0x02, 0x03]), width: 100, height: 100 },
        ]),
      /valid JPEG/,
    )
  })
})
