import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  hevcCodecStringFromHvcC,
  hvcCNalLengthSize,
  parseHeicAuxDepth,
} from '../src/lib/heicAux.ts'

function u16(v: number) {
  return [(v >> 8) & 0xff, v & 0xff]
}
function u32(v: number) {
  return [(v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff]
}
function ascii(s: string) {
  return [...s].map((c) => c.charCodeAt(0))
}
function box(type: string, payload: number[]) {
  return [...u32(payload.length + 8), ...ascii(type), ...payload]
}
function fullBox(type: string, version: number, flags: number, payload: number[]) {
  return box(type, [version, (flags >> 16) & 0xff, (flags >> 8) & 0xff, flags & 0xff, ...payload])
}

function hvcCPayload(profileByte: number, compat: number, level: number, lengthSizeMinusOne: number) {
  const p = new Array(23).fill(0)
  p[0] = 1
  p[1] = profileByte
  p[2] = (compat >>> 24) & 0xff
  p[3] = (compat >>> 16) & 0xff
  p[4] = (compat >>> 8) & 0xff
  p[5] = compat & 0xff
  p[6] = 0xb0
  p[12] = level
  p[21] = 0xfc | lengthSizeMinusOne
  return p
}

interface BuildOptions {
  auxUrn?: string
  withAuxl?: boolean
  withHvcC?: boolean
}

function buildHeic(opts: BuildOptions = {}) {
  const auxUrn = opts.auxUrn ?? 'urn:mpeg:mpegB:cicp:systems:auxiliary:depth'
  const payload = [0, 0, 0, 4, 0x26, 0x01, 0xaa, 0xbb]
  const ftyp = box('ftyp', [...ascii('heic'), 0, 0, 0, 0, ...ascii('mif1')])

  const buildMeta = (dataOffset: number) => {
    const pitm = fullBox('pitm', 0, 0, u16(1))
    const infe = (id: number, type: string) =>
      fullBox('infe', 2, 0, [...u16(id), ...u16(0), ...ascii(type), 0])
    const iinf = fullBox('iinf', 0, 0, [...u16(2), ...infe(1, 'hvc1'), ...infe(2, 'hvc1')])
    const iloc = fullBox('iloc', 0, 0, [
      0x44,
      0x00,
      ...u16(2),
      ...u16(1),
      ...u16(0),
      ...u16(1),
      ...u32(0),
      ...u32(0),
      ...u16(2),
      ...u16(0),
      ...u16(1),
      ...u32(dataOffset),
      ...u32(payload.length),
    ])
    const auxl = box('auxl', [...u16(2), ...u16(1), ...u16(1)])
    const iref = fullBox('iref', 0, 0, opts.withAuxl === false ? [] : auxl)
    const hvcC = box('hvcC', hvcCPayload(0x01, 0x60000000, 93, 3))
    const auxC = fullBox('auxC', 0, 0, [...ascii(auxUrn), 0])
    const ispe = fullBox('ispe', 0, 0, [...u32(640), ...u32(480)])
    const ipcoChildren = [...(opts.withHvcC === false ? [] : hvcC), ...auxC, ...ispe]
    const ipco = box('ipco', ipcoChildren)
    const ipma = fullBox('ipma', 0, 0, [
      ...u32(2),
      ...u16(1),
      2,
      1,
      2,
      ...u16(2),
      3,
      1,
      2,
      3,
    ])
    const iprp = box('iprp', [...ipco, ...ipma])
    return fullBox('meta', 0, 0, [...pitm, ...iinf, ...iloc, ...iref, ...iprp])
  }

  const metaLen = buildMeta(0).length
  const dataOffset = ftyp.length + metaLen
  const meta = buildMeta(dataOffset)
  return new Uint8Array([...ftyp, ...meta, ...payload])
}

describe('parseHeicAuxDepth', () => {
  it('locates the depth auxiliary item referenced by the primary image and returns its bytes and HEVC config', () => {
    const bytes = buildHeic()
    const item = parseHeicAuxDepth(bytes)
    assert.ok(item, 'depth auxiliary item should be found')
    assert.equal(item!.itemId, 2)
    assert.equal(item!.auxType, 'urn:mpeg:mpegB:cicp:systems:auxiliary:depth')
    assert.deepEqual(Array.from(item!.data), [0, 0, 0, 4, 0x26, 0x01, 0xaa, 0xbb])
    assert.equal(item!.hvcC[1], 0x01)
    assert.equal(item!.width, 640)
    assert.equal(item!.height, 480)
  })

  it('accepts Apple disparity auxiliary URNs', () => {
    const item = parseHeicAuxDepth(buildHeic({ auxUrn: 'urn:com:apple:photo:2019:aux:disparity' }))
    assert.ok(item)
    assert.match(item!.auxType, /disparity/)
  })

  it('ignores HDR gain-map auxiliary images', () => {
    assert.equal(parseHeicAuxDepth(buildHeic({ auxUrn: 'urn:com:apple:photo:2020:aux:hdrgainmap' })), null)
  })

  it('returns null when there is no auxiliary reference or no HEVC config', () => {
    assert.equal(parseHeicAuxDepth(buildHeic({ withAuxl: false })), null)
    assert.equal(parseHeicAuxDepth(buildHeic({ withHvcC: false })), null)
  })

  it('returns null for non-HEIF input', () => {
    assert.equal(parseHeicAuxDepth(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])), null)
  })
})

describe('HEVC decoder configuration', () => {
  it('derives an RFC 6381 hvc1 codec string from hvcC', () => {
    const main = new Uint8Array(hvcCPayload(0x01, 0x60000000, 93, 3))
    main.set([0xb0, 0, 0, 0, 0, 0], 6)
    assert.equal(hevcCodecStringFromHvcC(main), 'hvc1.1.6.L93.B0')
    const main10 = new Uint8Array(hvcCPayload(0x02, 0x40000000, 120, 3))
    main10.set([0xb0, 0, 0, 0, 0, 0], 6)
    assert.equal(hevcCodecStringFromHvcC(main10), 'hvc1.2.2.L120.B0')
  })

  it('reads the NAL length-prefix size from hvcC', () => {
    assert.equal(hvcCNalLengthSize(new Uint8Array(hvcCPayload(0x01, 0x60000000, 93, 3))), 4)
    assert.equal(hvcCNalLengthSize(new Uint8Array(hvcCPayload(0x01, 0x60000000, 93, 1))), 2)
  })
})

describe('resampleGridBilinear', () => {
  it('preserves a linear ramp when resampling to a different resolution', async () => {
    const { resampleGridBilinear } = await import('../src/space/heicDepthDecode.ts')
    const src = new Float32Array(4 * 2)
    for (let y = 0; y < 2; y++) for (let x = 0; x < 4; x++) src[y * 4 + x] = x / 3
    const out = resampleGridBilinear(src, 4, 2, 8, 4)
    assert.ok(out[0]! >= 0 && out[0]! < 0.1, 'left edge clamps to the first column')
    assert.ok(Math.abs(out[7]! - 1) < 1e-6, 'right edge clamps to the last column')
    for (let x = 1; x < 8; x++) assert.ok(out[x]! >= out[x - 1]! - 1e-6, 'ramp stays monotonic')
    assert.equal(out.length, 32)
  })
})
