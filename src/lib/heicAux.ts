/**
 * Pure ISO/IEC 14496-12 (HEIF) reader that locates an Apple auxiliary depth / disparity
 * image inside a HEIC still, plus the HEVC decoder configuration needed to decode it.
 * No DOM or codec dependency. Decoding is handled separately in src/space/heicDepthDecode.ts.
 *
 * Structure walked: meta → pitm, iinf/infe, iloc, iref(auxl), iprp(ipco, ipma).
 * Properties: auxC (auxiliary type URN), hvcC (HEVC config), ispe (size).
 */

export interface HeicAuxDepthItem {
  itemId: number
  auxType: string
  /** Raw item payload: length-prefixed HEVC NAL units */
  data: Uint8Array
  /** hvcC box payload (HEVCDecoderConfigurationRecord) */
  hvcC: Uint8Array
  width?: number
  height?: number
}

interface BoxRef {
  type: string
  start: number
  end: number
}

const DEPTH_URN_RE = /depth|disparity/i

function readU16(b: Uint8Array, o: number): number {
  return (b[o]! << 8) | b[o + 1]!
}

function readU32(b: Uint8Array, o: number): number {
  return ((b[o]! << 24) | (b[o + 1]! << 16) | (b[o + 2]! << 8) | b[o + 3]!) >>> 0
}

function readUint(b: Uint8Array, o: number, size: number): number {
  let v = 0
  for (let i = 0; i < size; i++) v = v * 256 + b[o + i]!
  return v
}

function fourCC(b: Uint8Array, o: number): string {
  return String.fromCharCode(b[o]!, b[o + 1]!, b[o + 2]!, b[o + 3]!)
}

function readBoxes(b: Uint8Array, start: number, end: number): BoxRef[] {
  const out: BoxRef[] = []
  let o = start
  while (o + 8 <= end) {
    let size = readU32(b, o)
    const type = fourCC(b, o + 4)
    let header = 8
    if (size === 1) {
      if (o + 16 > end) break
      size = readUint(b, o + 8, 8)
      header = 16
    } else if (size === 0) {
      size = end - o
    }
    if (size < header || o + size > end) break
    out.push({ type, start: o + header, end: o + size })
    o += size
  }
  return out
}

function findBox(boxes: BoxRef[], type: string): BoxRef | undefined {
  return boxes.find((box) => box.type === type)
}

function parseIinf(b: Uint8Array, box: BoxRef): Map<number, string> {
  const types = new Map<number, string>()
  const version = b[box.start]!
  const countOffset = box.start + 4
  const childStart = countOffset + (version === 0 ? 2 : 4)
  for (const infe of readBoxes(b, childStart, box.end)) {
    if (infe.type !== 'infe') continue
    const v = b[infe.start]!
    if (v < 2) continue
    const idSize = v === 2 ? 2 : 4
    const id = readUint(b, infe.start + 4, idSize)
    const typeOffset = infe.start + 4 + idSize + 2
    types.set(id, fourCC(b, typeOffset))
  }
  return types
}

interface ItemLocation {
  constructionMethod: number
  extents: Array<{ offset: number; length: number }>
  baseOffset: number
}

function parseIloc(b: Uint8Array, box: BoxRef): Map<number, ItemLocation> {
  const out = new Map<number, ItemLocation>()
  const version = b[box.start]!
  const sizes = b[box.start + 4]!
  const offsetSize = sizes >> 4
  const lengthSize = sizes & 0x0f
  const sizes2 = b[box.start + 5]!
  const baseOffsetSize = sizes2 >> 4
  const indexSize = version === 1 || version === 2 ? sizes2 & 0x0f : 0
  let o = box.start + 6
  const count = version < 2 ? readU16(b, o) : readU32(b, o)
  o += version < 2 ? 2 : 4
  for (let i = 0; i < count; i++) {
    const id = version < 2 ? readU16(b, o) : readU32(b, o)
    o += version < 2 ? 2 : 4
    let constructionMethod = 0
    if (version === 1 || version === 2) {
      constructionMethod = readU16(b, o) & 0x0f
      o += 2
    }
    o += 2 // data_reference_index
    const baseOffset = readUint(b, o, baseOffsetSize)
    o += baseOffsetSize
    const extentCount = readU16(b, o)
    o += 2
    const extents: Array<{ offset: number; length: number }> = []
    for (let e = 0; e < extentCount; e++) {
      if (indexSize > 0) o += indexSize
      const offset = readUint(b, o, offsetSize)
      o += offsetSize
      const length = readUint(b, o, lengthSize)
      o += lengthSize
      extents.push({ offset, length })
    }
    out.set(id, { constructionMethod, extents, baseOffset })
  }
  return out
}

/** Map from auxiliary item id to the primary item ids it references via `auxl`. */
function parseAuxReferences(b: Uint8Array, box: BoxRef): Array<{ from: number; to: number[] }> {
  const refs: Array<{ from: number; to: number[] }> = []
  const version = b[box.start]!
  const idSize = version === 0 ? 2 : 4
  for (const ref of readBoxes(b, box.start + 4, box.end)) {
    if (ref.type !== 'auxl') continue
    const from = readUint(b, ref.start, idSize)
    const count = readU16(b, ref.start + idSize)
    const to: number[] = []
    let o = ref.start + idSize + 2
    for (let i = 0; i < count; i++) {
      to.push(readUint(b, o, idSize))
      o += idSize
    }
    refs.push({ from, to })
  }
  return refs
}

interface Property {
  type: string
  start: number
  end: number
}

function parseIpco(b: Uint8Array, box: BoxRef): Property[] {
  return readBoxes(b, box.start, box.end).map((p) => ({
    type: p.type,
    start: p.start,
    end: p.end,
  }))
}

function parseIpma(b: Uint8Array, box: BoxRef): Map<number, number[]> {
  const out = new Map<number, number[]>()
  const version = b[box.start]!
  const flags = ((b[box.start + 1]! << 16) | (b[box.start + 2]! << 8) | b[box.start + 3]!) >>> 0
  const wide = (flags & 1) === 1
  let o = box.start + 4
  const entries = readU32(b, o)
  o += 4
  for (let i = 0; i < entries; i++) {
    const id = version < 1 ? readU16(b, o) : readU32(b, o)
    o += version < 1 ? 2 : 4
    const assocCount = b[o]!
    o += 1
    const indices: number[] = []
    for (let a = 0; a < assocCount; a++) {
      if (wide) {
        indices.push(readU16(b, o) & 0x7fff)
        o += 2
      } else {
        indices.push(b[o]! & 0x7f)
        o += 1
      }
    }
    out.set(id, indices)
  }
  return out
}

function auxTypeOf(b: Uint8Array, prop: Property): string {
  let end = prop.start + 4
  while (end < prop.end && b[end] !== 0) end++
  let s = ''
  for (let i = prop.start + 4; i < end; i++) s += String.fromCharCode(b[i]!)
  return s
}

function ispeSize(b: Uint8Array, prop: Property): { width: number; height: number } {
  return { width: readU32(b, prop.start + 4), height: readU32(b, prop.start + 8) }
}

/**
 * Locate the auxiliary depth / disparity item that belongs to the primary HEIC image.
 * Returns null when the file has no such item, the item cannot be extracted, or it
 * lacks an HEVC configuration.
 */
export function parseHeicAuxDepth(bytes: Uint8Array): HeicAuxDepthItem | null {
  const top = readBoxes(bytes, 0, bytes.length)
  const meta = findBox(top, 'meta')
  if (!meta) return null
  const metaBoxes = readBoxes(bytes, meta.start + 4, meta.end)
  const iinfBox = findBox(metaBoxes, 'iinf')
  const ilocBox = findBox(metaBoxes, 'iloc')
  const irefBox = findBox(metaBoxes, 'iref')
  const iprpBox = findBox(metaBoxes, 'iprp')
  if (!iinfBox || !ilocBox || !irefBox || !iprpBox) return null

  const itemTypes = parseIinf(bytes, iinfBox)
  const locations = parseIloc(bytes, ilocBox)
  const auxRefs = parseAuxReferences(bytes, irefBox)
  const iprpBoxes = readBoxes(bytes, iprpBox.start, iprpBox.end)
  const ipcoBox = findBox(iprpBoxes, 'ipco')
  const ipmaBox = findBox(iprpBoxes, 'ipma')
  if (!ipcoBox || !ipmaBox) return null

  const properties = parseIpco(bytes, ipcoBox)
  const associations = parseIpma(bytes, ipmaBox)
  const idatBox = findBox(metaBoxes, 'idat')

  const propertiesOf = (itemId: number): Property[] =>
    (associations.get(itemId) ?? [])
      .map((index) => properties[index - 1])
      .filter((p): p is Property => Boolean(p))

  for (const ref of auxRefs) {
    const props = propertiesOf(ref.from)
    const auxC = props.find((p) => p.type === 'auxC')
    if (!auxC) continue
    const auxType = auxTypeOf(bytes, auxC)
    if (!DEPTH_URN_RE.test(auxType) || /hdrgainmap/i.test(auxType)) continue
    if (itemTypes.get(ref.from) === 'grid') continue

    const hvcCProp = props.find((p) => p.type === 'hvcC')
    if (!hvcCProp) return null
    const location = locations.get(ref.from)
    if (!location) return null
    const data = extractItemData(bytes, location, idatBox)
    if (!data) return null

    const ispe = props.find((p) => p.type === 'ispe')
    const size = ispe ? ispeSize(bytes, ispe) : undefined
    return {
      itemId: ref.from,
      auxType,
      data,
      hvcC: bytes.subarray(hvcCProp.start, hvcCProp.end),
      width: size?.width,
      height: size?.height,
    }
  }
  return null
}

function extractItemData(
  bytes: Uint8Array,
  location: ItemLocation,
  idat: BoxRef | undefined,
): Uint8Array | null {
  if (location.constructionMethod !== 0 && location.constructionMethod !== 1) return null
  const base = location.constructionMethod === 1 ? (idat ? idat.start : -1) : 0
  if (base < 0) return null
  const parts: Uint8Array[] = []
  let total = 0
  for (const ext of location.extents) {
    const start = base + location.baseOffset + ext.offset
    const end = start + ext.length
    if (start < 0 || end > bytes.length) return null
    parts.push(bytes.subarray(start, end))
    total += ext.length
  }
  const out = new Uint8Array(total)
  let o = 0
  for (const p of parts) {
    out.set(p, o)
    o += p.length
  }
  return out
}

/**
 * RFC 6381 HEVC codec string derived from an hvcC record, e.g. `hvc1.1.6.L93.B0`
 * for Main profile level 3.1.
 */
export function hevcCodecStringFromHvcC(hvcC: Uint8Array): string {
  const b = hvcC
  const profileByte = b[1]!
  const profileSpace = profileByte >> 6
  const tier = (profileByte >> 5) & 1
  const profileIdc = profileByte & 0x1f
  const compat = readU32(b, 2)
  let reversed = 0
  for (let i = 0; i < 32; i++) reversed = (reversed << 1) | ((compat >>> i) & 1)
  reversed >>>= 0
  const level = b[12]!
  const constraints: number[] = []
  for (let i = 6; i < 12; i++) constraints.push(b[i]!)
  while (constraints.length > 0 && constraints[constraints.length - 1] === 0) constraints.pop()

  const space = profileSpace === 0 ? '' : String.fromCharCode(64 + profileSpace)
  const hex = constraints.map((c) => c.toString(16).toUpperCase().padStart(2, '0'))
  const parts = [
    `hvc1.${space}${profileIdc}`,
    reversed.toString(16).toUpperCase(),
    `${tier ? 'H' : 'L'}${level}`,
  ]
  parts.push(...hex)
  return parts.join('.')
}

/** NAL length prefix size in bytes, from hvcC lengthSizeMinusOne. */
export function hvcCNalLengthSize(hvcC: Uint8Array): number {
  return (hvcC[21]! & 0x03) + 1
}
