/**
 * Zero-dependency in-browser ONNX protobuf graph rewriter that converts unfused
 * scaled dot-product attention triplets:
 *
 *   MatMul(Q, K^T) -> Softmax(axis=-1) -> MatMul(P, V)
 *
 * into Q-chunked attention using standard ONNX opset-18 ops:
 *
 *   Split(Q, axis=-2, num_outputs=K) -> [Q_0..Q_{K-1}]
 *   for c in 0..K-1:
 *     MatMul(Q_c, K^T) -> Softmax(axis=-1) -> MatMul(P_c, V) -> O_c
 *   Concat([O_0..O_{K-1}], axis=-2) -> Out
 *
 * Why this matters on iPhone Safari / WebKit:
 *   TripoSR's `triplane_q8.onnx` runs 16 unfused transformer layers over 3,072
 *   triplane tokens × 16 heads. Each `QK^T` and `Softmax` fp32 tensor is
 *   16 × 3072 × 3072 × 4 bytes = 604 MB (1,208 MB live simultaneously), pushing
 *   WASM linear memory to ~1,757 MB and triggering iOS WebKit tab jetsam.
 *   Splitting Q into K=32 exact chunks (3072 / 32 = 96 queries/chunk) shrinks
 *   each attention tensor 32× (604 MB -> 18.8 MB), cutting measured `triplane_q8`
 *   WASM inference peak from 1,757 MB down to 962 MB with ~5e-7 numerical parity
 *   and zero changes to the 461 MB external weight file.
 */

interface ProtoField {
  fieldNo: number
  wireType: number
  val?: bigint
  bytes?: Uint8Array
  raw: Uint8Array
}

interface ParsedNode {
  fieldIndex: number
  inputs: string[]
  outputs: string[]
  name: string
  opType: string
  raw: Uint8Array
}

export interface AttentionRewriteResult {
  bytes: Uint8Array
  rewrittenBlocks: number
  numChunks: number
}

/**
 * Compute a safe ONNX opset-18 Split(axis=-2, num_outputs=K) chunk count so
 * both per-view frame attention (`M = (W/14)*(H/14) + registers`) and global
 * cross-view attention split cleanly with non-empty final chunks:
 * `(K - 1) * ceil((M + 8) / K) < M`.
 */
export function computeSafeAttentionChunks(width: number, height: number): number {
  const minPatches = Math.max(16, Math.floor(width / 14) * Math.floor(height / 14))
  let k = Math.min(16, Math.max(4, Math.floor(Math.sqrt(minPatches)) - 1))
  while (k > 2) {
    const chunkMax = Math.ceil((minPatches + 8) / k)
    if ((k - 1) * chunkMax < minPatches) break
    k--
  }
  return Math.max(2, k)
}

const textEncoder = new TextEncoder()
const textDecoder = new TextDecoder()

function readVarint(b: Uint8Array, pos: number): [bigint, number] {
  let val = 0n
  let shift = 0n
  for (;;) {
    if (pos >= b.length) {
      throw new Error('Unexpected EOF while decoding ONNX protobuf varint.')
    }
    const byte = BigInt(b[pos++]!)
    val |= (byte & 0x7fn) << shift
    if ((byte & 0x80n) === 0n) break
    shift += 7n
  }
  return [val, pos]
}

function encodeVarint(val: number | bigint): Uint8Array {
  let v = typeof val === 'bigint' ? val : BigInt(val)
  if (v < 0n) v = BigInt.asUintN(64, v)
  const out: number[] = []
  for (;;) {
    const byte = Number(v & 0x7fn)
    v >>= 7n
    if (v === 0n) {
      out.push(byte)
      break
    }
    out.push(byte | 0x80)
  }
  return Uint8Array.from(out)
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
  let total = 0
  for (let i = 0; i < parts.length; i++) total += parts[i]!.byteLength
  const out = new Uint8Array(total)
  let off = 0
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i]!
    out.set(p, off)
    off += p.byteLength
  }
  return out
}

function encodeTag(fieldNo: number, wireType: number): Uint8Array {
  return encodeVarint((BigInt(fieldNo) << 3n) | BigInt(wireType))
}

function encodeBytesField(fieldNo: number, bytes: Uint8Array): Uint8Array {
  return concatBytes([
    encodeTag(fieldNo, 2),
    encodeVarint(bytes.byteLength),
    bytes,
  ])
}

function encodeStringField(fieldNo: number, str: string): Uint8Array {
  return encodeBytesField(fieldNo, textEncoder.encode(str))
}

function encodeVarintField(fieldNo: number, val: number | bigint): Uint8Array {
  return concatBytes([encodeTag(fieldNo, 0), encodeVarint(val)])
}

function parseFields(b: Uint8Array, start = 0, end = b.length): ProtoField[] {
  const fields: ProtoField[] = []
  let pos = start
  while (pos < end) {
    const fieldStart = pos
    const [tagBig, p1] = readVarint(b, pos)
    pos = p1
    const fieldNo = Number(tagBig >> 3n)
    const wireType = Number(tagBig & 7n)
    if (wireType === 0) {
      const [val, p2] = readVarint(b, pos)
      fields.push({ fieldNo, wireType, val, raw: b.subarray(fieldStart, p2) })
      pos = p2
    } else if (wireType === 2) {
      const [lenBig, p2] = readVarint(b, pos)
      const len = Number(lenBig)
      fields.push({
        fieldNo,
        wireType,
        bytes: b.subarray(p2, p2 + len),
        raw: b.subarray(fieldStart, p2 + len),
      })
      pos = p2 + len
    } else if (wireType === 5) {
      fields.push({
        fieldNo,
        wireType,
        bytes: b.subarray(pos, pos + 4),
        raw: b.subarray(fieldStart, pos + 4),
      })
      pos += 4
    } else if (wireType === 1) {
      fields.push({
        fieldNo,
        wireType,
        bytes: b.subarray(pos, pos + 8),
        raw: b.subarray(fieldStart, pos + 8),
      })
      pos += 8
    } else {
      throw new Error(`Unsupported ONNX protobuf wire type: ${wireType}`)
    }
  }
  return fields
}

function encodeIntAttribute(name: string, intVal: number): Uint8Array {
  // AttributeProto: name=1 (string), i=3 (int64), type=20 (INT = 2)
  return concatBytes([
    encodeStringField(1, name),
    encodeVarintField(3, intVal),
    encodeVarintField(20, 2),
  ])
}

function encodeNodeProto(node: {
  inputs: string[]
  outputs: string[]
  name: string
  opType: string
  attrs?: Uint8Array[]
}): Uint8Array {
  const parts: Uint8Array[] = []
  for (const inp of node.inputs) parts.push(encodeStringField(1, inp))
  for (const out of node.outputs) parts.push(encodeStringField(2, out))
  if (node.name) parts.push(encodeStringField(3, node.name))
  parts.push(encodeStringField(4, node.opType))
  if (node.attrs) {
    for (const attr of node.attrs) parts.push(encodeBytesField(5, attr))
  }
  return concatBytes(parts)
}

function isSoftmaxLastAxis(nodeBytes: Uint8Array): boolean {
  const nf = parseFields(nodeBytes)
  const attrFields = nf.filter((f) => f.fieldNo === 5 && f.bytes)
  for (const af of attrFields) {
    const parsed = parseFields(af.bytes!)
    const nameField = parsed.find((x) => x.fieldNo === 1 && x.bytes)
    if (!nameField || textDecoder.decode(nameField.bytes!) !== 'axis') continue
    const iField = parsed.find((x) => x.fieldNo === 3 && x.val !== undefined)
    if (!iField) return true
    const signed = BigInt.asIntN(64, iField.val!)
    return signed === -1n || signed === 3n
  }
  // ONNX opset 13+ Softmax default axis is -1.
  return true
}

/**
 * Rewrite all `MatMul -> Softmax(axis=-1) -> MatMul` attention blocks in an
 * ONNX opset-18 ModelProto into `numChunks` Q-chunks. External data offsets in
 * initializers are preserved untouched.
 */
export function rewriteAttentionQChunks(
  onnxBytes: Uint8Array,
  numChunks = 32,
): AttentionRewriteResult {
  const chunks = Math.max(2, Math.floor(numChunks))
  const modelFields = parseFields(onnxBytes)
  const graphFieldIdx = modelFields.findIndex(
    (f) => f.fieldNo === 7 && f.bytes,
  )
  if (graphFieldIdx < 0) {
    return { bytes: onnxBytes, rewrittenBlocks: 0, numChunks: chunks }
  }

  const graphFields = parseFields(modelFields[graphFieldIdx]!.bytes!)
  const nodes: ParsedNode[] = []
  const nodeBytesByFi = new Map<number, Uint8Array>()

  for (let fi = 0; fi < graphFields.length; fi++) {
    const f = graphFields[fi]!
    if (f.fieldNo !== 1 || !f.bytes) continue
    const nf = parseFields(f.bytes)
    const inputs: string[] = []
    const outputs: string[] = []
    let name = ''
    let opType = ''
    for (const x of nf) {
      if (x.fieldNo === 1 && x.bytes) inputs.push(textDecoder.decode(x.bytes))
      else if (x.fieldNo === 2 && x.bytes) outputs.push(textDecoder.decode(x.bytes))
      else if (x.fieldNo === 3 && x.bytes) name = textDecoder.decode(x.bytes)
      else if (x.fieldNo === 4 && x.bytes) opType = textDecoder.decode(x.bytes)
    }
    nodes.push({ fieldIndex: fi, inputs, outputs, name, opType, raw: f.raw })
    nodeBytesByFi.set(fi, f.bytes)
  }

  const producerByOutput = new Map<string, ParsedNode>()
  const consumersByInput = new Map<string, ParsedNode[]>()
  for (const n of nodes) {
    for (const o of n.outputs) producerByOutput.set(o, n)
    for (const inp of n.inputs) {
      let list = consumersByInput.get(inp)
      if (!list) {
        list = []
        consumersByInput.set(inp, list)
      }
      list.push(n)
    }
  }

  const dropFi = new Set<number>()
  const replaceAtFi = new Map<number, Uint8Array[]>()
  let rewrittenBlocks = 0

  for (const sm of nodes) {
    if (sm.opType !== 'Softmax') continue
    if (sm.inputs.length !== 1 || sm.outputs.length !== 1) continue
    const smBytes = nodeBytesByFi.get(sm.fieldIndex)
    if (!smBytes || !isSoftmaxLastAxis(smBytes)) continue

    const mm0 = producerByOutput.get(sm.inputs[0]!)
    const smConsumers = consumersByInput.get(sm.outputs[0]!) ?? []
    const mm0Consumers = mm0 ? (consumersByInput.get(mm0.outputs[0]!) ?? []) : []

    if (
      !mm0 ||
      mm0.opType !== 'MatMul' ||
      mm0.inputs.length !== 2 ||
      mm0Consumers.length !== 1
    ) {
      continue
    }
    if (
      smConsumers.length !== 1 ||
      smConsumers[0]!.opType !== 'MatMul' ||
      smConsumers[0]!.inputs.length !== 2
    ) {
      continue
    }

    const mm1 = smConsumers[0]!
    if (mm1.inputs[0] !== sm.outputs[0]) continue

    const qIn = mm0.inputs[0]!
    const kTIn = mm0.inputs[1]!
    const vIn = mm1.inputs[1]!
    const outName = mm1.outputs[0]!

    const prefix = `${mm0.name || `attn_${rewrittenBlocks}`}_qc`
    const qOuts = Array.from({ length: chunks }, (_, c) => `${prefix}_q_${c}`)
    const oOuts = Array.from({ length: chunks }, (_, c) => `${prefix}_o_${c}`)

    const replacementNodes: Uint8Array[] = []
    replacementNodes.push(
      encodeNodeProto({
        inputs: [qIn],
        outputs: qOuts,
        name: `${prefix}_split`,
        opType: 'Split',
        attrs: [
          encodeIntAttribute('axis', -2),
          encodeIntAttribute('num_outputs', chunks),
        ],
      }),
    )

    for (let c = 0; c < chunks; c++) {
      const sOut = `${prefix}_s_${c}`
      const pOut = `${prefix}_p_${c}`
      replacementNodes.push(
        encodeNodeProto({
          inputs: [qOuts[c]!, kTIn],
          outputs: [sOut],
          name: `${prefix}_mm0_${c}`,
          opType: 'MatMul',
        }),
      )
      replacementNodes.push(
        encodeNodeProto({
          inputs: [sOut],
          outputs: [pOut],
          name: `${prefix}_sm_${c}`,
          opType: 'Softmax',
          attrs: [encodeIntAttribute('axis', -1)],
        }),
      )
      replacementNodes.push(
        encodeNodeProto({
          inputs: [pOut, vIn],
          outputs: [oOuts[c]!],
          name: `${prefix}_mm1_${c}`,
          opType: 'MatMul',
        }),
      )
    }

    replacementNodes.push(
      encodeNodeProto({
        inputs: oOuts,
        outputs: [outName],
        name: `${prefix}_concat`,
        opType: 'Concat',
        attrs: [encodeIntAttribute('axis', -2)],
      }),
    )

    dropFi.add(mm0.fieldIndex)
    dropFi.add(sm.fieldIndex)
    replaceAtFi.set(
      mm1.fieldIndex,
      replacementNodes.map((n) => encodeBytesField(1, n)),
    )
    rewrittenBlocks++
  }

  if (rewrittenBlocks === 0) {
    return { bytes: onnxBytes, rewrittenBlocks: 0, numChunks: chunks }
  }

  const newGraphParts: Uint8Array[] = []
  for (let fi = 0; fi < graphFields.length; fi++) {
    const f = graphFields[fi]!
    if (dropFi.has(fi)) continue
    const repl = replaceAtFi.get(fi)
    if (repl) {
      for (const enc of repl) newGraphParts.push(enc)
      continue
    }
    // Drop GraphProto.value_info (field 13) so removed intermediates don't confuse shape inference.
    if (f.fieldNo === 13) continue
    newGraphParts.push(f.raw)
  }
  const newGraphBytes = concatBytes(newGraphParts)

  const newModelParts: Uint8Array[] = []
  for (let i = 0; i < modelFields.length; i++) {
    if (i === graphFieldIdx) {
      newModelParts.push(encodeBytesField(7, newGraphBytes))
    } else {
      newModelParts.push(modelFields[i]!.raw)
    }
  }

  return {
    bytes: concatBytes(newModelParts),
    rewrittenBlocks,
    numChunks: chunks,
  }
}
