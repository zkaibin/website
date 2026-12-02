import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import * as ort from 'onnxruntime-web/webgpu'
import { rewriteAttentionQChunks } from '../src/lib/onnxAttentionChunker.ts'

// Minimal ONNX protobuf builder for constructing a real opset-18 attention ModelProto in tests.
const te = new TextEncoder()

function varint(val: number | bigint): Uint8Array {
  let v = typeof val === 'bigint' ? val : BigInt(val)
  if (v < 0n) v = BigInt.asUintN(64, v)
  const out: number[] = []
  for (;;) {
    const b = Number(v & 0x7fn)
    v >>= 7n
    if (v === 0n) {
      out.push(b)
      break
    }
    out.push(b | 0x80)
  }
  return Uint8Array.from(out)
}

function concat(parts: Uint8Array[]): Uint8Array {
  const total = parts.reduce((s, p) => s + p.byteLength, 0)
  const out = new Uint8Array(total)
  let off = 0
  for (const p of parts) {
    out.set(p, off)
    off += p.byteLength
  }
  return out
}

const tag = (f: number, w: number) => varint((BigInt(f) << 3n) | BigInt(w))
const fVarint = (f: number, v: number | bigint) => concat([tag(f, 0), varint(v)])
const fBytes = (f: number, b: Uint8Array) => concat([tag(f, 2), varint(b.byteLength), b])
const fStr = (f: number, s: string) => fBytes(f, te.encode(s))

function tensorValueInfo(name: string, dims: number[]): Uint8Array {
  // TensorShapeProto.Dimension { dim_value = 1 }
  const shape = concat(dims.map((d) => fBytes(1, fVarint(1, d))))
  // TypeProto.Tensor { elem_type=1 (FLOAT=1), shape=2 }
  const tensorType = concat([fVarint(1, 1), fBytes(2, shape)])
  // TypeProto { tensor_type = 1 }
  const typeProto = fBytes(1, tensorType)
  // ValueInfoProto { name = 1, type = 2 }
  return concat([fStr(1, name), fBytes(2, typeProto)])
}

function nodeProto(
  opType: string,
  name: string,
  inputs: string[],
  outputs: string[],
  attrs: Uint8Array[] = [],
): Uint8Array {
  return concat([
    ...inputs.map((i) => fStr(1, i)),
    ...outputs.map((o) => fStr(2, o)),
    fStr(3, name),
    fStr(4, opType),
    ...attrs.map((a) => fBytes(5, a)),
  ])
}

function intAttr(name: string, val: number): Uint8Array {
  return concat([fStr(1, name), fVarint(3, val), fVarint(20, 2)])
}

function buildSyntheticAttentionOnnx(
  heads: number,
  qLen: number,
  kvLen: number,
  dim: number,
): Uint8Array {
  const n0 = nodeProto('MatMul', '/attn/MatMul', ['Q', 'KT'], ['scores'])
  const n1 = nodeProto('Softmax', '/attn/Softmax', ['scores'], ['probs'], [
    intAttr('axis', -1),
  ])
  const n2 = nodeProto('MatMul', '/attn/MatMul_1', ['probs', 'V'], ['Out'])

  const graph = concat([
    fBytes(1, n0),
    fBytes(1, n1),
    fBytes(1, n2),
    fStr(2, 'synthetic_attn'),
    fBytes(11, tensorValueInfo('Q', [1, heads, qLen, dim])),
    fBytes(11, tensorValueInfo('KT', [1, heads, dim, kvLen])),
    fBytes(11, tensorValueInfo('V', [1, heads, kvLen, dim])),
    fBytes(12, tensorValueInfo('Out', [1, heads, qLen, dim])),
  ])

  // OperatorSetIdProto { domain = "", version = 18 }
  const opset = concat([fStr(1, ''), fVarint(2, 18)])
  // ModelProto { ir_version=1 (9), graph=7, opset_import=8 }
  return concat([fVarint(1, 9), fBytes(7, graph), fBytes(8, opset)])
}

function buildNonAttentionOnnx(): Uint8Array {
  const n0 = nodeProto('Add', '/add', ['A', 'B'], ['C'])
  const graph = concat([
    fBytes(1, n0),
    fStr(2, 'simple_add'),
    fBytes(11, tensorValueInfo('A', [1, 4])),
    fBytes(11, tensorValueInfo('B', [1, 4])),
    fBytes(12, tensorValueInfo('C', [1, 4])),
  ])
  const opset = concat([fStr(1, ''), fVarint(2, 18)])
  return concat([fVarint(1, 9), fBytes(7, graph), fBytes(8, opset)])
}

describe('onnxAttentionChunker', () => {
  it('leaves non-attention graphs completely unchanged', () => {
    const orig = buildNonAttentionOnnx()
    const res = rewriteAttentionQChunks(orig, 8)
    assert.equal(res.rewrittenBlocks, 0)
    assert.equal(res.bytes, orig)
  })

  it('rewrites attention triplets into Q-chunks with exact ORT WASM numerical parity', async () => {
    ort.env.wasm.numThreads = 1
    ort.env.wasm.proxy = false

    const H = 4
    const Nq = 32
    const Nkv = 24
    const D = 8

    const origBytes = buildSyntheticAttentionOnnx(H, Nq, Nkv, D)

    const mk = (len: number, seed: number) => {
      const a = new Float32Array(len)
      for (let i = 0; i < len; i++) {
        a[i] = Math.sin((i + 1) * 0.37 + seed) * 0.5
      }
      return a
    }
    const qData = mk(H * Nq * D, 1)
    const ktData = mk(H * D * Nkv, 2)
    const vData = mk(H * Nkv * D, 3)

    const runModel = async (modelBytes: Uint8Array) => {
      const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['wasm'],
        executionMode: 'sequential',
        enableCpuMemArena: false,
        enableMemPattern: true,
        graphOptimizationLevel: 'all',
      })
      try {
        const res = await session.run({
          Q: new ort.Tensor('float32', qData, [1, H, Nq, D]),
          KT: new ort.Tensor('float32', ktData, [1, H, D, Nkv]),
          V: new ort.Tensor('float32', vData, [1, H, Nkv, D]),
        })
        return Float32Array.from(res.Out!.data as Float32Array)
      } finally {
        await session.release()
      }
    }

    const expected = await runModel(origBytes)

    // Test both an exact divisor (8 chunks: 32/8 = 4) and a non-divisor (5 chunks)
    for (const numChunks of [8, 5]) {
      const patched = rewriteAttentionQChunks(origBytes, numChunks)
      assert.equal(patched.rewrittenBlocks, 1)
      assert.equal(patched.numChunks, numChunks)

      const actual = await runModel(patched.bytes)
      assert.equal(actual.length, expected.length)

      let maxDiff = 0
      for (let i = 0; i < expected.length; i++) {
        const diff = Math.abs(actual[i]! - expected[i]!)
        if (diff > maxDiff) maxDiff = diff
      }
      assert.ok(
        maxDiff < 1e-6,
        `numChunks=${numChunks} expected maxDiff < 1e-6, got ${maxDiff}`,
      )
    }
  })
})
