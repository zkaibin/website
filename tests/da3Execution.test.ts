import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  buildDa3ExecutionAttempts,
  readOrtFloat32Tensor,
  validateDa3Outputs,
} from '../src/space/da3Execution'

describe('buildDa3ExecutionAttempts', () => {
  it('tries WebGPU first then falls back to Q-chunked WASM and raw WASM on desktop', () => {
    const attempts = buildDa3ExecutionAttempts({
      useGpu: true,
      hasChunkedGraph: true,
    })
    assert.deepEqual(
      attempts.map((a) => [a.ep, a.useChunkedGraph]),
      [
        ['webgpu', true],
        ['wasm', true],
        ['wasm', false],
      ],
    )
  })

  it('skips WebGPU on iOS/WASM-forced profiles and keeps raw WASM fallback', () => {
    const attempts = buildDa3ExecutionAttempts({
      useGpu: false,
      hasChunkedGraph: true,
    })
    assert.deepEqual(
      attempts.map((a) => [a.ep, a.useChunkedGraph]),
      [
        ['wasm', true],
        ['wasm', false],
      ],
    )
  })
})

describe('readOrtFloat32Tensor', () => {
  it('prefers async getData() for WebGPU tensors and falls back to synchronous .data', async () => {
    const gpuTensor = {
      async getData() {
        return new Float32Array([1.5, 2.5, 3.5])
      },
    }
    const cpuTensor = {
      data: new Float32Array([4.0, 5.0]),
    }

    assert.deepEqual(
      Array.from(await readOrtFloat32Tensor(gpuTensor)),
      [1.5, 2.5, 3.5],
    )
    assert.deepEqual(Array.from(await readOrtFloat32Tensor(cpuTensor)), [4, 5])
  })
})

describe('validateDa3Outputs', () => {
  it('accepts finite positive depths and finite camera matrices', () => {
    const numViews = 2
    const w = 4
    const h = 4
    const px = numViews * w * h
    assert.doesNotThrow(() =>
      validateDa3Outputs(
        {
          depths: new Float32Array(px).fill(1.2),
          confidences: new Float32Array(px).fill(2.0),
          extrinsics: new Float32Array(numViews * 12).fill(0),
          intrinsics: new Float32Array(numViews * 9).fill(1),
        },
        numViews,
        w,
        h,
      ),
    )
  })

  it('rejects silent all-NaN or all-zero WebGPU depth outputs so WASM fallback triggers', () => {
    const numViews = 2
    const w = 4
    const h = 4
    const px = numViews * w * h
    assert.throws(
      () =>
        validateDa3Outputs(
          {
            depths: new Float32Array(px).fill(Number.NaN),
            confidences: new Float32Array(px).fill(1),
            extrinsics: new Float32Array(numViews * 12),
            intrinsics: new Float32Array(numViews * 9),
          },
          numViews,
          w,
          h,
        ),
      /invalid depth values/,
    )

    assert.throws(
      () =>
        validateDa3Outputs(
          {
            depths: new Float32Array(px).fill(0),
            confidences: new Float32Array(px).fill(1),
            extrinsics: new Float32Array(numViews * 12),
            intrinsics: new Float32Array(numViews * 9),
          },
          numViews,
          w,
          h,
        ),
      /invalid depth values/,
    )
  })
})
