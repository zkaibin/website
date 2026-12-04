/**
 * Pure execution-plan & output-validation helpers for the on-device Depth Anything 3
 * ONNX worker (`src/workers/da3Space.worker.ts`).
 *
 * Keeps WebGPU → WASM fallback and silent-NaN detection deterministic and unit-testable.
 */

export interface Da3ExecutionAttempt {
  ep: 'webgpu' | 'wasm'
  providers: string[]
  useChunkedGraph: boolean
  label: string
}

export interface Da3RawOutputs {
  depths: Float32Array
  confidences: Float32Array
  extrinsics: Float32Array
  intrinsics: Float32Array
}

export interface OrtTensorLike {
  data?: ArrayLike<number>
  getData?: () => Promise<ArrayLike<number>>
}

/**
 * Build the ordered list of `(executionProvider, graphVariant)` attempts.
 *
 * On desktop browsers with hardware WebGPU (e.g. Mac Mini Chrome), WebGPU may
 * pass `InferenceSession.create()` yet fail at `session.run()` (unsupported
 * Resize/Einsum/ScatterND shader, storage buffer limit, or GPU device loss) or
 * emit NaN depths. Always keeping a WASM fallback after WebGPU guarantees full
 * desktop reliability matching iPhone Safari/Chrome.
 */
export function buildDa3ExecutionAttempts(params: {
  useGpu: boolean
  hasChunkedGraph: boolean
}): Da3ExecutionAttempt[] {
  const attempts: Da3ExecutionAttempt[] = []

  if (params.useGpu) {
    attempts.push({
      ep: 'webgpu',
      providers: ['webgpu', 'wasm'],
      useChunkedGraph: params.hasChunkedGraph,
      label: params.hasChunkedGraph ? 'webgpu (Q-chunked)' : 'webgpu',
    })
  }

  if (params.hasChunkedGraph) {
    attempts.push({
      ep: 'wasm',
      providers: ['wasm'],
      useChunkedGraph: true,
      label: 'wasm (Q-chunked)',
    })
  }

  attempts.push({
    ep: 'wasm',
    providers: ['wasm'],
    useChunkedGraph: false,
    label: 'wasm',
  })

  return attempts
}

/**
 * Safely copy a Float32Array out of an ORT tensor whether it lives on CPU
 * (`.data`) or on a WebGPU buffer (async `.getData()`).
 */
export async function readOrtFloat32Tensor(
  tensor: OrtTensorLike,
): Promise<Float32Array> {
  if (typeof tensor.getData === 'function') {
    const raw = await tensor.getData()
    return Float32Array.from(raw)
  }
  if (tensor.data !== undefined) {
    return Float32Array.from(tensor.data)
  }
  throw new Error('ONNX Runtime output tensor exposed no readable data.')
}

/**
 * Validate DA3 outputs before accepting them from an execution provider.
 * Catches truncated tensors as well as silent WebGPU Dawn/Metal NaN or
 * all-zero depth corruption so the worker automatically falls back to WASM.
 */
export function validateDa3Outputs(
  outputs: Da3RawOutputs,
  numViews: number,
  width: number,
  height: number,
): void {
  const expectedPixels = numViews * width * height
  if (outputs.depths.length < expectedPixels) {
    throw new Error(
      `DA3 depth output too short (${outputs.depths.length} < ${expectedPixels}).`,
    )
  }
  if (outputs.confidences.length < expectedPixels) {
    throw new Error(
      `DA3 confidence output too short (${outputs.confidences.length} < ${expectedPixels}).`,
    )
  }
  if (outputs.extrinsics.length < numViews * 12) {
    throw new Error(
      `DA3 extrinsics output too short (${outputs.extrinsics.length} < ${numViews * 12}).`,
    )
  }
  if (outputs.intrinsics.length < numViews * 9) {
    throw new Error(
      `DA3 intrinsics output too short (${outputs.intrinsics.length} < ${numViews * 9}).`,
    )
  }

  // Sample depths to reject silent all-NaN / all-zero GPU failures
  const stride = Math.max(1, Math.floor(expectedPixels / 2048))
  let sampled = 0
  let finitePositive = 0
  for (let i = 0; i < expectedPixels; i += stride) {
    sampled++
    const d = outputs.depths[i]!
    if (Number.isFinite(d) && d > 1e-4) finitePositive++
  }
  if (sampled === 0 || finitePositive < Math.max(1, Math.floor(sampled * 0.05))) {
    throw new Error(
      `DA3 returned invalid depth values (${finitePositive}/${sampled} finite positive).`,
    )
  }

  for (let i = 0; i < numViews * 12; i++) {
    if (!Number.isFinite(outputs.extrinsics[i]!)) {
      throw new Error('DA3 returned non-finite camera extrinsics.')
    }
  }
  for (let i = 0; i < numViews * 9; i++) {
    if (!Number.isFinite(outputs.intrinsics[i]!)) {
      throw new Error('DA3 returned non-finite camera intrinsics.')
    }
  }
}
