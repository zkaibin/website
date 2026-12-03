import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  basisToQuaternion,
  depthViewsToGaussianPly,
  invertAffine44,
  isPlyOpenGlYUp,
  parsePlyVertexCount,
} from '../src/space/depthViewsToGaussianPly'
import {
  planLocalSplatBudget,
  selectUniformIndices,
} from '../src/space/localSplat'

describe('invertAffine44 & basisToQuaternion', () => {
  it('inverts a rigid rotation + translation matrix accurately', () => {
    // 90 deg rotation around Z + translation (2, -3, 4)
    const m = new Float64Array([
      0, -1, 0, 2,
      1, 0, 0, -3,
      0, 0, 1, 4,
      0, 0, 0, 1,
    ])
    const inv = invertAffine44(m)
    // m * inv should equal identity
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        let sum = 0
        for (let k = 0; k < 4; k++) sum += m[r * 4 + k] * inv[k * 4 + c]
        assert.ok(
          Math.abs(sum - (r === c ? 1 : 0)) < 1e-9,
          `entry (${r},${c}) was ${sum}`,
        )
      }
    }
  })

  it('produces a unit quaternion for any orthonormal frame', () => {
    const [w, x, y, z] = basisToQuaternion(1, 0, 0, 0, 1, 0, 0, 0, 1)
    assert.ok(Math.abs(Math.hypot(w, x, y, z) - 1) < 1e-6)
    assert.ok(Math.abs(w - 1) < 1e-6)

    // 90 deg around Y: t1=(0,0,-1), t2=(0,1,0), n=(1,0,0)
    const q2 = basisToQuaternion(0, 0, -1, 0, 1, 0, 1, 0, 0)
    assert.ok(Math.abs(Math.hypot(...q2) - 1) < 1e-6)
  })
})

describe('depthViewsToGaussianPly', () => {
  it('fuses two overlapping views into anisotropic surface-aligned 3DGS PLY and recovers camera trajectory', () => {
    const numViews = 2
    const width = 16
    const height = 16
    const hw = width * height
    const depths = new Float32Array(numViews * hw).fill(2.0)
    const confidences = new Float32Array(numViews * hw).fill(3.0)
    const rgbFrames = new Uint8Array(numViews * hw * 3)
    for (let i = 0; i < numViews * hw; i++) {
      rgbFrames[i * 3] = 200
      rgbFrames[i * 3 + 1] = 120
      rgbFrames[i * 3 + 2] = 80
    }

    // View 0 at origin (w2c = I); View 1 translated +0.2 in world X (w2c tx = -0.2)
    const extrinsics = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      1, 0, 0, -0.2,
      0, 1, 0, 0,
      0, 0, 1, 0,
    ])
    const intrinsics = new Float32Array([
      20, 0, 8,
      0, 20, 8,
      0, 0, 1,
      20, 0, 8,
      0, 20, 8,
      0, 0, 1,
    ])

    const res = depthViewsToGaussianPly({
      numViews,
      width,
      height,
      depths,
      confidences,
      extrinsics,
      intrinsics,
      rgbFrames,
      confDropPercentile: 0,
    })

    assert.ok(res.splatCount > 100 && res.splatCount <= numViews * hw)
    assert.equal(parsePlyVertexCount(res.plyBytes), res.splatCount)
    assert.equal(isPlyOpenGlYUp(res.plyBytes), true)
    assert.equal(res.cameraTrajectory.length, 2)
    // Camera 1 should be +0.2 to the right of Camera 0 in OpenGL world X
    const dxCam = res.cameraTrajectory[1][0] - res.cameraTrajectory[0][0]
    assert.ok(Math.abs(dxCam - 0.2) < 1e-4, `expected dxCam ~0.2, got ${dxCam}`)

    // Verify anisotropic scale: normal thickness (scale_2) < tangent radius (scale_0)
    const headerEnd = new TextDecoder().decode(res.plyBytes).indexOf('end_header\n')
    const dataOffset = headerEnd + 'end_header\n'.length
    const dv = new DataView(
      res.plyBytes.buffer,
      res.plyBytes.byteOffset + dataOffset,
    )
    const logS0 = dv.getFloat32(28, true)
    const logS2 = dv.getFloat32(36, true)
    assert.ok(logS2 < logS0, `expected flattened normal logScale (${logS2}) < tangent (${logS0})`)
  })
})

describe('planLocalSplatBudget & selectUniformIndices', () => {
  it('keeps iOS ViT token budget compact and dimensions multiples of 14', () => {
    const ios = planLocalSplatBudget({
      availableViews: 16,
      aspectRatio: 4 / 3,
      isIOS: true,
      isMobile: true,
      preferFallback: true,
      highDetail: false,
    })
    assert.ok(ios.maxViews <= 6)
    assert.equal(ios.width % 14, 0)
    assert.equal(ios.height % 14, 0)
    const tokens = ios.maxViews * (ios.width / 14) * (ios.height / 14)
    assert.ok(tokens <= 1_400, `expected iOS tokens <= 1400, got ${tokens}`)
  })

  it('spans first and last views uniformly when subsampling keyframes', () => {
    assert.deepEqual(selectUniformIndices(16, 6), [0, 3, 6, 9, 12, 15])
    assert.deepEqual(selectUniformIndices(4, 8), [0, 1, 2, 3])
    assert.deepEqual(selectUniformIndices(5, 1), [2])
  })
})

describe('PLY header helpers', () => {
  it('reads element vertex count and OpenGL Y-up comment from PLY headers', () => {
    const opencvHeader = new TextEncoder().encode(
      'ply\nformat binary_little_endian 1.0\nelement vertex 418920\nproperty float x\nend_header\n',
    )
    assert.equal(parsePlyVertexCount(opencvHeader), 418920)
    assert.equal(isPlyOpenGlYUp(opencvHeader), false)

    const openglHeader = new TextEncoder().encode(
      'ply\nformat binary_little_endian 1.0\ncomment coordinate_system opengl_y_up\nelement vertex 1024\nend_header\n',
    )
    assert.equal(parsePlyVertexCount(openglHeader), 1024)
    assert.equal(isPlyOpenGlYUp(openglHeader), true)

    assert.equal(parsePlyVertexCount(new Uint8Array([1, 2, 3, 4])), undefined)
    assert.equal(isPlyOpenGlYUp(new Uint8Array([1, 2, 3, 4])), false)
  })
})
