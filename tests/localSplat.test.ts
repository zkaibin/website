import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  basisToQuaternion,
  buildAlignedSceneGeometry,
  classifySecondaryPointAgainstHero,
  computeAngularSpanDegrees,
  computeBaselineRatio,
  computeCameraYawDegrees,
  computeDepthAdaptiveCellKey,
  computeHeroFovY,
  depthViewsToGaussianPly,
  invertAffine44,
  isPlyOpenGlYUp,
  LN_SCALE_2DGS_ZERO,
  orderSecondaryViewIndicesByYaw,
  parsePlyCameraMeta,
  parsePlyVertexCount,
  permuteMultiViewDa3Buffers,
  recommendedNavModeForBaseline,
  shouldEnableWideCoverage,
  StreamingDisocclusionAccumulator,
} from '../src/space/depthViewsToGaussianPly'
import { buildHeroTearMask } from '../src/space/heroDepthRefine'
import {
  planLocalSplatBudget,
  selectUniformIndices,
} from '../src/space/localSplat'
import { computeSafeAttentionChunks } from '../src/lib/onnxAttentionChunker'

describe('invertAffine44 & basisToQuaternion', () => {
  it('inverts a rigid rotation + translation matrix accurately', () => {
    const m = new Float64Array([
      0, -1, 0, 2,
      1, 0, 0, -3,
      0, 0, 1, 4,
      0, 0, 0, 1,
    ])
    const inv = invertAffine44(m)
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        let sum = 0
        for (let k = 0; k < 4; k++) sum += m[r * 4 + k]! * inv[k * 4 + c]!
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

    const q2 = basisToQuaternion(0, 0, -1, 0, 1, 0, 1, 0, 0)
    assert.ok(Math.abs(Math.hypot(...q2) - 1) < 1e-6)
  })
})

describe('Camera FOV, baseline & nav defaults', () => {
  it('computes vertical FOV from camera intrinsics fy and clamps outliers', () => {
    // fy = height / (2 * tan(30°)) => fovY = 60°
    const fy60 = 200 / (2 * Math.tan((30 * Math.PI) / 180))
    assert.ok(Math.abs(computeHeroFovY(fy60, 200) - 60) < 0.05)
    assert.equal(computeHeroFovY(10_000, 100), 25)
    assert.equal(computeHeroFovY(10, 1000), 80)
  })

  it('selects orbit/parallax default for narrow-baseline Live Photos and walk for panning videos', () => {
    const livePhotoTraj: Array<[number, number, number]> = [
      [0, 0, 0],
      [0.08, 0, 0],
      [0.15, 0.02, 0],
    ]
    const liveRatio = computeBaselineRatio(livePhotoTraj, 2.0)
    assert.ok(liveRatio < 0.25)
    assert.equal(recommendedNavModeForBaseline(liveRatio), 'orbit')

    const panTraj: Array<[number, number, number]> = [
      [0, 0, 0],
      [0.6, 0, 0],
      [1.2, 0, -0.2],
    ]
    const panRatio = computeBaselineRatio(panTraj, 2.0)
    assert.ok(panRatio >= 0.25)
    assert.equal(recommendedNavModeForBaseline(panRatio), 'walk')
  })

  it('measures camera yaw / angular span and enables wide-orbit coverage for multi-photo walk-arounds', () => {
    assert.ok(Math.abs(computeCameraYawDegrees([0, 0, 0], [0, 0, -2]) - 0) < 1e-6)
    assert.ok(Math.abs(computeCameraYawDegrees([2, 0, -2], [0, 0, -2]) - 90) < 1e-4)
    assert.ok(Math.abs(computeCameraYawDegrees([-2, 0, -2], [0, 0, -2]) + 90) < 1e-4)

    const walkAround: Array<[number, number, number]> = [
      [0, 0, 0],
      [1.2, 0, -0.4],
      [2.0, 0, -1.2],
      [2.2, 0, -2.4],
    ]
    const span = computeAngularSpanDegrees(walkAround, [0, 0, -2])
    assert.ok(span > 45, `expected wide angular span, got ${span}`)
    assert.equal(
      shouldEnableWideCoverage({
        baselineRatio: 0.18,
        angularSpanDeg: span,
        numViews: 4,
        isPhotoBurst: true,
      }),
      true,
    )
    assert.equal(
      shouldEnableWideCoverage({
        baselineRatio: 0.05,
        angularSpanDeg: 12,
        numViews: 3,
        isPhotoBurst: false,
      }),
      false,
    )
    assert.equal(
      shouldEnableWideCoverage({
        baselineRatio: 0.16,
        angularSpanDeg: 32,
        numViews: 7,
        isPhotoBurst: true,
      }),
      true,
    )
    assert.equal(recommendedNavModeForBaseline(0.1, 60), 'walk')
  })

  it('orders secondary views by yaw and permutes DA3 buffers while keeping Hero at slot 0', () => {
    const cams: Array<[number, number, number]> = [
      [0, 0, 0], // Hero · 0°
      [2, 0, -2], // +90°
      [-2, 0, -2], // -90°
      [0.5, 0, -0.2], // small +yaw (~15°)
    ]
    const order = orderSecondaryViewIndicesByYaw(cams, [0, 0, -2])
    assert.equal(order[0], 0)
    // Secondary ascending yaw: -90° (2), ~15° (3), +90° (1)
    assert.deepEqual(order, [0, 2, 3, 1])

    const pixels = 4
    const depths = new Float32Array([
      1, 1, 1, 1, // v0
      2, 2, 2, 2, // v1
      3, 3, 3, 3, // v2
      4, 4, 4, 4, // v3
    ])
    const conf = new Float32Array(depths.length).fill(1)
    const extrinsics = new Float32Array(4 * 12)
    const intrinsics = new Float32Array(4 * 9)
    for (let v = 0; v < 4; v++) {
      extrinsics[v * 12] = v + 1
      intrinsics[v * 9] = (v + 1) * 10
    }
    const permuted = permuteMultiViewDa3Buffers({
      order,
      pixelsPerView: pixels,
      depths,
      confidences: conf,
      extrinsics,
      intrinsics,
    })
    assert.deepEqual([...permuted.depths], [1, 1, 1, 1, 3, 3, 3, 3, 4, 4, 4, 4, 2, 2, 2, 2])
    assert.equal(permuted.extrinsics[0], 1)
    assert.equal(permuted.extrinsics[12], 3)
    assert.equal(permuted.extrinsics[24], 4)
    assert.equal(permuted.extrinsics[36], 2)
    assert.equal(permuted.intrinsics[0], 10)
    assert.equal(permuted.intrinsics[9], 30)
  })
})

describe('Depth-adaptive deduplication & Hero visibility/ghost gating', () => {
  it('quantizes close foreground points more finely than distant background points', () => {
    // Two nearby foreground points at z=-0.6 (0.008 apart) should land in distinct cells
    const fgA = computeDepthAdaptiveCellKey(0, 0, -0.6, 2.0, 250)
    const fgB = computeDepthAdaptiveCellKey(0.008, 0, -0.6, 2.0, 250)
    assert.notEqual(fgA, fgB)

    // Two distant background points at z=-8.0 (0.008 apart) should merge into the same cell
    const bgA = computeDepthAdaptiveCellKey(0, 0, -8.0, 2.0, 250)
    const bgB = computeDepthAdaptiveCellKey(0.008, 0, -8.0, 2.0, 250)
    assert.equal(bgA, bgB)
  })

  it('classifies secondary points into hero-visible, disoccluded, dynamic-ghost, out-of-frustum, and tear-fill', () => {
    const w = 16
    const h = 16
    const heroDepth = new Float32Array(w * h).fill(2.0)
    // Add a sharp cliff on the far right (x >= 12) so center (x=8) stays clean interior FG
    for (let y = 0; y < h; y++) {
      for (let x = 12; x < w; x++) {
        heroDepth[y * w + x] = 4.0
      }
    }
    const heroTearMask = buildHeroTearMask(heroDepth, w, h, 1.12)
    const K = { fxNorm: 1.0, fyNorm: 1.0, cxNorm: 0.5, cyNorm: 0.5 }

    // Same surface as Hero (z = 2.0 at center) -> hero-visible
    assert.equal(
      classifySecondaryPointAgainstHero({
        wx: 0,
        wy: 0,
        wz: -2.0,
        heroDepth,
        heroTearMask,
        heroWidth: w,
        heroHeight: h,
        heroIntrinsicsNorm: K,
      }),
      'hero-visible',
    )

    // Landing on the Hero cliff tear edge (x=12 -> u=0.8 -> wx = (0.8-0.5)*4.0 = 1.2, z=4.0) -> hero-tear-fill
    assert.equal(
      classifySecondaryPointAgainstHero({
        wx: 1.2,
        wy: 0,
        wz: -4.0,
        heroDepth,
        heroTearMask,
        heroWidth: w,
        heroHeight: h,
        heroIntrinsicsNorm: K,
      }),
      'hero-tear-fill',
    )

    // Behind Hero foreground (z = 3.2 > 2.0) -> disoccluded
    assert.equal(
      classifySecondaryPointAgainstHero({
        wx: 0,
        wy: 0,
        wz: -3.2,
        heroDepth,
        heroTearMask,
        heroWidth: w,
        heroHeight: h,
        heroIntrinsicsNorm: K,
      }),
      'disoccluded',
    )

    // Floating in front of Hero (z = 1.4 < 2.0 * 0.92) -> dynamic-ghost (moving subject!)
    assert.equal(
      classifySecondaryPointAgainstHero({
        wx: 0,
        wy: 0,
        wz: -1.4,
        heroDepth,
        heroTearMask,
        heroWidth: w,
        heroHeight: h,
        heroIntrinsicsNorm: K,
      }),
      'dynamic-ghost',
    )

    // Outside Hero frustum (wx = +5 at z = 2.0) -> out-of-frustum
    assert.equal(
      classifySecondaryPointAgainstHero({
        wx: 5.0,
        wy: 0,
        wz: -2.0,
        heroDepth,
        heroTearMask,
        heroWidth: w,
        heroHeight: h,
        heroIntrinsicsNorm: K,
      }),
      'out-of-frustum',
    )

    // Behind Hero camera -> behind-camera
    assert.equal(
      classifySecondaryPointAgainstHero({
        wx: 0,
        wy: 0,
        wz: 1.0,
        heroDepth,
        heroTearMask,
        heroWidth: w,
        heroHeight: h,
        heroIntrinsicsNorm: K,
      }),
      'behind-camera',
    )
  })

  it('streams secondary frames, rejects Hero-visible & ghost pixels, keeps disocclusions, and builds pure-2DGS export', () => {
    const w = 16
    const h = 16
    const hw = w * h
    const depths = new Float32Array(2 * hw)
    // View 0 (Hero): uniform wall at z=2.0
    depths.fill(2.0, 0, hw)
    // View 1 (shifted right +0.3): left half has disoccluded background z=3.2, right half matches Hero z=2.0
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        depths[hw + y * w + x] = x < 8 ? 3.2 : 2.0
      }
    }
    const confidences = new Float32Array(2 * hw).fill(4.0)
    const extrinsics = new Float32Array([
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
      1, 0, 0, -0.3, 0, 1, 0, 0, 0, 0, 1, 0,
    ])
    const intrinsics = new Float32Array([
      16, 0, 8, 0, 16, 8, 0, 0, 1,
      16, 0, 8, 0, 16, 8, 0, 0, 1,
    ])

    const heroDepth = depths.subarray(0, hw)
    const heroTearMask = buildHeroTearMask(heroDepth, w, h, 1.12)
    const geo = buildAlignedSceneGeometry({
      numViews: 2,
      da3Width: w,
      da3Height: h,
      depths,
      confidences,
      extrinsics,
      intrinsics,
      heroDepth,
      heroDepthWidth: w,
      heroDepthHeight: h,
    })

    const acc = new StreamingDisocclusionAccumulator({
      geometry: geo,
      heroDepth,
      heroTearMask,
      heroWidth: w,
      heroHeight: h,
      maxSplats: 10_000,
      use2DGS: true,
    })

    const secRgba = new Uint8ClampedArray(32 * 32 * 4).fill(200)
    acc.ingestSecondaryFrame({
      viewIndex: 1,
      frameRgba: secRgba,
      frameWidth: 32,
      frameHeight: 32,
      da3Depth: depths.subarray(hw, 2 * hw),
      da3Conf: confidences.subarray(hw, 2 * hw),
      da3Width: w,
      da3Height: h,
      sharpnessWeight: 1.0,
    })

    assert.ok(acc.stats.disoccluded > 0, 'Expected disoccluded background splats to be kept')
    assert.ok(acc.stats.rejectedHeroVisible > 0, 'Expected Hero-visible pixels to be skipped')

    const hybrid = acc.finalizeHybridPly()
    assert.ok(hybrid.splatCount > 0)
    assert.equal(parsePlyVertexCount(hybrid.plyBytes), hybrid.splatCount)

    // Wide-coverage with a strongly side-looking camera should emit Hero-overlapping backups
    const sideDepths = new Float32Array(2 * hw)
    sideDepths.fill(2.0, 0, hw)
    sideDepths.fill(2.0, hw, 2 * hw)
    const sideExt = new Float32Array([
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
      // ~40° yaw: camera translated along +X and slightly forward
      1, 0, 0, -1.2, 0, 1, 0, 0, 0, 0, 1, 0.4,
    ])
    const sideGeo = buildAlignedSceneGeometry({
      numViews: 2,
      da3Width: w,
      da3Height: h,
      depths: sideDepths,
      confidences,
      extrinsics: sideExt,
      intrinsics,
      heroDepth,
      heroDepthWidth: w,
      heroDepthHeight: h,
    })
    const wideAcc = new StreamingDisocclusionAccumulator({
      geometry: {
        ...sideGeo,
        baselineRatio: Math.max(0.3, sideGeo.baselineRatio),
        angularSpanDeg: Math.max(50, sideGeo.angularSpanDeg),
      },
      heroDepth,
      heroTearMask,
      heroWidth: w,
      heroHeight: h,
      maxSplats: 10_000,
      use2DGS: true,
      wideCoverageMode: true,
      rejectColorInconsistentGhosts: false,
    })
    wideAcc.ingestSecondaryFrame({
      viewIndex: 1,
      frameRgba: secRgba,
      frameWidth: 32,
      frameHeight: 32,
      da3Depth: sideDepths.subarray(hw, 2 * hw),
      da3Conf: confidences.subarray(hw, 2 * hw),
      da3Width: w,
      da3Height: h,
      sharpnessWeight: 1.0,
    })
    assert.ok(
      wideAcc.stats.wideAngleBackup + wideAcc.stats.outOfFrustum + wideAcc.stats.disoccluded >
        0,
      'Wide-coverage mode should emit side-angle / out-of-frustum / disocclusion surfels',
    )

    const heroRgba = new Uint8ClampedArray(32 * 32 * 4).fill(180)
    const exported = acc.buildPure2DgsExportPly({
      heroRgba,
      heroRgbWidth: 32,
      heroRgbHeight: 32,
      maxExportSplats: 10_000,
    })
    assert.ok(
      exported.splatCount > hybrid.splatCount,
      'Pure-2DGS export should include both high-res Hero surfels and disocclusion splats',
    )
  })
})

describe('depthViewsToGaussianPly', () => {
  it('fuses two overlapping views into surface-aligned 2DGS PLY and recovers exact Hero framing', () => {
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
    assert.ok(res.heroFovY >= 25 && res.heroFovY <= 80)
    assert.equal(res.heroLookTarget[0], res.heroPosition[0])
    assert.equal(res.heroLookTarget[1], res.heroPosition[1])
    assert.ok(res.heroLookTarget[2] < res.heroPosition[2])

    const dxCam = res.cameraTrajectory[1]![0] - res.cameraTrajectory[0]![0]
    assert.ok(Math.abs(dxCam - 0.2) < 1e-4, `expected dxCam ~0.2, got ${dxCam}`)

    // Verify 2DGS flattened normal scale (LN_SCALE_2DGS_ZERO = -32 < tangent)
    const headerEnd = new TextDecoder().decode(res.plyBytes).indexOf('end_header\n')
    const dataOffset = headerEnd + 'end_header\n'.length
    const dv = new DataView(
      res.plyBytes.buffer,
      res.plyBytes.byteOffset + dataOffset,
    )
    const logS0 = dv.getFloat32(28, true)
    const logS2 = dv.getFloat32(36, true)
    assert.equal(logS2, LN_SCALE_2DGS_ZERO)
    assert.ok(logS2 < logS0)
  })
})

describe('planLocalSplatBudget, Q-chunking & selectUniformIndices', () => {
  it('raises iOS DA3 resolution via Q-chunked attention while staying patch-aligned and safe', () => {
    const ios = planLocalSplatBudget({
      availableViews: 16,
      aspectRatio: 4 / 3,
      isIOS: true,
      isMobile: true,
      preferFallback: true,
      highDetail: false,
      isVideoClip: true,
    })
    assert.ok(ios.maxViews <= 6)

    const photoBurst = planLocalSplatBudget({
      availableViews: 7,
      aspectRatio: 4 / 3,
      isIOS: false,
      isMobile: false,
      preferFallback: false,
      highDetail: false,
      isVideoClip: false,
    })
    const videoBudget = planLocalSplatBudget({
      availableViews: 7,
      aspectRatio: 4 / 3,
      isIOS: false,
      isMobile: false,
      preferFallback: false,
      highDetail: false,
      isVideoClip: true,
    })
    assert.ok(
      photoBurst.maxViews >= videoBudget.maxViews,
      'Photo bursts should reserve at least as many views as video clips',
    )
    assert.ok(
      photoBurst.maxSplats >= videoBudget.maxSplats,
      'Photo bursts should allow a denser splat budget for orbit coverage',
    )
    assert.ok(ios.width >= 280, `expected higher Q-chunked iOS width >= 280, got ${ios.width}`)
    assert.equal(ios.width % 14, 0)
    assert.equal(ios.height % 14, 0)
    const tokens = ios.maxViews * (ios.width / 14) * (ios.height / 14)
    assert.ok(tokens <= 2_900, `expected iOS tokens <= 2900, got ${tokens}`)
    assert.ok(ios.attentionChunks >= 8)

    // Verify ONNX opset-18 Split(num_outputs=K) safety across typical resolutions
    for (const [w, h] of [
      [224, 168],
      [336, 252],
      [392, 294],
      [448, 336],
      [112, 112],
    ]) {
      const k = computeSafeAttentionChunks(w, h)
      const minPatches = (w / 14) * (h / 14)
      assert.ok(
        (k - 1) * Math.ceil((minPatches + 8) / k) < minPatches,
        `unsafe chunk count k=${k} for ${w}x${h} (${minPatches} patches)`,
      )
    }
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

  it('round-trips Photo3D Hero camera framing comments from exported PLY headers', () => {
    const header = new TextEncoder().encode(
      [
        'ply',
        'format binary_little_endian 1.0',
        'comment coordinate_system opengl_y_up',
        'comment photo3d_hero_pos 0.12500 -0.05000 2.40000',
        'comment photo3d_hero_target 0.12500 -0.05000 0.40000',
        'comment photo3d_hero_fov 52.500',
        'comment photo3d_baseline_ratio 0.08000',
        'element vertex 512',
        'end_header\n',
      ].join('\n'),
    )
    const meta = parsePlyCameraMeta(header)
    assert.ok(meta)
    assert.deepEqual(meta.heroPosition, [0.125, -0.05, 2.4])
    assert.deepEqual(meta.heroLookTarget, [0.125, -0.05, 0.4])
    assert.equal(meta.heroFovY, 52.5)
    assert.equal(meta.baselineRatio, 0.08)

    const plainHeader = new TextEncoder().encode(
      'ply\nformat binary_little_endian 1.0\nelement vertex 10\nend_header\n',
    )
    assert.equal(parsePlyCameraMeta(plainHeader), undefined)
  })
})
