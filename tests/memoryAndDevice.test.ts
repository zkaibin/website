import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  fetchBinarySingleBuffer,
  releaseCanvas,
} from '../src/lib/memory.ts'
import { buildDeviceProfile, tierForProfile } from '../src/lib/device.ts'
import {
  canRunTripoSR,
  tripoBatchSizeFor,
  tripoResolutionFor,
  tripoSlabCellsFor,
  tripoTextureSizesFor,
} from '../src/lib/tripoSR.ts'
import { canUseBiRefNet, canUseRmbg14, preferredMatteKind } from '../src/lib/matte.ts'
import { encodeGlb, srgbToLinear, tripoToYUp } from '../src/lib/glbEncode.ts'

describe('memory hygiene utilities', () => {
  it('releaseCanvas zeroes width and height safely', () => {
    const fakeCanvas = { width: 1024, height: 768 }
    releaseCanvas(fakeCanvas)
    assert.equal(fakeCanvas.width, 0)
    assert.equal(fakeCanvas.height, 0)
    assert.doesNotThrow(() => releaseCanvas(null))
    assert.doesNotThrow(() => releaseCanvas(undefined))
  })

  it('fetchBinarySingleBuffer streams known Content-Length into one exact buffer', async () => {
    const payload = new Uint8Array(1000)
    for (let i = 0; i < payload.length; i++) payload[i] = i & 255

    const mockFetch: typeof fetch = async () => {
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(payload.slice(0, 300))
          controller.enqueue(payload.slice(300, 750))
          controller.enqueue(payload.slice(750, 1000))
          controller.close()
        },
      })
      return new Response(stream, {
        status: 200,
        headers: { 'content-length': String(payload.byteLength) },
      })
    }

    const progress: Array<[number, number]> = []
    const out = await fetchBinarySingleBuffer(
      'https://example.test/weights.bin',
      undefined,
      (r, t) => progress.push([r, t]),
      mockFetch,
    )

    assert.equal(out.byteLength, payload.byteLength)
    assert.deepEqual(Array.from(out), Array.from(payload))
    assert.deepEqual(progress, [
      [300, 1000],
      [750, 1000],
      [1000, 1000],
    ])
  })

  it('fetchBinarySingleBuffer handles unknown Content-Length and oversize streams', async () => {
    const payload = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

    // Unknown Content-Length
    const noLenFetch: typeof fetch = async () => {
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(payload.slice(0, 4))
          controller.enqueue(payload.slice(4))
          controller.close()
        },
      })
      return new Response(stream, { status: 200 })
    }
    const out1 = await fetchBinarySingleBuffer(
      'https://example.test/nolen',
      undefined,
      undefined,
      noLenFetch,
    )
    assert.deepEqual(Array.from(out1), Array.from(payload))

    // Declared Content-Length smaller than actual bytes
    const shortLenFetch: typeof fetch = async () => {
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(payload.slice(0, 5))
          controller.enqueue(payload.slice(5))
          controller.close()
        },
      })
      return new Response(stream, {
        status: 200,
        headers: { 'content-length': '4' },
      })
    }
    const out2 = await fetchBinarySingleBuffer(
      'https://example.test/shortlen',
      undefined,
      undefined,
      shortLenFetch,
    )
    assert.deepEqual(Array.from(out2), Array.from(payload))
  })
})

describe('iPhone Safari vs Desktop profile parity', () => {
  const iphoneProfile = buildDeviceProfile({
    userAgent:
      'Mozilla/5.0 (iPhone; CPU iPhone OS 18_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Mobile/15E148 Safari/604.1',
    maxTouchPoints: 5,
    innerWidth: 390,
    hasWebGPU: true,
    webgpuSoftware: false,
    deviceMemoryGb: null,
  })

  const desktopProfile = buildDeviceProfile({
    userAgent:
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    maxTouchPoints: 0,
    innerWidth: 1440,
    hasWebGPU: true,
    webgpuSoftware: false,
    deviceMemoryGb: 8,
  })

  it('configures iPhone Safari for serialized chunked desktop-quality parity', () => {
    assert.equal(iphoneProfile.isIOS, true)
    assert.equal(iphoneProfile.useTiledDepth, true)
    assert.equal(iphoneProfile.lazyDepth, true)
    assert.equal(iphoneProfile.useIsolatedWorkers, true)
    assert.equal(iphoneProfile.disposeModelsAfterUse, true)
    assert.equal(iphoneProfile.forceWasmML, true)
    // Desktop-parity quality targets
    assert.equal(iphoneProfile.inferenceLongEdge, desktopProfile.inferenceLongEdge)
    assert.equal(iphoneProfile.meshGrid, desktopProfile.meshGrid)
    assert.equal(tierForProfile(iphoneProfile), 'quality')
    assert.equal(canRunTripoSR(iphoneProfile), true)
    // BiRefNet Lite 512 fp16 peaks at ~2,138 MB WASM; iOS avoids it and uses RMBG-1.4 int8 (~547 MB WASM).
    assert.equal(canUseBiRefNet(iphoneProfile), false)
    assert.equal(canUseBiRefNet(desktopProfile), true)
    assert.equal(canUseRmbg14(iphoneProfile), true)
    assert.equal(preferredMatteKind(iphoneProfile), 'rmbg-1.4')
    assert.equal(preferredMatteKind(desktopProfile), 'rmbg-1.4')
    assert.equal(tripoResolutionFor(iphoneProfile), 256)
    assert.equal(tripoResolutionFor(desktopProfile), 256)
    // Tighter serialized chunk sizes on iOS
    assert.ok(iphoneProfile.depthTileEdge < desktopProfile.depthTileEdge)
    assert.ok(tripoSlabCellsFor(iphoneProfile) < tripoSlabCellsFor(desktopProfile))
    assert.ok(tripoBatchSizeFor(iphoneProfile) < tripoBatchSizeFor(desktopProfile))
    assert.deepEqual(tripoTextureSizesFor(iphoneProfile), { projSize: 1024, atlasSize: 1024 })

    // Explicit ?ep=webgpu override flips forceWasmML for testing on iOS 26
    const iosWebGpuOverride = buildDeviceProfile({
      userAgent:
        'Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1',
      maxTouchPoints: 5,
      innerWidth: 390,
      hasWebGPU: true,
      webgpuSoftware: false,
      deviceMemoryGb: null,
      epOverride: 'webgpu',
    })
    assert.equal(iosWebGpuOverride.forceWasmML, false)
  })

  it('keeps desktop fast single-pass WebGPU path intact', () => {
    assert.equal(desktopProfile.isIOS, false)
    assert.equal(desktopProfile.useTiledDepth, false)
    assert.equal(desktopProfile.lazyDepth, false)
    assert.equal(desktopProfile.useIsolatedWorkers, true)
    assert.equal(desktopProfile.forceWasmML, false)
    assert.equal(tierForProfile(desktopProfile), 'quality')
    assert.equal(desktopProfile.maxTextureEdge, 3072)
    assert.deepEqual(tripoTextureSizesFor(desktopProfile), { projSize: 2048, atlasSize: 2048 })
    assert.equal(desktopProfile.meshGrid, 256)
  })
})

describe('GLB export and coordinate transform', () => {
  it('rotates TripoSR coords to Y-up, converts sRGB to linear, and encodes valid GLB', () => {
    const oriented = tripoToYUp({
      positions: new Float32Array([1, 2, 3, -1, 0, 1, 0, 1, -1]),
      colors: new Float32Array([0.5, 1, 0, 0.5, 0.5, 0.5, 1, 0, 0]),
      indices: new Uint32Array([0, 1, 2]),
    })
    // (x, y, z) -> (y, z, x)
    assert.deepEqual(Array.from(oriented.positions.slice(0, 3)), [2, 3, 1])
    assert.ok(Math.abs(oriented.colors[0]! - srgbToLinear(0.5)) < 1e-6)

    const buf = encodeGlb(oriented)
    const view = new DataView(buf)
    assert.equal(view.getUint32(0, true), 0x46546c67) // glTF
    assert.equal(view.getUint32(4, true), 2)
    assert.equal(view.getUint32(8, true), buf.byteLength)
  })
})
