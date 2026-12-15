/**
 * Face box + 106-point landmarks (on-device) used to anchor the head outline.
 * Detector: UltraFace RFB-320 (MIT). Landmarks: face-landmarks-2d-106 fp32 (Apache-2.0).
 * Mirrors server/photo3d_api/face.py. Any failure returns null and the plain outline is kept.
 */

import { fetchBinarySingleBuffer } from './memory'

const DETECTOR_URL =
  'https://huggingface.co/wide-video/ultraface-v0.0.0/resolve/main/version-RFB-320_simplified_fixed.onnx'
const LANDMARK_URL =
  'https://huggingface.co/kunkunlin1221/face-landmarks-2d-106_mbv1/resolve/main/coordinate_reg_mbv1_fp32.onnx'
const DETECTOR_MIN_SCORE = 0.85
const LANDMARK_CROP = 192
const CONTOUR_COUNT = 33

type OrtModule = typeof import('onnxruntime-web/webgpu')
type Session = import('onnxruntime-web').InferenceSession

export interface SubjectFrame {
  x0: number
  y0: number
  framed: number
}

export interface DetectedFaceBox {
  x1: number
  y1: number
  x2: number
  y2: number
  score: number
}

let sessionsPromise: Promise<{ det: Session; lm: Session }> | null = null
let detectorPromise: Promise<Session> | null = null

async function loadSessions(): Promise<{ det: Session; lm: Session }> {
  if (!sessionsPromise) {
    sessionsPromise = (async () => {
      const ort: OrtModule = await import('onnxruntime-web/webgpu')
      try {
        ort.env.wasm.numThreads = 1
        ort.env.wasm.proxy = false
      } catch {
        /* ignore */
      }
      const [detBytes, lmBytes] = await Promise.all([
        fetchBinarySingleBuffer(DETECTOR_URL, undefined),
        fetchBinarySingleBuffer(LANDMARK_URL, undefined),
      ])
      const det = await ort.InferenceSession.create(detBytes, { executionProviders: ['wasm'] })
      const lm = await ort.InferenceSession.create(lmBytes, { executionProviders: ['wasm'] })
      detectorPromise = Promise.resolve(det)
      return { det, lm }
    })()
    sessionsPromise.catch(() => {
      sessionsPromise = null
      detectorPromise = null
    })
  }
  return sessionsPromise
}

async function loadDetector(): Promise<Session> {
  if (detectorPromise) return detectorPromise
  detectorPromise = (async () => {
    const ort: OrtModule = await import('onnxruntime-web/webgpu')
    try {
      ort.env.wasm.numThreads = 1
      ort.env.wasm.proxy = false
    } catch {
      /* ignore */
    }
    const detBytes = await fetchBinarySingleBuffer(DETECTOR_URL, undefined)
    return ort.InferenceSession.create(detBytes, { executionProviders: ['wasm'] })
  })()
  detectorPromise.catch(() => {
    detectorPromise = null
  })
  return detectorPromise
}

function canvasRgb(source: CanvasImageSource, w: number, h: number): Uint8ClampedArray {
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  try {
    const ctx = c.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw new Error('2D canvas unavailable for face detection.')
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(source, 0, 0, w, h)
    return ctx.getImageData(0, 0, w, h).data
  } finally {
    c.width = 0
    c.height = 0
  }
}

/**
 * Detect the highest-confidence face with UltraFace RFB-320.
 * Returns axis-aligned box in source pixel coordinates, or null.
 */
export async function detectLargestFace(
  source: HTMLCanvasElement,
): Promise<DetectedFaceBox | null> {
  try {
    const det = await loadDetector()
    const ort = (await import('onnxruntime-web/webgpu')) as OrtModule
    const sw = source.width
    const sh = source.height
    const small = canvasRgb(source, 320, 240)
    const detInput = new Float32Array(3 * 240 * 320)
    for (let i = 0; i < 240 * 320; i++) {
      detInput[i] = (small[i * 4]! - 127) / 128
      detInput[240 * 320 + i] = (small[i * 4 + 1]! - 127) / 128
      detInput[2 * 240 * 320 + i] = (small[i * 4 + 2]! - 127) / 128
    }
    const detOut = await det.run({
      [det.inputNames[0]!]: new ort.Tensor('float32', detInput, [1, 3, 240, 320]),
    })
    const scores = detOut[det.outputNames[0]!]!.data as Float32Array
    const boxes = detOut[det.outputNames[1]!]!.data as Float32Array
    let best = 0
    for (let i = 1; i < scores.length / 2; i++) {
      if (scores[i * 2 + 1]! > scores[best * 2 + 1]!) best = i
    }
    const score = scores[best * 2 + 1]!
    if (score < DETECTOR_MIN_SCORE) return null
    return {
      x1: boxes[best * 4]! * sw,
      y1: boxes[best * 4 + 1]! * sh,
      x2: boxes[best * 4 + 2]! * sw,
      y2: boxes[best * 4 + 3]! * sh,
      score,
    }
  } catch {
    return null
  }
}

/**
 * Detect the most confident face on the source canvas and return its first 33 landmark
 * contour points as interleaved (u, v) in the TripoSR projection UV space of `frame`.
 */
export async function detectFaceContourUv(
  source: HTMLCanvasElement,
  frame: SubjectFrame,
): Promise<Float32Array | null> {
  try {
    const { det, lm } = await loadSessions()
    const ort = (await import('onnxruntime-web/webgpu')) as OrtModule
    const sw = source.width
    const sh = source.height

    const small = canvasRgb(source, 320, 240)
    const detInput = new Float32Array(3 * 240 * 320)
    for (let i = 0; i < 240 * 320; i++) {
      detInput[i] = (small[i * 4]! - 127) / 128
      detInput[240 * 320 + i] = (small[i * 4 + 1]! - 127) / 128
      detInput[2 * 240 * 320 + i] = (small[i * 4 + 2]! - 127) / 128
    }
    const detOut = await det.run({
      [det.inputNames[0]!]: new ort.Tensor('float32', detInput, [1, 3, 240, 320]),
    })
    const scores = detOut[det.outputNames[0]!]!.data as Float32Array
    const boxes = detOut[det.outputNames[1]!]!.data as Float32Array
    let best = 0
    for (let i = 1; i < scores.length / 2; i++) {
      if (scores[i * 2 + 1]! > scores[best * 2 + 1]!) best = i
    }
    if (scores[best * 2 + 1]! < DETECTOR_MIN_SCORE) return null

    const bx1 = boxes[best * 4]! * sw
    const by1 = boxes[best * 4 + 1]! * sh
    const bx2 = boxes[best * 4 + 2]! * sw
    const by2 = boxes[best * 4 + 3]! * sh
    const cx = (bx1 + bx2) * 0.5
    const cy = (by1 + by2) * 0.5
    const side = Math.max(bx2 - bx1, by2 - by1) * 1.4
    const left = cx - side * 0.5
    const top = cy - side * 0.5

    const crop = document.createElement('canvas')
    crop.width = LANDMARK_CROP
    crop.height = LANDMARK_CROP
    let lmInput: Float32Array
    try {
      const ctx = crop.getContext('2d', { willReadFrequently: true })
      if (!ctx) throw new Error('2D canvas unavailable for landmarks.')
      ctx.drawImage(source, left, top, side, side, 0, 0, LANDMARK_CROP, LANDMARK_CROP)
      const px = ctx.getImageData(0, 0, LANDMARK_CROP, LANDMARK_CROP).data
      const plane = LANDMARK_CROP * LANDMARK_CROP
      lmInput = new Float32Array(3 * plane)
      for (let i = 0; i < plane; i++) {
        lmInput[i] = px[i * 4]! / 255
        lmInput[plane + i] = px[i * 4 + 1]! / 255
        lmInput[2 * plane + i] = px[i * 4 + 2]! / 255
      }
    } finally {
      crop.width = 0
      crop.height = 0
    }
    const lmOut = await lm.run({
      [lm.inputNames[0]!]: new ort.Tensor('float32', lmInput, [1, 3, LANDMARK_CROP, LANDMARK_CROP]),
    })
    const raw = lmOut[lm.outputNames[0]!]!.data as Float32Array
    const contourUv = new Float32Array(CONTOUR_COUNT * 2)
    const scale = side / LANDMARK_CROP
    for (let k = 0; k < CONTOUR_COUNT; k++) {
      const pxCrop = ((raw[k * 2]! + 1) * 0.5) * LANDMARK_CROP
      const pyCrop = ((raw[k * 2 + 1]! + 1) * 0.5) * LANDMARK_CROP
      const sx = left + pxCrop * scale
      const sy = top + pyCrop * scale
      contourUv[k * 2] = (sx - frame.x0) / frame.framed
      contourUv[k * 2 + 1] = (sy - frame.y0) / frame.framed
    }
    return contourUv
  } catch {
    return null
  }
}
