import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  PHOTO3D_MAX_AUX_VIEWS,
  PHOTO3D_VIDEO_FRAME_BUDGET,
  classifyPhoto3dUpload,
} from '../src/lib/multiViewIngest.ts'

describe('multiViewIngest', () => {
  it('exposes bounded aux / video frame budgets for Photo→GLB', () => {
    assert.equal(PHOTO3D_MAX_AUX_VIEWS, 3)
    assert.ok(PHOTO3D_VIDEO_FRAME_BUDGET >= 4)
    assert.ok(PHOTO3D_VIDEO_FRAME_BUDGET <= 16)
  })

  it('classifies an empty selection as unsupported', async () => {
    const summary = await classifyPhoto3dUpload([])
    assert.equal(summary.kind, 'unsupported')
    assert.equal(summary.photoFiles.length, 0)
  })

  it('classifies a JPEG photo burst as photos', async () => {
    const files = [
      new File([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], 'front.jpg', {
        type: 'image/jpeg',
      }),
      new File([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], 'back.jpg', {
        type: 'image/jpeg',
      }),
      new File([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], 'side.jpg', {
        type: 'image/jpeg',
      }),
    ]
    const summary = await classifyPhoto3dUpload(files)
    assert.equal(summary.kind, 'photos')
    assert.equal(summary.photoFiles.length, 3)
  })

  it('classifies an mp4 as video', async () => {
    const files = [
      new File([new Uint8Array(32)], 'orbit.mp4', { type: 'video/mp4' }),
    ]
    const summary = await classifyPhoto3dUpload(files)
    assert.equal(summary.kind, 'video')
    assert.ok(summary.videoFile)
    assert.equal(summary.videoFile!.name, 'orbit.mp4')
  })

  it('rejects 3DGS splat uploads with a Space-tab hint', async () => {
    // Extension-only .spz (gzip magic optional) — Space classifier maps via SPLAT_EXT_MAP.
    const files = [
      new File([new Uint8Array(8)], 'scene.spz', {
        type: 'application/octet-stream',
      }),
    ]
    const summary = await classifyPhoto3dUpload(files)
    assert.equal(summary.kind, 'unsupported')
    assert.match(summary.notice ?? '', /3D Space/i)
  })
})

