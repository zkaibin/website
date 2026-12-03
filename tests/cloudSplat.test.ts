import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  extractGlbUrlFromGradioData,
  extractPlyUrlFromGradioData,
  parseGradioSseChunk,
  parsePlyVertexCount,
} from '../src/space/cloudSplat'

describe('parseGradioSseChunk', () => {
  it('parses heartbeat and complete events and preserves trailing partial frames', () => {
    const chunk = [
      'event: heartbeat',
      'data: null',
      '',
      'event: complete',
      'data: ["ok", {"url": "https://example.hf.space/file=scene.ply"}]',
      '',
      'event: partial',
      'data: {"incomp',
    ].join('\n')

    const { events, remainder } = parseGradioSseChunk(chunk)
    assert.equal(events.length, 2)
    assert.equal(events[0].event, 'heartbeat')
    assert.equal(events[0].data, null)
    assert.equal(events[1].event, 'complete')
    assert.ok(Array.isArray(events[1].data))
    assert.ok(remainder.startsWith('event: partial'))
  })
})

describe('extractPlyUrlFromGradioData', () => {
  it('finds the 3DGS .ply URL inside nested Gradio File update payloads', () => {
    const payload = [
      { url: 'https://justinmeans-da3-gaussiansplat.hf.space/gradio_api/file=/tmp/scene.glb' },
      'Reconstruction Success (12 frames).',
      null,
      {
        __type__: 'update',
        visible: true,
        value: {
          path: '/tmp/session/gs_ply/0000.ply',
          url: 'https://justinmeans-da3-gaussiansplat.hf.space/gradio_api/file=/tmp/session/gs_ply/0000.ply',
          orig_name: '0000.ply',
        },
      },
    ]

    const url = extractPlyUrlFromGradioData(
      payload,
      'https://justinmeans-da3-gaussiansplat.hf.space',
    )
    assert.equal(
      url,
      'https://justinmeans-da3-gaussiansplat.hf.space/gradio_api/file=/tmp/session/gs_ply/0000.ply',
    )
  })

  it('normalizes server filesystem paths via /gradio_api/file=', () => {
    const url = extractPlyUrlFromGradioData(
      [{ path: '/tmp/gs_ply/0000.ply' }],
      'https://example.hf.space',
    )
    assert.equal(
      url,
      'https://example.hf.space/gradio_api/file=/tmp/gs_ply/0000.ply',
    )
  })

  it('returns null when no .ply output exists', () => {
    assert.equal(
      extractPlyUrlFromGradioData(['only text', { url: 'https://a.test/mesh.glb' }]),
      null,
    )
  })

  it('extracts scene.glb URLs from official Depth Anything 3 payloads', () => {
    const payload = [
      {
        path: '/tmp/gradio/abc/scene.glb',
        url: 'https://depth-anything-depth-anything-3.hf.space/gradio_api/file=/tmp/gradio/abc/scene.glb',
        orig_name: 'scene.glb',
      },
      'Reconstruction Success (10 frames).',
    ]
    assert.equal(
      extractGlbUrlFromGradioData(
        payload,
        'https://depth-anything-depth-anything-3.hf.space',
      ),
      'https://depth-anything-depth-anything-3.hf.space/gradio_api/file=/tmp/gradio/abc/scene.glb',
    )
  })
})

describe('parsePlyVertexCount', () => {
  it('reads element vertex count from binary PLY headers', () => {
    const header = new TextEncoder().encode(
      'ply\nformat binary_little_endian 1.0\nelement vertex 418920\nproperty float x\nend_header\n',
    )
    assert.equal(parsePlyVertexCount(header), 418920)
  })

  it('returns undefined for non-PLY buffers', () => {
    assert.equal(parsePlyVertexCount(new Uint8Array([1, 2, 3, 4])), undefined)
  })
})
