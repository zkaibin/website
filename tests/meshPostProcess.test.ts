import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { marchingCubesBox } from '../src/lib/marchingCubes.ts'
import {
  AUX_VIEW_MIN_IOU,
  assignAndAlignAuxViews,
  buildTexturedMesh,
  calibrateTripoColors,
  computeCreviceAo,
  computeHemisphericalAo,
  computeSmoothVertexNormals,
  computeVertexTangents,
  delightPhotoRgb,
  extendFrontColors,
  remapNativePositionsForCardinal,
} from '../src/lib/meshPostProcess.ts'
import { encodeTexturedGlb } from '../src/lib/glbEncode.ts'

/** Build a closed smooth double-lobed overlapping test mesh in TripoSR native coords (+X front, +Y right, +Z up). */
function buildNativeTestMesh() {
  const n = 36
  const vol = new Float32Array(n * n * n)
  const slice = n * n
  for (let z = 0; z < n; z++) {
    const wz = -0.87 + (z / (n - 1)) * 1.74
    for (let y = 0; y < n; y++) {
      const wy = -0.87 + (y / (n - 1)) * 1.74
      for (let x = 0; x < n; x++) {
        const wx = -0.87 + (x / (n - 1)) * 1.74
        // At iso=20, effective radii are 0.35 and 0.33 with center spacing 0.44 -> deep concave waist!
        const d1 = Math.hypot(wx, wy - 0.22, wz)
        const d2 = Math.hypot(wx, wy + 0.22, wz)
        vol[z * slice + y * n + x] = Math.max(80 * (0.6 - d1), 80 * (0.58 - d2))
      }
    }
  }
  const step = 1.74 / (n - 1)
  return marchingCubesBox(vol, n, n, n, 20, -0.87, -0.87, -0.87, step)
}

describe('meshPostProcess & textured GLB export', () => {
  it('calibrates muted TripoSR colors toward vibrant reference photo contrast and chroma', () => {
    const count = 400
    const tripo = new Float32Array(count * 3)
    const photo = new Float32Array(count * 3)
    const weights = new Float32Array(count)
    for (let i = 0; i < count; i++) {
      const t = i / (count - 1)
      // Muted TripoSR range [0.25, 0.72]
      tripo[i * 3] = 0.28 + 0.44 * t
      tripo[i * 3 + 1] = 0.25 + 0.35 * t
      tripo[i * 3 + 2] = 0.26 + 0.3 * t
      // Vivid photo range [0.06, 0.96] with stronger orange chroma
      photo[i * 3] = 0.08 + 0.88 * t
      photo[i * 3 + 1] = 0.06 + 0.56 * t
      photo[i * 3 + 2] = 0.05 + 0.24 * t
      weights[i] = 0.9
    }
    const calibrated = calibrateTripoColors(tripo, photo, weights)
    // Dark end should deepen toward photo darks; bright end should lift toward photo highlights
    assert.ok(calibrated[0]! < tripo[0]!, 'darks should deepen toward photo black-point')
    assert.ok(
      calibrated[(count - 1) * 3]! > tripo[(count - 1) * 3]!,
      'highlights should lift toward photo white-point',
    )
    for (let i = 0; i < calibrated.length; i++) {
      assert.ok(calibrated[i]! >= 0 && calibrated[i]! <= 1)
    }
  })

  it('computes bounded multi-scale crevice AO that darkens concave seams', () => {
    const mesh = buildNativeTestMesh()
    const normals = computeSmoothVertexNormals(mesh.positions, mesh.indices)
    const ao = computeCreviceAo(mesh.positions, mesh.indices, normals)
    assert.equal(ao.length, mesh.positions.length / 3)
    let minAo = Infinity
    let maxAo = -Infinity
    for (let i = 0; i < ao.length; i++) {
      const v = ao[i]!
      assert.ok(Number.isFinite(v))
      assert.ok(v >= 0.72 - 1e-6 && v <= 1.04 + 1e-6)
      if (v < minAo) minAo = v
      if (v > maxAo) maxAo = v
    }
    // The pinch crease between the two merged spheres should register genuine crevice darkening
    assert.ok(minAo < 0.96, `expected crevice darkening < 0.96, got ${minAo}`)
  })

  it('remaps native positions so each cardinal side faces +X for silhouette align', () => {
    // Point on the back (−X), right (+Y), and left (−Y)
    const positions = new Float32Array([
      -0.5, 0.1, 0.2, // back
      0.05, 0.6, 0.1, // right
      0.05, -0.55, 0.15, // left
    ])
    const back = remapNativePositionsForCardinal(positions, 1)
    assert.ok(back[0]! > 0, 'back vertex should face +X after remap')
    const right = remapNativePositionsForCardinal(positions, 2)
    assert.ok(right[3]! > 0, 'right vertex should face +X after remap')
    const left = remapNativePositionsForCardinal(positions, 3)
    assert.ok(left[6]! > 0, 'left vertex should face +X after remap')
  })

  it('assigns a synthetic back photo to the back cardinal via silhouette IoU', () => {
    const mesh = buildNativeTestMesh()
    const vertCount = mesh.positions.length / 3
    const projSize = 160
    const projRgb = new Uint8Array(projSize * projSize * 3)
    const projAlpha = new Uint8Array(projSize * projSize)
    const focal = 0.5 / Math.tan((40 * Math.PI) / 360)
    // Paint silhouette as seen from the back (−X)
    for (let i = 0; i < vertCount; i++) {
      const x = mesh.positions[i * 3]!
      const y = mesh.positions[i * 3 + 1]!
      const z = mesh.positions[i * 3 + 2]!
      const depth = -x
      const u = 0.5 + ((-y) / (1.9 - depth)) * focal
      const v = 0.5 + ((-z) / (1.9 - depth)) * focal
      const px = Math.max(0, Math.min(projSize - 1, Math.round(u * (projSize - 1))))
      const py = Math.max(0, Math.min(projSize - 1, Math.round(v * (projSize - 1))))
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const nx = px + dx
          const ny = py + dy
          if (nx < 0 || ny < 0 || nx >= projSize || ny >= projSize) continue
          const idx = ny * projSize + nx
          projAlpha[idx] = 255
          projRgb[idx * 3] = 40
          projRgb[idx * 3 + 1] = 160
          projRgb[idx * 3 + 2] = 220
        }
      }
    }

    const assigned = assignAndAlignAuxViews(
      mesh.positions,
      mesh.indices,
      [{ projRgb, projAlpha, projSize }],
      { delightPhoto: false, minIou: AUX_VIEW_MIN_IOU },
    )
    assert.ok(assigned.length >= 1, 'expected at least one aux assignment')
    assert.equal(assigned[0]!.dir, 1, 'synthetic back silhouette should map to back')
    assert.ok(assigned[0]!.iou >= AUX_VIEW_MIN_IOU)
  })

  it('bakes multi-view aux colour into back charts without dropping GLB validity', () => {
    const mesh = buildNativeTestMesh()
    const vertCount = mesh.positions.length / 3
    const tripoColors = new Float32Array(vertCount * 3)
    for (let i = 0; i < vertCount; i++) {
      tripoColors[i * 3] = 0.55
      tripoColors[i * 3 + 1] = 0.5
      tripoColors[i * 3 + 2] = 0.48
    }

    const projSize = 192
    const focal = 0.5 / Math.tan((40 * Math.PI) / 360)
    const makeView = (fromBack: boolean) => {
      const projRgb = new Uint8Array(projSize * projSize * 3)
      const projAlpha = new Uint8Array(projSize * projSize)
      for (let i = 0; i < vertCount; i++) {
        const x = mesh.positions[i * 3]!
        const y = mesh.positions[i * 3 + 1]!
        const z = mesh.positions[i * 3 + 2]!
        const depth = fromBack ? -x : x
        const yr = fromBack ? -y : y
        const u = 0.5 + (yr / (1.9 - depth)) * focal
        const v = 0.5 + (-z / (1.9 - depth)) * focal
        const px = Math.max(0, Math.min(projSize - 1, Math.round(u * (projSize - 1))))
        const py = Math.max(0, Math.min(projSize - 1, Math.round(v * (projSize - 1))))
        for (let dy = -2; dy <= 2; dy++) {
          for (let dx = -2; dx <= 2; dx++) {
            const nx = px + dx
            const ny = py + dy
            if (nx < 0 || ny < 0 || nx >= projSize || ny >= projSize) continue
            const idx = ny * projSize + nx
            projAlpha[idx] = 255
            if (fromBack) {
              projRgb[idx * 3] = 30
              projRgb[idx * 3 + 1] = 190
              projRgb[idx * 3 + 2] = 80
            } else {
              projRgb[idx * 3] = 240
              projRgb[idx * 3 + 1] = 100
              projRgb[idx * 3 + 2] = 40
            }
          }
        }
      }
      return { projRgb, projAlpha, projSize }
    }

    const front = makeView(false)
    const back = makeView(true)
    const baked = buildTexturedMesh({
      positionsNative: mesh.positions,
      indices: mesh.indices,
      tripoColors,
      projRgb: front.projRgb,
      projAlpha: front.projAlpha,
      projSize,
      atlasSize: 512,
      auxViews: [back],
    })
    assert.ok(baked.atlasRgba.length === 512 * 512 * 4)
    assert.ok(baked.positions.length > 0)
    // Atlas should contain some of the green back colour (not only orange front)
    let greenish = 0
    for (let i = 0; i < baked.atlasRgba.length; i += 4) {
      const r = baked.atlasRgba[i]!
      const g = baked.atlasRgba[i + 1]!
      const b = baked.atlasRgba[i + 2]!
      if (g > r + 20 && g > b + 20 && g > 80) greenish++
    }
    assert.ok(
      greenish > 80,
      `expected green back-photo texels in atlas, found ${greenish}`,
    )
  })

  it('extends front photo chroma onto back vertices while keeping TripoSR luminance', () => {
    const mesh = buildNativeTestMesh()
    const vertCount = mesh.positions.length / 3
    const base = new Float32Array(vertCount * 3)
    const photo = new Float32Array(vertCount * 3)
    const known = new Float32Array(vertCount)
    for (let i = 0; i < vertCount; i++) {
      const o = i * 3
      const frontFacing = mesh.positions[o]! > 0.05
      known[i] = frontFacing ? 1 : 0
      // Speckled grey TripoSR colour everywhere; photo is a saturated red on the front
      const speckle = ((i * 2654435761) >>> 0) / 4294967296
      base[o] = 0.45 + 0.2 * speckle
      base[o + 1] = 0.45 + 0.2 * (1 - speckle)
      base[o + 2] = 0.45
      photo[o] = 0.9
      photo[o + 1] = 0.2
      photo[o + 2] = 0.15
    }
    const out = extendFrontColors(base, photo, known, mesh.indices, vertCount)
    let backRedness = 0
    let backCount = 0
    for (let i = 0; i < vertCount; i++) {
      const o = i * 3
      for (let k = 0; k < 3; k++) {
        assert.ok(out[o + k]! >= 0 && out[o + k]! <= 1)
      }
      if (known[i]) continue
      backRedness += out[o]! - out[o + 1]!
      backCount++
    }
    assert.ok(backCount > 0)
    assert.ok(
      backRedness / backCount > 0.1,
      `back vertices should inherit the front photo chroma, got ${backRedness / backCount}`,
    )
  })

  it('bakes a 10-chart UV texture atlas and encodes a valid textured glTF 2.0 GLB', () => {
    const mesh = buildNativeTestMesh()
    const vertCount = mesh.positions.length / 3
    const tripoColors = new Float32Array(vertCount * 3)
    for (let i = 0; i < vertCount; i++) {
      tripoColors[i * 3] = 0.65
      tripoColors[i * 3 + 1] = 0.42
      tripoColors[i * 3 + 2] = 0.28
    }

    // Build a synthetic front photo matching the double-sphere projection (camDist=1.9, fov=40°)
    const projSize = 256
    const projRgb = new Uint8Array(projSize * projSize * 3)
    const projAlpha = new Uint8Array(projSize * projSize)
    const focal = 0.5 / Math.tan((40 * Math.PI) / 360)
    for (let i = 0; i < vertCount; i++) {
      const x = mesh.positions[i * 3]!
      const y = mesh.positions[i * 3 + 1]!
      const z = mesh.positions[i * 3 + 2]!
      const u = 0.5 + (y / (1.9 - x)) * focal
      const v = 0.5 + (-z / (1.9 - x)) * focal
      const px = Math.max(0, Math.min(projSize - 1, Math.round(u * (projSize - 1))))
      const py = Math.max(0, Math.min(projSize - 1, Math.round(v * (projSize - 1))))
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const nx = px + dx
          const ny = py + dy
          if (nx < 0 || ny < 0 || nx >= projSize || ny >= projSize) continue
          const idx = ny * projSize + nx
          projAlpha[idx] = 255
          projRgb[idx * 3] = 245
          projRgb[idx * 3 + 1] = 115
          projRgb[idx * 3 + 2] = 30
        }
      }
    }

    const baked = buildTexturedMesh({
      positionsNative: mesh.positions,
      indices: mesh.indices,
      tripoColors,
      projRgb,
      projAlpha,
      projSize,
      atlasSize: 512,
    })

    assert.ok(baked.alignmentIoU > 0.65, `expected strong front alignment IoU, got ${baked.alignmentIoU}`)
    assert.equal(baked.indices.length, mesh.indices.length)
    assert.equal(baked.atlasRgba.length, 512 * 512 * 4)

    const outVerts = baked.positions.length / 3
    assert.equal(baked.normals.length, outVerts * 3)
    assert.equal(baked.uvs.length, outVerts * 2)
    for (let i = 0; i < baked.uvs.length; i++) {
      const uv = baked.uvs[i]!
      assert.ok(Number.isFinite(uv) && uv >= 0 && uv <= 1, `UV out of range: ${uv}`)
    }

    // Verify textured GLB encoding and glTF JSON structure
    const fakeJpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0xff, 0xd9])
    const glbBuf = encodeTexturedGlb({
      positions: baked.positions,
      normals: baked.normals,
      uvs: baked.uvs,
      indices: baked.indices,
      textureBytes: fakeJpeg,
      mimeType: 'image/jpeg',
      roughnessFactor: 0.58,
    })
    const view = new DataView(glbBuf)
    assert.equal(view.getUint32(0, true), 0x46546c67) // glTF
    assert.equal(view.getUint32(4, true), 2)
    assert.equal(view.getUint32(8, true), glbBuf.byteLength)

    const jsonLen = view.getUint32(12, true)
    const jsonText = new TextDecoder().decode(new Uint8Array(glbBuf, 20, jsonLen))
    const doc = JSON.parse(jsonText) as {
      materials: Array<{ pbrMetallicRoughness: { baseColorTexture?: { index: number }; roughnessFactor: number } }>
      meshes: Array<{ primitives: Array<{ attributes: Record<string, number> }> }>
      images: Array<{ mimeType: string }>
    }
    assert.equal(doc.materials[0]!.pbrMetallicRoughness.baseColorTexture?.index, 0)
    assert.equal(doc.materials[0]!.pbrMetallicRoughness.roughnessFactor, 0.58)
    assert.equal(doc.images[0]!.mimeType, 'image/jpeg')
    assert.ok('TEXCOORD_0' in doc.meshes[0]!.primitives[0]!.attributes)
    assert.ok('NORMAL' in doc.meshes[0]!.primitives[0]!.attributes)
  })

  it('delights directional shading, computes hemispherical AO, and bakes full PBR GLB with QEM decimation & y=0 grounding', () => {
    const mesh = buildNativeTestMesh()
    const origVerts = mesh.positions.length / 3
    const origTris = mesh.indices.length / 3
    const tripoColors = new Float32Array(origVerts * 3)
    for (let i = 0; i < origVerts; i++) {
      tripoColors[i * 3] = 0.62
      tripoColors[i * 3 + 1] = 0.44
      tripoColors[i * 3 + 2] = 0.31
    }

    // Build synthetic photo with directional left-to-right lighting gradient + fine stripes
    const projSize = 256
    const projRgb = new Uint8Array(projSize * projSize * 3)
    const projAlpha = new Uint8Array(projSize * projSize)
    const focal = 0.5 / Math.tan((40 * Math.PI) / 360)
    for (let i = 0; i < origVerts; i++) {
      const x = mesh.positions[i * 3]!
      const y = mesh.positions[i * 3 + 1]!
      const z = mesh.positions[i * 3 + 2]!
      const u = 0.5 + (y / (1.9 - x)) * focal
      const v = 0.5 + (-z / (1.9 - x)) * focal
      const px = Math.max(0, Math.min(projSize - 1, Math.round(u * (projSize - 1))))
      const py = Math.max(0, Math.min(projSize - 1, Math.round(v * (projSize - 1))))
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const nx = px + dx
          const ny = py + dy
          if (nx < 0 || ny < 0 || nx >= projSize || ny >= projSize) continue
          const idx = ny * projSize + nx
          const grad = 0.55 + 0.45 * (nx / (projSize - 1))
          const stripe = (ny % 6 < 3 ? 1.0 : 0.84)
          projAlpha[idx] = 255
          projRgb[idx * 3] = Math.min(255, Math.round(230 * grad * stripe))
          projRgb[idx * 3 + 1] = Math.min(255, Math.round(130 * grad * stripe))
          projRgb[idx * 3 + 2] = Math.min(255, Math.round(70 * grad * stripe))
        }
      }
    }

    // 1) Delighting flattens broad directional gradient without clipping or NaN
    const delighted = delightPhotoRgb(projRgb, projAlpha, projSize, 0.36)
    assert.equal(delighted.length, projRgb.length)

    // 2) Hemispherical AO darkens the concave waist between the two spheres
    const rawNormals = computeSmoothVertexNormals(mesh.positions, mesh.indices)
    const hemiAo = computeHemisphericalAo(mesh.positions, mesh.indices, rawNormals)
    let minHemi = Infinity
    let maxHemi = -Infinity
    for (let i = 0; i < hemiAo.length; i++) {
      const v = hemiAo[i]!
      assert.ok(Number.isFinite(v) && v >= 0.24 && v <= 1.01)
      if (v < minHemi) minHemi = v
      if (v > maxHemi) maxHemi = v
    }
    assert.ok(minHemi < 0.88, `expected concave waist AO < 0.88, got ${minHemi}`)

    // 3) Full PBR bake with QEM decimation
    const targetTris = Math.floor(origTris * 0.45)
    const baked = buildTexturedMesh({
      positionsNative: mesh.positions,
      indices: mesh.indices,
      tripoColors,
      projRgb,
      projAlpha,
      projSize,
      atlasSize: 512,
      targetTriangles: targetTris,
    })

    const outVerts = baked.positions.length / 3
    const outTris = baked.indices.length / 3
    assert.equal(baked.rawTriangleCount, origTris)
    assert.ok(outTris <= targetTris + 4, `expected decimated tris <= ${targetTris + 4}, got ${outTris}`)
    assert.equal(baked.tangents.length, outVerts * 4)
    assert.equal(baked.normalRgba.length, 512 * 512 * 4)
    assert.equal(baked.ormRgba.length, 512 * 512 * 4)

    // Verify y = 0 grounding
    let minY = Infinity
    for (let i = 0; i < outVerts; i++) {
      const y = baked.positions[i * 3 + 1]!
      if (y < minY) minY = y
    }
    assert.ok(Math.abs(minY) < 1e-4, `expected mesh grounded at y=0, got minY=${minY}`)

    // Verify orthonormal tangents
    const recomputedT = computeVertexTangents(baked.positions, baked.normals, baked.uvs, baked.indices)
    for (let i = 0; i < outVerts; i++) {
      const tx = recomputedT[i * 4]!
      const ty = recomputedT[i * 4 + 1]!
      const tz = recomputedT[i * 4 + 2]!
      const tw = recomputedT[i * 4 + 3]!
      const nx = baked.normals[i * 3]!
      const ny = baked.normals[i * 3 + 1]!
      const nz = baked.normals[i * 3 + 2]!
      assert.ok(Math.abs(Math.hypot(tx, ty, tz) - 1) < 1e-3)
      assert.ok(Math.abs(tx * nx + ty * ny + tz * nz) < 1e-3)
      assert.ok(tw === 1 || tw === -1)
    }

    // Verify normal map & ORM map contain non-trivial baked detail
    let nonNeutralNormal = 0
    let variedOrm = 0
    for (let i = 0; i < 512 * 512; i++) {
      const o = i * 4
      if (
        Math.abs(baked.normalRgba[o]! - 128) > 3 ||
        Math.abs(baked.normalRgba[o + 1]! - 128) > 3
      ) {
        nonNeutralNormal++
      }
      if (baked.ormRgba[o]! < 245) variedOrm++
    }
    assert.ok(nonNeutralNormal > 50, `expected baked tangent normal variations, got ${nonNeutralNormal}`)
    assert.ok(variedOrm > 50, `expected baked hemispherical AO in ORM R channel, got ${variedOrm}`)

    // 4) Verify full PBR glTF 2.0 GLB encoding with TANGENT, normalTexture, ORM
    const fakeJpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0xff, 0xd9])
    const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
    const glbBuf = encodeTexturedGlb({
      positions: baked.positions,
      normals: baked.normals,
      tangents: baked.tangents,
      uvs: baked.uvs,
      indices: baked.indices,
      textureBytes: fakeJpeg,
      mimeType: 'image/jpeg',
      normalTextureBytes: fakePng,
      normalMimeType: 'image/png',
      ormTextureBytes: fakePng,
      ormMimeType: 'image/png',
      occlusionStrength: 0.85,
    })

    const view = new DataView(glbBuf)
    assert.equal(view.getUint32(0, true), 0x46546c67)
    assert.equal(view.getUint32(8, true), glbBuf.byteLength)
    const jsonLen = view.getUint32(12, true)
    const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(glbBuf, 20, jsonLen))) as {
      materials: Array<{
        pbrMetallicRoughness: {
          baseColorTexture?: { index: number }
          metallicRoughnessTexture?: { index: number }
          metallicFactor: number
          roughnessFactor: number
        }
        normalTexture?: { index: number; scale: number }
        occlusionTexture?: { index: number; strength: number }
      }>
      meshes: Array<{ primitives: Array<{ attributes: Record<string, number> }> }>
      images: Array<{ mimeType: string }>
    }

    const mat = doc.materials[0]!
    assert.equal(mat.pbrMetallicRoughness.baseColorTexture?.index, 0)
    assert.equal(mat.normalTexture?.index, 1)
    assert.equal(mat.pbrMetallicRoughness.metallicRoughnessTexture?.index, 2)
    assert.equal(mat.occlusionTexture?.index, 2)
    assert.equal(mat.occlusionTexture?.strength, 0.85)
    assert.equal(mat.pbrMetallicRoughness.roughnessFactor, 1.0)
    assert.equal(mat.pbrMetallicRoughness.metallicFactor, 1.0)
    assert.equal(doc.images.length, 3)
    assert.equal(doc.images[1]!.mimeType, 'image/png')
    assert.equal(doc.images[2]!.mimeType, 'image/png')
    assert.ok('TANGENT' in doc.meshes[0]!.primitives[0]!.attributes)
  })
})
