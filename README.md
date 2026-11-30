# Photo3D

Client-only SPA: upload a photo → on-device monocular depth → textured parallax mesh → optional **occlusion / side fill** (layered mesh + LaMa inpaint) → orbit → save a PNG from a new angle.

**Live:** [https://zkaibin.github.io/website/](https://zkaibin.github.io/website/) (project site — Vite `base` is `/website/`)

**Privacy:** inference never leaves the browser. Photos are not uploaded for processing (depth or fill).

## Deploy (GitHub Pages)

CI builds `dist/` and deploys via [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) on every push to `main` (Source: **GitHub Actions**).

Do **not** use the Jekyll “Deploy … Pages” sample workflow — this is a Vite SPA, not Jekyll. Only `deploy-pages.yml` should publish the site.

No custom domain. Project site URL: https://zkaibin.github.io/website/ (not `zkaibin.github.io`).

## Stack

- Vite + React + TypeScript
- Three.js (OrbitControls + layered depth mesh)
- Transformers.js + ONNX Runtime Web (WebGPU when available, WASM fallback)
- LaMa ONNX for client-side occlusion / side inpaint

## Depth models

| Tier | Model | Approx. download | When used |
|---|---|---|---|
| **Quality (default)** | Depth Anything V2 **Base** (`onnx-community/depth-anything-v2-base-ONNX`, q8) | ~103 MB | Desktop / higher-memory devices |
| **Fallback** | Depth Anything V2 **Small** (`onnx-community/depth-anything-v2-small-ONNX`, fp16) | ~50 MB | Mobile, low memory, or if Base fails (OOM / unsupported ops) |

## Occlusion fill models (on-device)

| Tier | Model | Approx. download | When used |
|---|---|---|---|
| **Quality (default)** | LaMa big-lama WebGPU fp32 (`toolsmonk/lama-webgpu` → `lama_webgpu.onnx`) | ~209 MB | Desktop / higher-memory |
| **Fallback** | LaMa int4/int8 rank≤4 (`othytenk/lama-int4-int8` → `lama_int4_int8_r4.onnx`) | ~37 MB | Mobile, **iPhone/iPad Safari**, low memory, or if fp32 fails |

Fill pipeline: depth-edge tear → dilated occlusion mask → **side pad** → heuristic seed → LaMa tiles (512²) → foreground + background layered meshes. Cancel keeps the MVP single mesh.

### iPhone / Safari memory path

Safari jetsams tabs near ~1–1.5 GB. Fill used to reset around ~90% progress when peak RAM spiked (depth weights + multiple full-res canvases + LaMa activations). The mobile path now:

- Forces the **37 MB** int4/int8 model and **WASM** (not WebGPU) on iOS/Safari
- Caps display texture (~1024) and **fill work canvas (~448 + ~7% pad)** so LaMa often runs as a **single 512 tile**
- Disposes the depth pipeline **before** loading LaMa
- Reuses tile NCHW / ImageData buffers, disposes ORT tensors each tile, yields between chunks
- Keeps background depth at **depth-map** resolution (not full texture pixels)
- Skips mipmaps + full-res mask preview on touch devices
- **Silhouette tear (quality):** FG mesh drops a smooth subject outline band only — not every internal depth edge (windows / panel noise). Mesh grid ~160, depth long-edge ~392, thicker heuristic seed + seam feather. Still disposes depth before LaMa.

Desktop quality path is unchanged (fp32 WebGPU when available, larger pad / resolution).

Weights download from Hugging Face on first use and are cached by the browser. Subsequent visits reuse the cache.

Attribution: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Apache-2.0); [LaMa](https://github.com/advimman/lama) (Apache-2.0); ONNX ports by onnx-community / toolsmonk / othytenk / Carve.

## Run locally

```bash
npm install
npm run dev
```

Open the printed local URL (default `http://localhost:5173/website/`).

Production build:

```bash
npm run build
npm run preview
```

### Notes

- First depth run downloads ~50–103 MB; first **Fill occlusions** downloads ~37–209 MB more. Progress + cancel are shown in the UI.
- Slow fill is expected (quality-first). WebGPU is much faster than WASM.
- Chrome / Edge / Firefox desktop recommended; tablets/phones (especially **iPhone Safari**) use the lighter fill path automatically.
- This is **parallax / layered depth-mesh** from a single photo — not multi-view reconstruction. Large orbits still invent content (artifacts possible).

## Scripts

| Command | Description |
|---|---|
| `npm run dev` | Dev server |
| `npm run build` | Typecheck + production bundle |
| `npm run preview` | Serve the production build |
| `npm run lint` | Oxlint |
