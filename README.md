# Photo3D

Client-only SPA: upload a photo → on-device monocular depth → textured parallax mesh → optional **occlusion fill** (G0–G2 universal, or **Hybrid H1** person path) → orbit → save a PNG from a new angle.

**Live:** [https://zkaibin.github.io/website/](https://zkaibin.github.io/website/) (project site — Vite `base` is `/website/`)

**Privacy:** inference never leaves the browser. Photos are not uploaded for processing (depth, matte, or fill).

## Deploy (GitHub Pages)

CI builds `dist/` and deploys via [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) on every push to `main` (Source: **GitHub Actions**).

Do **not** use the Jekyll “Deploy … Pages” sample workflow — this is a Vite SPA, not Jekyll. Only `deploy-pages.yml` should publish the site.

No custom domain. Project site URL: https://zkaibin.github.io/website/ (not `zkaibin.github.io`).

## Stack

- Vite + React + TypeScript
- Three.js (OrbitControls + layered depth mesh)
- Transformers.js + ONNX Runtime Web (WebGPU when available, WASM fallback)
- U²-Net-p / BiRefNet Lite ONNX for soft subject matte; LaMa ONNX for on-device occlusion / side inpaint

## Depth models

| Tier | Model | Approx. download | When used |
|---|---|---|---|
| **Quality (default)** | Depth Anything V2 **Base** (`onnx-community/depth-anything-v2-base-ONNX`, q8) | ~103 MB | Desktop / higher-memory devices |
| **Fallback** | Depth Anything V2 **Small** (`onnx-community/depth-anything-v2-small-ONNX`, fp16) | ~50 MB | Mobile, low memory, or if Base fails (OOM / unsupported ops) |

## Occlusion fill models (on-device)

| Stage | Model | Approx. download | When used |
|---|---|---|---|
| **G0 Matte** | U²-Net-p (`edgetools/u2netp` → `u2netp.onnx`) | ~4.4 MB | Non-person path; H1 fallback if BiRefNet fails |
| **H1 Matte** | BiRefNet Lite 512 fp16 (`studioludens/birefnet-lite-512` → `onnx/model_fp16.onnx`) | ~94 MB | Person / portrait gate (auto or force) |
| **G1/G2 / H1 Inpaint quality** | LaMa big-lama WebGPU fp32 (`toolsmonk/lama-webgpu` → `lama_webgpu.onnx`) | ~209 MB | Desktop / higher-memory; H1 one-tile try when probe OK |
| **G1/G2 / H1 Inpaint fallback** | LaMa int4/int8 rank≤4 (`othytenk/lama-int4-int8` → `lama_int4_int8_r4.onnx`) | ~37 MB | Mobile, **iPhone/iPad Safari**, low memory, or if fp32 fails |

### Paths

**G0 → G1 → G2** (cars, pets, objects — non-person):

1. Dispose depth → U²-Net-p soft matte → dispose matte  
2. Fuller subject-body invent + side pad → heuristic seed → LaMa tiles (512²)  
3. Optional mid-layer when depth clusters cleanly; dispose LaMa  
4. Soft-alpha FG mesh + silhouette drop over invented BG (+ mid)

**Hybrid H1** (person preferred):

1. Person gate (auto heuristic, or footer **Portrait fill** force/off)  
2. Dispose depth → **BiRefNet Lite** matte (fallback U²-Net-p) → dispose  
3. **Clean dilated hole** invent mask from matte (not noisy depth flood)  
4. **Force one-tile** work image (pad included ≤ 512²)  
5. Strongest sequential LaMa that fits (~1.1 GB peak; iPhone stays int4)  
6. Full-res FG + soft alpha; BG invent at one-tile; G2 mid-layer kept on env branch  

Full virtual clean-stage (Option B) is **not** shipped. Cancel / OOM keeps the MVP single mesh.

Opt-in **Higher quality fill (slower)** raises work resolution / multi-tile on the **non-person** phone path. On H1 person path, iPhone still forces one-tile.

### iPhone / Safari memory path (~1.1 GB peak target)

Safari jetsams tabs near ~1–1.5 GB. The mobile path:

- Forces the **37 MB** int4/int8 LaMa and **WASM** (not WebGPU) on iOS/Safari
- Caps display texture (~1024) and **default fill work (~448 + pad)** so LaMa runs as a **single 512 tile** (H1 always one-tile)
- **Unload order:** depth → matte (U²-Net-p ~4.4 MB or BiRefNet Lite ~94 MB) → dispose → LaMa → dispose → build meshes
- Reuses tile NCHW / ImageData buffers, disposes ORT tensors each tile, yields between chunks
- Keeps background / mid depth at **depth-map** resolution (not full texture pixels)
- Skips mipmaps + full-res mask preview on touch devices
- Never loads depth + matte + LaMa concurrently; never BiRefNet + fp32 LaMa together

Desktop quality path keeps fp32 WebGPU when available, larger pad, and (non-person) higher resolution / multi-tile.

Weights download from Hugging Face on first use and are cached by the browser. Subsequent visits reuse the cache.

Attribution: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Apache-2.0); [U²-Net](https://github.com/xuebinqin/U-2-Net) (Apache-2.0); [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) (MIT); [LaMa](https://github.com/advimman/lama) (Apache-2.0); ONNX ports by onnx-community / edgetools / studioludens / toolsmonk / othytenk.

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

### How to try fill (incl. H1 person)

1. Upload a photo (regression set: car, hair portrait, fur pet).
2. Click **Fill occlusions** (or enable auto-fill in the footer).
3. Wait for matte → invent → optional mid-layer (cancel anytime → original mesh).
4. Orbit to reveal invented content across the subject body; toggle **Use original mesh** to compare.
5. Optional: **Higher quality fill (slower)** for non-person multi-tile on phone.
6. Optional: **Portrait fill** cycles `auto` → `force on` → `off` (person gate override for BiRefNet H1).

Footer shows matte id, fill tier, `person-gate`, `one-tile`, and `h1-person` / `g0-g2` when a fill completes.

### Notes

- First depth run downloads ~50–103 MB; first fill downloads ~4.4 MB matte (or ~94 MB BiRefNet on person) + ~37–209 MB LaMa. Progress + cancel are shown in the UI.
- Slow fill is expected (quality-first). Multi-minute phone fills are OK.
- Chrome / Edge / Firefox desktop recommended; tablets/phones (especially **iPhone Safari**) use the lighter fill path automatically.
- This is **parallax / layered depth-mesh** from a single photo — not multi-view reconstruction. Large orbits still invent content (artifacts possible).

## Scripts

| Command | Description |
|---|---|
| `npm run dev` | Dev server |
| `npm run build` | Typecheck + production bundle |
| `npm run preview` | Serve the production build |
| `npm run lint` | Oxlint |
