# Photo3D

Client-only SPA: upload a photo → on-device monocular depth → textured parallax mesh → optional **occlusion fill** (G0–G2 universal, or **Hybrid H1** person path) → optional **TripoSR solid mesh** (on-device) or **Cloud GLB** via Hunyuan3D-2 on Hugging Face (free Space, photo uploaded) → full 360° orbit → save a PNG / **Download GLB**.

Optional **local GLB API** (`server/`) runs the same TripoSR ONNX path on a Mac Mini / LAN host (`POST /v1/image-to-glb`) so phones and other devices can convert without uploading to HF.

**Live:** [https://zkaibin.github.io/website/](https://zkaibin.github.io/website/) (project site — Vite `base` is `/website/`)

**Privacy:** inference never leaves the browser. Photos are not uploaded for processing (depth, matte, or fill).

## Deploy (GitHub Pages)

CI builds `dist/` and deploys via [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) on every push to `main` (Source: **GitHub Actions**).

Do **not** use the Jekyll “Deploy … Pages” sample workflow — this is a Vite SPA, not Jekyll. Only `deploy-pages.yml` should publish the site.

No custom domain. Project site URL: https://zkaibin.github.io/website/ (not `zkaibin.github.io`).

## Stack

- Vite + React + TypeScript
- Three.js (OrbitControls + layered depth mesh + solid TripoSR mesh)
- Transformers.js + ONNX Runtime Web (WebGPU when available, WASM fallback)
- U²-Net-p / BiRefNet Lite ONNX for soft subject matte; LaMa ONNX for on-device occlusion / side inpaint
- TripoSR ONNX (`cgb/triposr-onnx-webgpu`, ~485 MB int8) for client-side image→mesh with tiled densify + marching cubes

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
2. Dispose depth → matte (**BiRefNet Lite** on desktop; **U²-Net-p** on iPhone) → dispose  
3. **Clean dilated hole** invent mask from matte (not noisy depth flood)  
4. Desktop: force one-tile work; **iPhone: sequential 256px content tiles** letterboxed into fixed 512² LaMa  
5. Strongest sequential LaMa that fits (~1.1 GB peak; iPhone stays int4)  
6. Full-res FG + soft alpha; iPhone skips generative mid-layer to protect peak RAM  

Full virtual clean-stage (Option B) is **not** shipped. Cancel / OOM keeps the MVP single mesh.

Opt-in **Higher quality fill (slower)** raises work resolution and streams more sequential micro-tiles on iPhone.

### iPhone / Safari memory path (~1.1 GB peak target)

Safari jetsams tabs near ~1–1.5 GB. The mobile path:

- Forces the **37 MB** int4/int8 LaMa and **WASM** (not WebGPU) on iOS/Safari
- Caps display texture (~768) and **default fill work (~384)**; HQ up to ~560 with **sequential 256px tiles** (LaMa graph stays 512²)
- **Skips BiRefNet Lite on iOS** (WASM heap + 94 MB + later LaMa jetsams); clean-hole H1 still runs with U²-Net-p
- **Skips generative mid-layer on iOS**; disables ORT CPU mem arena; `forceContextLoss` on viewer unmount
- **Unload order:** depth → matte → dispose/settle → LaMa (one content tile at a time) → dispose/settle → build meshes
- Reuses tile NCHW / ImageData buffers, disposes ORT tensors each tile, settles between tiles
- Keeps background depth at **depth-map** resolution (not full texture pixels)
- Skips mipmaps + full-res mask preview; drops ImageBitmap after texture canvas is built
- Never loads depth + matte + LaMa concurrently; never two heavy models at once

Desktop quality path keeps BiRefNet + fp32 WebGPU when available, larger pad, and higher resolution / multi-tile.

Weights download from Hugging Face on first use and are cached by the browser. Subsequent visits reuse the cache.

Attribution: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Apache-2.0); [U²-Net](https://github.com/xuebinqin/U-2-Net) (Apache-2.0); [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) (MIT); [LaMa](https://github.com/advimman/lama) (Apache-2.0); [TripoSR](https://github.com/VAST-AI-Research/TripoSR) / [cgb/triposr-onnx-webgpu](https://huggingface.co/cgb/triposr-onnx-webgpu) (MIT / Apache-2.0); ONNX ports by onnx-community / edgetools / studioludens / toolsmonk / othytenk / cgb.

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

### Cloud GLB (free Hugging Face Space)

1. After depth, click **Cloud GLB (free)**.
2. Photo is **uploaded** to the public [`tencent/Hunyuan3D-2`](https://huggingface.co/spaces/tencent/Hunyuan3D-2) Space (Gradio queue, no API key).
3. When done, orbit the GLB full 360°; **Download GLB** saves the file locally.
4. Cancel anytime keeps the local parallax / fill / on-device mesh.

Privacy: this path leaves the browser. HF Space queues / ZeroGPU limits apply. Hunyuan community license — check before commercial use.

### On-device 3D model (TripoSR)

Same ONNX weights everywhere (`cgb/triposr-onnx-webgpu`, ~485 MB):

1. After depth (and optional fill), click **On-device 3D** (desktop / Android).
2. Subject matte → mid-grey 0.85 framing → triplane encode → **tiled** density decode → marching cubes → vertex colour.
3. Orbit freely (full 360°). **Download GLB** exports the mesh.
4. Mobile (non-iPhone) uses a **slower constrained path** (lower resolution, tiny batches) — same model, not a lighter substitute.

**iPhone Safari:** loading the ~485 MB encoder usually exceeds the ~1.1–1.5 GB tab jetsam limit. **Slowing densify does not help** — peak RAM is the encoder. Use **Local server 3D** (Mac Mini API, same ONNX) or experimental **On-device 3D (risky)** which often reloads the tab.

**Fill occlusions ≠ 360° mesh.** Fill invents behind/side pixels on a parallax depth mesh (limited orbit). **On-device 3D** / **Local server 3D** / **Cloud GLB** are what produce a closed mesh you can spin fully. If On-device fails, the app keeps the parallax/fill view — that is not a successful 360° result.

### Local server 3D (same model on Mac Mini)

1. Run `server/` on the Mini (`PHOTO3D_HOST=0.0.0.0` for LAN).
2. On the phone, open Photo3D, set **Local API URL** in the footer to `http://<mini-lan-ip>:8787`.
3. Tap **Local server 3D** — photo stays on your LAN; mesh uses the same TripoSR ONNX as desktop.

### Local GLB API (Mac Mini / LAN)

Run TripoSR ONNX on a always-on machine (Apple Silicon uses CoreML via onnxruntime — **not** CUDA):

```bash
cd server
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m photo3d_api   # http://127.0.0.1:8787
```

`POST /v1/image-to-glb` with multipart `image` → binary `.glb`. Full setup, LAN bind, and optional token: see [`server/README.md`](server/README.md).

### Notes

- First depth run downloads ~50–103 MB; first fill downloads ~4.4 MB matte (or ~94 MB BiRefNet on person) + ~37–209 MB LaMa; first TripoSR download ~485 MB. Progress + cancel are shown in the UI.
- Slow fill / mesh densify is expected (quality-first, sequential tiles). Multi-minute runs are OK.
- Chrome / Edge / Firefox desktop recommended; tablets/phones (especially **iPhone Safari**) use the lighter fill path automatically and cannot run TripoSR.
- Parallax / layered depth-mesh is **not** multi-view reconstruction. TripoSR produces a closed mesh with invented backs — useful for 360° viewing, not photogrammetry accuracy.

## Scripts

| Command | Description |
|---|---|
| `npm run dev` | Dev server |
| `npm run build` | Typecheck + production bundle |
| `npm run preview` | Serve the production build |
| `npm run lint` | Oxlint |
| `npm run api` | Local image→GLB API (requires `server/.venv` + deps) |
