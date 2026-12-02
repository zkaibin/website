# Photo3D

Client-first SPA: upload a photo → on-device monocular depth preview → full 360° **On-device 3D** (TripoSR 256³) or **Cloud GLB** via Hunyuan3D-2 on Hugging Face (free Space, photo uploaded) → orbit 360° → save a PNG / **Download GLB**.

Optional **local GLB API** (`server/`) runs the same TripoSR ONNX path on a Mac Mini / LAN host (`POST /v1/image-to-glb`) so any device on your LAN can generate 3D without uploading to Hugging Face.

**Live:** [https://zkaibin.github.io/website/](https://zkaibin.github.io/website/) (project site — Vite `base` is `/website/`)

**Privacy:** on-device depth and on-device 3D never leave the browser. Cloud GLB is opt-in.

## Deploy (GitHub Pages)

CI builds `dist/` and deploys via [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) on every push to `main` (Source: **GitHub Actions**).

Do **not** use the Jekyll “Deploy … Pages” sample workflow — this is a Vite SPA, not Jekyll. Only `deploy-pages.yml` should publish the site.

No custom domain. Project site URL: https://zkaibin.github.io/website/ (not `zkaibin.github.io`).

## Stack

- Vite + React + TypeScript
- Three.js (OrbitControls + parallax depth preview + solid TripoSR mesh + GLB loader)
- Transformers.js + ONNX Runtime Web (WebGPU when available, WASM fallback)
- Depth Anything V2 (single-pass on desktop; serialized coarse + overlapping fine tiles on iPhone Safari)
- BiRefNet Lite / U²-Net-p ONNX for TripoSR subject cutout
- TripoSR ONNX (`cgb/triposr-onnx-webgpu`, ~485 MB int8) for client-side image→3D mesh with serialized Z-slab 256³ marching cubes and depth-gated front color projection

## Depth models

| Tier | Model | Approx. download | When used |
|---|---|---|---|
| **Quality (default)** | Depth Anything V2 **Base** (`onnx-community/depth-anything-v2-base-ONNX`, q8) | ~103 MB | Desktop and tiled-chunked iOS |
| **Fallback** | Depth Anything V2 **Small** (`onnx-community/depth-anything-v2-small-ONNX`, fp16) | ~50 MB | Low-memory fallback or if Base fails (OOM / unsupported ops) |

## Serialized iPhone Safari memory architecture (~1.1 GB cap)

To preserve desktop quality (518px depth detail + 256³ TripoSR mesh) under iPhone Safari's ~1.1 GB jetsam cap:

- **Tiled depth estimation (`depthTiling.ts`)**: Runs a global coarse pass (`<=336px`, ~5.6× smaller ViT attention peak than 518px) followed by overlapping fine tiles aligned with least-squares affine scale/shift and raised-cosine feather blending, then immediately disposes the depth session before WebGL allocates buffers.
- **Single-buffer binary downloads (`memory.ts`)**: Streams large ONNX weights directly into one pre-allocated `Uint8Array(Content-Length)`, eliminating the 2× chunk-concatenation peak (~485 MB saved on TripoSR, ~94 MB saved on BiRefNet).
- **Strict stage serialization & disposal**: Unmounts `DepthViewer` (with `renderer.forceContextLoss()`) before ML loads; disposes depth → matte → TripoSR encoder → decoder in order with explicit canvas zeroing (`width = height = 0`) and multi-frame GC settle pauses.
- **Watertight Z-slab 256³ marching cubes (`marchingCubes.ts`)**: Streams fine 256³ density refinement and marching cubes in 16-slice Z-slabs (~4.4 MB slab vs ~67 MB full volume) with a sliding 2-slice topological integer vertex cache (<100 KB vs ~150 MB string map), producing a bit-for-bit identical 256³ mesh.
- **Note on iOS Safari hard constraint**: `triplane_q8.onnx.data` is a single ~485 MB file; during ONNX Runtime WASM session creation, Emscripten temporarily holds external data alongside parsed weights near Safari's jetsam ceiling on older/lower-RAM iPhones. **Cloud GLB** and **Local server 3D** remain one tap away if a device cannot fit the single encoder file.

Attribution: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Apache-2.0); [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) (MIT); [U²-Net](https://github.com/xuebinqin/U-2-Net) (Apache-2.0); [TripoSR](https://github.com/VAST-AI-Research/TripoSR) / [cgb/triposr-onnx-webgpu](https://huggingface.co/cgb/triposr-onnx-webgpu) (MIT / Apache-2.0); ONNX ports by onnx-community / studioludens / edgetools / cgb.

## Run locally

```bash
npm install
npm run dev
```

Open the printed local URL (default `http://localhost:5173/website/`).

Production build & tests:

```bash
npm test
npm run lint
npm run build
npm run preview
```

### Cloud GLB (free Hugging Face Space)

1. After depth preview, click **Cloud GLB (free)**.
2. Photo is **uploaded** to the public [`tencent/Hunyuan3D-2`](https://huggingface.co/spaces/tencent/Hunyuan3D-2) Space (Gradio queue, no API key).
3. When done, orbit the GLB full 360°; **Download GLB** saves the file locally.
4. Cancel anytime keeps the local view.

Privacy: this path leaves the browser. HF Space queues / ZeroGPU limits apply. Hunyuan community license — check before commercial use.

### On-device 3D model (TripoSR)

Same ONNX weights everywhere (`cgb/triposr-onnx-webgpu`, ~485 MB):

1. After depth preview, click **On-device 3D**.
2. Subject cutout (BiRefNet Lite with U²-Net-p fallback) → mid-grey 0.85 framing → triplane encode → adaptive coarse/mid shell → serialized Z-slab 256³ marching cubes → Taubin smooth → chunked vertex colour → depth-gated front colour projection.
3. Orbit freely (full 360°). **Download GLB** exports the mesh.

### Local GLB API (Mac Mini / LAN)

Run TripoSR ONNX on an always-on machine (Apple Silicon uses CoreML via onnxruntime — **not** CUDA):

```bash
cd server
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m photo3d_api   # http://127.0.0.1:8787
```

`POST /v1/image-to-glb` with multipart `image` → binary `.glb`. Full setup, LAN bind, and optional token: see [`server/README.md`](server/README.md).

## Scripts

| Command | Description |
|---|---|
| `npm run dev` | Dev server |
| `npm run build` | Typecheck + production bundle |
| `npm run preview` | Serve the production build |
| `npm run lint` | Oxlint |
| `npm test` | Unit & integration tests + GLB smoke check |
| `npm run api` | Local image→GLB API (requires `server/.venv` + deps) |
