# Photo3D

Client-only SPA: upload a photo (or a short orbit video / multi-angle burst) → on-device monocular depth preview → full 360° **On-device 3D** (TripoSR 256³) → orbit 360° → save a PNG / **Download GLB**. Extra views improve back/side colour on the exported mesh; geometry still comes from the sharpest Hero frame.

Optional standalone **local GLB API** (`server/`) runs the same TripoSR ONNX path on a Mac Mini / LAN host (`POST /v1/image-to-glb`) for CLI / local developer workflows.

**Live:** [https://zkaibin.github.io/website/](https://zkaibin.github.io/website/) (project site — Vite `base` is `/website/`)

**Privacy:** 100% in-browser — depth estimation, 3D mesh generation, and 3DGS virtual space reconstruction run on-device and never upload your photos or videos.

**Paper Tools** also includes an on-device **IC Photo** helper for Singapore ICA passport / NRIC photos (`?mode=paper&tool=ic-photo`): auto-frame to 35×45 mm and export a 400×514 JPEG for e-Services.

## Deploy (GitHub Pages)

CI builds `dist/` and deploys via [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) on every push to `main` (Source: **GitHub Actions**).

Do **not** use the Jekyll “Deploy … Pages” sample workflow — this is a Vite SPA, not Jekyll. Only `deploy-pages.yml` should publish the site.

No custom domain. Project site URL: https://zkaibin.github.io/website/ (not `zkaibin.github.io`).

## Stack

- Vite + React + TypeScript
- Three.js (OrbitControls + parallax depth preview + solid TripoSR mesh)
- Transformers.js + ONNX Runtime Web (WebGPU when available, WASM fallback)
- Depth Anything V2 (single-pass on desktop; serialized coarse + overlapping fine tiles on iPhone Safari)
- BiRefNet Lite / U²-Net-p ONNX for TripoSR subject cutout
- TripoSR ONNX (`cgb/triposr-onnx-webgpu`, ~485 MB int8) for client-side image→3D mesh with serialized Z-slab 256³ marching cubes and depth-gated front color projection

## Depth models

| Tier | Model | Approx. download | When used |
|---|---|---|---|
| **Quality (default)** | Depth Anything V2 **Base** (`onnx-community/depth-anything-v2-base-ONNX`, q8) | ~103 MB | Desktop and tiled-chunked iOS |
| **Fallback** | Depth Anything V2 **Small** (`onnx-community/depth-anything-v2-small-ONNX`, fp16) | ~50 MB | Low-memory fallback or if Base fails (OOM / unsupported ops) |

## Serialized iPhone Safari memory architecture (~1.0–1.5 GB cap)

To preserve desktop quality (518px depth detail + 256³ TripoSR mesh) under iPhone Safari / iOS Chrome's WebKit jetsam limit:

- **Ephemeral per-stage Web Workers (`src/workers/`)**: Runs Depth Anything V2, subject matte (BiRefNet Lite / U²-Net-p), TripoSR encoder, and TripoSR decoder each inside its own dedicated Web Worker and calls `worker.terminate()` immediately afterward. Because WebAssembly linear memory never shrinks inside a living instance, terminating each worker is the only way WebKit unmaps 100% of that model's WASM heap before the next stage allocates.
- **Lazy depth on iOS**: Photo upload opens a zero-WebGL, zero-ML 2D preview so **On-device 3D** starts with 0 MB of depth WASM. Users can still opt in to **Depth parallax** (5-chunk tiled depth inside an isolated worker).
- **Tiled depth estimation (`depthTiling.ts`)**: Runs a global coarse pass (`<=336px`, ~5.6× smaller ViT attention peak than 518px) followed by overlapping fine tiles aligned with least-squares affine scale/shift and raised-cosine feather blending.
- **Single-buffer binary downloads (`memory.ts`)**: Streams large ONNX weights directly into one pre-allocated `Uint8Array(Content-Length)`, eliminating the 2× chunk-concatenation peak (~461 MB saved on TripoSR, ~94 MB saved on BiRefNet).
- **Watertight Z-slab 256³ marching cubes (`marchingCubes.ts`)**: Streams fine 256³ density refinement and marching cubes in 16-slice Z-slabs (~4.4 MB slab vs ~67 MB full volume) with a sliding 2-slice topological integer vertex cache (<100 KB vs ~150 MB string map), producing a bit-for-bit identical 256³ mesh.
- **Crash-resume breadcrumb & `?debug=1` HUD (`diagnostics.ts`, `DebugOverlay.tsx`)**: Persists the active stage to `localStorage` before each heavy step so an OS tab kill shows **"Last run crashed at: `<stage>`"** on reload with a copyable report. Append `?debug=1` to view the live stage, active/terminated worker, EP, and available memory signals (`?ep=webgpu` / `?ep=wasm` overrides execution provider for testing).
- **In-browser Q-chunked attention rewrite (`onnxAttentionChunker.ts`)**: `cgb/triposr-onnx-webgpu` (`triplane_q8.onnx`) ships 44 unfused `MatMul → Softmax → MatMul` attention blocks over `16 × 3072 × 3072` fp32 tensors (two 604 MB matrices live simultaneously, pushing WASM inference to **1,757 MB**). Before creating the encoder session on WASM/iOS, Photo3D rewrites the 0.84 MB protobuf in memory (~75 ms, touching 0 bytes of the 461 MB external weight file) to split queries into 32 uniform chunks (`3072 / 32 = 96` tokens/chunk, 18.8 MB/tensor), cutting measured `tripo:encoder:infer` WASM peak from **1,757 MB → 962 MB** (~5e-7 numerical parity with desktop).
- **Measured ORT WASM peaks**: `U²-Net-p` on iOS = **219 MB** WASM (desktop keeps `BiRefNet Lite`, which takes 2,138 MB in WASM); Q-chunked `triplane_q8` = **515 MB** session / **962 MB** inference peak (lower than the ~1.05 GB `create-session` peak with 461 MB external data); `decoder.onnx` + Z-slab 256³ MC = **~80 MB**.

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

### On-device 3D model (TripoSR)

Same ONNX weights everywhere (`cgb/triposr-onnx-webgpu`, ~485 MB):

1. Drop a single photo, several angles around the subject, or a short orbit video (`.mp4` / `.mov` / `.webm`). Sharpness + parallax scoring picks a Hero frame for shape and up to three side/back views for colour.
2. After depth preview, click **On-device 3D**.
3. Subject cutout (BiRefNet Lite with U²-Net-p fallback) → mid-grey 0.85 framing → triplane encode → adaptive coarse/mid shell → serialized Z-slab 256³ marching cubes → Taubin smooth → chunked vertex colour → depth-gated front colour projection → optional silhouette-matched aux views projected onto back/left/right UV charts (remaining gaps still use harmonic fill).
4. Orbit freely (full 360°). **Download GLB** exports the mesh.

Tip: walk slowly around the subject (or shoot front + back + both sides). TripoSR is still single-image for geometry — multi-view mainly lifts back/side texture fidelity versus inventing colour from the front alone.

### 3D Space — Video / Live Photo → 3D Gaussian Splatting (3DGS)

An isolated feature tab (**Video / Live Photo → 3D Space** / `?mode=space`, lazy-loaded so the existing single-photo pipeline stays untouched):

1. Drop a short panning video (`.mp4` / `.mov` / `.webm`), an Apple Live Photo pair (`.heic` + `.mov` from Files/Finder), a multi-angle photo burst, or an existing 3DGS file (`.ply` / `.spz` / `.sog` / `.splat` / `.ksplat` / `.rad`) — or click **Try sample 3DGS space** for an instant on-device walkthrough.
2. Client-side Laplacian sharpness scoring selects the crispest keyframes in the browser and inspects HEIC boxes for Apple auxiliary depth metadata. Multi-angle stills prefer visual coverage over file order, then reorder by estimated camera yaw after pose estimation.
3. Click **On-device 3DGS (private)** to run [`onnx-community/depth-anything-v3-small`](https://huggingface.co/onnx-community/depth-anything-v3-small) (~100 MB, Apache-2.0, cached locally) inside an isolated ephemeral Web Worker (WebGPU on desktop, WASM on iOS Safari — freed immediately when done). It jointly predicts multi-view camera poses, intrinsics, depth, and confidence, then synthesizes surface-aligned anisotropic 3D Gaussian Splats (`.ply`) with voxel fusion entirely in your browser. Wide multi-photo / walk-around captures enable **wide-orbit coverage**: denser side-angle backup surfels, photometric ghost rejection for moving people, and Walk navigation when the camera arc is large enough.
4. Explore the space in real time via [`@sparkjsdev/spark`](https://github.com/sparkjsdev/spark/) (WebGL2) with first-person **Walk / Fly** (`WASD`, `Q`/`E`, drag-to-look, double-click teleport, mobile thumbstick + gyro), **Orbit** toggle, **Auto tour**, **Flip up**, and **Download PLY / SPZ** export.

Tip for true 360° rooms: walk slowly around the space (or shoot 6–12 stills spanning as much of a circle as you can). Coverage outside the photographed arcs is filled heuristically; angles you never captured cannot be reconstructed from thin air.

### Paper Tools — Batch Worksheet Handwriting Cleaner → PDF

An extensible study & paper utility tab (**Paper Tools** / `?mode=paper`, lazy-loaded via `src/paper/toolsRegistry.ts` so additional worksheet/study tools can be registered cleanly in the future):

1. Drop a batch of student paper photos/scans (`.jpg` / `.png` / `.webp` or scanned `.pdf`), click **Scan with camera**, or click **Try 2-page sample worksheet**.
2. Camera scan (and angled photos you upload) detects the four page corners in the browser, shows them as draggable handles, and perspective-warps the sheet to a flat upright page before the PDF is built. A live edge outline is drawn on the camera preview. If detection is unsure, use the full photo or drag the corners. Optional **Enhanced** and **Black & white** document filters sit alongside the handwriting cleaner. Heavy detection stays inside the Paper tab and only runs when you scan or open a photo.
3. Runs 100% in-browser illumination flattening & paper whitening, blue/red/green pen & highlighter removal (preserving printed black text underneath highlighters), graphite pencil working-step removal, and optional connected-component black-pen working-step cleanup while preserving printed questions, answer lines, tables, and diagrams.
4. Inspect results with **Split compare** or **Removed mask**, fine-tune with **Erase / Restore brush & box** touch-up tools (with Undo/Redo), rotate/deskew/reorder pages, and apply settings across the whole batch.
5. Export a print-ready multi-page **PDF** (`A4` / `Letter` / `Fit`, `Auto` / `Portrait` / `Landscape`, margins, and `1 / sheet` or `2-up` layout) or open directly for printing. Cropped scans pick A4, Letter, or a fitted page from the sheet's aspect, in the matching orientation.

### Local GLB API (optional standalone dev server in `server/`)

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
