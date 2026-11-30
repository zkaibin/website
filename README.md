# Photo3D

Client-only SPA: upload a photo → on-device monocular depth → textured parallax mesh → orbit → save a PNG from a new angle.

**Live:** [https://zkaibin.github.io/website/](https://zkaibin.github.io/website/) (project site — Vite `base` is `/website/`)

**Privacy:** inference never leaves the browser. Photos are not uploaded for processing.

## Deploy (GitHub Pages)

CI builds `dist/` and deploys via [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) on every push to `main`.

**One-time setup** (required; the API cannot enable this for you):

1. Open [Settings → Pages](https://github.com/zkaibin/website/settings/pages)
2. Under **Build and deployment → Source**, choose **GitHub Actions**
3. Merge this deploy PR (or re-run the **Deploy GitHub Pages** workflow after enabling)
4. Wait for the workflow to finish, then open https://zkaibin.github.io/website/

No custom domain is configured. This is **not** a user site (`zkaibin.github.io`); the repo name `website` makes it a project site at `/website/`.

## Stack

- Vite + React + TypeScript
- Three.js (OrbitControls + depth mesh)
- Transformers.js + ONNX Runtime Web (WebGPU when available, WASM fallback)

## Depth models

| Tier | Model | Approx. download | When used |
|---|---|---|---|
| **Quality (default)** | Depth Anything V2 **Base** (`onnx-community/depth-anything-v2-base-ONNX`, q8) | ~103 MB | Desktop / higher-memory devices |
| **Fallback** | Depth Anything V2 **Small** (`onnx-community/depth-anything-v2-small-ONNX`, fp16) | ~50 MB | Mobile, low memory, or if Base fails (OOM / unsupported ops) |

Weights download from Hugging Face on first visit and are cached by the browser (`env.useBrowserCache`). Subsequent visits reuse the cache.

Attribution: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Apache-2.0), ONNX exports by onnx-community.

## Run locally

```bash
npm install
npm run dev
```

Open the printed local URL (default `http://localhost:5173`).

Production build:

```bash
npm run build
npm run preview
```

### Notes

- First run downloads the depth model (~50–103 MB). Progress is shown in the UI.
- Chrome / Edge / Firefox desktop recommended; tablets/phones use the fallback path automatically.
- This is **parallax / depth-mesh exploration** from a single photo — not multi-view reconstruction. Occlusions can stretch when you orbit far.

## Scripts

| Command | Description |
|---|---|
| `npm run dev` | Dev server |
| `npm run build` | Typecheck + production bundle |
| `npm run preview` | Serve the production build |
| `npm run lint` | Oxlint |
