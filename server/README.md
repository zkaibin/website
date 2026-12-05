# Photo3D local GLB API

Run image → GLB on a **Mac Mini** (or any LAN machine) with the same TripoSR ONNX weights as the browser app. Photos stay on your network — nothing is sent to Hugging Face cloud Spaces.

## Requirements

- Python 3.10+
- ~1 GB disk for ONNX weights (downloaded once to `~/.cache/photo3d/`)
- macOS Apple Silicon: onnxruntime uses **CoreML** when available  
- Otherwise: CPU (slower; still fine for occasional jobs)

This is **not** the CUDA/PyTorch TripoSR stack. Macs have no CUDA; this ONNX path is the supported Mac Mini setup.

## Setup (Mac Mini)

```bash
cd server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
# Loopback only (default)
python -m photo3d_api

# LAN (other devices on Wi‑Fi can call the Mini)
PHOTO3D_HOST=0.0.0.0 PHOTO3D_PORT=8787 python -m photo3d_api

# Optional shared secret
PHOTO3D_API_TOKEN=my-secret python -m photo3d_api
```

Open API docs: [http://127.0.0.1:8787/docs](http://127.0.0.1:8787/docs)

## API

| Method | Path | Body | Result |
|---|---|---|---|
| `GET` | `/health` | — | `{ ok: true }` |
| `GET` | `/v1/info` | — | Model id / device / cache |
| `POST` | `/v1/image-to-glb` | `multipart/form-data` field `image` (+ optional `aux` side photos) | binary `.glb` |

Optional query: `resolution=96` (48–160). Higher = slower / denser mesh.

The browser SPA projects optional orbit photos / video keyframes onto back/left/right UV charts. This local API still builds geometry+texture from the hero `image` today; extra `aux` files are accepted for forward-compatible clients (`X-Photo3D-Aux-Accepted` reports how many were received).

```bash
curl -sS -X POST 'http://127.0.0.1:8787/v1/image-to-glb?resolution=96' \
  -F 'image=@photo.jpg' \
  -o photo-photo3d.glb

# Optional aux angles (accepted; hero drives the mesh today):
curl -sS -X POST 'http://127.0.0.1:8787/v1/image-to-glb' \
  -F 'image=@front.jpg' \
  -F 'aux=@back.jpg' \
  -F 'aux=@left.jpg' \
  -o multi-photo3d.glb

# With token:
curl -sS -X POST 'http://127.0.0.1:8787/v1/image-to-glb' \
  -H 'Authorization: Bearer my-secret' \
  -F 'image=@photo.jpg' \
  -o out.glb
```

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `PHOTO3D_HOST` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN) |
| `PHOTO3D_PORT` | `8787` | Port |
| `PHOTO3D_API_TOKEN` | _(empty)_ | If set, require `Authorization: Bearer …` |
| `PHOTO3D_MODEL_CACHE` | `~/.cache/photo3d/triposr-onnx` | ONNX weight directory |
| `PHOTO3D_MAX_UPLOAD_MB` | `25` | Upload size cap |
| `PHOTO3D_CORS_ORIGINS` | localhost Vite + GitHub Pages | Allowed browser origins |

## launchd (optional, keep Mini API always on)

Create `~/Library/LaunchAgents/com.photo3d.glb-api.plist` pointing at the venv’s `python -m photo3d_api`, then:

```bash
launchctl load ~/Library/LaunchAgents/com.photo3d.glb-api.plist
```

## Notes

- First request downloads ~485 MB of ONNX weights.
- Densify is intentionally tiled / slow (same as the browser path). Prefer `resolution=96` first.
- Subject matte is a lightweight heuristic; for people/complex scenes, crop tightly or use a clean background.
