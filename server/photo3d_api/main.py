"""
Local Photo3D API — image → GLB for Mac Mini / LAN hosts.

  cd server
  python -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  python -m photo3d_api

Then: POST /v1/image-to-glb with multipart field `image`.
"""

from __future__ import annotations

import io
import os
import time
from typing import Annotated

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image

from . import __version__
from .pipeline import image_to_glb, model_info

app = FastAPI(
  title='Photo3D local GLB API',
  version=__version__,
  description='Convert a single image to a vertex-coloured GLB via TripoSR ONNX. '
  'Designed to run on a Mac Mini (CoreML) or any CPU host on your LAN.',
)

# Local / LAN SPA callers (Vite dev, GitHub Pages over localhost tunnel, etc.)
_origins = os.environ.get(
  'PHOTO3D_CORS_ORIGINS',
  'http://localhost:5173,http://127.0.0.1:5173,https://zkaibin.github.io',
).split(',')
app.add_middleware(
  CORSMiddleware,
  allow_origins=[o.strip() for o in _origins if o.strip()],
  allow_methods=['GET', 'POST', 'OPTIONS'],
  allow_headers=['*'],
)


def _check_token(authorization: str | None) -> None:
  expected = os.environ.get('PHOTO3D_API_TOKEN', '').strip()
  if not expected:
    return
  if not authorization or not authorization.startswith('Bearer '):
    raise HTTPException(status_code=401, detail='Bearer token required.')
  token = authorization.removeprefix('Bearer ').strip()
  if token != expected:
    raise HTTPException(status_code=403, detail='Invalid token.')


@app.get('/health')
def health() -> dict:
  return {
    'ok': True,
    'version': __version__,
    'service': 'photo3d-glb-api',
  }


@app.get('/v1/info')
def info(
  authorization: Annotated[str | None, Header()] = None,
) -> dict:
  _check_token(authorization)
  try:
    return {'ok': True, **model_info()}
  except Exception as exc:  # noqa: BLE001 — surface load errors to operator
    raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post('/v1/image-to-glb')
async def create_glb(
  image: UploadFile = File(..., description='JPEG/PNG/WebP hero photo (geometry)'),
  aux: list[UploadFile] | None = File(
    default=None,
    description='Optional side/back photos (up to 3). Browser SPA uses these for '
    'back/side texture; the local API currently uses the hero image only for '
    'geometry+texture (aux accepted for forward-compatible clients).',
  ),
  resolution: int = Query(
    256,
    ge=48,
    le=256,
    description='Adaptive marching-cubes grid (256 default)',
  ),
  authorization: Annotated[str | None, Header()] = None,
) -> Response:
  _check_token(authorization)

  raw = await image.read()
  if not raw:
    raise HTTPException(status_code=400, detail='Empty upload.')
  max_bytes = int(os.environ.get('PHOTO3D_MAX_UPLOAD_MB', '25')) * 1024 * 1024
  if len(raw) > max_bytes:
    raise HTTPException(status_code=413, detail='Image too large.')

  aux_count = 0
  if aux:
    for extra in aux[:3]:
      extra_raw = await extra.read()
      if extra_raw:
        aux_count += 1

  try:
    pil = Image.open(io.BytesIO(raw))
    pil.load()
  except Exception as exc:  # noqa: BLE001
    raise HTTPException(status_code=400, detail=f'Invalid image: {exc}') from exc

  t0 = time.perf_counter()
  try:
    glb = image_to_glb(pil, resolution=resolution)
  except Exception as exc:  # noqa: BLE001
    raise HTTPException(status_code=500, detail=str(exc)) from exc
  elapsed = time.perf_counter() - t0

  base = (image.filename or 'photo').rsplit('.', 1)[0]
  filename = f'{base}-photo3d.glb'
  return Response(
    content=glb,
    media_type='model/gltf-binary',
    headers={
      'Content-Disposition': f'attachment; filename="{filename}"',
      'X-Photo3D-Seconds': f'{elapsed:.2f}',
      'X-Photo3D-Resolution': str(resolution),
      'X-Photo3D-Bytes': str(len(glb)),
      'X-Photo3D-Aux-Accepted': str(aux_count),
    },
  )
