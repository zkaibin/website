"""python -m photo3d_api"""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
  host = os.environ.get('PHOTO3D_HOST', '127.0.0.1')
  port = int(os.environ.get('PHOTO3D_PORT', '8787'))
  uvicorn.run(
    'photo3d_api.main:app',
    host=host,
    port=port,
    reload=False,
  )


if __name__ == '__main__':
  main()
