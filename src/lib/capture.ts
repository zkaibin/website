/** Export the current WebGL canvas frame as a PNG download. */
export async function downloadCanvasPng(
  canvas: HTMLCanvasElement,
  fileName = 'photo3d-view.png',
): Promise<void> {
  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob((b) => resolve(b), 'image/png'),
  )

  if (!blob) {
    // Fallback for older Safari quirks
    const dataUrl = canvas.toDataURL('image/png')
    triggerDownload(dataUrl, fileName)
    return
  }

  await downloadBlob(blob, fileName)
}

/** Trigger a browser download for any Blob (PNG, GLB, …). */
export async function downloadBlob(
  blob: Blob,
  fileName: string,
): Promise<void> {
  const url = URL.createObjectURL(blob)
  triggerDownload(url, fileName)
  setTimeout(() => URL.revokeObjectURL(url), 4_000)
}

function triggerDownload(href: string, fileName: string): void {
  const a = document.createElement('a')
  a.href = href
  a.download = fileName
  a.rel = 'noopener'
  document.body.appendChild(a)
  a.click()
  a.remove()
}
