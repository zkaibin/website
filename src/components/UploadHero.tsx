import { useCallback, useRef, useState, type DragEvent, type ChangeEvent } from 'react'

interface Props {
  disabled?: boolean
  onFile: (file: File) => void
}

export default function UploadHero({ disabled, onFile }: Props) {
  const inputRef = useRef<HTMLInputElement>(null)
  const glbInputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)

  const accept = useCallback(
    (file: File | undefined | null) => {
      if (!file || disabled) return
      onFile(file)
    },
    [disabled, onFile],
  )

  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDragging(false)
    accept(e.dataTransfer.files?.[0])
  }

  const onChange = (e: ChangeEvent<HTMLInputElement>) => {
    accept(e.target.files?.[0])
    e.target.value = ''
  }

  return (
    <section className="hero" aria-label="Photo3D upload">
      <div className="hero-atmosphere" aria-hidden="true" />
      <div className="hero-grain" aria-hidden="true" />

      <div className="hero-content">
        <p className="hero-kicker">On-device 3D</p>
        <h1 className="brand">Photo3D</h1>
        <p className="hero-lede">
          Drop a photo to generate a full 360° 3D model on-device, or open a
          saved <code>.glb</code> exported from Photo3D or Blender.
        </p>

        <div
          className={`dropzone ${dragging ? 'is-dragging' : ''} ${disabled ? 'is-disabled' : ''}`}
          onDragEnter={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragOver={(e) => e.preventDefault()}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault()
              inputRef.current?.click()
            }
          }}
          onClick={() => !disabled && inputRef.current?.click()}
          aria-label="Upload a photo or .glb model"
        >
          <span className="dropzone-title">Drop a photo or .glb here</span>
          <span className="dropzone-sub">or click to choose · JPEG / PNG / WebP / GLB</span>
          <span className="dropzone-cta">Open photo</span>
        </div>

        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          hidden
          onChange={onChange}
          disabled={disabled}
        />

        {/* Omit `accept` intentionally so iOS/macOS Safari Files never grays out .glb files. */}
        <input
          ref={glbInputRef}
          type="file"
          hidden
          onChange={onChange}
          disabled={disabled}
        />

        <div className="space-sample-row">
          <button
            type="button"
            className="btn ghost"
            onClick={() => !disabled && glbInputRef.current?.click()}
            disabled={disabled}
          >
            Open saved .glb
          </button>
        </div>

        <p className="privacy-note">
          On-device depth, 3D generation, and <code>.glb</code> viewing stay in
          your browser — your files are never uploaded.
        </p>
      </div>
    </section>
  )
}
