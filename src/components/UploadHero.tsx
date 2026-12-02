import { useCallback, useRef, useState, type DragEvent, type ChangeEvent } from 'react'

interface Props {
  disabled?: boolean
  onFile: (file: File) => void
}

export default function UploadHero({ disabled, onFile }: Props) {
  const inputRef = useRef<HTMLInputElement>(null)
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
        <p className="hero-kicker">On-device &amp; Cloud 3D</p>
        <h1 className="brand">Photo3D</h1>
        <p className="hero-lede">
          Drop a photo. Generate a full 360° 3D model on-device in your browser
          or via free Cloud GLB — then orbit and download as GLB.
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
          aria-label="Upload a photo"
        >
          <span className="dropzone-title">Drop a photo here</span>
          <span className="dropzone-sub">or click to choose · JPEG / PNG / WebP</span>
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

        <p className="privacy-note">
          On-device depth &amp; 3D stay in your browser. Cloud GLB is opt-in.
        </p>
      </div>
    </section>
  )
}
