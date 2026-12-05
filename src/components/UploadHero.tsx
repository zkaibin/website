import { useCallback, useRef, useState, type DragEvent, type ChangeEvent } from 'react'

interface Props {
  disabled?: boolean
  /** Multi-file drop: photos, orbit video, or a single .glb */
  onFiles: (files: File[]) => void
}

export default function UploadHero({ disabled, onFiles }: Props) {
  const inputRef = useRef<HTMLInputElement>(null)
  const glbInputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)

  const acceptList = useCallback(
    (list: FileList | null | undefined) => {
      if (!list || list.length === 0 || disabled) return
      onFiles(Array.from(list))
    },
    [disabled, onFiles],
  )

  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDragging(false)
    acceptList(e.dataTransfer.files)
  }

  const onChange = (e: ChangeEvent<HTMLInputElement>) => {
    acceptList(e.target.files)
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
          Drop a photo, a short orbit video, or several angles for a fuller
          360° model — extras improve back and side colour on the{' '}
          <code>.glb</code>. Or open a saved export from Photo3D / Blender.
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
          aria-label="Upload photos, orbit video, or a .glb model"
        >
          <span className="dropzone-title">Drop photos, video, or .glb</span>
          <span className="dropzone-sub">
            JPEG / PNG / WebP · MP4 / MOV / WebM · multi-angle burst · GLB
          </span>
          <span className="dropzone-cta">Choose files</span>
        </div>

        {/* Omit restrictive `accept` so multi-select + video stay available on iOS. */}
        <input
          ref={inputRef}
          type="file"
          multiple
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
          your browser — your files are never uploaded. Orbit video and extra
          angles stay on-device too; they only refine back/side texture.
        </p>
      </div>
    </section>
  )
}
