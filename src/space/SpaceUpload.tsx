import {
  useCallback,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from 'react'

export type FrameBudgetPreset = 10 | 16 | 24

interface Props {
  disabled?: boolean
  frameBudget: FrameBudgetPreset
  highDetail: boolean
  onFrameBudgetChange: (frames: FrameBudgetPreset) => void
  onHighDetailChange: (high: boolean) => void
  onFiles: (files: File[]) => void
  onOpenSample: () => void
}

export default function SpaceUpload({
  disabled,
  frameBudget,
  highDetail,
  onFrameBudgetChange,
  onHighDetailChange,
  onFiles,
  onOpenSample,
}: Props) {
  const inputRef = useRef<HTMLInputElement>(null)
  const splatInputRef = useRef<HTMLInputElement>(null)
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
    <section className="hero space-hero" aria-label="3D Space upload">
      <div className="hero-atmosphere space-atmosphere" aria-hidden="true" />
      <div className="hero-grain" aria-hidden="true" />

      <div className="hero-content space-hero-content">
        <p className="hero-kicker">3D Gaussian Splatting · Virtual Space</p>
        <h1 className="brand">Photo3D Space</h1>
        <p className="hero-lede">
          Drop a short panning video, an Apple Live Photo pair, 6–12 multi-angle
          photos around a space, or a saved <code>.ply</code>/<code>.spz</code>/
          <code>.glb</code> file — then walk the reconstructed 3D orbit.
        </p>

        <div
          className={`dropzone space-dropzone ${dragging ? 'is-dragging' : ''} ${disabled ? 'is-disabled' : ''}`}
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
          aria-label="Upload video, Live Photo, photos, or 3DGS splat file"
        >
          <span className="dropzone-title">
            Drop video, Live Photo, multi-angle photos, or 3DGS
          </span>
          <span className="dropzone-sub">
            MP4 / MOV / WebM · Live Photo (.heic/.jpg + .mov) · multi-angle JPG /
            PNG · .ply / .spz / .sog / .splat / .glb
          </span>
          <span className="dropzone-cta">Choose files</span>
        </div>

        {/* Omit `accept` intentionally: iOS/macOS Safari and Android gray out
            unregistered 3DGS extensions (.ply, .spz, .sog, .splat, .ksplat, .rad)
            when `video/*` or `image/*` MIME types are listed in `accept`. */}
        <input
          ref={inputRef}
          type="file"
          multiple
          hidden
          onChange={onChange}
          disabled={disabled}
        />

        <input
          ref={splatInputRef}
          type="file"
          hidden
          onChange={onChange}
          disabled={disabled}
        />

        <div className="space-upload-controls">
          <div className="space-preset-group" role="group" aria-label="Keyframes to sample">
            <span className="space-preset-label">Keyframes</span>
            {([10, 16, 24] as const).map((n) => (
              <button
                key={n}
                type="button"
                className={`btn ghost space-pill ${frameBudget === n ? 'is-active' : ''}`}
                onClick={() => onFrameBudgetChange(n)}
              >
                {n === 10 ? 'Fast · 10' : n === 16 ? 'Balanced · 16' : 'Dense · 24'}
              </button>
            ))}
          </div>

          <label className="space-toggle">
            <input
              type="checkbox"
              checked={highDetail}
              onChange={(e) => onHighDetailChange(e.target.checked)}
            />
            <span>Higher detail (more views &amp; resolution, slower)</span>
          </label>
        </div>

        <div className="space-sample-row">
          <button
            type="button"
            className="btn ghost"
            onClick={() => !disabled && splatInputRef.current?.click()}
            disabled={disabled}
          >
            Open saved .ply / .spz / .glb
          </button>
          <button
            type="button"
            className="btn ghost"
            onClick={onOpenSample}
            disabled={disabled}
          >
            Try sample 3DGS space (on-device)
          </button>
        </div>

        <div className="space-capture-tip">
          <strong>Tip for iPhone Live Photos &amp; videos:</strong> On iOS
          Safari, picking a Live Photo from Photos strips its <code>.MOV</code>{' '}
          motion and HEIC depth map. For best results, record a slow 5–15 s arc
          around your space, or tap <em>••• → Save as Video</em> on a Live
          Photo, or pick the unmodified <code>.HEIC</code> + <code>.MOV</code>{' '}
          pair from Files.
        </div>

        <p className="privacy-note">
          On-device 3DGS (Depth Anything 3 Small ONNX, ~100 MB cached locally)
          and <code>.ply</code>/<code>.spz</code> viewing run 100% in your
          browser — nothing is uploaded.
        </p>
      </div>
    </section>
  )
}
