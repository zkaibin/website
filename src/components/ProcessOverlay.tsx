interface Props {
  label: string
  progress: number
  onCancel: () => void
}

export default function ProcessOverlay({ label, progress, onCancel }: Props) {
  const pct = Math.max(0, Math.min(100, Math.round(progress)))

  return (
    <div className="process-overlay" role="status" aria-live="polite">
      <div className="process-panel">
        <p className="process-brand">Photo3D</p>
        <h2 className="process-title">Building your space</h2>
        <p className="process-label">{label}</p>
        <div className="process-bar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
          <div className="process-bar-fill" style={{ width: `${pct}%` }} />
        </div>
        <p className="process-pct">{pct}%</p>
        <button type="button" className="btn ghost" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </div>
  )
}
