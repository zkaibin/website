export type AppMode = 'photo' | 'space' | 'paper'

interface ModeSwitchProps {
  activeMode: AppMode
  onSelectMode: (mode: AppMode) => void
}

export default function ModeSwitch({
  activeMode,
  onSelectMode,
}: ModeSwitchProps) {
  return (
    <nav className="mode-switch" aria-label="Feature mode">
      <button
        type="button"
        className={`mode-switch-btn ${activeMode === 'photo' ? 'is-active' : ''}`}
        aria-current={activeMode === 'photo' ? 'page' : undefined}
        onClick={() => onSelectMode('photo')}
      >
        <span className="mode-label-full">Photo → 3D Model</span>
        <span className="mode-label-short">Photo 3D</span>
      </button>
      <button
        type="button"
        className={`mode-switch-btn ${activeMode === 'space' ? 'is-active' : ''}`}
        aria-current={activeMode === 'space' ? 'page' : undefined}
        onClick={() => onSelectMode('space')}
      >
        <span className="mode-label-full">Video / Live Photo → 3D Space</span>
        <span className="mode-label-short">3D Space</span>
        <span className="mode-badge">3DGS</span>
      </button>
      <button
        type="button"
        className={`mode-switch-btn ${activeMode === 'paper' ? 'is-active' : ''}`}
        aria-current={activeMode === 'paper' ? 'page' : undefined}
        onClick={() => onSelectMode('paper')}
      >
        Paper Tools
        <span className="mode-badge mode-badge-mint">Tools</span>
      </button>
    </nav>
  )
}
