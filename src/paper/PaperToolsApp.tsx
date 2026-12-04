import { useState } from 'react'
import ModeSwitch, { type AppMode } from '../components/ModeSwitch'
import type { DeviceProfile } from '../lib/device'
import { PAPER_TOOLS, type PaperToolId } from './toolsRegistry'
import WorksheetCleanerTool from './WorksheetCleanerTool'

interface PaperToolsAppProps {
  profile: DeviceProfile | null
  onSwitchMode: (mode: AppMode) => void
}

export default function PaperToolsApp({
  profile,
  onSwitchMode,
}: PaperToolsAppProps) {
  const [activeTool, setActiveTool] = useState<PaperToolId>(
    PAPER_TOOLS[0]!.id,
  )

  return (
    <div className="paper-app">
      <ModeSwitch activeMode="paper" onSelectMode={onSwitchMode} />

      {PAPER_TOOLS.length > 1 && (
        <nav className="paper-tool-tabs" aria-label="Paper studio tools">
          {PAPER_TOOLS.map((tool) => (
            <button
              key={tool.id}
              type="button"
              className={`btn ghost paper-chip ${activeTool === tool.id ? 'is-active' : ''}`}
              onClick={() => setActiveTool(tool.id)}
            >
              {tool.shortName}
              <span className="mode-badge mode-badge-mint">{tool.badge}</span>
            </button>
          ))}
        </nav>
      )}

      {activeTool === 'handwriting-cleaner' && (
        <WorksheetCleanerTool profile={profile} />
      )}
    </div>
  )
}
