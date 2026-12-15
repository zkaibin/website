import { useEffect, useState } from 'react'
import ModeSwitch, { type AppMode } from '../components/ModeSwitch'
import type { DeviceProfile } from '../lib/device'
import IcPhotoTool from './IcPhotoTool'
import {
  PAPER_TOOLS,
  paperToolFromSearchParam,
  type PaperToolId,
} from './toolsRegistry'
import WorksheetCleanerTool from './WorksheetCleanerTool'

interface PaperToolsAppProps {
  profile: DeviceProfile | null
  onSwitchMode: (mode: AppMode) => void
}

function readInitialTool(): PaperToolId {
  if (typeof window === 'undefined') return PAPER_TOOLS[0]!.id
  const fromUrl = paperToolFromSearchParam(
    new URLSearchParams(window.location.search).get('tool'),
  )
  return fromUrl ?? PAPER_TOOLS[0]!.id
}

export default function PaperToolsApp({
  profile,
  onSwitchMode,
}: PaperToolsAppProps) {
  const [activeTool, setActiveTool] = useState<PaperToolId>(readInitialTool)

  useEffect(() => {
    const url = new URL(window.location.href)
    if (activeTool === PAPER_TOOLS[0]!.id) {
      url.searchParams.delete('tool')
    } else {
      url.searchParams.set('tool', activeTool)
    }
    window.history.replaceState({}, '', url)
  }, [activeTool])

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
              aria-current={activeTool === tool.id ? 'page' : undefined}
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
      {activeTool === 'ic-photo' && <IcPhotoTool profile={profile} />}
    </div>
  )
}
