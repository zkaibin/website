export type PaperToolId = 'handwriting-cleaner' | 'ic-photo'

export interface PaperToolDefinition {
  id: PaperToolId
  name: string
  shortName: string
  badge: string
  description: string
}

/**
 * Registry of study & paper utilities hosted inside the Paper Tools tab.
 * Append new entries here and handle their id in `PaperToolsApp.tsx` to add
 * future worksheet / scanning / study tools without altering tab navigation.
 */
export const PAPER_TOOLS: readonly PaperToolDefinition[] = [
  {
    id: 'handwriting-cleaner',
    name: 'Handwriting Cleaner → PDF',
    shortName: 'Handwriting Cleaner',
    badge: 'PDF',
    description:
      'Batch-scan student papers or worksheets, automatically remove handwriting answers and working steps while keeping original printed questions, and export a print-ready PDF.',
  },
  {
    id: 'ic-photo',
    name: 'IC Photo (Singapore ICA)',
    shortName: 'IC Photo',
    badge: 'ICA',
    description:
      'Take or upload a portrait, auto-frame to Singapore ICA passport / IC size (35×45 mm), and download a 400×514 JPEG for e-Services — entirely on-device.',
  },
] as const

export function paperToolFromSearchParam(
  raw: string | null,
): PaperToolId | null {
  if (!raw) return null
  const match = PAPER_TOOLS.find((t) => t.id === raw)
  return match?.id ?? null
}
