export interface PersonaDisplayFields {
  nom?: string
  name?: string
  persona_title?: string
  persona_type?: string
  general_description?: string
  description?: string
  behavioral_profile?: {
    summary?: string
  }
}

export function getDisplayPersonaName(value?: string | null): string {
  if (!value) return 'Unknown'
  const normalized = value.replace(/\s+/g, ' ').trim()
  const stripped = normalized.replace(/\s*[-–—]\s*(?:Navigateur|Acheteur|Client|Voyageur)\b.*$/i, '')
  return stripped.replace(/\s*[-–—].*$/i, '').trim()
}

export function getDisplayPersonaTitle(persona: PersonaDisplayFields): string {
  const candidates = [
    persona.persona_title,
    persona.persona_type,
    persona.behavioral_profile?.summary,
    persona.general_description,
    persona.description,
  ]
  for (const candidate of candidates) {
    if (candidate && candidate.trim()) {
      return candidate.trim()
    }
  }
  return getDisplayPersonaName(persona.nom || persona.name)
}
