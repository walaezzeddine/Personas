export interface BehavioralProfile {
  summary?: string
  navigation_pattern?: string
  decision_style?: string
  exploration_depth?: string
  friction_tolerance?: string
  attention_style?: string
  exit_behavior?: string
  risk_appetite?: string
  patience_pattern?: string
  quitting_rule?: string
  detail_focus?: string
  confidence_threshold?: string
}

export interface PersonaScenario {
  name?: string
  objectif?: string
  description?: string
  key_actions?: string[]
  success_criteria?: string[]
}

export interface QualityScores {
  realism?: number
  task_fit?: number
  grounding?: number
  uniqueness?: number
}

export interface PersonaData {
  id: string
  nom?: string
  name?: string
  persona_title?: string
  persona_type?: string
  speed?: string
  vitesse_navigation?: string
  device?: string
  website_domain?: string
  website_id?: string
  objective?: string
  objectif?: string
  is_active?: boolean
  sensibilite_prix?: string
  tolerance_erreurs?: string
  patience_attente_sec?: number
  style_navigation?: string
  comportements_specifiques?: string[]
  motivation_principale?: string
  douleurs?: string[]
  actions_site?: string[]
  scenario?: PersonaScenario
  patterns_comportement?: string[]
  exploration_fonctionnalites?: string[]
  general_description?: string
  description?: string
  behavioral_profile?: BehavioralProfile
  quality_score?: number
  quality_scores?: QualityScores
}
