import { useEffect } from 'react'
import { getDisplayPersonaName, getDisplayPersonaTitle } from './utils/personaDisplay'
import type { PersonaData } from './types'


interface PersonaDetailModalProps {
  persona: PersonaData
  onClose: () => void
}

export function PersonaDetailModal({ persona, onClose }: PersonaDetailModalProps) {
  const displayedActions =
    persona.scenario?.key_actions &&
    Array.isArray(persona.scenario.key_actions) &&
    persona.scenario.key_actions.length > 0
      ? persona.scenario.key_actions
      : persona.actions_site || []
  const displayedActionsTitle =
    persona.scenario?.key_actions &&
    Array.isArray(persona.scenario.key_actions) &&
    persona.scenario.key_actions.length > 0
      ? 'Test Scenario Steps'
      : 'Likely Site Actions'

  useEffect(() => {
    const handleEscape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', handleEscape)
    return () => document.removeEventListener('keydown', handleEscape)
  }, [onClose])

  return (
    <>
      <div className="modal-backdrop" onClick={onClose} />
      <div className="modal-dialog">
        <div className="modal-content">
          <div className="modal-header">
            <h2 className="modal-title">{getDisplayPersonaTitle(persona)}</h2>
            <p className="persona-modal-subtitle">{getDisplayPersonaName(persona.nom)}</p>
            <button
              type="button"
              className="modal-close"
              onClick={onClose}
              aria-label="Close"
            >
              ✕
            </button>
          </div>

          {persona.general_description && (
            <div className="persona-summary-section">
              <h3 className="section-title">📝 General Description</h3>
              <p>{persona.general_description}</p>
            </div>
          )}

          {persona.behavioral_profile?.summary && (
            <div className="persona-summary-section">
              <h3 className="section-title">🧠 Behavioral Summary</h3>
              <p>{persona.behavioral_profile.summary}</p>
            </div>
          )}
          <div className="modal-body">
            {/* Primary Objective */}
            {persona.objectif && (
              <div className="detail-section">
                <h3 className="section-title">🎯 Objective</h3>
                <p className="detail-text">{persona.objectif}</p>
              </div>
            )}

            {/* Core Profile */}
            <div className="detail-section">
              <h3 className="section-title">👤 Profile</h3>
              <div className="profile-grid">
                {persona.device && (
                  <div className="profile-item">
                    <span className="profile-label">Device Preference</span>
                    <span className="profile-value">{persona.device}</span>
                  </div>
                )}
                {persona.vitesse_navigation && (
                  <div className="profile-item">
                    <span className="profile-label">Navigation Speed</span>
                    <span className="profile-value">{persona.vitesse_navigation}</span>
                  </div>
                )}
                {persona.style_navigation && (
                  <div className="profile-item">
                    <span className="profile-label">Navigation Style</span>
                    <span className="profile-value">{persona.style_navigation}</span>
                  </div>
                )}
                {persona.patience_attente_sec && (
                  <div className="profile-item">
                    <span className="profile-label">Wait Patience</span>
                    <span className="profile-value">{persona.patience_attente_sec}s</span>
                  </div>
                )}
                {persona.tolerance_erreurs && (
                  <div className="profile-item">
                    <span className="profile-label">Error Tolerance</span>
                    <span className="profile-value">{persona.tolerance_erreurs}</span>
                  </div>
                )}
              </div>
            </div>

            {/* Motivation */}
            {persona.motivation_principale && (
              <div className="detail-section">
                <h3 className="section-title">💡 Motivation</h3>
                <p className="detail-text">{persona.motivation_principale}</p>
              </div>
            )}

            {/* Scenario steps when available; otherwise persona-level likely actions */}
            {displayedActions.length > 0 && (
              <div className="detail-section">
                <h3 className="section-title">⚡ {displayedActionsTitle}</h3>
                <ol className="detail-list actions-list">
                  {displayedActions.map((action, idx) => (
                    <li key={idx}>{action}</li>
                  ))}
                </ol>
              </div>
            )}

            {/* Behavior Patterns */}
            {persona.patterns_comportement && Array.isArray(persona.patterns_comportement) && persona.patterns_comportement.length > 0 && (
              <div className="detail-section">
                <h3 className="section-title">📊 Behavior Patterns</h3>
                <ul className="detail-list">
                  {persona.patterns_comportement.map((pattern, idx) => (
                    <li key={idx}>{pattern}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Feature Exploration */}
            {persona.exploration_fonctionnalites && Array.isArray(persona.exploration_fonctionnalites) && persona.exploration_fonctionnalites.length > 0 && (
              <div className="detail-section">
                <h3 className="section-title">🔍 Feature Exploration</h3>
                <ul className="detail-list">
                  {persona.exploration_fonctionnalites.map((feature, idx) => (
                    <li key={idx}>{feature}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Specific Behaviors/Quirks */}
            {persona.comportements_specifiques && Array.isArray(persona.comportements_specifiques) && persona.comportements_specifiques.length > 0 && (
              <div className="detail-section">
                <h3 className="section-title">🔄 Specific Behaviors</h3>
                <ul className="detail-list">
                  {persona.comportements_specifiques.map((behavior, idx) => (
                    <li key={idx}>{behavior}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Pain Points */}
            {persona.douleurs && Array.isArray(persona.douleurs) && persona.douleurs.length > 0 && (
              <div className="detail-section">
                <h3 className="section-title">⚠️ Pain Points & Frustrations</h3>
                <ul className="detail-list pain-points">
                  {persona.douleurs.map((pain, idx) => (
                    <li key={idx}>{pain}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          <div className="modal-footer">
            <button
              type="button"
              className="btn btn-primary"
              onClick={onClose}
            >
              Close
            </button>
          </div>
        </div>
      </div>
    </>
  )
}
