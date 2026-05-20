import SkeletonStates from '../components/SkeletonStates'

type Props = {
  state: 'idle' | 'generating' | 'running'
  error: string
  onOpenScript: () => void
  onRegenerate: () => void
}

export default function StatesScreen({ state, error, onOpenScript, onRegenerate }: Props) {
  const isGenerating = state === 'generating'
  const isRunning = state === 'running'

  if (isGenerating || isRunning) {
    return (
      <section className="panel full">
        <h2>États de chargement et erreur</h2>
        <SkeletonStates />
      </section>
    )
  }

  return (
    <section className="panel full">
      <h2>États de chargement et erreur</h2>

      <div className="state-block">
        <h3>Génération en cours</h3>
        <div className="skeleton">
          <div className="line short" />
          <div className="line" />
          <div className="line medium" />
        </div>
        <p className="muted">
          {isGenerating ? 'Le modèle génère le script, veuillez patienter…' : 'État inactif.'}
        </p>
      </div>

      <div className="state-block">
        <h3>Exécution en cours</h3>
        <div className="badges">
          <span className={`badge ${isRunning ? 'running' : 'pending'}`}>1. Open page</span>
          <span className={`badge ${isRunning ? 'running' : 'pending'}`}>2. Fill</span>
          <span className={`badge ${isRunning ? 'running' : 'pending'}`}>3. Submit</span>
        </div>
      </div>

      <div className="state-block">
        <h3>Erreur d'exécution</h3>
        <div className="error-panel">
          <strong>{error ? 'Erreur détectée' : 'Aucune erreur courante'}</strong>
          <p className="muted">
            {error || 'Le dernier run ne contient pas d\'erreur.'}
          </p>
          <div className="error-actions">
            <button onClick={onOpenScript}>Modifier le script</button>
            <button className="alt" onClick={onRegenerate}>Régénérer</button>
          </div>
        </div>
      </div>
    </section>
  )
}
