import SkeletonResults from '../components/SkeletonResults'

type Props = {
  result: {
    status: string
    durationMs: number
    logs: unknown[]
    errorMessage: string
    screenshotBase64: string | null
  } | null
  loading?: boolean
}

function getStepName(entry: unknown, index: number): string {
  if (!entry || typeof entry !== 'object') return `Step ${index + 1}`
  const row = entry as { action?: string; tool?: string; step?: number }
  return row.action || row.tool || `Step ${row.step ?? index + 1}`
}

function getStepDuration(entry: unknown): number {
  if (!entry || typeof entry !== 'object') return 0
  const row = entry as { duration_ms?: number; duration?: number }
  if (Number.isFinite(row.duration_ms)) return Number(row.duration_ms)
  if (Number.isFinite(row.duration)) return Number(row.duration)
  return 0
}

function hasStepError(entry: unknown): string {
  if (!entry || typeof entry !== 'object') return ''
  const row = entry as { error?: string | null; response?: string }
  return row.error || ''
}

export default function ResultsScreen({ result, loading }: Props) {
  const steps = (result?.logs || []).slice(0, 12)

  if (loading && !result) {
    return (
      <section className="panel full">
        <h2>Résultats d'exécution</h2>
        <SkeletonResults />
      </section>
    )
  }

  if (!result) {
    return (
      <section className="panel full">
        <h2>Résultats d'exécution</h2>
        <p className="status">Aucun résultat disponible. Lance un test d'abord.</p>
      </section>
    )
  }

  return (
    <section className="panel full">
      <h2>Résultats d'exécution</h2>
      <div className="results-meta">
        <div className={`status-badge ${result?.status === 'success' || result?.status === 'completed' ? 'success' : 'error'}`}>
          {result?.status === 'success' || result?.status === 'completed' ? 'Succès' : (result?.status || 'N/A')}
        </div>
        <div className="meta-item">Durée: <strong>{((result?.durationMs || 0) / 1000).toFixed(1)}s</strong></div>
      </div>

      {result?.errorMessage && <p className="status status-error">{result.errorMessage}</p>}

      <div className="results-grid">
        <div className="steps">
          <h3>Détails des étapes</h3>
          {steps.length === 0 && <p className="status">Aucun log d'exécution disponible.</p>}
          {steps.map((s, i) => {
            const err = hasStepError(s)
            const duration = getStepDuration(s)
            return (
            <div key={i} className={`step ${err ? 'error' : 'success'}`}>
              <div className="step-left">
                <div className="step-name">{getStepName(s, i)}</div>
                <div className="step-duration">{duration}ms</div>
              </div>
              <div className="step-right">{err ? '✗' : '✓'}</div>
              {err && <div className="step-error">{err}</div>}
            </div>
            )
          })}
        </div>

        {result?.screenshotBase64 && (
          <div className="screenshot">
            <h3>Capture finale</h3>
            <img src={`data:image/png;base64,${result.screenshotBase64}`} alt="screenshot" />
          </div>
        )}
      </div>
    </section>
  )
}
