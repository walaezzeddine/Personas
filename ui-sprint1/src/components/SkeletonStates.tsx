export default function SkeletonStates() {
  return (
    <div className="skeleton-states">
      <div className="state-block">
        <h3>Génération en cours</h3>
        <div className="skeleton-steps-animated">
          {[1, 2, 3, 4].map((idx) => (
            <div key={idx} className={`skeleton-step-animated ${idx === 1 ? 'active' : 'pending'}`}>
              <div className="skeleton-step-dot" />
              <div className="skeleton-step-line short" />
            </div>
          ))}
        </div>
      </div>

      <div className="state-block">
        <h3>Exécution en cours</h3>
        <div className="badges">
          <span className="badge running">1. Open page</span>
          <span className="badge pending">2. Fill</span>
          <span className="badge pending">3. Submit</span>
        </div>
      </div>

      <div className="state-block">
        <h3>Progression</h3>
        <div className="loading-bar">
          <div className="loading-bar-fill animated-progress" />
        </div>
        <p className="muted" style={{ marginTop: '8px' }}>Veuillez patienter…</p>
      </div>
    </div>
  )
}
